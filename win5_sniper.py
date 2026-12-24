import os
import re
import sys
import json
import time
import random
import argparse
import itertools
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from curl_cffi import requests as cffi_requests

# 既存の sniper_engine.py を読み取り専用でインポート（本番ロジック無改造）
from sniper_engine import (
    JST,
    PLACE_MAP,
    JRASniperAI,
    now_jst,
    safe_get,
    fetch_kaisai_races,
    fetch_shutuba,
    _unpack_odds_data,
    _to_float_odds,
)

WIN5_VERSION = "win5-sc6-v1.0"
LOG_DIR = "win5_logs"
JSONL_PATH = os.path.join(LOG_DIR, "win5_air_log.jsonl")
SUMMARY_CSV_PATH = os.path.join(LOG_DIR, "win5_air_summary.csv")

# 2023-2024実測固定の帯別歪み補正係数（未来リークなし・検証済み）
MULT_2324 = {
    "5-10": 0.795,
    "11-15": 1.127,
    "16-20": 1.372,
    "21-30": 1.141,
    "31+": 0.737,
}

# SC6 確定パラメータ（案Aベースライン）
SC6_PARAMS = {
    "max_boxes": 6,
    "max_total_points": 100,
    "max_box_points": 20,
    "max_per_race": 8,
    "min_horse_edge": 0.85,
    "min_edge_prod": 1.25,
    "max_pop1": 2,
    "pop_sum_min": 14,
    "pop_sum_max": 28,
    "min_target_combos": 20,
    "out_penalty": -2.0,
    # フォールバック条件（既存確定知見）
    "fb_max_runs": 2,
    "fb_min_days": 150,
}


def resolve_model_dir() -> str:
    for d in (".", "deploy_files_v4", "models"):
        if os.path.exists(os.path.join(d, "feature_config.json")):
            return d
    return "."


def parse_jpy_amount(text: str):
    if not text:
        return None
    s = text.replace(",", "").replace(" ", "").replace("\u3000", "")
    if "億" in s or "万" in s:
        m_oku = re.search(r"(\d+)億", s)
        m_man = re.search(r"(\d+)万", s)
        oku = int(m_oku.group(1)) if m_oku else 0
        man = int(m_man.group(1)) if m_man else 0
        rem = re.split(r"[億万]", s)[-1]
        m_yen = re.search(r"(\d+)円", rem)
        yen = int(m_yen.group(1)) if m_yen else 0
        val = oku * 100_000_000 + man * 10_000 + yen
        return val if val > 0 else None
    m = re.search(r"(\d+)円", s)
    return int(m.group(1)) if m else None


def band_mult_vec(pop_sum_arr: np.ndarray) -> np.ndarray:
    out = np.ones_like(pop_sum_arr, dtype=float)
    out[pop_sum_arr <= 10] = MULT_2324["5-10"]
    out[(pop_sum_arr >= 11) & (pop_sum_arr <= 15)] = MULT_2324["11-15"]
    out[(pop_sum_arr >= 16) & (pop_sum_arr <= 20)] = MULT_2324["16-20"]
    out[(pop_sum_arr >= 21) & (pop_sum_arr <= 30)] = MULT_2324["21-30"]
    out[pop_sum_arr >= 31] = MULT_2324["31+"]
    return out


def fetch_win5_page_info(date_yyyymmdd: str) -> dict:
    """指定日のWIN5対象5レースIDおよび確定結果（存在すれば）を取得"""
    url = f"https://race.netkeiba.com/top/win5.html?date={date_yyyymmdd}"
    html = safe_get(url)
    if not html:
        return {"race_ids": [], "is_no_hit": False, "actual_payoff": None, "co_amount": 0}

    soup = BeautifulSoup(html, "lxml")
    raw_rids = list(dict.fromkeys(re.findall(r"race_id=(\d{12})", html)))

    # 当日開催レースIDと照合して対象5レースのみ発走順に抽出
    day_races = fetch_kaisai_races(date_yyyymmdd)
    day_rid_set = {r["race_id"] for r in day_races}
    if day_rid_set:
        matched_rids = [rid for rid in raw_rids if rid in day_rid_set]
    else:
        matched_rids = [rid for rid in raw_rids if rid[:4] == date_yyyymmdd[:4] and rid[4:6] in PLACE_MAP]

    # 5レース以上見つかった場合は先頭5件を採用
    race_ids = matched_rids[:5]

    txt = soup.get_text(" ", strip=True)
    m_sold = re.search(r"発売票数[^\d]{0,10}([0-9,]+)票", txt)
    m_hits = re.search(r"的中票数[^\d]{0,10}([0-9,]+)票", txt)
    sold_tickets = int(m_sold.group(1).replace(",", "")) if m_sold else None
    hit_tickets = int(m_hits.group(1).replace(",", "")) if m_hits else None

    is_no_hit = ("的中なし" in txt) or (hit_tickets == 0)
    pay_raws = re.findall(r"(?:払戻金|配当)[^0-9]{0,15}([0-9,億万]+円)", txt)
    pay_vals = [v for v in (parse_jpy_amount(x) for x in pay_raws) if v is not None]
    co_raws = re.findall(r"キャリーオーバー[^0-9]{0,15}([0-9,億万]+円)", txt)
    co_vals = [v for v in (parse_jpy_amount(x) for x in co_raws) if v is not None]

    actual_payoff = 0 if is_no_hit else (pay_vals[0] if pay_vals else None)
    co_amount = co_vals[0] if co_vals else 0

    return {
        "race_ids": race_ids,
        "is_no_hit": is_no_hit,
        "actual_payoff": actual_payoff,
        "co_amount": co_amount,
        "sold_tickets": sold_tickets,
        "hit_tickets": hit_tickets,
    }


def fetch_win_odds_only(race_id: str) -> dict:
    """単勝リアルタイムオッズ(type=1)のみ軽量取得"""
    win_map = {}
    j1 = safe_get(
        f"https://race.netkeiba.com/api/api_get_jra_odds.html?race_id={race_id}&type=1&action=init&compress=0",
        is_json=True,
    )
    o1 = _unpack_odds_data(j1).get("1", {})
    if isinstance(o1, dict):
        for k, v in o1.items():
            if str(k).isdigit() and isinstance(v, list) and len(v) >= 1:
                ov = _to_float_odds(v[0])
                if ov > 0:
                    win_map[int(k)] = ov
    return win_map


def fetch_race_result_and_final_odds(race_id: str) -> dict:
    """確定結果ページから1着馬番リスト（同着対応）と確定単勝オッズを取得"""
    html = safe_get(f"https://race.netkeiba.com/race/result.html?race_id={race_id}")
    winners = []
    final_odds = {}
    if not html:
        return {"winners": winners, "final_odds": final_odds}

    soup = BeautifulSoup(html, "lxml")
    for tr in soup.find_all("tr", class_="HorseList"):
        rank_td = tr.find("td", class_=re.compile(r"Result_Num"))
        uma_td = tr.find("td", class_=re.compile(r"Num.*Txt_C|Umaban"))
        odds_td = tr.find("td", class_=re.compile(r"Odds"))

        if not uma_td:
            # 念のため列位置フォールバック（0:着順, 1:枠, 2:馬番）
            tds = tr.find_all("td")
            if len(tds) >= 10:
                rank_txt = tds[0].get_text(strip=True)
                uma_txt = tds[2].get_text(strip=True)
            else:
                continue
        else:
            rank_txt = rank_td.get_text(strip=True) if rank_td else ""
            uma_txt = uma_td.get_text(strip=True)

        if not uma_txt.isdigit():
            continue
        hnum = int(uma_txt)
        if rank_txt == "1":
            winners.append(hnum)

        if odds_td:
            m = re.search(r"(\d+\.\d+)", odds_td.get_text(" ", strip=True))
            if m:
                final_odds[hnum] = float(m.group(1))
        else:
            # テキスト全体から単勝オッズ候補を拾う（結果行内の小数）
            for td in tr.find_all("td"):
                cls = " ".join(td.get("class", []))
                if "Odds" in cls or "Txt_R" in cls:
                    t = td.get_text(strip=True)
                    if re.match(r"^\d{1,3}\.\d$", t):
                        final_odds[hnum] = float(t)
                        break

    return {"winners": sorted(set(winners)), "final_odds": final_odds}


def apply_fallback_and_prepare(
    ai: JRASniperAI,
    race_meta: dict,
    horses: list,
    df_pred: pd.DataFrame,
) -> tuple:
    """
    JRA走歴2戦以下 / 前走間隔150日以上（履歴なし含む）を市場勝率へフォールバックし、
    レース内合計1.0に再正規化。あわせて警告情報（上位人気フォールバック・馬体重未発表）を返す。
    """
    race_dt = pd.to_datetime(race_meta["date"])
    h_by_num = {int(h["horse_num"]): h for h in horses}

    df = df_pred.copy()
    df["pop"] = df["win_odds"].rank(method="min").astype(int)
    df["p_win_ai_orig"] = df["p_win"].astype(float)

    fb_flags = []
    fb_reasons = []
    weight_missing = 0

    for _, row in df.iterrows():
        hnum = int(row["horse_num"])
        h = h_by_num.get(hnum, {})
        hid = str(h.get("horse_id", "UNKNOWN"))
        if pd.isna(h.get("horse_weight", np.nan)):
            weight_missing += 1

        hsum = ai.horse_summary.get(hid, {})
        past_runs = float(hsum.get("horse_past_runs", 0))
        hist = [r for r in ai.horse_last5.get(hid, []) if str(r.get("date", "")) < race_meta["date"]]
        days_since = None
        if hist and hist[-1].get("date"):
            days_since = (race_dt - pd.to_datetime(hist[-1]["date"])).days

        reason = ""
        if past_runs <= SC6_PARAMS["fb_max_runs"]:
            reason = f"走歴{int(past_runs)}戦"
        elif days_since is None:
            reason = "履歴欠損"
        elif days_since >= SC6_PARAMS["fb_min_days"]:
            reason = f"休養{int(days_since)}日"

        fb_flags.append(bool(reason))
        fb_reasons.append(reason)

    df["is_fallback"] = fb_flags
    df["fb_reason"] = fb_reasons

    # フォールバック対象馬は市場勝率で置換し、全体を再正規化
    p_adj = np.where(df["is_fallback"], df["mkt_win_prob"].values, df["p_win_ai_orig"].values)
    p_adj = np.clip(p_adj, 1e-6, 0.99)
    df["p_win"] = p_adj / p_adj.sum()
    df["mkt_win_prob"] = df["mkt_win_prob"] / df["mkt_win_prob"].sum()
    df["edge"] = df["p_win"] / df["mkt_win_prob"].clip(lower=1e-9)

    top3_fb = df[(df["pop"] <= 3) & (df["is_fallback"])]
    warnings = {
        "weight_missing_cnt": weight_missing,
        "head_count": len(df),
        "top3_fallback": [
            f"{int(r['horse_num'])}番{r['horse_name']}({int(r['pop'])}人気/{r['fb_reason']})"
            for _, r in top3_fb.iterrows()
        ],
    }
    return df, warnings


def run_sc6_optimizer(race_dfs: list) -> dict:
    """
    確定仕様 SC6（L2直接被覆型・小フォーメーション6本・各上限20点・合計上限100点）を実行。
    """
    p = SC6_PARAMS
    cands = []
    for rdf in race_dfs:
        sub = rdf[["horse_num", "horse_name", "win_odds", "p_win", "mkt_win_prob", "edge", "pop"]].copy()
        cand = sub[sub["edge"] >= p["min_horse_edge"]].copy()
        if len(cand) == 0:
            cand = sub.nlargest(1, "p_win").copy()
        cand["ord"] = cand["p_win"] * np.power(cand["edge"], 0.5)
        cands.append(cand.sort_values("ord", ascending=False).head(p["max_per_race"]).reset_index(drop=True))

    shape = tuple(len(c) for c in cands)
    p_t = np.ones(shape, dtype=float)
    q_t = np.ones(shape, dtype=float)
    e_t = np.ones(shape, dtype=float)
    pop_sum_t = np.zeros(shape, dtype=int)
    pop1_t = np.zeros(shape, dtype=int)

    for r in range(5):
        d = [1] * 5
        d[r] = shape[r]
        p_t *= cands[r]["p_win"].values.reshape(d)
        q_t *= cands[r]["mkt_win_prob"].values.reshape(d)
        e_t *= cands[r]["edge"].values.reshape(d)
        pr = cands[r]["pop"].values.reshape(d)
        pop_sum_t += pr
        pop1_t += (pr == 1).astype(int)

    ev_raw_t = 0.70 * e_t
    mult_t = band_mult_vec(pop_sum_t)
    ev_adj_t = ev_raw_t * mult_t
    est_pay_adj_t = (70.0 / np.clip(q_t, 1e-12, None)) * mult_t

    is_target = (
        (pop1_t <= p["max_pop1"])
        & (pop_sum_t >= p["pop_sum_min"])
        & (pop_sum_t <= p["pop_sum_max"])
        & (e_t >= p["min_edge_prod"])
    )
    v_idx = np.where(is_target.ravel())[0]
    if len(v_idx) < p["min_target_combos"]:
        return {
            "bet": False,
            "reason": f"L2対象組合せ不足({len(v_idx)}点 < {p['min_target_combos']}点)",
            "boxes": [],
            "combos": [],
            "points": 0,
            "hit_prob": 0.0,
            "ev_raw": 0.0,
            "ev_adj": 0.0,
            "purity": 0.0,
            "cov_l2": 0.0,
            "median_est_payoff": 0,
        }

    score_t = p_t * e_t
    top_idx = v_idx[np.argsort(score_t.ravel()[v_idx])[::-1][: p["max_total_points"]]]
    top_mask = np.zeros(p_t.size, dtype=bool)
    top_mask[top_idx] = True
    top_mask = top_mask.reshape(shape)

    top_mean = float(score_t[top_mask].mean())
    val_t = np.full(shape, p["out_penalty"], dtype=float)
    val_t[is_target] = 0.15
    val_t[top_mask] = 1.0 + (score_t[top_mask] / max(top_mean, 1e-12))

    used = np.zeros(shape, dtype=bool)
    boxes = []
    total_pts = 0

    for _ in range(p["max_boxes"]):
        rem = p["max_total_points"] - total_pts
        if rem <= 0:
            break
        seed_score = np.where((~used) & top_mask, val_t, -1e9)
        flat_best = int(np.argmax(seed_score))
        if seed_score.ravel()[flat_best] <= 0:
            break

        seed = np.unravel_index(flat_best, shape)
        sel = [[seed[r]] for r in range(5)]
        cur_pts = 1
        box_limit = min(rem, p["max_box_points"])

        while True:
            best_gpp, best_move = 0.0, None
            for r in range(5):
                other_prod = cur_pts // len(sel[r])
                if cur_pts + other_prod > box_limit:
                    continue
                sel_set = set(sel[r])
                for h_idx in range(shape[r]):
                    if h_idx in sel_set:
                        continue
                    ix = np.ix_(*[sel[j] if j != r else [h_idx] for j in range(5)])
                    if used[ix].any() or (not top_mask[ix].any()):
                        continue
                    gpp = float(val_t[ix].sum()) / other_prod
                    if gpp > best_gpp:
                        best_gpp = gpp
                        best_move = (r, h_idx, cur_pts + other_prod)
            if best_move is None:
                break
            r_add, h_add, cur_pts = best_move
            sel[r_add].append(h_add)

        ix_box = np.ix_(*sel)
        used[ix_box] = True
        total_pts += cur_pts
        horses_box = [sorted(int(cands[r]["horse_num"].iloc[i]) for i in sel[r]) for r in range(5)]
        boxes.append({
            "horses": horses_box,
            "counts": [len(x) for x in horses_box],
            "points": int(cur_pts),
            "ev_adj": round(float(ev_adj_t[ix_box].mean()), 3),
            "purity": round(float(is_target[ix_box].mean()), 3),
        })

    if total_pts == 0:
        return {
            "bet": False,
            "reason": "圧縮フォーメーション生成ゼロ",
            "boxes": [],
            "combos": [],
            "points": 0,
            "hit_prob": 0.0,
            "ev_raw": 0.0,
            "ev_adj": 0.0,
            "purity": 0.0,
            "cov_l2": 0.0,
            "median_est_payoff": 0,
        }

    combos = sorted({
        tuple(c)
        for b in boxes
        for c in itertools.product(*b["horses"])
    })
    return {
        "bet": True,
        "reason": "OK",
        "boxes": boxes,
        "combos": [list(c) for c in combos],
        "points": int(total_pts),
        "hit_prob": round(float(p_t[used].sum()), 5),
        "ev_raw": round(float(ev_raw_t[used].mean()), 3),
        "ev_adj": round(float(ev_adj_t[used].mean()), 3),
        "purity": round(float((used & is_target).sum() / max(used.sum(), 1)), 3),
        "cov_l2": round(float((used & top_mask).sum() / max(top_mask.sum(), 1)), 3),
        "median_est_payoff": int(np.median(est_pay_adj_t[used])),
    }


def send_discord(content: str, dry_run: bool = False):
    webhook = os.environ.get("WIN5_DISCORD_WEBHOOK_URL") or os.environ.get("DISCORD_WEBHOOK_URL")
    print("\n--- Discord 出力プレビュー ---")
    print(content)
    print("------------------------------")
    if dry_run:
        print("[DRY-RUN] Discord送信をスキップしました。")
        return
    if not webhook:
        print("[WARN] DISCORD_WEBHOOK_URL が未設定のため送信をスキップしました。")
        return

    # Discord 2000文字上限対策で安全分割送信
    chunks = []
    cur = ""
    for line in content.splitlines(keepends=True):
        if len(cur) + len(line) > 1900:
            chunks.append(cur)
            cur = line
        else:
            cur += line
    if cur:
        chunks.append(cur)

    for ch in chunks:
        resp = cffi_requests.post(webhook, json={"content": ch}, timeout=15)
        if resp.status_code not in (200, 204):
            print(f"[WARN] Discord通知失敗 status={resp.status_code}: {resp.text[:200]}")
        time.sleep(0.5)


def upsert_jsonl(record: dict):
    os.makedirs(LOG_DIR, exist_ok=True)
    rows = []
    if os.path.exists(JSONL_PATH):
        with open(JSONL_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if obj.get("date_str") != record["date_str"]:
                        rows.append(obj)
                except Exception:
                    pass
    rows.append(record)
    rows.sort(key=lambda x: x.get("date_str", ""))
    with open(JSONL_PATH, "w", encoding="utf-8") as f:
        for obj in rows:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def rebuild_summary_csv():
    if not os.path.exists(JSONL_PATH):
        return
    rows = []
    with open(JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            sc6 = r.get("sc6", {})
            st = r.get("settled", {})
            rows.append({
                "date": r.get("date"),
                "predict_time_jst": r.get("predict_time_jst"),
                "bet": sc6.get("bet", False),
                "points": sc6.get("points", 0),
                "cost_yen": sc6.get("points", 0) * 100 if sc6.get("bet") else 0,
                "hit_prob_pct": round(sc6.get("hit_prob", 0.0) * 100, 2),
                "ev_adj_live": sc6.get("ev_adj", 0.0),
                "purity_pct": round(sc6.get("purity", 0.0) * 100, 1),
                "settled": bool(st),
                "is_hit": st.get("is_hit"),
                "actual_payoff": st.get("actual_payoff"),
                "pnl_yen": st.get("pnl_yen"),
                "ev_adj_on_final_odds": st.get("ev_adj_on_final_odds"),
                "combo_overlap_pct": st.get("combo_overlap_pct"),
            })
    pd.DataFrame(rows).to_csv(SUMMARY_CSV_PATH, index=False, encoding="utf-8-sig")


def run_predict(date_yyyymmdd: str, dry_run: bool = False):
    date_fmt = f"{date_yyyymmdd[:4]}-{date_yyyymmdd[4:6]}-{date_yyyymmdd[6:8]}"
    print(f"[{WIN5_VERSION}] WIN5予測開始: {date_fmt} (JST {now_jst().strftime('%H:%M:%S')})")

    w5_info = fetch_win5_page_info(date_yyyymmdd)
    rids = w5_info["race_ids"]
    if len(rids) != 5:
        print(f"本日はWIN5非開催または対象5レース未確定のため終了します (検出={len(rids)}レース)")
        return

    ai = JRASniperAI(model_dir=resolve_model_dir())
    race_metas, race_dfs, race_warnings = [], [], []

    for idx, rid in enumerate(rids, 1):
        meta, horses = fetch_shutuba(rid, race_date=date_fmt)
        if not meta or len(horses) < 5:
            print(f"[ERROR] {idx}R目({rid})の出馬表取得に失敗")
            return
        win_map = fetch_win_odds_only(rid)
        if len(win_map) < 5:
            print(f"[ERROR] {idx}R目({rid})の単勝オッズ取得に失敗 (取得={len(win_map)}頭)")
            return
        df_raw = ai.predict_race(meta, horses, win_map)
        if df_raw.empty:
            print(f"[ERROR] {idx}R目({rid})の推論結果が空")
            return
        df_prepped, warn = apply_fallback_and_prepare(ai, meta, horses, df_raw)
        race_metas.append(meta)
        race_dfs.append(df_prepped)
        race_warnings.append(warn)
        time.sleep(random.uniform(0.3, 0.6))

    sc6 = run_sc6_optimizer(race_dfs)

    # Discord通知文組み立て（即PAT入力しやすいフォーマット）
    lines = [
        f"🎯 **【WIN5 AIエア運用 ({WIN5_VERSION})】 {date_fmt}**",
        f"取得時刻: {now_jst().strftime('%H:%M')} JST",
        "",
        "**■ 対象5レース**",
    ]
    for i, (m, w) in enumerate(zip(race_metas, race_warnings), 1):
        wt_note = f" ⚠️馬体重未発表{w['weight_missing_cnt']}頭" if w["weight_missing_cnt"] > 0 else ""
        lines.append(f"{i}. {m['place_name']}{m['race_num']}R {m['race_name']} ({m['post_time']}発走 / {m['surface']}{m['distance']}m){wt_note}")

    if sc6["bet"]:
        lines += [
            "",
            f"**■ 判定：参加（エア）｜合計 {sc6['points']}点（{sc6['points']*100:,}円）**",
            f"補正EV: **{sc6['ev_adj']:.3f}** (素EV {sc6['ev_raw']:.3f})｜想定的中率: **{sc6['hit_prob']*100:.2f}%**｜純度: {sc6['purity']*100:.1f}%",
            f"想定払戻中央値: 約 **{sc6['median_est_payoff']:,}円**",
            "",
            "**■ 即PAT入力用フォーメーション（重複ゼロ）**",
            "```",
        ]
        for i, b in enumerate(sc6["boxes"], 1):
            f_str = " × ".join(",".join(map(str, hs)) for hs in b["horses"])
            lines.append(f"#{i} ({b['points']:2d}点): {f_str}")
        lines.append("```")
    else:
        lines += [
            "",
            f"**■ 判定：見送り（ケン）**｜理由: {sc6['reason']}",
        ]

    # 上位人気フォールバック注意表示
    fb_notes = []
    for i, w in enumerate(race_warnings, 1):
        if w["top3_fallback"]:
            fb_notes.append(f"{i}R目: " + " / ".join(w["top3_fallback"]))
    if fb_notes:
        lines += ["", "**⚠️ 上位人気フォールバック（市場勝率使用）**"] + fb_notes

    # 乖離検証用スナップショット保存
    snapshot = {
        "version": WIN5_VERSION,
        "date": date_fmt,
        "date_str": date_yyyymmdd,
        "predict_time_jst": now_jst().strftime("%Y-%m-%d %H:%M:%S"),
        "races": [
            {
                "race_id": m["race_id"],
                "label": f"{m['place_name']}{m['race_num']}R {m['race_name']}",
                "post_time": m["post_time"],
                "horses": df[["horse_num", "horse_name", "win_odds", "mkt_win_prob", "p_win", "edge", "pop", "is_fallback"]].to_dict("records"),
            }
            for m, df in zip(race_metas, race_dfs)
        ],
        "sc6": sc6,
        "settled": {},
    }

    if not dry_run:
        upsert_jsonl(snapshot)
        rebuild_summary_csv()

    send_discord("\n".join(lines), dry_run=dry_run)


def run_settle(date_yyyymmdd: str, dry_run: bool = False):
    if not os.path.exists(JSONL_PATH):
        print("照合対象のログファイルが存在しません。")
        return

    target_rec = None
    all_recs = []
    with open(JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            all_recs.append(obj)
            if obj.get("date_str") == date_yyyymmdd:
                target_rec = obj

    if target_rec is None:
        print(f"{date_yyyymmdd} の予測ログが見つからないため終了します。")
        return
    if target_rec.get("settled") and not dry_run:
        print(f"{date_yyyymmdd} はすでに照合済みです。")
        return

    w5_info = fetch_win5_page_info(date_yyyymmdd)
    if (not w5_info["is_no_hit"]) and (w5_info["actual_payoff"] is None):
        print(f"{date_yyyymmdd} のWIN5確定払戻が未公開のため終了します。")
        return

    # 5レースの確定1着・確定単勝オッズを取得し、確定オッズ基準でSC6を再評価
    ai = JRASniperAI(model_dir=resolve_model_dir())
    win_sets = []
    final_race_dfs = []
    final_ok = True

    for r_info in target_rec["races"]:
        rid = r_info["race_id"]
        res = fetch_race_result_and_final_odds(rid)
        if not res["winners"]:
            print(f"[WARN] {rid} の確定着順が未取得")
            return
        win_sets.append(set(res["winners"]))

        if len(res["final_odds"]) >= 5:
            meta, horses = fetch_shutuba(rid, race_date=target_rec["date"])
            df_raw = ai.predict_race(meta, horses, res["final_odds"])
            if not df_raw.empty:
                df_f, _ = apply_fallback_and_prepare(ai, meta, horses, df_raw)
                final_race_dfs.append(df_f)
            else:
                final_ok = False
        else:
            final_ok = False
        time.sleep(random.uniform(0.3, 0.5))

    sc6_live = target_rec["sc6"]
    live_combos = {tuple(c) for c in sc6_live.get("combos", [])}
    is_hit = False
    if sc6_live.get("bet") and (not w5_info["is_no_hit"]):
        for wc in itertools.product(*win_sets):
            if wc in live_combos:
                is_hit = True
                break

    cost = sc6_live.get("points", 0) * 100 if sc6_live.get("bet") else 0
    actual_payoff = 0 if w5_info["is_no_hit"] else int(w5_info["actual_payoff"])
    ret = actual_payoff if is_hit else 0
    pnl = ret - cost

    # 14:35時点買い目 vs 確定オッズでの乖離測定
    overlap_pct = None
    ev_on_final = None
    if final_ok and len(final_race_dfs) == 5 and sc6_live.get("bet"):
        sc6_final = run_sc6_optimizer(final_race_dfs)
        final_combos = {tuple(c) for c in sc6_final.get("combos", [])}
        if live_combos:
            overlap_pct = round(len(live_combos & final_combos) / len(live_combos) * 100, 1)

        # 14:35買い目を確定オッズ上の補正EVで採点
        f_maps = [
            {int(r["horse_num"]): (float(r["edge"]), int(r["pop"])) for _, r in df_f.iterrows()}
            for df_f in final_race_dfs
        ]
        ev_list = []
        for comb in live_combos:
            e_prod, pop_s = 1.0, 0
            ok = True
            for r_i, hnum in enumerate(comb):
                if hnum not in f_maps[r_i]:
                    ok = False
                    break
                e_prod *= f_maps[r_i][hnum][0]
                pop_s += f_maps[r_i][hnum][1]
            if ok:
                ev_list.append(0.70 * e_prod * float(band_mult_vec(np.array([pop_s]))[0]))
        if ev_list:
            ev_on_final = round(float(np.mean(ev_list)), 3)

    target_rec["settled"] = {
        "settled_time_jst": now_jst().strftime("%Y-%m-%d %H:%M:%S"),
        "winners": [sorted(list(s)) for s in win_sets],
        "is_no_hit": w5_info["is_no_hit"],
        "actual_payoff": actual_payoff,
        "is_hit": is_hit,
        "cost_yen": cost,
        "return_yen": ret,
        "pnl_yen": pnl,
        "ev_adj_on_final_odds": ev_on_final,
        "combo_overlap_pct": overlap_pct,
    }

    if not dry_run:
        upsert_jsonl(target_rec)
        rebuild_summary_csv()

    # 累計エア成績の集計
    settled_all = [r["settled"] for r in all_recs if r.get("settled") and r["date_str"] != date_yyyymmdd]
    settled_all.append(target_rec["settled"])
    tot_cost = sum(x.get("cost_yen", 0) for x in settled_all)
    tot_ret = sum(x.get("return_yen", 0) for x in settled_all)
    tot_hits = sum(1 for x in settled_all if x.get("is_hit"))
    tot_roi = (tot_ret / tot_cost * 100) if tot_cost > 0 else 0.0

    win_str = " - ".join("/".join(map(str, sorted(s))) for s in win_sets)
    pay_str = "的中なし（キャリーオーバー）" if w5_info["is_no_hit"] else f"{actual_payoff:,}円"
    lines = [
        f"📊 **【WIN5 エア結果照合】 {target_rec['date']}**",
        f"勝馬: `{win_str}`｜実払戻: **{pay_str}**",
        f"結果: **{'🎉 的中！' if is_hit else '❌ ハズレ' if sc6_live.get('bet') else '⏸ ケン'}**（収支: {pnl:+,}円）",
    ]
    if ev_on_final is not None:
        lines.append(
            f"タイムラグ乖離: 補正EV **{sc6_live['ev_adj']:.3f} → {ev_on_final:.3f}**（確定時買い目一致率: **{overlap_pct:.1f}%**）"
        )
    lines.append(
        f"累計エア成績 ({len(settled_all)}開催): 的中 {tot_hits}回｜投資 {tot_cost:,}円｜回収 {tot_ret:,}円（ROI {tot_roi:.1f}%）"
    )
    send_discord("\n".join(lines), dry_run=dry_run)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["predict", "settle"], required=True)
    parser.add_argument("--date", default="", help="YYYYMMDD（省略時は当日JST）")
    parser.add_argument("--dry-run", action="store_true", help="Discord送信・ログ保存を行わないテスト実行")
    args = parser.parse_args()

    date_str = args.date.strip() or now_jst().strftime("%Y%m%d")
    if args.mode == "predict":
        run_predict(date_str, dry_run=args.dry_run)
    else:
        run_settle(date_str, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
