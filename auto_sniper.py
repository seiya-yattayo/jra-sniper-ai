import os
import sys
import json
import time
import zlib
import base64
import random
import urllib.request
from datetime import datetime

import numpy as np
import pandas as pd

from sniper_engine import (
    JST,
    ENGINE_VERSION,
    DEFAULT_SNIPER_RULES,
    JRASniperAI,
    calc_harville,
    now_jst,
    safe_get,
    fetch_kaisai_races,
    fetch_shutuba,
    fetch_realtime_odds,
    fetch_race_payoffs,
)

# ================= 本番 v4.3 設定（変更なし） =================
LOG_FILE = "sniper_log.csv"
DEFAULT_BUDGET = 1000
LOG_COLUMNS = [
    "engine_version",
    "recorded_at", "date", "race_id", "place_name", "race_num", "race_name",
    "surface", "distance", "race_class", "post_time", "bet_type", "odds_source",
    "combos", "odds_list", "stakes", "total_stake", "prob_sum", "syn_odds",
    "syn_ev", "syn_theory_ev", "ai_edge", "bets_json", "status", "hit",
    "payout", "profit", "settled_at",
]

TEXT_COLUMNS = [
    "engine_version", "recorded_at", "date", "race_id", "place_name",
    "race_name", "surface", "race_class", "post_time", "bet_type",
    "odds_source", "combos", "odds_list", "stakes", "bets_json",
    "status", "settled_at",
]
INT_COLUMNS = ["total_stake", "payout", "profit"]

# ================= 裏検証ログ設定（通知なし・完全隔離） =================
SHADOW_SYNC_FILE = "shadow_sync_log.csv"
SHADOW_SYNC_STAKE = 1000
SHADOW_SYNC_COLUMNS = [
    "recorded_at", "date", "race_id", "place_name", "race_num", "race_name",
    "surface", "distance", "race_class", "head_count", "post_time", "mins_left",
    "combo", "p_sync", "p_mkt_cal", "theory_odds_cal", "theory_ev",
    "real_odds", "real_ev", "front_diff", "gate_diff", "pass_strict",
    "stake", "status", "hit", "payout", "profit", "settled_at",
]
SHADOW_SYNC_TEXT_COLS = [
    "recorded_at", "date", "race_id", "place_name", "race_name",
    "surface", "race_class", "post_time", "combo", "status", "settled_at",
]
SHADOW_SYNC_INT_COLS = ["race_num", "distance", "head_count", "pass_strict", "stake", "payout", "profit"]

# 2023〜2026全期間学習 確定係数（案SYNC：馬連）
SHADOW_SYNC_WEIGHTS = {
    "mkt": {
        "intercept": -0.040023,
        "coef": {
            "logit_mkt": 0.921155,
            "head_count": -0.014032,
            "is_turf": -0.032896,
        },
    },
    "sync": {
        "intercept": -0.039392,
        "coef": {
            "logit_base": 0.2915,
            "logit_t3": 0.308215,
            "logit_mkt": 0.264689,
            "log_top3_prod": 0.237197,
            "diff_base_mkt": 0.026811,
            "diff_t3_mkt": 0.043526,
            "head_count": 0.013223,
            "is_turf": -0.018319,
            "front_diff": -0.094321,
            "gate_diff": -0.136082,
        },
    },
}

SHADOW_ODDS_FILE = "shadow_odds_log.csv"
SHADOW_ODDS_COLUMNS = [
    "date", "race_id", "place_name", "race_num", "post_time",
    "snapshot", "recorded_at", "mins_left", "head_count", "win_odds_json",
]
SHADOW_ODDS_TEXT_COLS = [
    "date", "race_id", "place_name", "post_time",
    "snapshot", "recorded_at", "win_odds_json",
]


# ================= 本番通知・ログ関数 =================
def send_discord(content: str = "", embeds: list = None):
    webhook_url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    if not webhook_url:
        print("ℹ️ DISCORD_WEBHOOK_URL 未設定のため通知をスキップしました。")
        return False

    payload = {}
    if content:
        payload["content"] = content
    if embeds:
        payload["embeds"] = embeds

    req = urllib.request.Request(
        webhook_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": f"JRA-Sniper-Bot/{ENGINE_VERSION}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            if 200 <= resp.status < 300:
                print("📣 Discord通知を送信しました。")
                return True
            print(f"⚠️ Discord通知エラー: HTTP {resp.status}")
            return False
    except Exception as e:
        print(f"⚠️ Discord通知送信に失敗: {e}")
        return False


def notify_sniper_signal(meta: dict, sig: dict, mins_left: float):
    lines = []
    for b in sig["bets"]:
        lines.append(
            f"・**{b['combo']}** オッズ **{b['odds']:.1f}倍**（理論 {b['theory_odds']:.1f}倍）"
            f"／ 理論EV **{b['theory_ev']:.2f}** ／ 実EV **{b['ev']:.2f}** ／ 目安 {b['stake']:,}円"
        )
    embed = {
        "title": f"🎯 {meta['place_name']}{meta['race_num']}R {meta['race_name']} 【{sig['bet_type']}】",
        "description": "\n".join(lines),
        "color": 0x22C55E,
        "fields": [
            {"name": "発走", "value": f"{meta['post_time']}（約{mins_left:.0f}分前）", "inline": True},
            {"name": "条件", "value": f"{meta['surface']}{meta['distance']}m / {meta['race_class']}", "inline": True},
            {"name": "AI純エッジ", "value": f"{sig['ai_edge']:.2f}倍", "inline": True},
            {"name": "理論EV", "value": f"{sig['syn_theory_ev']:.2f}", "inline": True},
            {"name": "実EV", "value": f"{sig['syn_ev']:.2f}", "inline": True},
            {"name": "AI確率", "value": f"{sig['prob_sum']*100:.1f}%", "inline": True},
        ],
        "footer": {"text": f"JRA AIスナイパー {ENGINE_VERSION}｜自動直前アラート"},
    }
    send_discord(
        content=f"🔥 **スナイプ対象検出！** {meta['place_name']}{meta['race_num']}R（{meta['post_time']}発走）",
        embeds=[embed],
    )


def load_log() -> pd.DataFrame:
    if os.path.exists(LOG_FILE):
        df = pd.read_csv(
            LOG_FILE,
            dtype={col: str for col in TEXT_COLUMNS},
        )
        for col in LOG_COLUMNS:
            if col not in df.columns:
                df[col] = "v4.1" if col == "engine_version" else ""
        for col in TEXT_COLUMNS:
            df[col] = df[col].fillna("").astype(object)
        df["engine_version"] = df["engine_version"].replace("", "v4.1")
        for col in INT_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        for col in ["hit", "syn_theory_ev", "ai_edge"]:
            df[col] = df[col].astype(object)
        return df[LOG_COLUMNS]
    return pd.DataFrame(columns=LOG_COLUMNS)


def save_log(df: pd.DataFrame):
    df[LOG_COLUMNS].to_csv(LOG_FILE, index=False, encoding="utf-8-sig")


def parse_post_dt(date_str: str, post_time: str):
    if not date_str or not post_time:
        return None
    try:
        dt = datetime.strptime(f"{date_str} {post_time}", "%Y-%m-%d %H:%M")
        return dt.replace(tzinfo=JST)
    except Exception:
        return None


def settle_pending_rows(df_log: pd.DataFrame, current_dt: datetime, payoff_cache: dict = None) -> int:
    """未採点(PENDING)のレースについて、発走12分後以降に確定払戻金を取得して自動採点"""
    pending_idx = df_log.index[df_log["status"] == "PENDING"].tolist()
    if not pending_idx:
        return 0

    settled_count = 0
    if payoff_cache is None:
        payoff_cache = {}

    for idx in pending_idx:
        row = df_log.loc[idx]
        rid = str(row["race_id"])
        pdt = parse_post_dt(str(row["date"]), str(row["post_time"]))
        if pdt is not None and (current_dt - pdt).total_seconds() < 12 * 60:
            continue

        if rid not in payoff_cache:
            payoff_cache[rid] = fetch_race_payoffs(rid)
            time.sleep(random.uniform(0.4, 0.8))

        payoffs = payoff_cache[rid]
        if not payoffs:
            continue

        btype = str(row["bet_type"])
        try:
            bets = json.loads(str(row["bets_json"]))
        except Exception:
            continue

        total_payout = 0
        for b in bets:
            pay_per_100 = payoffs.get((btype, str(b["combo"])), 0)
            if pay_per_100 > 0:
                total_payout += int((int(b["stake"]) // 100) * pay_per_100)

        cost = int(float(row["total_stake"]))
        profit = total_payout - cost
        df_log.at[idx, "status"] = "SETTLED"
        df_log.at[idx, "hit"] = 1 if total_payout > 0 else 0
        df_log.at[idx, "payout"] = int(total_payout)
        df_log.at[idx, "profit"] = int(profit)
        df_log.at[idx, "settled_at"] = current_dt.strftime("%Y-%m-%d %H:%M:%S")
        settled_count += 1
        print(f"🧾 自動採点完了: {row['place_name']}{row['race_num']}R [{btype}] 払戻 {total_payout:,}円 (損益 {profit:+,}円)")

    return settled_count


# ================= 裏ログ①：馬連 案SYNC 関連関数 =================
def _safe_logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def load_shadow_sync_log() -> pd.DataFrame:
    if os.path.exists(SHADOW_SYNC_FILE):
        df = pd.read_csv(
            SHADOW_SYNC_FILE,
            dtype={col: str for col in SHADOW_SYNC_TEXT_COLS},
        )
        for col in SHADOW_SYNC_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        for col in SHADOW_SYNC_TEXT_COLS:
            df[col] = df[col].fillna("").astype(object)
        for col in SHADOW_SYNC_INT_COLS:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        df["hit"] = df["hit"].astype(object)
        return df[SHADOW_SYNC_COLUMNS]
    return pd.DataFrame(columns=SHADOW_SYNC_COLUMNS)


def save_shadow_sync_log(df: pd.DataFrame):
    df[SHADOW_SYNC_COLUMNS].to_csv(SHADOW_SYNC_FILE, index=False, encoding="utf-8-sig")


def settle_shadow_sync_rows(df_sync: pd.DataFrame, current_dt: datetime, payoff_cache: dict) -> int:
    pending_idx = df_sync.index[df_sync["status"] == "PENDING"].tolist()
    if not pending_idx:
        return 0

    settled_count = 0
    for idx in pending_idx:
        row = df_sync.loc[idx]
        rid = str(row["race_id"])
        pdt = parse_post_dt(str(row["date"]), str(row["post_time"]))
        if pdt is not None and (current_dt - pdt).total_seconds() < 12 * 60:
            continue

        if rid not in payoff_cache:
            payoff_cache[rid] = fetch_race_payoffs(rid)
            time.sleep(random.uniform(0.4, 0.8))

        payoffs = payoff_cache[rid]
        if not payoffs:
            continue

        combo = str(row["combo"])
        stake = int(row["stake"]) if int(row["stake"]) > 0 else SHADOW_SYNC_STAKE
        pay_per_100 = payoffs.get(("馬連", combo), 0)
        payout = int((stake // 100) * pay_per_100) if pay_per_100 > 0 else 0
        profit = payout - stake

        df_sync.at[idx, "status"] = "SETTLED"
        df_sync.at[idx, "hit"] = 1 if payout > 0 else 0
        df_sync.at[idx, "payout"] = payout
        df_sync.at[idx, "profit"] = profit
        df_sync.at[idx, "settled_at"] = current_dt.strftime("%Y-%m-%d %H:%M:%S")
        settled_count += 1
        print(f"🧪 [Shadow SYNC] 自動採点: {row['place_name']}{row['race_num']}R 馬連 {combo} 払戻 {payout:,}円 (損益 {profit:+,}円)")

    return settled_count


def evaluate_shadow_sync(ai: JRASniperAI, meta: dict, horses: list, df_pred: pd.DataFrame, umaren_odds: dict):
    """馬連 案SYNC を評価し、1R最大1点の候補辞書を返す（通知なし）"""
    if df_pred.empty or len(df_pred) < 5 or not umaren_odds:
        return None

    hnums = df_pred["horse_num"].astype(int).to_numpy()
    n = len(hnums)
    hid_map = {int(h["horse_num"]): str(h["horse_id"]) for h in horses}

    # 過去3走の平均第1コーナー通過率（リークゼロ）
    fr_list = []
    for hnum in hnums:
        hid = hid_map.get(int(hnum), "")
        hist = [r for r in ai.horse_last5.get(hid, []) if str(r.get("date", "")) < meta["date"]]
        vals = [
            float(r["_cur_pass_first_ratio"])
            for r in hist[-3:]
            if r.get("_cur_pass_first_ratio") is not None and pd.notna(r.get("_cur_pass_first_ratio"))
        ]
        fr_list.append(float(np.mean(vals)) if vals else 0.5)
    fr = np.array(fr_list, dtype=np.float64)

    hc_meta = float(meta.get("head_count") or n)
    gt = (hnums.astype(np.float64) - 0.5) / max(hc_meta, 1.0)

    p_win = np.clip(df_pred["p_win"].to_numpy(dtype=np.float64), 1e-6, None)
    p_win = p_win / p_win.sum()
    p_t3n = np.clip(df_pred["p_t3n"].to_numpy(dtype=np.float64), 1e-6, None)
    p_t3n = p_t3n / p_t3n.sum()
    p_top3 = np.clip(df_pred["p_top3"].to_numpy(dtype=np.float64), 1e-6, 0.999)
    mkt_w = np.clip(df_pred["mkt_win_prob"].to_numpy(dtype=np.float64), 1e-6, None)
    mkt_w = mkt_w / mkt_w.sum()

    Q_ai, _, _ = calc_harville(p_win, gamma2=1.0, gamma3=1.0)
    Q_t3, _, _ = calc_harville(p_t3n, gamma2=1.0, gamma3=1.0)
    Q_mk, _, _ = calc_harville(mkt_w, gamma2=1.0, gamma3=1.0)

    iu, ju = np.triu_indices(n, k=1)
    logit_base = _safe_logit(Q_ai[iu, ju])
    logit_t3 = _safe_logit(Q_t3[iu, ju])
    logit_mkt = _safe_logit(Q_mk[iu, ju])
    log_top3_prod = np.log(p_top3[iu] * p_top3[ju])
    diff_base_mkt = logit_base - logit_mkt
    diff_t3_mkt = logit_t3 - logit_mkt
    front_diff = np.abs(fr[iu] - fr[ju])
    gate_diff = np.abs(gt[iu] - gt[ju])
    is_turf = 1.0 if meta.get("surface") == "芝" else 0.0
    head_count = float(n)

    wm = SHADOW_SYNC_WEIGHTS["mkt"]
    cm = wm["coef"]
    z_mkt = wm["intercept"] + cm["logit_mkt"] * logit_mkt + cm["head_count"] * head_count + cm["is_turf"] * is_turf
    p_mkt_cal = _sigmoid(z_mkt)
    p_mkt_cal = np.clip(p_mkt_cal / p_mkt_cal.sum(), 1e-6, 1.0 - 1e-6)

    ws = SHADOW_SYNC_WEIGHTS["sync"]
    cs = ws["coef"]
    z_sync = (
        ws["intercept"]
        + cs["logit_base"] * logit_base
        + cs["logit_t3"] * logit_t3
        + cs["logit_mkt"] * logit_mkt
        + cs["log_top3_prod"] * log_top3_prod
        + cs["diff_base_mkt"] * diff_base_mkt
        + cs["diff_t3_mkt"] * diff_t3_mkt
        + cs["head_count"] * head_count
        + cs["is_turf"] * is_turf
        + cs["front_diff"] * front_diff
        + cs["gate_diff"] * gate_diff
    )
    p_sync = _sigmoid(z_sync)
    p_sync = np.clip(p_sync / p_sync.sum(), 1e-6, 1.0 - 1e-6)

    theory_odds_cal = 0.775 / p_mkt_cal
    theory_ev = p_sync * theory_odds_cal

    cands = []
    for k in range(len(iu)):
        t_odds = float(theory_odds_cal[k])
        t_ev = float(theory_ev[k])
        if not (t_ev >= 1.05 and 3.0 <= t_odds <= 30.0):
            continue
        h1, h2 = int(hnums[iu[k]]), int(hnums[ju[k]])
        combo = f"{min(h1, h2)}-{max(h1, h2)}"
        r_odds = float(umaren_odds.get(combo, 0.0))
        if r_odds <= 0:
            continue
        prob = float(p_sync[k])
        r_ev = prob * r_odds
        pass_strict = int(1.05 <= t_ev < 1.20 and 1.05 <= r_ev <= 2.50 and 3.0 <= r_odds <= 30.0)
        cands.append({
            "combo": combo,
            "p_sync": round(prob, 5),
            "p_mkt_cal": round(float(p_mkt_cal[k]), 5),
            "theory_odds_cal": round(t_odds, 1),
            "theory_ev": round(t_ev, 3),
            "real_odds": round(r_odds, 1),
            "real_ev": round(r_ev, 3),
            "front_diff": round(float(front_diff[k]), 4),
            "gate_diff": round(float(gate_diff[k]), 4),
            "pass_strict": pass_strict,
        })

    if not cands:
        return None
    cands.sort(key=lambda x: (x["theory_ev"], x["real_ev"]), reverse=True)
    return cands[0]


# ================= 裏ログ②：発走前オッズ変動 関連関数 =================
def load_shadow_odds_log() -> pd.DataFrame:
    if os.path.exists(SHADOW_ODDS_FILE):
        df = pd.read_csv(
            SHADOW_ODDS_FILE,
            dtype={col: str for col in SHADOW_ODDS_TEXT_COLS},
        )
        for col in SHADOW_ODDS_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        for col in SHADOW_ODDS_TEXT_COLS:
            df[col] = df[col].fillna("").astype(object)
        return df[SHADOW_ODDS_COLUMNS]
    return pd.DataFrame(columns=SHADOW_ODDS_COLUMNS)


def save_shadow_odds_log(df: pd.DataFrame):
    df[SHADOW_ODDS_COLUMNS].to_csv(SHADOW_ODDS_FILE, index=False, encoding="utf-8-sig")


def fetch_win_odds_only(race_id: str) -> dict:
    """パドック前スナップショット用：単勝(type=1)のみ軽量取得"""
    resp = safe_get(
        f"https://race.netkeiba.com/api/api_get_jra_odds.html?race_id={race_id}&type=1&action=init&compress=0",
        is_json=True,
    )
    if not isinstance(resp, dict):
        return {}
    data = resp.get("data")
    odds_root = {}
    if isinstance(data, dict):
        odds_root = data.get("odds", {}) if "odds" in data else data
    elif isinstance(data, str) and data:
        try:
            raw = zlib.decompress(base64.b64decode(data))
            parsed = json.loads(raw.decode("utf-8"))
            if isinstance(parsed, dict):
                odds_root = parsed.get("odds", parsed)
        except Exception:
            return {}
    o1 = odds_root.get("1", {}) if isinstance(odds_root, dict) else {}
    win_map = {}
    if isinstance(o1, dict):
        for k, v in o1.items():
            if str(k).isdigit() and isinstance(v, list) and len(v) >= 1:
                try:
                    ov = float(str(v[0]).replace(",", "").strip())
                    if ov > 0:
                        win_map[int(k)] = ov
                except Exception:
                    pass
    return win_map


# ================= メイン処理 =================
def run_robot():
    current_dt = now_jst()
    if "--test-notify" in sys.argv:
        ok = send_discord(
            content=f"✅ **JRA AIスナイパー {ENGINE_VERSION} 通知テスト成功**（{current_dt.strftime('%Y-%m-%d %H:%M:%S')} JST）\n対象レースが発走2〜20分前に検出されると、このチャンネルに自動で届きます。"
        )
        if not ok:
            sys.exit(1)
        return

    today_str = current_dt.strftime("%Y%m%d")
    force_mode = "--force" in sys.argv
    print(f"🤖 JRA自動検証ロボット起動 ({ENGINE_VERSION}): {current_dt.strftime('%Y-%m-%d %H:%M:%S')} JST (force={force_mode})")

    df_log = load_log()
    payoff_cache = {}

    # 1. 終了レースの自動採点（本番 v4.3）
    settled_cnt = settle_pending_rows(df_log, current_dt, payoff_cache=payoff_cache)

    # 1b. 裏ログ読み込み＆案SYNC自動採点（完全隔離）
    df_shadow_sync = pd.DataFrame(columns=SHADOW_SYNC_COLUMNS)
    df_shadow_odds = pd.DataFrame(columns=SHADOW_ODDS_COLUMNS)
    settled_shadow_cnt = 0
    shadow_sync_rids = set()
    shadow_odds_keys = set()
    try:
        df_shadow_sync = load_shadow_sync_log()
        settled_shadow_cnt = settle_shadow_sync_rows(df_shadow_sync, current_dt, payoff_cache)
        shadow_sync_rids = set(df_shadow_sync["race_id"].astype(str))
        df_shadow_odds = load_shadow_odds_log()
        shadow_odds_keys = set(zip(df_shadow_odds["race_id"].astype(str), df_shadow_odds["snapshot"].astype(str)))
    except Exception as e:
        print(f"⚠️ [Shadow] 初期化・採点エラー（本番への影響なし）: {e}")

    # 2. 本日のJRA開催レースを取得
    races = fetch_kaisai_races(today_str)
    if not races:
        print(f"ℹ️ 本日({today_str})のJRA開催レースは見つかりませんでした。")
        if settled_cnt > 0 or not os.path.exists(LOG_FILE):
            save_log(df_log)
        if settled_shadow_cnt > 0:
            try:
                save_shadow_sync_log(df_shadow_sync)
            except Exception as e:
                print(f"⚠️ [Shadow] 保存エラー: {e}")
        return

    print(f"🏇 本日のJRA開催: 全{len(races)}レース検出")

    # 2b. 裏ログ②（パドック前：発走40〜60分前の単勝オッズ記録）
    new_shadow_odds = []
    try:
        for r in races:
            pdt = parse_post_dt(r["date"], r["post_time"])
            if pdt is None:
                continue
            mins_left = (pdt - current_dt).total_seconds() / 60.0
            rid = r["race_id"]
            if 40.0 <= mins_left <= 60.0 and (rid, "early") not in shadow_odds_keys:
                w_early = fetch_win_odds_only(rid)
                if w_early:
                    new_shadow_odds.append({
                        "date": r["date"],
                        "race_id": rid,
                        "place_name": r["place_name"],
                        "race_num": r["race_num"],
                        "post_time": r["post_time"],
                        "snapshot": "early",
                        "recorded_at": current_dt.strftime("%Y-%m-%d %H:%M:%S"),
                        "mins_left": round(mins_left, 1),
                        "head_count": len(w_early),
                        "win_odds_json": json.dumps({str(k): round(float(v), 1) for k, v in sorted(w_early.items())}, ensure_ascii=False),
                    })
                    shadow_odds_keys.add((rid, "early"))
                    print(f"🧪 [Shadow Odds] early記録: {r['place_name']}{r['race_num']}R (発走{mins_left:.0f}分前 / {len(w_early)}頭)")
                time.sleep(random.uniform(0.25, 0.5))
    except Exception as e:
        print(f"⚠️ [Shadow Odds] early記録エラー（本番への影響なし）: {e}")

    active_btypes = [bt for bt, r in DEFAULT_SNIPER_RULES.items() if r.get("enabled", True)]
    existing_keys = set(
        zip(
            df_log["race_id"].astype(str),
            df_log["bet_type"].astype(str),
            df_log["engine_version"].astype(str),
        )
    )

    # 締切前スナイプ対象（発走2分前〜20分前）のレースを抽出
    target_races = []
    for r in races:
        pdt = parse_post_dt(r["date"], r["post_time"])
        if pdt is None:
            continue
        mins_left = (pdt - current_dt).total_seconds() / 60.0
        if (2.0 <= mins_left <= 20.0) or (force_mode and mins_left >= 2.0):
            target_races.append((r, mins_left))

    print(f"🎯 今回スキャン対象（締切前レース）: {len(target_races)}レース / 対象券種: {active_btypes}")

    new_records = []
    new_shadow_sync = []
    if target_races and active_btypes:
        ai = JRASniperAI(model_dir=".")
        for r, mins_left in target_races:
            rid = r["race_id"]
            if all((rid, bt, ENGINE_VERSION) in existing_keys for bt in active_btypes):
                continue

            meta, horses = fetch_shutuba(rid, race_date=r["date"])
            if not meta or not horses:
                continue
            if meta["surface"] == "障害" or meta["race_class"] == "新馬":
                print(f"⏭️ {meta['place_name']}{meta['race_num']}R ({meta['race_class']}/{meta['surface']}): 対象外スキップ")
                continue

            win_odds, umaren_odds, wide_odds = fetch_realtime_odds(rid)
            if not win_odds:
                print(f"⚠️ {meta['place_name']}{meta['race_num']}R: リアルオッズ未取得のためスキップ")
                continue

            # 裏ログ②（直前：発走2〜15分前の単勝オッズを既存データから流用記録）
            try:
                if ((2.0 <= mins_left <= 15.0) or force_mode) and (rid, "final") not in shadow_odds_keys:
                    new_shadow_odds.append({
                        "date": meta["date"],
                        "race_id": rid,
                        "place_name": meta["place_name"],
                        "race_num": meta["race_num"],
                        "post_time": meta["post_time"],
                        "snapshot": "final",
                        "recorded_at": current_dt.strftime("%Y-%m-%d %H:%M:%S"),
                        "mins_left": round(mins_left, 1),
                        "head_count": len(win_odds),
                        "win_odds_json": json.dumps({str(k): round(float(v), 1) for k, v in sorted(win_odds.items())}, ensure_ascii=False),
                    })
                    shadow_odds_keys.add((rid, "final"))
                    print(f"🧪 [Shadow Odds] final記録: {meta['place_name']}{meta['race_num']}R (発走{mins_left:.0f}分前)")
            except Exception as e:
                print(f"⚠️ [Shadow Odds] final記録エラー（本番への影響なし）: {e}")

            df_pred = ai.predict_race(meta, horses, win_odds)
            signals = ai.evaluate_sniper(df_pred, umaren_odds, wide_odds, rules=DEFAULT_SNIPER_RULES, budget=DEFAULT_BUDGET)

            if not signals:
                print(f"👀 {meta['place_name']}{meta['race_num']}R (発走{mins_left:.0f}分前): 合格条件なし（見送り）")
            else:
                for sig in signals:
                    bt = sig["bet_type"]
                    if (rid, bt, ENGINE_VERSION) in existing_keys:
                        continue
                    if sig["odds_source"] != "REAL":
                        print(f"⚠️ {meta['place_name']}{meta['race_num']}R [{bt}]: リアルオッズ未取得のため記録見送り")
                        continue
                    combos_str = " / ".join(b["combo"] for b in sig["bets"])
                    odds_str = " / ".join(f"{b['odds']:.1f}" for b in sig["bets"])
                    stakes_str = " / ".join(f"{b['stake']}" for b in sig["bets"])
                    new_records.append({
                        "engine_version": ENGINE_VERSION,
                        "recorded_at": current_dt.strftime("%Y-%m-%d %H:%M:%S"),
                        "date": meta["date"],
                        "race_id": rid,
                        "place_name": meta["place_name"],
                        "race_num": meta["race_num"],
                        "race_name": meta["race_name"],
                        "surface": meta["surface"],
                        "distance": meta["distance"],
                        "race_class": meta["race_class"],
                        "post_time": meta["post_time"],
                        "bet_type": bt,
                        "odds_source": sig["odds_source"],
                        "combos": combos_str,
                        "odds_list": odds_str,
                        "stakes": stakes_str,
                        "total_stake": sig["total_stake"],
                        "prob_sum": sig["prob_sum"],
                        "syn_odds": sig["syn_odds"],
                        "syn_ev": sig["syn_ev"],
                        "syn_theory_ev": sig["syn_theory_ev"],
                        "ai_edge": sig["ai_edge"],
                        "bets_json": json.dumps(sig["bets"], ensure_ascii=False),
                        "status": "PENDING",
                        "hit": "",
                        "payout": 0,
                        "profit": 0,
                        "settled_at": "",
                    })
                    existing_keys.add((rid, bt, ENGINE_VERSION))
                    notify_sniper_signal(meta, sig, mins_left)
                    print(
                        f"🔥 スナイプ記録({ENGINE_VERSION}): {meta['place_name']}{meta['race_num']}R [{bt}] {combos_str} "
                        f"(理論EV={sig['syn_theory_ev']:.2f}, 実EV={sig['syn_ev']:.2f}, 純エッジ={sig['ai_edge']:.2f}倍, オッズ={sig['syn_odds']:.1f}倍)"
                    )

            # 裏ログ①（馬連 案SYNC：通知なし・別ファイル記録）
            try:
                if rid not in shadow_sync_rids:
                    sync_pick = evaluate_shadow_sync(ai, meta, horses, df_pred, umaren_odds)
                    if sync_pick:
                        new_shadow_sync.append({
                            "recorded_at": current_dt.strftime("%Y-%m-%d %H:%M:%S"),
                            "date": meta["date"],
                            "race_id": rid,
                            "place_name": meta["place_name"],
                            "race_num": meta["race_num"],
                            "race_name": meta["race_name"],
                            "surface": meta["surface"],
                            "distance": int(meta["distance"]) if meta.get("distance") else 0,
                            "race_class": meta["race_class"],
                            "head_count": len(df_pred),
                            "post_time": meta["post_time"],
                            "mins_left": round(mins_left, 1),
                            "combo": sync_pick["combo"],
                            "p_sync": sync_pick["p_sync"],
                            "p_mkt_cal": sync_pick["p_mkt_cal"],
                            "theory_odds_cal": sync_pick["theory_odds_cal"],
                            "theory_ev": sync_pick["theory_ev"],
                            "real_odds": sync_pick["real_odds"],
                            "real_ev": sync_pick["real_ev"],
                            "front_diff": sync_pick["front_diff"],
                            "gate_diff": sync_pick["gate_diff"],
                            "pass_strict": sync_pick["pass_strict"],
                            "stake": SHADOW_SYNC_STAKE,
                            "status": "PENDING",
                            "hit": "",
                            "payout": 0,
                            "profit": 0,
                            "settled_at": "",
                        })
                        shadow_sync_rids.add(rid)
                        print(
                            f"🧪 [Shadow SYNC] 記録: {meta['place_name']}{meta['race_num']}R 馬連 {sync_pick['combo']} "
                            f"(理論EV={sync_pick['theory_ev']:.2f}, 実EV={sync_pick['real_ev']:.2f}, 実オッズ={sync_pick['real_odds']:.1f}倍, strict={sync_pick['pass_strict']})"
                        )
            except Exception as e:
                print(f"⚠️ [Shadow SYNC] 評価エラー（本番への影響なし）: {e}")

            time.sleep(random.uniform(0.6, 1.2))

    # 本番ログ保存
    if new_records:
        df_new = pd.DataFrame(new_records)
        df_log = df_new if df_log.empty else pd.concat([df_log, df_new], ignore_index=True)

    if new_records or settled_cnt > 0 or not os.path.exists(LOG_FILE):
        save_log(df_log)
        print(f"💾 {LOG_FILE} 更新完了（新規記録: {len(new_records)}件 / 新規採点: {settled_cnt}件 / 累計: {len(df_log)}件）")
    else:
        print("✅ 今回は新規記録・採点ともにありませんでした。")

    # 裏ログ①保存
    try:
        if new_shadow_sync:
            df_ns = pd.DataFrame(new_shadow_sync)
            df_shadow_sync = df_ns if df_shadow_sync.empty else pd.concat([df_shadow_sync, df_ns], ignore_index=True)
        if new_shadow_sync or settled_shadow_cnt > 0:
            save_shadow_sync_log(df_shadow_sync)
            print(f"💾 {SHADOW_SYNC_FILE} 更新完了（新規: {len(new_shadow_sync)}件 / 採点: {settled_shadow_cnt}件 / 累計: {len(df_shadow_sync)}件）")
    except Exception as e:
        print(f"⚠️ [Shadow SYNC] 保存エラー: {e}")

    # 裏ログ②保存
    try:
        if new_shadow_odds:
            df_no = pd.DataFrame(new_shadow_odds)
            df_shadow_odds = df_no if df_shadow_odds.empty else pd.concat([df_shadow_odds, df_no], ignore_index=True)
            save_shadow_odds_log(df_shadow_odds)
            print(f"💾 {SHADOW_ODDS_FILE} 更新完了（新規: {len(new_shadow_odds)}件 / 累計: {len(df_shadow_odds)}件）")
    except Exception as e:
        print(f"⚠️ [Shadow Odds] 保存エラー: {e}")


if __name__ == "__main__":
    run_robot()
