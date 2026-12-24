import os
import sys
import time
import random
import itertools
import statistics
import pandas as pd
import streamlit as st

# リポジトリルートをパスに追加して既存モジュールを読み取り専用で参照
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from sniper_engine import JRASniperAI, now_jst, fetch_shutuba
from win5_sniper import (
    WIN5_VERSION,
    fetch_win5_page_info,
    fetch_win_odds_only,
    fetch_race_result_and_final_odds,
    apply_fallback_and_prepare,
    run_sc6_optimizer,
)

st.set_page_config(page_title="WIN5 AIスナイパー (SC6)", page_icon="🎯", layout="wide")


@st.cache_resource(show_spinner="モデルと馬DBを読み込み中...")
def load_ai():
    for cand in (ROOT_DIR, os.path.join(ROOT_DIR, "deploy_files_v4"), os.path.join(ROOT_DIR, "models")):
        if os.path.exists(os.path.join(cand, "feature_config.json")):
            return JRASniperAI(model_dir=cand)
    return JRASniperAI(model_dir=ROOT_DIR)


def fetch_answer_data(date_yyyymmdd: str, race_metas: list, existing_w5_info: dict = None) -> dict:
    """対象5レースの確定1着馬番とWIN5公式払戻を取得"""
    w5_info = existing_w5_info if existing_w5_info is not None else fetch_win5_page_info(date_yyyymmdd)
    race_winners = []
    for m in race_metas:
        r_res = fetch_race_result_and_final_odds(m["race_id"])
        race_winners.append(r_res.get("winners", []))
        time.sleep(random.uniform(0.15, 0.3))
    return {
        "checked_time": now_jst().strftime("%H:%M:%S JST"),
        "w5_info": w5_info,
        "race_winners": race_winners,
    }


def build_hybrid_300(
    race_dfs: list,
    sc6: dict,
    max_total_points: int = 300,
    max_extra_boxes: int = 6,
    min_payoff: int = 30000,
) -> dict:
    """
    A案：現行SC6（最大100点）＋ 重複ゼロの本命〜中穴カバー枠（残り約200点・最大6本）
    合計最大300点（3万円）で的中率を最大化しつつ、トリガミ（想定払戻3万円未満）を回避する。
    """
    # 全出走馬の勝率・市場勝率マップを作成
    race_info = []
    cand_horses = []
    for df in race_dfs:
        info = {}
        for _, r in df.iterrows():
            h = int(r["horse_num"])
            info[h] = (max(float(r["p_win"]), 1e-6), max(float(r["mkt_win_prob"]), 1e-6))
        race_info.append(info)

        # カバー枠用の候補馬（AI勝率上位5頭 ∪ 市場勝率上位5頭、最大7頭）
        top_ai = df.sort_values("p_win", ascending=False)["horse_num"].astype(int).head(5).tolist()
        top_mkt = df.sort_values("mkt_win_prob", ascending=False)["horse_num"].astype(int).head(5).tolist()
        merged = []
        for h in top_ai + top_mkt:
            if h not in merged:
                merged.append(h)
        cand_horses.append(merged[:7])

    def eval_combo(c):
        p_c = 1.0
        m_c = 1.0
        for r_i, h in enumerate(c):
            p_h, m_h = race_info[r_i][h]
            p_c *= p_h
            m_c *= m_h
        pay_c = min(600_000_000.0, 70.0 / max(m_c, 1e-12))
        ev_raw_c = p_c * (pay_c / 100.0)
        return p_c, pay_c, ev_raw_c

    boxes = []
    used_combos = set()

    # 1. 既存SC6の買い目を主力枠としてそのまま組み込む
    sc6_points = 0
    sc6_hit_prob = 0.0
    if sc6.get("bet"):
        for b in sc6.get("boxes", []):
            b_combos = list(itertools.product(*b["horses"]))
            b_hit = 0.0
            b_ev_sum = 0.0
            for c in b_combos:
                used_combos.add(c)
                p_c, _, ev_c = eval_combo(c)
                b_hit += p_c
                b_ev_sum += ev_c
            boxes.append({
                "tag": "SC6主力",
                "horses": b["horses"],
                "points": len(b_combos),
                "ev_adj": b.get("ev_adj"),
                "ev_raw": round(b_ev_sum / max(1, len(b_combos)), 3),
                "hit_prob": b_hit,
                "purity": b.get("purity", 1.0),
            })
        sc6_points = len(used_combos)
        sc6_hit_prob = sum(eval_combo(c)[0] for c in used_combos)

    # 2. カバー枠用の全候補組み合わせをスコアリング
    combo_stats = {}
    for c in itertools.product(*cand_horses):
        if c in used_combos:
            continue
        p_c, pay_c, ev_raw_c = eval_combo(c)
        # 想定払戻3万円未満のガチガチ決着（トリガミ）は優先度を大きく下げる
        w_pay = 1.0 if pay_c >= min_payoff else 0.15
        ev_clip = min(1.3, max(0.4, ev_raw_c))
        score = p_c * w_pay * (ev_clip ** 0.35)
        combo_stats[c] = (score, p_c, pay_c, ev_raw_c)

    sorted_combos = sorted(combo_stats.keys(), key=lambda x: combo_stats[x][0], reverse=True)

    # 3. 重複ゼロ保証の貪欲フォーメーション生成（最大6本・合計300点上限）
    rem_budget = max_total_points - len(used_combos)
    for _ in range(max_extra_boxes):
        if rem_budget <= 0:
            break
        avail = [c for c in sorted_combos if c not in used_combos]
        if not avail:
            break

        ref_idx = min(len(avail) - 1, max(10, rem_budget))
        tau = combo_stats[avail[ref_idx]][0] * 0.55

        seed = avail[0]
        box_sets = [{seed[r]} for r in range(5)]
        box_pts = 1
        max_box_pts = min(rem_budget, 72)

        while True:
            best_cand = None  # (avg_score, r, h, new_pts)
            for r in range(5):
                cur_len = len(box_sets[r])
                new_pts = (box_pts // cur_len) * (cur_len + 1)
                if new_pts > max_box_pts:
                    continue
                for h in cand_horses[r]:
                    if h in box_sets[r]:
                        continue
                    lists = [sorted(box_sets[i]) if i != r else [h] for i in range(5)]
                    delta = list(itertools.product(*lists))
                    # 絶対条件：既存買い目（SC6および前パック）と1点も重複しない
                    if any(c in used_combos for c in delta):
                        continue
                    avg_s = sum(combo_stats[c][0] for c in delta) / len(delta)
                    if best_cand is None or avg_s > best_cand[0]:
                        best_cand = (avg_s, r, h, new_pts)

            if best_cand is None:
                break
            min_req = tau * 0.40 if box_pts < 4 else tau
            if best_cand[0] < min_req:
                break
            _, best_r, best_h, new_pts = best_cand
            box_sets[best_r].add(best_h)
            box_pts = new_pts

        horses_list = [sorted(s) for s in box_sets]
        b_combos = list(itertools.product(*horses_list))
        b_hit = 0.0
        b_ev_sum = 0.0
        over_30k = 0
        for c in b_combos:
            used_combos.add(c)
            p_c, pay_c, ev_c = eval_combo(c)
            b_hit += p_c
            b_ev_sum += ev_c
            if pay_c >= min_payoff:
                over_30k += 1

        rem_budget -= len(b_combos)
        boxes.append({
            "tag": "本命カバー",
            "horses": horses_list,
            "points": len(b_combos),
            "ev_adj": None,
            "ev_raw": round(b_ev_sum / max(1, len(b_combos)), 3),
            "hit_prob": b_hit,
            "purity": over_30k / max(1, len(b_combos)),
        })

    # 4. 全体集計
    all_combos = sorted(used_combos)
    total_pts = len(all_combos)
    if total_pts == 0:
        return {"bet": False, "reason": "有効な買い目を構成できませんでした", "boxes": [], "combos": []}

    hit_sum = 0.0
    ev_sum = 0.0
    pay_list = []
    for c in all_combos:
        p_c, pay_c, ev_c = eval_combo(c)
        hit_sum += p_c
        ev_sum += ev_c
        pay_list.append(pay_c)

    return {
        "bet": True,
        "is_hybrid": True,
        "points": total_pts,
        "sc6_points": sc6_points,
        "cover_points": total_pts - sc6_points,
        "sc6_hit_prob": sc6_hit_prob,
        "sc6_was_bet": bool(sc6.get("bet")),
        "ev_raw": round(ev_sum / total_pts, 3),
        "ev_adj": sc6.get("ev_adj") if sc6.get("bet") else None,
        "hit_prob": hit_sum,
        "purity": sum(1 for p in pay_list if p >= min_payoff) / total_pts,
        "median_est_payoff": int(statistics.median(pay_list)),
        "min_est_payoff": int(min(pay_list)),
        "boxes": boxes,
        "combos": all_combos,
    }


st.title("🎯 WIN5 専用AIスナイパー（SC6）")
st.caption(
    f"モデル: v4.3残差学習流用 / 通常: {WIN5_VERSION}（最大100点）｜特別: A案300点ハイブリッド（最大300点）｜"
    "※午前中の実行時は馬体重未発表のため参考値となります"
)

# =========================================================
# 1. モード選択＆リアルタイムWIN5推奨目計算
# =========================================================
mode_label = st.radio(
    "作戦モード",
    options=[
        "🎯 通常モード（SC6・最大100点 / 1万円）",
        "🔥 特別300点ハイブリッド（A案：SC6主力＋本命カバー / 最大3万円）",
    ],
    horizontal=True,
)
is_hybrid_mode = mode_label.startswith("🔥")

col_date, col_btn = st.columns([1, 2])
with col_date:
    target_date = st.date_input("対象日（デフォルト：本日）", value=now_jst().date())
with col_btn:
    st.write("")
    st.write("")
    btn_text = (
        "🔥 今のオッズで300点ハイブリッドを計算"
        if is_hybrid_mode
        else "🎯 今のオッズでWIN5推奨目を計算"
    )
    run_clicked = st.button(
        btn_text,
        type="primary",
        use_container_width=True,
    )

if (now_jst().date() - target_date).days >= 14:
    st.warning("⚠️ 14日以上前の過去日が選択されています。最新の馬DBを使用するため、当時のAI予測や的中結果の正確な再現はできません。")

if run_clicked:
    date_yyyymmdd = target_date.strftime("%Y%m%d")
    date_fmt = target_date.strftime("%Y-%m-%d")

    with st.status(f"{date_fmt} のWIN5対象5レースと最新オッズを取得中...", expanded=True) as status:
        w5_info = fetch_win5_page_info(date_yyyymmdd)
        rids = w5_info.get("race_ids", [])

        if len(rids) != 5:
            status.update(label="WIN5非開催または対象レース未確定", state="error")
            st.warning(f"{date_fmt} はWIN5対象5レースが見つかりませんでした（検出: {len(rids)}レース）。開催日を選んで再実行してください。")
            st.stop()

        ai = load_ai()
        race_metas, race_dfs, race_warnings = [], [], []
        failed = False

        for idx, rid in enumerate(rids, 1):
            st.write(f"・{idx}R目 ({rid}) の出馬表・単勝オッズを取得＆推論中...")
            meta, horses = fetch_shutuba(rid, race_date=date_fmt)
            if not meta or len(horses) < 5:
                st.error(f"{idx}R目 ({rid}) の出馬表取得に失敗しました。")
                failed = True
                break
            win_map = fetch_win_odds_only(rid)
            if len(win_map) < 5:
                st.error(f"{idx}R目 ({rid}) の単勝オッズが未発売または取得失敗です（取得: {len(win_map)}頭）。")
                failed = True
                break
            df_raw = ai.predict_race(meta, horses, win_map)
            if df_raw.empty:
                st.error(f"{idx}R目 ({rid}) の推論結果が空です。")
                failed = True
                break

            df_prepped, warn = apply_fallback_and_prepare(ai, meta, horses, df_raw)
            race_metas.append(meta)
            race_dfs.append(df_prepped)
            race_warnings.append(warn)
            time.sleep(random.uniform(0.2, 0.4))

        if failed:
            status.update(label="データ取得エラー", state="error")
            st.stop()

        st.write("・SC6フォーメーション（最大6本・100点上限）を最適化中...")
        sc6_base = run_sc6_optimizer(race_dfs)

        if is_hybrid_mode:
            st.write("・A案：本命〜中穴カバー枠（重複ゼロ・最大300点）を構築中...")
            plan = build_hybrid_300(race_dfs, sc6_base, max_total_points=300, max_extra_boxes=6, min_payoff=30000)
        else:
            plan = sc6_base

        # 過去日またはWIN5確定済みの場合は、答え合わせ用の1着出目も自動で取得
        answer_data = None
        is_past_or_settled = (
            target_date < now_jst().date()
            or w5_info.get("is_no_hit")
            or (w5_info.get("actual_payoff") is not None)
        )
        if is_past_or_settled:
            st.write("・確定レースの出目・払戻金を取得して答え合わせ中...")
            answer_data = fetch_answer_data(date_yyyymmdd, race_metas, existing_w5_info=w5_info)

        status.update(label=f"計算完了（{now_jst().strftime('%H:%M:%S')} JST 時点のオッズ）", state="complete", expanded=False)

    st.session_state["win5_last_result"] = {
        "date_yyyymmdd": date_yyyymmdd,
        "date_fmt": date_fmt,
        "calc_time": now_jst().strftime("%Y-%m-%d %H:%M JST"),
        "mode_name": "🔥 特別300点ハイブリッド（A案）" if is_hybrid_mode else "🎯 通常モード（SC6）",
        "race_metas": race_metas,
        "race_dfs": race_dfs,
        "race_warnings": race_warnings,
        "sc6": plan,
        "answer_data": answer_data,
    }

# =========================================================
# 2. 計算結果と答え合わせの表示
# =========================================================
res = st.session_state.get("win5_last_result")
if res:
    sc6 = res["sc6"]
    is_hybrid_res = bool(sc6.get("is_hybrid"))
    race_metas = res["race_metas"]
    race_dfs = res["race_dfs"]
    race_warnings = res["race_warnings"]
    answer_data = res.get("answer_data")

    head_c1, head_c2 = st.columns([3, 1])
    with head_c1:
        st.subheader(f"📌 {res['date_fmt']} 推奨買い目｜{res['mode_name']}（{res['calc_time']} 時点）")
    with head_c2:
        if st.button("🔍 結果・出目を答え合わせ", use_container_width=True):
            with st.spinner("最新レース結果とWIN5払戻を取得中..."):
                res["answer_data"] = fetch_answer_data(res["date_yyyymmdd"], race_metas)
                answer_data = res["answer_data"]

    # 警告チェック（馬体重未発表・上位人気フォールバック）
    wt_missing_races = [
        f"{i}R({m['place_name']}{m['race_num']}R: {w['weight_missing_cnt']}頭)"
        for i, (m, w) in enumerate(zip(race_metas, race_warnings), 1)
        if w["weight_missing_cnt"] > 0
    ]
    if wt_missing_races:
        st.info("⚠️ 馬体重未発表レースあり（午前中や発走70分前以前は正常）：" + " / ".join(wt_missing_races))

    fb_notes = [
        f"{i}R目: " + "・".join(w["top3_fallback"])
        for i, w in enumerate(race_warnings, 1)
        if w["top3_fallback"]
    ]
    if fb_notes:
        st.warning("⚠️ 上位人気フォールバック対象（市場勝率をそのまま使用）：\n" + "\n".join(f"- {x}" for x in fb_notes))

    if is_hybrid_res and not sc6.get("sc6_was_bet"):
        st.info("ℹ️ 通常SC6は「見送り（ケン）」判定だったため、特別モードとして全枠を本命〜中穴カバーで構成しました。")

    # --- 答え合わせパネル（1レース以上確定していれば表示） ---
    race_winners = answer_data["race_winners"] if answer_data else [[] for _ in range(5)]
    settled_races_cnt = sum(1 for ws in race_winners if len(ws) > 0)

    if answer_data is not None:
        w5_res = answer_data["w5_info"]
        st.markdown(f"#### 🏁 答え合わせ（出目・結果｜取得 {answer_data['checked_time']}）")

        if settled_races_cnt == 0:
            st.info("まだ確定したレースがありません。1レース目の確定後に「🔍 結果・出目を答え合わせ」を押すと途中経過が見られます。")
        else:
            deme_str = " - ".join("/".join(map(str, ws)) if ws else "?" for ws in race_winners)
            all_combos = {tuple(c) for c in sc6.get("combos", [])}
            surviving_combos = [
                c for c in all_combos
                if all((not race_winners[r]) or (c[r] in race_winners[r]) for r in range(5))
            ]

            cost_yen = sc6["points"] * 100 if sc6["bet"] else 0
            is_no_hit = bool(w5_res.get("is_no_hit"))
            actual_pay = w5_res.get("actual_payoff")

            if settled_races_cnt == 5:
                is_hit = sc6["bet"] and (not is_no_hit) and (len(surviving_combos) > 0)
                pay_disp = "的中なし（キャリーオーバー）" if is_no_hit else (f"{int(actual_pay):,}円" if actual_pay is not None else "取得中")
                if not sc6["bet"]:
                    st.info(f"⏸ **見送り（ケン）**｜確定出目：`{deme_str}`｜実払戻：**{pay_disp}**")
                elif is_hit:
                    hit_boxes = [
                        f"#{i}" + (f"({b['tag']})" if b.get("tag") else "")
                        for i, b in enumerate(sc6["boxes"], 1)
                        if all(any(w in b["horses"][r] for w in race_winners[r]) for r in range(5))
                    ]
                    ret_yen = int(actual_pay) if actual_pay is not None else 0
                    pnl_yen = ret_yen - cost_yen
                    st.success(
                        f"🎉 **的中！（{', '.join(hit_boxes)}）**｜確定出目：`{deme_str}`｜"
                        f"実払戻：**{pay_disp}**｜収支：**{pnl_yen:+,}円**"
                    )
                else:
                    race_cov = sum(
                        1 for r in range(5)
                        if any(any(w in b["horses"][r] for w in race_winners[r]) for b in sc6["boxes"])
                    )
                    st.error(
                        f"❌ **ハズレ**（全パック合算で {race_cov}/5レースカバー）｜確定出目：`{deme_str}`｜"
                        f"実払戻：**{pay_disp}**｜収支：**{-cost_yen:+,}円**"
                    )
            else:
                if sc6["bet"]:
                    if len(surviving_combos) > 0:
                        st.success(
                            f"🔥 **途中経過（{settled_races_cnt}/5レース確定）：{len(surviving_combos)}点 生存中！**｜"
                            f"現在出目：`{deme_str}`"
                        )
                    else:
                        st.warning(
                            f"💨 **途中経過（{settled_races_cnt}/5レース確定）：全点脱落**｜"
                            f"現在出目：`{deme_str}`"
                        )
                else:
                    st.info(f"⏸ **見送り（ケン）**｜途中出目（{settled_races_cnt}/5確定）：`{deme_str}`")

            # レースごとの1着馬・買い目カバー状況テーブル
            ans_rows = []
            for r_i, (m, df_r, ws) in enumerate(zip(race_metas, race_dfs, race_winners)):
                bought_nums = sorted({h for b in sc6.get("boxes", []) for h in b["horses"][r_i]})
                if ws:
                    w_labels = []
                    for w in ws:
                        hit_row = df_r[df_r["horse_num"] == w]
                        if not hit_row.empty:
                            hr = hit_row.iloc[0]
                            w_labels.append(f"{w}番 {hr['horse_name']} ({int(hr['pop'])}人気 / {hr['win_odds']:.1f}倍)")
                        else:
                            w_labels.append(f"{w}番")
                    win_text = " / ".join(w_labels)
                    cov_mark = "⭕ 買い目あり" if any(w in bought_nums for w in ws) else "❌ 抜け"
                else:
                    win_text = "未確定"
                    cov_mark = "・"

                ans_rows.append({
                    "順": f"{r_i + 1}R目",
                    "レース": f"{m['place_name']}{m['race_num']}R {m['race_name']}",
                    "1着出目（馬名・人気）": win_text,
                    "購入馬番（全パック合算）": ",".join(map(str, bought_nums)) if bought_nums else "-",
                    "結果": cov_mark,
                })
            st.dataframe(pd.DataFrame(ans_rows), use_container_width=True, hide_index=True)

    # --- 買い目メトリクス＆フォーメーション表示 ---
    if sc6["bet"]:
        m1, m2, m3, m4 = st.columns(4)
        if is_hybrid_res:
            m1.metric(
                "合計点数 / 金額",
                f"{sc6['points']}点（{sc6['points'] * 100:,}円）",
                f"SC6 {sc6['sc6_points']}点 ＋ カバー {sc6['cover_points']}点",
            )
            m2.metric(
                "全体想定的中率",
                f"{sc6['hit_prob'] * 100:.2f}%",
                f"SC6単体 {sc6['sc6_hit_prob'] * 100:.2f}% からUP",
            )
            m3.metric(
                "全体素EV",
                f"{sc6['ev_raw']:.3f}",
                f"3万円以上比率 {sc6['purity'] * 100:.1f}%",
            )
            m4.metric(
                "想定払戻中央値",
                f"約{sc6['median_est_payoff'] // 10000:,}万円",
                f"最低目安 {sc6['min_est_payoff']:,}円",
            )
        else:
            m1.metric("合計点数 / 金額", f"{sc6['points']}点", f"{sc6['points'] * 100:,}円")
            m2.metric("歪み補正EV", f"{sc6['ev_adj']:.3f}", f"素EV {sc6['ev_raw']:.3f}")
            m3.metric("想定的中率", f"{sc6['hit_prob'] * 100:.2f}%", f"純度 {sc6['purity'] * 100:.1f}%")
            m4.metric("想定払戻中央値", f"約{sc6['median_est_payoff'] // 10000:,}万円", f"{sc6['median_est_payoff']:,}円")

        st.markdown(f"#### 🧾 即PAT入力用フォーメーション（全{len(sc6['boxes'])}本・重複ゼロ）")
        ipat_lines = []
        box_rows = []
        for i, b in enumerate(sc6["boxes"], 1):
            f_str = " × ".join(",".join(map(str, hs)) for hs in b["horses"])
            tag_prefix = f"[{b['tag']}] " if b.get("tag") else ""
            ipat_lines.append(f"#{i:2d} {tag_prefix}({b['points']:2d}点): {f_str}")

            row_dict = {"本数": f"#{i}"}
            if is_hybrid_res:
                row_dict["区分"] = b.get("tag", "")
            row_dict.update({
                "点数": b["points"],
                "1R目": ",".join(map(str, b["horses"][0])),
                "2R目": ",".join(map(str, b["horses"][1])),
                "3R目": ",".join(map(str, b["horses"][2])),
                "4R目": ",".join(map(str, b["horses"][3])),
                "5R目": ",".join(map(str, b["horses"][4])),
            })
            if is_hybrid_res:
                row_dict["的中率%"] = round(b.get("hit_prob", 0.0) * 100, 2)
                row_dict["素EV"] = b.get("ev_raw", 0.0)
            else:
                row_dict["補正EV"] = b["ev_adj"]
                row_dict["純度%"] = round(b["purity"] * 100, 1)

            if settled_races_cnt > 0:
                flags = [
                    (any(w in b["horses"][r] for w in race_winners[r]) if race_winners[r] else None)
                    for r in range(5)
                ]
                marks = "".join("⭕" if f is True else ("❌" if f is False else "・") for f in flags)
                hit_cnt = sum(1 for f in flags if f is True)
                if settled_races_cnt == 5:
                    judge = "🎉 的中" if hit_cnt == 5 else f"❌ ({hit_cnt}/5)"
                else:
                    judge = "🔥 生存中" if all(f is not False for f in flags) else f"❌ ({hit_cnt}/{settled_races_cnt})"
                row_dict["1〜5R成否"] = marks
                row_dict["判定"] = judge

            box_rows.append(row_dict)

        st.code("\n".join(ipat_lines), language="text")
        st.dataframe(pd.DataFrame(box_rows), use_container_width=True, hide_index=True)
    else:
        st.error(f"⏸ 判定：見送り（ケン）｜理由: {sc6['reason']}")

    # 対象5レースごとの出走馬・AI評価アコーディオン
    with st.expander("📋 対象5レースのAI勝率・エッジ詳細を見る", expanded=False):
        for i, (m, df) in enumerate(zip(race_metas, race_dfs), 1):
            ws = race_winners[i - 1]
            win_badge = f" ｜ 🏁 1着: {','.join(map(str, ws))}番" if ws else ""
            st.markdown(f"**{i}. {m['place_name']}{m['race_num']}R {m['race_name']}**（{m['post_time']}発走 / {m['surface']}{m['distance']}m）{win_badge}")
            disp = df.sort_values("p_win", ascending=False)[
                ["horse_num", "horse_name", "pop", "win_odds", "mkt_win_prob", "p_win", "edge", "is_fallback"]
            ].copy()
            disp["mkt_win_prob"] = (disp["mkt_win_prob"] * 100).round(1)
            disp["p_win"] = (disp["p_win"] * 100).round(1)
            disp["edge"] = disp["edge"].round(3)
            disp.columns = ["馬番", "馬名", "人気", "単勝オッズ", "市場勝率%", "AI勝率%", "純エッジ", "FB"]
            st.dataframe(disp, use_container_width=True, hide_index=True)

# =========================================================
# 3. 自動エア運用ログ（14:15自動実行＆17:30照合の履歴）
# =========================================================
st.divider()
st.subheader("📊 自動エア運用ログ（14:15通知 × 17:30確定照合）")

summary_csv = os.path.join(ROOT_DIR, "win5_logs", "win5_air_summary.csv")
if os.path.exists(summary_csv):
    log_df = pd.read_csv(summary_csv)
    settled_df = log_df[log_df["settled"] == True]
    c1, c2, c3, c4 = st.columns(4)
    tot_cost = int(settled_df["cost_yen"].sum()) if not settled_df.empty else 0
    tot_pnl = int(settled_df["pnl_yen"].sum()) if not settled_df.empty else 0
    tot_ret = tot_cost + tot_pnl
    tot_hits = int(settled_df["is_hit"].fillna(False).sum()) if not settled_df.empty else 0
    roi = (tot_ret / tot_cost * 100.0) if tot_cost > 0 else 0.0

    c1.metric("確定開催数", f"{len(settled_df)}回", f"的中 {tot_hits}回")
    c2.metric("累計投資（エア）", f"{tot_cost:,}円")
    c3.metric("累計回収（エア）", f"{tot_ret:,}円", f"収支 {tot_pnl:+,}円")
    c4.metric("累計ROI", f"{roi:.1f}%")
    st.dataframe(log_df.sort_values("date", ascending=False), use_container_width=True, hide_index=True)
else:
    st.info("まだ自動エア運用ログがありません。初回の日曜14:15自動実行のあとからここに成績・タイムラグ乖離履歴が表示されます。")
