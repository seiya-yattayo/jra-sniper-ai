import os
import json
import time
import random

import numpy as np
import pandas as pd
import streamlit as st

from sniper_engine import (
    DEFAULT_SNIPER_RULES,
    JRASniperAI,
    now_jst,
    fetch_kaisai_races,
    fetch_shutuba,
    fetch_realtime_odds,
)

st.set_page_config(
    page_title="JRA AIスナイパー v4",
    page_icon="🎯",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
.block-container { padding-top: 1.2rem; padding-bottom: 2.5rem; }
.signal-card {
    background-color: #0e1a2b;
    border: 2px solid #22c55e;
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 12px;
    color: #f8fafc;
}
.signal-title { font-size: 1.05rem; font-weight: 700; color: #4ade80; margin-bottom: 6px; }
.signal-meta  { font-size: 0.88rem; color: #cbd5e1; margin-bottom: 8px; }
/* スマホでラジオボタンを押しやすいチップ型にする */
div[role="radiogroup"] { gap: 0.35rem; flex-wrap: wrap; }
div[role="radiogroup"] label {
    background-color: #f1f5f9;
    padding: 6px 12px;
    border-radius: 8px;
    border: 1px solid #cbd5e1;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_ai():
    return JRASniperAI(model_dir=".")


ai = load_ai()
st.title("🎯 JRA AIスナイパー v4")
updated_date = ai.cfg.get("data_updated_until", ai.cfg.get("trained_until", "-"))
st.caption(f"6年分×血統×LGB/CB合議ハイブリッドAI｜最新データ日: {updated_date}")

tab1, tab2, tab3 = st.tabs(["⚡ リアルタイム予想", "📊 確定精査・勝敗一覧", "⚙️ スナイパー設定"])

# ==========================================
# タブ3（設定値を先に定義）
# ==========================================
with tab3:
    st.subheader("スナイパー合格基準（1レース予算・期待値）")
    budget = st.number_input("1レース投資予算（円）", min_value=1000, max_value=100000, value=1000, step=1000)

    col_w, col_s, col_u = st.columns(3)
    with col_w:
        st.markdown("**ワイド（主力）**")
        w_ev = st.number_input("ワイド EV下限", 0.80, 2.00, DEFAULT_SNIPER_RULES["ワイド"]["min_ev"], 0.05)
        w_pr = st.number_input("ワイド 的中率下限", 0.10, 0.80, DEFAULT_SNIPER_RULES["ワイド"]["min_prob_sum"], 0.05)
        w_mo = st.number_input("ワイド 最大オッズ", 5.0, 50.0, DEFAULT_SNIPER_RULES["ワイド"]["max_odds"], 1.0)
        w_pt = st.radio("ワイド 最大点数", [1, 2, 3], index=1, horizontal=True)
    with col_s:
        st.markdown("**単勝（厳選）**")
        s_ev = st.number_input("単勝 EV下限", 0.80, 2.00, DEFAULT_SNIPER_RULES["単勝"]["min_ev"], 0.05)
        s_pr = st.number_input("単勝 的中率下限", 0.05, 0.60, DEFAULT_SNIPER_RULES["単勝"]["min_prob_sum"], 0.05)
        s_mo = st.number_input("単勝 最大オッズ", 5.0, 50.0, DEFAULT_SNIPER_RULES["単勝"]["max_odds"], 1.0)
        s_pt = st.radio("単勝 最大点数", [1, 2, 3], index=1, horizontal=True)
    with col_u:
        st.markdown("**馬連（中穴）**")
        u_ev = st.number_input("馬連 EV下限", 0.80, 2.00, DEFAULT_SNIPER_RULES["馬連"]["min_ev"], 0.05)
        u_pr = st.number_input("馬連 的中率下限", 0.05, 0.50, DEFAULT_SNIPER_RULES["馬連"]["min_prob_sum"], 0.05)
        u_mo = st.number_input("馬連 最大オッズ", 10.0, 100.0, DEFAULT_SNIPER_RULES["馬連"]["max_odds"], 5.0)
        u_pt = st.radio("馬連 最大点数", [1, 2, 3], index=1, horizontal=True)

    active_rules = {
        "ワイド": {"min_ev": w_ev, "min_prob_sum": w_pr, "min_odds": 2.0, "max_odds": w_mo, "max_points": w_pt},
        "単勝":   {"min_ev": s_ev, "min_prob_sum": s_pr, "min_odds": 2.0, "max_odds": s_mo, "max_points": s_pt},
        "馬連":   {"min_ev": u_ev, "min_prob_sum": u_pr, "min_odds": 3.0, "max_odds": u_mo, "max_points": u_pt},
    }

# ==========================================
# タブ1：リアルタイム予想（1レース解析 ＆ 全レース一括スキャン）
# ==========================================
with tab1:
    today_dt = now_jst().date()
    sel_date = st.date_input("開催日", value=today_dt)
    date_yyyymmdd = sel_date.strftime("%Y%m%d")

    @st.cache_data(ttl=300)
    def get_races_cached(d_str):
        return fetch_kaisai_races(d_str)

    races = get_races_cached(date_yyyymmdd)
    if not races:
        st.info(f"📅 {sel_date.strftime('%Y/%m/%d')} のJRA開催レースは見つかりませんでした（土日を選んでください）。")
    else:
        st.success(f"🏇 {sel_date.strftime('%Y/%m/%d')} のJRA開催: 全{len(races)}レースを取得済み")

        c1, c2 = st.columns(2)
        run_scan_all = c1.button("🔍 発走前レースを一括スキャン", use_container_width=True, type="primary")
        if c2.button("🔄 オッズを最新化", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

        if run_scan_all:
            now_t = now_jst().strftime("%H:%M")
            upcoming = [r for r in races if (not r["post_time"]) or (date_yyyymmdd != now_jst().strftime("%Y%m%d")) or (r["post_time"] >= now_t)]
            if not upcoming:
                st.warning("発走前のレースがありません。")
            else:
                prog = st.progress(0, text="リアルタイムオッズで全レース解析中...")
                found_any = False
                for i, r in enumerate(upcoming):
                    prog.progress((i + 1) / len(upcoming), text=f"解析中: {r['place_name']}{r['race_num']}R {r['race_name']} ({i+1}/{len(upcoming)})")
                    meta, horses = fetch_shutuba(r["race_id"], race_date=r["date"])
                    if not meta or meta["surface"] == "障害" or meta["race_class"] == "新馬":
                        continue
                    w_o, u_o, wi_o = fetch_realtime_odds(r["race_id"])
                    if not w_o:
                        continue
                    df_p = ai.predict_race(meta, horses, w_o)
                    sigs = ai.evaluate_sniper(df_p, u_o, wi_o, rules=active_rules, budget=int(budget))
                    if sigs:
                        found_any = True
                        for sig in sigs:
                            bets_html = "<br>".join(
                                f"・<b>{b['combo']}</b> オッズ {b['odds']:.1f}倍 ／ AI確率 {b['prob']*100:.1f}% ／ EV <b>{b['ev']:.2f}</b> → <b>{b['stake']:,}円</b>"
                                for b in sig["bets"]
                            )
                            st.markdown(f"""
                            <div class="signal-card">
                                <div class="signal-title">🔥 {meta['place_name']}{meta['race_num']}R {meta['race_name']} 【{sig['bet_type']}】</div>
                                <div class="signal-meta">{meta['post_time']}発走｜{meta['surface']}{meta['distance']}m ({meta['ground_state']})｜合算AI確率 {sig['prob_sum']*100:.1f}%｜合成オッズ {sig['syn_odds']:.2f}倍｜合成EV {sig['syn_ev']:.2f} ({sig['odds_source']})</div>
                                <div>{bets_html}</div>
                            </div>
                            """, unsafe_allow_html=True)
                    time.sleep(random.uniform(0.25, 0.5))
                prog.empty()
                if not found_any:
                    st.info("👀 現時点でスナイパー合格基準を満たすレースはありません（見送り推奨）。")

        st.divider()
        st.subheader("🔎 個別レースの詳細診断")

        places = list(dict.fromkeys(r["place_name"] for r in races))
        sel_place = st.radio("① 競馬場を選択", places, horizontal=True)

        place_races = sorted(
            [r for r in races if r["place_name"] == sel_place],
            key=lambda x: x["race_num"],
        )
        race_nums = [r["race_num"] for r in place_races]
        sel_rnum = st.radio(
            "② レース番号を選択",
            race_nums,
            format_func=lambda n: f"{n}R",
            horizontal=True,
        )
        r = next(x for x in place_races if x["race_num"] == sel_rnum)
        st.caption(f"選択中: **{r['place_name']}{r['race_num']}R {r['race_name']}**（発走 {r['post_time'] or '--:--'}）")

        if st.button("🎯 このレースをAI診断する", use_container_width=True):
            with st.spinner(f"{r['place_name']}{r['race_num']}R の出馬表とリアルタイムオッズを取得中..."):
                meta, horses = fetch_shutuba(r["race_id"], race_date=r["date"])
                w_o, u_o, wi_o = fetch_realtime_odds(r["race_id"])

            if not meta or not horses:
                st.error("出馬表の取得に失敗しました。")
            elif meta["surface"] == "障害" or meta["race_class"] == "新馬":
                st.warning(f"⚠️ このレースは「{meta['race_class']} / {meta['surface']}」のため、スナイパー対象外（自動見送り）です。")
            elif not w_o:
                st.warning("⚠️ リアルタイムオッズがまだ発売されていないか、取得できませんでした。")
            else:
                st.markdown(f"**{meta['place_name']}{meta['race_num']}R {meta['race_name']}**（{meta['surface']}{meta['distance']}m・{meta['ground_state']}・{meta['race_class']}・{meta['head_count']}頭）")
                df_p = ai.predict_race(meta, horses, w_o)
                sigs = ai.evaluate_sniper(df_p, u_o, wi_o, rules=active_rules, budget=int(budget))

                if sigs:
                    for sig in sigs:
                        st.success(f"🔥 【{sig['bet_type']} 合格】 合成EV: {sig['syn_ev']:.2f} / 合成オッズ: {sig['syn_odds']:.2f}倍 / 合算AI確率: {sig['prob_sum']*100:.1f}% ({sig['odds_source']})")
                        st.dataframe(pd.DataFrame(sig["bets"]).rename(columns={
                            "combo": "買い目", "prob": "AI確率", "odds": "オッズ", "ev": "期待値", "stake": "配分(円)"
                        }), use_container_width=True, hide_index=True)
                else:
                    st.info("👀 スナイパー合格基準を満たす買い目はありません（見送り推奨）。")

                st.markdown("##### 🐎 全出走馬 AI評価一覧（AI3着内確率順）")
                disp = df_p.sort_values("p_top3", ascending=False).copy()
                disp["単勝オッズ"] = disp["win_odds"].map(lambda x: f"{x:.1f}倍")
                disp["AI勝率"] = (disp["p_win"] * 100).map(lambda x: f"{x:.1f}%")
                disp["市場勝率"] = (disp["mkt_win_prob"] * 100).map(lambda x: f"{x:.1f}%")
                disp["AI3着内"] = (disp["p_top3"] * 100).map(lambda x: f"{x:.1f}%")
                disp["単勝EV"] = disp["win_ev"].map(lambda x: f"{x:.2f}")
                st.dataframe(
                    disp[["horse_num", "horse_name", "jockey_name", "単勝オッズ", "AI勝率", "市場勝率", "AI3着内", "単勝EV"]].rename(
                        columns={"horse_num": "馬番", "horse_name": "馬名", "jockey_name": "騎手"}
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

# ==========================================
# タブ2：確定精査・期待値クリアレース勝敗一覧
# ==========================================
with tab2:
    h_col1, h_col2 = st.columns([3, 1])
    with h_col1:
        st.subheader("🤖 確定精査・勝敗一覧")
    with h_col2:
        if st.button("🔄 最新化", use_container_width=True, key="reload_log"):
            st.rerun()

    if not os.path.exists("sniper_log.csv"):
        st.info("まだ自動検証ログ（sniper_log.csv）が作成されていません。土日の開催時間帯に自動記録が始まると、ここに勝敗一覧が表示されます。")
    else:
        df_log = pd.read_csv("sniper_log.csv", dtype={"race_id": str, "combos": str, "odds_list": str})
        if df_log.empty:
            st.info("ロボットは正常に稼働していますが、まだ期待値基準を満たしたスナイプ記録がありません。")
        else:
            # 数値列を安全に変換
            df_log["total_stake_num"] = pd.to_numeric(df_log["total_stake"], errors="coerce").fillna(0).astype(int)
            df_log["payout_num"] = pd.to_numeric(df_log["payout"], errors="coerce").fillna(0).astype(int)
            df_log["profit_num"] = pd.to_numeric(df_log["profit"], errors="coerce").fillna(0).astype(int)
            df_log["hit_num"] = pd.to_numeric(df_log["hit"], errors="coerce").fillna(-1).astype(int)
            df_log["syn_ev_num"] = pd.to_numeric(df_log["syn_ev"], errors="coerce").fillna(0.0)

            # 勝敗ラベルを付与
            def judge_label(row):
                if row["status"] == "SETTLED":
                    return "🏆 勝ち" if row["hit_num"] == 1 else "❌ 負け"
                return "⏳ 未確定"

            df_log["結果"] = df_log.apply(judge_label, axis=1)
            df_log["レース"] = df_log["place_name"].astype(str) + df_log["race_num"].astype(str) + "R"

            # 開催日フィルタ（全期間 or 特定の開催日）
            dates = sorted(df_log["date"].dropna().astype(str).unique().tolist(), reverse=True)
            sel_log_date = st.selectbox("📅 表示する期間", ["全期間"] + dates, index=0)

            df_view = df_log if sel_log_date == "全期間" else df_log[df_log["date"].astype(str) == sel_log_date].copy()

            settled = df_view[df_view["status"] == "SETTLED"].copy()
            pending = df_view[df_view["status"] == "PENDING"].copy()

            # サマリー表示（○勝○敗・回収率・収支）
            if not settled.empty:
                wins = int((settled["hit_num"] == 1).sum())
                losses = int((settled["hit_num"] == 0).sum())
                tot_bet = int(settled["total_stake_num"].sum())
                tot_pay = int(settled["payout_num"].sum())
                tot_prof = tot_pay - tot_bet
                roi = (tot_pay / tot_bet * 100) if tot_bet > 0 else 0.0

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("勝敗（確定）", f"{wins}勝 {losses}敗")
                c2.metric("的中率", f"{(wins / len(settled) * 100):.1f}%")
                c3.metric("回収率 (ROI)", f"{roi:.1f}%")
                c4.metric("収支", f"{tot_prof:+,}円")
            else:
                st.info(f"⏳ 結果待ち（未確定）のレースが {len(pending)}件 あります。発走12分後以降に自動で確定精査されます。")

            # 期待値クリアレース 勝敗一覧
            st.markdown("##### 📋 期待値クリアレース 勝敗一覧")
            status_filter = st.radio(
                "絞り込み",
                ["すべて", "🏆 勝ち", "❌ 負け", "⏳ 未確定"],
                horizontal=True,
                label_visibility="collapsed",
            )
            df_list = df_view.iloc[::-1].copy()
            if status_filter != "すべて":
                df_list = df_list[df_list["結果"] == status_filter]

            if df_list.empty:
                st.caption("該当するレースはありません。")
            else:
                disp_list = pd.DataFrame({
                    "結果": df_list["結果"],
                    "日付": df_list["date"].astype(str),
                    "発走": df_list["post_time"].fillna("--:--").astype(str),
                    "レース": df_list["レース"],
                    "券種": df_list["bet_type"].astype(str),
                    "買い目": df_list["combos"].astype(str),
                    "EV": df_list["syn_ev_num"].map(lambda x: f"{x:.2f}"),
                    "投資": df_list["total_stake_num"].map(lambda x: f"{x:,}円"),
                    "払戻": df_list.apply(lambda r: f"{r['payout_num']:,}円" if r["status"] == "SETTLED" else "—", axis=1),
                    "損益": df_list.apply(lambda r: f"{r['profit_num']:+,}円" if r["status"] == "SETTLED" else "—", axis=1),
                })
                st.dataframe(disp_list, use_container_width=True, hide_index=True)

            # 確定済みがある場合のみ、券種別成績と収支グラフを表示
            if not settled.empty:
                st.divider()
                st.markdown("##### 🎫 券種別 確定成績")
                summary_rows = []
                for bt, g in settled.groupby("bet_type"):
                    w = int((g["hit_num"] == 1).sum())
                    l = int((g["hit_num"] == 0).sum())
                    tb = int(g["total_stake_num"].sum())
                    tp = int(g["payout_num"].sum())
                    summary_rows.append({
                        "券種": bt,
                        "勝敗": f"{w}勝{l}敗",
                        "的中率": f"{(w / len(g) * 100):.1f}%",
                        "投資額": f"{tb:,}円",
                        "払戻額": f"{tp:,}円",
                        "回収率": f"{(tp / tb * 100 if tb > 0 else 0):.1f}%",
                        "純利益": f"{tp - tb:+,}円",
                    })
                st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

                st.markdown("##### 📈 累計損益推移（円）")
                settled_sorted = settled.sort_values(["date", "post_time", "race_id"]).reset_index(drop=True)
                settled_sorted["累計収支"] = settled_sorted["profit_num"].cumsum()
                st.line_chart(settled_sorted["累計収支"])
