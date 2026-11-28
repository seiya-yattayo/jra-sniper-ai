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

tab1, tab2, tab3 = st.tabs(["⚡ リアルタイム予想", "📊 自動検証ロボット成績", "⚙️ スナイパー設定"])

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

        # スマホでキーパッドが出ないボタン選択UI（競馬場 → レース番号）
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
# タブ2：自動検証ロボット成績（リアルオッズ蓄積ログ）
# ==========================================
with tab2:
    st.subheader("🤖 土日・完全放置ロボット リアルオッズ検証成績")
    if not os.path.exists("sniper_log.csv"):
        st.info("まだ自動検証ログ（sniper_log.csv）が作成されていません。土日の開催時間帯にGitHub Actionsが自動記録を始めると、ここにリアルタイム成績が表示されます。")
    else:
        df_log = pd.read_csv("sniper_log.csv")
        if df_log.empty:
            st.info("ロボットは正常に稼働していますが、まだ合格基準を満たしたスナイプ記録がありません。")
        else:
            settled = df_log[df_log["status"] == "SETTLED"].copy()
            pending = df_log[df_log["status"] == "PENDING"].copy()

            c1, c2, c3, c4 = st.columns(4)
            if not settled.empty:
                tot_bet = int(settled["total_stake"].sum())
                tot_pay = int(settled["payout"].sum())
                tot_prof = tot_pay - tot_bet
                roi = (tot_pay / tot_bet * 100) if tot_bet > 0 else 0.0
                hit_rate = (settled["hit"].astype(float).mean() * 100)
                c1.metric("確定レース数", f"{len(settled)}件")
                c2.metric("的中率", f"{hit_rate:.1f}%")
                c3.metric("回収率 (ROI)", f"{roi:.1f}%")
                c4.metric("累計収支", f"{tot_prof:+,}円")

                st.markdown("##### 🎫 券種別リアルオッズ成績")
                summary_rows = []
                for bt, g in settled.groupby("bet_type"):
                    tb = int(g["total_stake"].sum())
                    tp = int(g["payout"].sum())
                    summary_rows.append({
                        "券種": bt,
                        "確定数": len(g),
                        "的中率": f"{g['hit'].astype(float).mean()*100:.1f}%",
                        "投資額": f"{tb:,}円",
                        "払戻額": f"{tp:,}円",
                        "回収率": f"{(tp/tb*100 if tb>0 else 0):.1f}%",
                        "純利益": f"{tp-tb:+,}円",
                    })
                st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

                st.markdown("##### 📈 累計損益推移（円）")
                settled_sorted = settled.sort_values(["date", "post_time", "race_id"]).reset_index(drop=True)
                settled_sorted["累計収支"] = settled_sorted["profit"].astype(int).cumsum()
                st.line_chart(settled_sorted["累計収支"])
            else:
                st.info(f"⏳ 結果待ち（PENDING）の記録が {len(pending)}件 あります。レース確定後に自動で採点されます。")

            if not pending.empty:
                st.markdown(f"##### ⏳ 結果待ち（未採点: {len(pending)}件）")
                st.dataframe(
                    pending[["date", "post_time", "place_name", "race_num", "bet_type", "combos", "odds_list", "syn_ev", "total_stake"]],
                    use_container_width=True,
                    hide_index=True,
                )

            st.markdown("##### 📋 全検証ログ履歴（最新順）")
            show_cols = ["date", "place_name", "race_num", "bet_type", "combos", "odds_list", "syn_ev", "total_stake", "payout", "profit", "status"]
            st.dataframe(df_log.iloc[::-1][show_cols], use_container_width=True, hide_index=True)
