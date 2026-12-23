import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import streamlit as st

from sniper_engine import (
    ENGINE_VERSION,
    DEFAULT_SNIPER_RULES,
    JRASniperAI,
    now_jst,
    fetch_kaisai_races,
    fetch_shutuba,
    fetch_realtime_odds,
    fetch_race_payoffs,
)

st.set_page_config(
    page_title=f"JRA AIスナイパー {ENGINE_VERSION}",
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


@st.cache_data(ttl=1800)
def _fetch_races_cached(d_str):
    return fetch_kaisai_races(d_str)


def get_races_safe(d_str):
    """レース一覧を取得。空結果のキャッシュ汚染を防ぎ、取得済み一覧があれば維持する"""
    cache_key = f"races_cache_{d_str}"
    races = _fetch_races_cached(d_str)
    if races:
        st.session_state[cache_key] = races
        return races
    _fetch_races_cached.clear()
    return st.session_state.get(cache_key, [])


@st.cache_data(ttl=300)
def get_race_base_cached(race_id, race_date):
    """出馬表とリアルオッズをまとめて取得（5分間キャッシュ）"""
    meta, horses = fetch_shutuba(race_id, race_date=race_date)
    if not meta or not horses or meta["surface"] == "障害" or meta["race_class"] == "新馬":
        return None
    w_o, u_o, wi_o = fetch_realtime_odds(race_id)
    if not w_o:
        return None
    return (meta, horses, w_o, u_o, wi_o)


@st.cache_data(ttl=300)
def get_payoffs_cached(race_id):
    """確定払戻金を取得（5分間キャッシュ）"""
    return fetch_race_payoffs(race_id)


def fetch_races_parallel(race_list, progress_bar=None, label_prefix="取得中"):
    """複数レースの出馬表・オッズを並列（5同時）で高速取得"""
    results = {}
    total = len(race_list)
    if total == 0:
        return results

    with ThreadPoolExecutor(max_workers=5) as ex:
        future_map = {
            ex.submit(get_race_base_cached, r["race_id"], r["date"]): r
            for r in race_list
        }
        done_cnt = 0
        for fut in as_completed(future_map):
            r = future_map[fut]
            done_cnt += 1
            if progress_bar is not None:
                progress_bar.progress(
                    done_cnt / total,
                    text=f"{label_prefix}: {r['place_name']}{r['race_num']}R ({done_cnt}/{total})",
                )
            try:
                data = fut.result()
                if data is not None:
                    results[r["race_id"]] = data
            except Exception:
                pass
    return results


ai = load_ai()
st.title(f"🎯 JRA AIスナイパー {ENGINE_VERSION}")
updated_date = ai.cfg.get("data_updated_until", ai.cfg.get("trained_until", "-"))
st.caption(f"AI純エッジ(理論EV)＆リアルEV二重厳選｜最新データ日: {updated_date}")

tab1, tab2, tab3 = st.tabs(["⚡ リアルタイム予想", "📊 確定精査・勝敗一覧", "⚙️ スナイパー設定"])

# ==========================================
# タブ3（設定値を先に定義）
# ==========================================
with tab3:
    st.subheader("スナイパー合格基準（1レース予算・期待値）")
    budget = st.number_input("1レース投資予算（円）", min_value=100, max_value=100000, value=1000, step=100)

    col_w, col_u, col_s = st.columns(3)
    with col_w:
        st.markdown("**ワイド（主力）**")
        w_en = st.checkbox("ワイドを有効", value=bool(DEFAULT_SNIPER_RULES["ワイド"]["enabled"]))
        w_tev = st.number_input("ワイド 理論EV下限", 0.70, 2.00, float(DEFAULT_SNIPER_RULES["ワイド"]["min_theory_ev"]), 0.05)
        w_ev = st.number_input("ワイド 実EV下限", 0.70, 2.50, float(DEFAULT_SNIPER_RULES["ワイド"]["min_ev"]), 0.05)
        w_ev_max = st.number_input("ワイド EV上限", 1.00, 5.00, float(DEFAULT_SNIPER_RULES["ワイド"]["max_ev"]), 0.05)
        w_pr = st.number_input("ワイド 的中率下限", 0.00, 0.80, float(DEFAULT_SNIPER_RULES["ワイド"]["min_prob_sum"]), 0.05)
        w_mo = st.number_input("ワイド 最大オッズ", 3.0, 50.0, float(DEFAULT_SNIPER_RULES["ワイド"]["max_odds"]), 1.0)
        w_pt = st.radio("ワイド 最大点数", [1, 2, 3], index=int(DEFAULT_SNIPER_RULES["ワイド"]["max_points"]) - 1, horizontal=True)
    with col_u:
        st.markdown("**馬連（主力）**")
        u_en = st.checkbox("馬連を有効", value=bool(DEFAULT_SNIPER_RULES["馬連"]["enabled"]))
        u_tev = st.number_input("馬連 理論EV下限", 0.70, 2.00, float(DEFAULT_SNIPER_RULES["馬連"]["min_theory_ev"]), 0.05)
        u_ev = st.number_input("馬連 実EV下限", 0.70, 2.50, float(DEFAULT_SNIPER_RULES["馬連"]["min_ev"]), 0.05)
        u_ev_max = st.number_input("馬連 EV上限", 1.00, 5.00, float(DEFAULT_SNIPER_RULES["馬連"]["max_ev"]), 0.05)
        u_pr = st.number_input("馬連 的中率下限", 0.00, 0.50, float(DEFAULT_SNIPER_RULES["馬連"]["min_prob_sum"]), 0.05)
        u_mo = st.number_input("馬連 最大オッズ", 5.0, 100.0, float(DEFAULT_SNIPER_RULES["馬連"]["max_odds"]), 5.0)
        u_pt = st.radio("馬連 最大点数", [1, 2, 3], index=int(DEFAULT_SNIPER_RULES["馬連"]["max_points"]) - 1, horizontal=True)
    with col_s:
        st.markdown("**単勝（参考・初期OFF）**")
        s_en = st.checkbox("単勝を有効", value=bool(DEFAULT_SNIPER_RULES["単勝"]["enabled"]))
        s_tev = st.number_input("単勝 理論EV下限", 0.70, 2.00, float(DEFAULT_SNIPER_RULES["単勝"]["min_theory_ev"]), 0.05)
        s_ev = st.number_input("単勝 実EV下限", 0.70, 2.50, float(DEFAULT_SNIPER_RULES["単勝"]["min_ev"]), 0.05)
        s_ev_max = st.number_input("単勝 EV上限", 1.00, 5.00, float(DEFAULT_SNIPER_RULES["単勝"]["max_ev"]), 0.05)
        s_pr = st.number_input("単勝 的中率下限", 0.00, 0.60, float(DEFAULT_SNIPER_RULES["単勝"]["min_prob_sum"]), 0.05)
        s_mo = st.number_input("単勝 最大オッズ", 5.0, 50.0, float(DEFAULT_SNIPER_RULES["単勝"]["max_odds"]), 1.0)
        s_pt = st.radio("単勝 最大点数", [1, 2, 3], index=int(DEFAULT_SNIPER_RULES["単勝"]["max_points"]) - 1, horizontal=True)

    active_rules = {
        "ワイド": {"enabled": w_en, "min_theory_ev": w_tev, "min_ev": w_ev, "max_ev": w_ev_max, "min_prob_sum": w_pr, "min_odds": 2.0, "max_odds": w_mo, "max_points": w_pt},
        "馬連":   {"enabled": u_en, "min_theory_ev": u_tev, "min_ev": u_ev, "max_ev": u_ev_max, "min_prob_sum": u_pr, "min_odds": 3.0, "max_odds": u_mo, "max_points": u_pt},
        "単勝":   {"enabled": s_en, "min_theory_ev": s_tev, "min_ev": s_ev, "max_ev": s_ev_max, "min_prob_sum": s_pr, "min_odds": 2.0, "max_odds": s_mo, "max_points": s_pt},
    }

# ==========================================
# タブ1：リアルタイム予想（1レース解析 ＆ 全レース一括スキャン）
# ==========================================
with tab1:
    today_dt = now_jst().date()
    sel_date = st.date_input("開催日", value=today_dt, key="tab1_date")
    date_yyyymmdd = sel_date.strftime("%Y%m%d")

    races = get_races_safe(date_yyyymmdd)
    if not races:
        st.info(f"📅 {sel_date.strftime('%Y/%m/%d')} のJRA開催レースは取得できませんでした（土日開催日か確認してください）。")
        if st.button("🔄 レース一覧を再取得", use_container_width=True, key="retry_races_btn"):
            _fetch_races_cached.clear()
            st.rerun()
    else:
        st.success(f"🏇 {sel_date.strftime('%Y/%m/%d')} のJRA開催: 全{len(races)}レースを取得済み")

        refreshed_at = st.session_state.pop("odds_refreshed_at", None)
        if refreshed_at:
            st.caption(f"✅ {refreshed_at} にオッズキャッシュを最新化しました。下のスキャンまたはAI診断を押すと最新オッズで計算されます。")

        c1, c2 = st.columns(2)
        run_scan_all = c1.button("🔍 発走前レースを一括スキャン", use_container_width=True, type="primary")
        if c2.button("🔄 オッズを最新化", use_container_width=True):
            get_race_base_cached.clear()
            get_payoffs_cached.clear()
            st.session_state["odds_refreshed_at"] = now_jst().strftime("%H:%M:%S")
            st.rerun()

        if run_scan_all:
            now_t = now_jst().strftime("%H:%M")
            upcoming = [r for r in races if (not r["post_time"]) or (date_yyyymmdd != now_jst().strftime("%Y%m%d")) or (r["post_time"] >= now_t)]
            if not upcoming:
                st.warning("発走前のレースがありません。終了済みレースの勝敗一覧は「📊 確定精査・勝敗一覧」タブから確認できます。")
            else:
                prog = st.progress(0, text="並列で高速スキャン中...")
                fetched = fetch_races_parallel(upcoming, progress_bar=prog, label_prefix="高速スキャン中")
                prog.empty()

                found_any = False
                for r in upcoming:
                    data = fetched.get(r["race_id"])
                    if not data:
                        continue
                    meta, horses, w_o, u_o, wi_o = data
                    df_p = ai.predict_race(meta, horses, w_o)
                    sigs = ai.evaluate_sniper(df_p, u_o, wi_o, rules=active_rules, budget=int(budget))
                    if sigs:
                        found_any = True
                        for sig in sigs:
                            bets_html = "<br>".join(
                                f"・<b>{b['combo']}</b> オッズ {b['odds']:.1f}倍 ／ AI確率 {b['prob']*100:.1f}% ／ 理論EV <b>{b['theory_ev']:.2f}</b> ／ 実EV <b>{b['ev']:.2f}</b> → <b>{b['stake']:,}円</b>"
                                for b in sig["bets"]
                            )
                            st.markdown(f"""
                            <div class="signal-card">
                                <div class="signal-title">🔥 {meta['place_name']}{meta['race_num']}R {meta['race_name']} 【{sig['bet_type']}】</div>
                                <div class="signal-meta">{meta['post_time']}発走｜{meta['surface']}{meta['distance']}m ({meta['ground_state']})｜AI純エッジ {sig['ai_edge']:.2f}倍｜理論EV {sig['syn_theory_ev']:.2f}｜実EV {sig['syn_ev']:.2f} ({sig['odds_source']})</div>
                                <div>{bets_html}</div>
                            </div>
                            """, unsafe_allow_html=True)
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
                    payoffs = get_payoffs_cached(r["race_id"])
                    for sig in sigs:
                        st.success(
                            f"🔥 【{sig['bet_type']} 合格】 理論EV: {sig['syn_theory_ev']:.2f} / 実EV: {sig['syn_ev']:.2f} "
                            f"/ AI純エッジ: {sig['ai_edge']:.2f}倍 / オッズ: {sig['syn_odds']:.1f}倍 ({sig['odds_source']})"
                        )
                        if payoffs:
                            total_pay = sum(
                                int((int(b["stake"]) // 100) * payoffs.get((sig["bet_type"], str(b["combo"])), 0))
                                for b in sig["bets"]
                                if payoffs.get((sig["bet_type"], str(b["combo"])), 0) > 0
                            )
                            prof = total_pay - int(sig["total_stake"])
                            if total_pay > 0:
                                st.success(f"🏆 **確定精査：勝ち（的中）** ｜ 払戻: **{total_pay:,}円** ｜ 損益: **{prof:+,}円**")
                            else:
                                st.error(f"❌ **確定精査：負け（不的中）** ｜ 払戻: 0円 ｜ 損益: **{prof:+,}円**")
                        st.dataframe(pd.DataFrame(sig["bets"])[["combo", "prob", "odds", "theory_odds", "theory_ev", "ev", "stake"]].rename(columns={
                            "combo": "買い目", "prob": "AI確率", "odds": "実オッズ", "theory_odds": "理論オッズ",
                            "theory_ev": "理論EV", "ev": "実EV", "stake": "配分(円)",
                        }), use_container_width=True, hide_index=True)
                else:
                    st.info("👀 スナイパー合格基準を満たす買い目はありません（見送り推奨）。")

                st.markdown("##### 🐎 全出走馬 AI評価一覧（AI勝率順）")
                disp = df_p.sort_values("p_win", ascending=False).copy()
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
# タブ2：確定精査・期待値クリアレース勝敗一覧（並列高速版）
# ==========================================
with tab2:
    st.subheader("📋 期待値ありレース 確定精査・勝敗一覧")
    st.caption("指定日の全レースを並列解析し、期待値基準を満たしたレースの勝敗・払戻を一覧表示します。")

    d_col1, d_col2 = st.columns([2, 2])
    with d_col1:
        audit_date = st.date_input("精査する開催日", value=now_jst().date(), key="audit_date")
    with d_col2:
        st.write("")
        run_audit = st.button("🔍 この日の期待値ありレースを一括精査", use_container_width=True, type="primary")

    if run_audit:
        t0 = time.time()
        audit_yyyymmdd = audit_date.strftime("%Y%m%d")
        audit_races = get_races_safe(audit_yyyymmdd)
        if not audit_races:
            st.warning(f"📅 {audit_date.strftime('%Y/%m/%d')} のJRA開催レースは取得できませんでした（少し待ってから再度お試しください）。")
        else:
            prog = st.progress(0, text="全レースのデータを並列取得中...")
            fetched = fetch_races_parallel(audit_races, progress_bar=prog, label_prefix="データ取得中")

            prog.progress(0.85, text="AI期待値判定を実行中...")
            matched = []
            for r in audit_races:
                data = fetched.get(r["race_id"])
                if not data:
                    continue
                meta, horses, w_o, u_o, wi_o = data
                df_p = ai.predict_race(meta, horses, w_o)
                sigs = ai.evaluate_sniper(df_p, u_o, wi_o, rules=active_rules, budget=int(budget))
                if sigs:
                    matched.append((r["race_id"], meta, sigs))

            payoff_map = {}
            if matched:
                prog.progress(0.92, text=f"期待値あり {len(matched)}レースの確定結果を取得中...")
                with ThreadPoolExecutor(max_workers=5) as ex:
                    pf_futures = {ex.submit(get_payoffs_cached, rid): rid for rid, _, _ in matched}
                    for fut in as_completed(pf_futures):
                        rid = pf_futures[fut]
                        try:
                            payoff_map[rid] = fut.result()
                        except Exception:
                            payoff_map[rid] = {}

            rows = []
            for rid, meta, sigs in matched:
                payoffs = payoff_map.get(rid) or {}
                for sig in sigs:
                    combos_str = " / ".join(b["combo"] for b in sig["bets"])
                    cost = int(sig["total_stake"])
                    if payoffs:
                        total_pay = sum(
                            int((int(b["stake"]) // 100) * payoffs.get((sig["bet_type"], str(b["combo"])), 0))
                            for b in sig["bets"]
                            if payoffs.get((sig["bet_type"], str(b["combo"])), 0) > 0
                        )
                        profit = total_pay - cost
                        status = "SETTLED"
                        result_label = "🏆 勝ち" if total_pay > 0 else "❌ 負け"
                        hit = 1 if total_pay > 0 else 0
                    else:
                        total_pay = 0
                        profit = 0
                        status = "PENDING"
                        result_label = "⏳ 未確定"
                        hit = -1

                    rows.append({
                        "結果": result_label,
                        "発走": meta["post_time"] or "--:--",
                        "レース": f"{meta['place_name']}{meta['race_num']}R",
                        "券種": sig["bet_type"],
                        "買い目": combos_str,
                        "理論EV": round(float(sig["syn_theory_ev"]), 2),
                        "実EV": round(float(sig["syn_ev"]), 2),
                        "投資": cost,
                        "払戻": total_pay,
                        "損益": profit,
                        "status": status,
                        "hit": hit,
                    })

            prog.empty()
            elapsed = time.time() - t0
            st.session_state["audit_results"] = pd.DataFrame(rows)
            st.session_state["audit_date_label"] = audit_date.strftime("%Y/%m/%d")
            st.session_state["audit_elapsed"] = elapsed

    if "audit_results" in st.session_state:
        df_res = st.session_state["audit_results"]
        date_lbl = st.session_state.get("audit_date_label", "")
        elapsed_sec = st.session_state.get("audit_elapsed", 0.0)
        st.markdown(f"#### 📅 {date_lbl} の精査結果（所要 {elapsed_sec:.1f}秒）")

        if df_res.empty:
            st.info("👀 この日は期待値基準を満たしたレースがありませんでした。")
        else:
            settled_r = df_res[df_res["status"] == "SETTLED"]
            pending_r = df_res[df_res["status"] == "PENDING"]

            if not settled_r.empty:
                wins = int((settled_r["hit"] == 1).sum())
                losses = int((settled_r["hit"] == 0).sum())
                tot_bet = int(settled_r["投資"].sum())
                tot_pay = int(settled_r["払戻"].sum())
                tot_prof = tot_pay - tot_bet
                roi = (tot_pay / tot_bet * 100) if tot_bet > 0 else 0.0

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("勝敗（確定）", f"{wins}勝 {losses}敗")
                c2.metric("的中率", f"{(wins / len(settled_r) * 100):.1f}%")
                c3.metric("回収率 (ROI)", f"{roi:.1f}%")
                c4.metric("収支", f"{tot_prof:+,}円")
            else:
                st.info(f"⏳ 結果待ち（未確定）のレースが {len(pending_r)}件 あります。")

            f_status = st.radio(
                "絞り込み",
                ["すべて", "🏆 勝ち", "❌ 負け", "⏳ 未確定"],
                horizontal=True,
                label_visibility="collapsed",
                key="audit_filter",
            )
            df_show = df_res if f_status == "すべて" else df_res[df_res["結果"] == f_status]

            if df_show.empty:
                st.caption("該当するレースはありません。")
            else:
                disp = pd.DataFrame({
                    "結果": df_show["結果"],
                    "発走": df_show["発走"],
                    "レース": df_show["レース"],
                    "券種": df_show["券種"],
                    "買い目": df_show["買い目"],
                    "理論EV": df_show["理論EV"].map(lambda x: f"{x:.2f}"),
                    "実EV": df_show["実EV"].map(lambda x: f"{x:.2f}"),
                    "投資": df_show["投資"].map(lambda x: f"{x:,}円"),
                    "払戻": df_show.apply(lambda r: f"{r['払戻']:,}円" if r["status"] == "SETTLED" else "—", axis=1),
                    "損益": df_show.apply(lambda r: f"{r['損益']:+,}円" if r["status"] == "SETTLED" else "—", axis=1),
                })
                st.dataframe(disp, use_container_width=True, hide_index=True)

    # ------------------------------------------
    # 下部：自動検証ロボットの累計蓄積ログ
    # ------------------------------------------
    st.divider()
    with st.expander("🤖 自動検証ロボット 累計蓄積ログ（sniper_log.csv）を見る", expanded=False):
        if not os.path.exists("sniper_log.csv"):
            st.info("まだ自動検証ログ（sniper_log.csv）が作成されていません。")
        else:
            df_log = pd.read_csv(
                "sniper_log.csv",
                dtype={"race_id": str, "combos": str, "odds_list": str, "engine_version": str},
            )
            if df_log.empty:
                st.info("まだ自動ロボットによる記録がありません（土日9:00〜自動記録されます）。")
            else:
                if "engine_version" not in df_log.columns:
                    df_log["engine_version"] = "v4.1"
                df_log["engine_version"] = df_log["engine_version"].fillna("").replace("", "v4.1")
                if "syn_theory_ev" not in df_log.columns:
                    df_log["syn_theory_ev"] = None

                ver_filter = st.radio(
                    "表示バージョン",
                    [f"{ENGINE_VERSION}のみ（新ロジック）", "すべて（旧版含む）"],
                    horizontal=True,
                    key="log_ver_filter",
                )
                if ver_filter.startswith(ENGINE_VERSION):
                    df_log = df_log[df_log["engine_version"] == ENGINE_VERSION].copy()

                if df_log.empty:
                    st.info(f"まだ {ENGINE_VERSION} の自動記録はありません（次回の開催日から自動記録されます）。")
                else:
                    df_log["total_stake_num"] = pd.to_numeric(df_log["total_stake"], errors="coerce").fillna(0).astype(int)
                    df_log["payout_num"] = pd.to_numeric(df_log["payout"], errors="coerce").fillna(0).astype(int)
                    df_log["profit_num"] = pd.to_numeric(df_log["profit"], errors="coerce").fillna(0).astype(int)
                    df_log["hit_num"] = pd.to_numeric(df_log["hit"], errors="coerce").fillna(-1).astype(int)
                    df_log["syn_ev_num"] = pd.to_numeric(df_log["syn_ev"], errors="coerce").fillna(0.0)
                    df_log["syn_tev_num"] = pd.to_numeric(df_log["syn_theory_ev"], errors="coerce")
                    df_log["結果"] = df_log.apply(
                        lambda r: ("🏆 勝ち" if r["hit_num"] == 1 else "❌ 負け") if r["status"] == "SETTLED" else "⏳ 未確定",
                        axis=1,
                    )
                    df_log["レース"] = df_log["place_name"].astype(str) + df_log["race_num"].astype(str) + "R"

                    settled = df_log[df_log["status"] == "SETTLED"]
                    if not settled.empty:
                        wins = int((settled["hit_num"] == 1).sum())
                        losses = int((settled["hit_num"] == 0).sum())
                        tb = int(settled["total_stake_num"].sum())
                        tp = int(settled["payout_num"].sum())
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("累計勝敗", f"{wins}勝 {losses}敗")
                        c2.metric("的中率", f"{(wins / len(settled) * 100):.1f}%")
                        c3.metric("回収率", f"{(tp / tb * 100 if tb > 0 else 0):.1f}%")
                        c4.metric("累計収支", f"{tp - tb:+,}円")

                    disp_log = pd.DataFrame({
                        "Ver": df_log["engine_version"].astype(str),
                        "結果": df_log["結果"],
                        "日付": df_log["date"].astype(str),
                        "レース": df_log["レース"],
                        "券種": df_log["bet_type"].astype(str),
                        "買い目": df_log["combos"].astype(str),
                        "理論EV": df_log["syn_tev_num"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "—"),
                        "実EV": df_log["syn_ev_num"].map(lambda x: f"{x:.2f}"),
                        "投資": df_log["total_stake_num"].map(lambda x: f"{x:,}円"),
                        "払戻": df_log.apply(lambda r: f"{r['payout_num']:,}円" if r["status"] == "SETTLED" else "—", axis=1),
                        "損益": df_log.apply(lambda r: f"{r['profit_num']:+,}円" if r["status"] == "SETTLED" else "—", axis=1),
                    })
                    st.dataframe(disp_log.iloc[::-1], use_container_width=True, hide_index=True)
