import os
import sys
import time
import random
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


st.title("🎯 WIN5 専用AIスナイパー（SC6）")
st.caption(
    f"モデル: v4.3残差学習流用 / 最適化: {WIN5_VERSION}（小フォーメーション6本・重複ゼロ・最大100点）｜"
    "※午前中の実行時は馬体重未発表のため参考値となります"
)

# =========================================================
# 1. リアルタイムWIN5推奨目計算（ワンタップ実行）
# =========================================================
col_date, col_btn = st.columns([1, 2])
with col_date:
    target_date = st.date_input("対象日（デフォルト：本日）", value=now_jst().date())
with col_btn:
    st.write("")
    st.write("")
    run_clicked = st.button(
        "🎯 今のオッズでWIN5推奨目を計算",
        type="primary",
        use_container_width=True,
    )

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
        sc6 = run_sc6_optimizer(race_dfs)
        status.update(label=f"計算完了（{now_jst().strftime('%H:%M:%S')} JST 時点のオッズ）", state="complete", expanded=False)

    # 取得結果をセッションに保持
    st.session_state["win5_last_result"] = {
        "date_fmt": date_fmt,
        "calc_time": now_jst().strftime("%Y-%m-%d %H:%M JST"),
        "race_metas": race_metas,
        "race_dfs": race_dfs,
        "race_warnings": race_warnings,
        "sc6": sc6,
    }

# 計算結果の表示
res = st.session_state.get("win5_last_result")
if res:
    sc6 = res["sc6"]
    race_metas = res["race_metas"]
    race_dfs = res["race_dfs"]
    race_warnings = res["race_warnings"]

    st.subheader(f"📌 {res['date_fmt']} 推奨買い目（{res['calc_time']} 時点）")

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

    if sc6["bet"]:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("合計点数 / 金額", f"{sc6['points']}点", f"{sc6['points'] * 100:,}円")
        m2.metric("歪み補正EV", f"{sc6['ev_adj']:.3f}", f"素EV {sc6['ev_raw']:.3f}")
        m3.metric("想定的中率", f"{sc6['hit_prob'] * 100:.2f}%", f"純度 {sc6['purity'] * 100:.1f}%")
        m4.metric("想定払戻中央値", f"約{sc6['median_est_payoff'] // 10000:,}万円", f"{sc6['median_est_payoff']:,}円")

        st.markdown("#### 🧾 即PAT入力用フォーメーション（重複ゼロ）")
        ipat_lines = []
        box_rows = []
        for i, b in enumerate(sc6["boxes"], 1):
            f_str = " × ".join(",".join(map(str, hs)) for hs in b["horses"])
            ipat_lines.append(f"#{i} ({b['points']:2d}点): {f_str}")
            box_rows.append({
                "本数": f"#{i}",
                "点数": b["points"],
                "1R目": ",".join(map(str, b["horses"][0])),
                "2R目": ",".join(map(str, b["horses"][1])),
                "3R目": ",".join(map(str, b["horses"][2])),
                "4R目": ",".join(map(str, b["horses"][3])),
                "5R目": ",".join(map(str, b["horses"][4])),
                "補正EV": b["ev_adj"],
                "純度%": round(b["purity"] * 100, 1),
            })

        st.code("\n".join(ipat_lines), language="text")
        st.dataframe(pd.DataFrame(box_rows), use_container_width=True, hide_index=True)
    else:
        st.error(f"⏸ 判定：見送り（ケン）｜理由: {sc6['reason']}")

    # 対象5レースごとの出走馬・AI評価アコーディオン
    with st.expander("📋 対象5レースのAI勝率・エッジ詳細を見る", expanded=False):
        for i, (m, df) in enumerate(zip(race_metas, race_dfs), 1):
            st.markdown(f"**{i}. {m['place_name']}{m['race_num']}R {m['race_name']}**（{m['post_time']}発走 / {m['surface']}{m['distance']}m）")
            disp = df.sort_values("p_win", ascending=False)[
                ["horse_num", "horse_name", "pop", "win_odds", "mkt_win_prob", "p_win", "edge", "is_fallback"]
            ].copy()
            disp["mkt_win_prob"] = (disp["mkt_win_prob"] * 100).round(1)
            disp["p_win"] = (disp["p_win"] * 100).round(1)
            disp["edge"] = disp["edge"].round(3)
            disp.columns = ["馬番", "馬名", "人気", "単勝オッズ", "市場勝率%", "AI勝率%", "純エッジ", "FB"]
            st.dataframe(disp, use_container_width=True, hide_index=True)

# =========================================================
# 2. 自動エア運用ログ（14:15自動実行＆17:30照合の履歴）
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
