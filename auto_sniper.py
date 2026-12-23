import os
import sys
import json
import time
import random
import urllib.request
from datetime import datetime

import pandas as pd

from sniper_engine import (
    JST,
    ENGINE_VERSION,
    DEFAULT_SNIPER_RULES,
    JRASniperAI,
    now_jst,
    fetch_kaisai_races,
    fetch_shutuba,
    fetch_realtime_odds,
    fetch_race_payoffs,
)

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


def settle_pending_rows(df_log: pd.DataFrame, current_dt: datetime) -> int:
    """未採点(PENDING)のレースについて、発走12分後以降に確定払戻金を取得して自動採点"""
    pending_idx = df_log.index[df_log["status"] == "PENDING"].tolist()
    if not pending_idx:
        return 0

    settled_count = 0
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

    # 1. 終了レースの自動採点
    settled_cnt = settle_pending_rows(df_log, current_dt)

    # 2. 本日のJRA開催レースを取得
    races = fetch_kaisai_races(today_str)
    if not races:
        print(f"ℹ️ 本日({today_str})のJRA開催レースは見つかりませんでした。")
        if settled_cnt > 0 or not os.path.exists(LOG_FILE):
            save_log(df_log)
        return

    print(f"🏇 本日のJRA開催: 全{len(races)}レース検出")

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

            time.sleep(random.uniform(0.6, 1.2))

    if new_records:
        df_new = pd.DataFrame(new_records)
        df_log = df_new if df_log.empty else pd.concat([df_log, df_new], ignore_index=True)

    if new_records or settled_cnt > 0 or not os.path.exists(LOG_FILE):
        save_log(df_log)
        print(f"💾 {LOG_FILE} 更新完了（新規記録: {len(new_records)}件 / 新規採点: {settled_cnt}件 / 累計: {len(df_log)}件）")
    else:
        print("✅ 今回は新規記録・採点ともにありませんでした。")


if __name__ == "__main__":
    run_robot()
