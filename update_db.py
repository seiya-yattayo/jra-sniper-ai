import os
import re
import sys
import json
import time
import random
from datetime import timedelta

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from sniper_engine import (
    PLACE_MAP,
    now_jst,
    safe_get,
    extract_race_class,
    dist_to_band,
    fetch_kaisai_races,
)


def parse_time_sec(text: str):
    """'1:33.5' や '58.2' を秒(float)に変換"""
    if not text:
        return np.nan
    t = text.strip()
    m = re.match(r"^(\d+):(\d{1,2}\.\d+)$", t)
    if m:
        return int(m.group(1)) * 60.0 + float(m.group(2))
    m2 = re.match(r"^(\d{2}\.\d+)$", t)
    if m2:
        return float(m2.group(1))
    return np.nan


def fetch_race_result(race_id: str, race_date: str):
    """netkeibaのレース結果ページから確定着順・タイム・上がり3F・通過順・オッズを取得"""
    url = f"https://race.netkeiba.com/race/result.html?race_id={race_id}"
    html = safe_get(url)
    if not html:
        return None, []

    soup = BeautifulSoup(html, "lxml")
    h1 = soup.find("h1", class_="RaceName")
    race_name = h1.get_text(strip=True) if h1 else ""
    d1 = soup.find("div", class_="RaceData01")
    d2 = soup.find("div", class_="RaceData02")
    d1_txt = d1.get_text(" ", strip=True) if d1 else ""
    d2_txt = d2.get_text(" ", strip=True) if d2 else ""

    if "障" in d1_txt or "障害" in race_name + d2_txt:
        surface = "障害"
    elif "芝" in d1_txt:
        surface = "芝"
    elif "ダ" in d1_txt:
        surface = "ダート"
    else:
        surface = "不明"

    dm = re.search(r"(\d{3,4})m", d1_txt)
    distance = int(dm.group(1)) if dm else None

    gm = re.search(r"馬場:(良|稍重|重|不良|稍|不)", d1_txt)
    ground_state = {"稍": "稍重", "不": "不良"}.get(gm.group(1), gm.group(1)) if gm else "良"

    race_class = extract_race_class(f"{race_name} {d2_txt}")
    place_code = race_id[4:6]

    table = soup.find("table", id="All_Result_Table") or soup.find("table", class_=re.compile(r"RaceTable01"))
    if not table:
        return None, []

    runners = []
    for tr in table.find_all("tr", class_="HorseList"):
        tds = tr.find_all("td")
        if len(tds) < 12:
            continue

        rank_txt = tds[0].get_text(strip=True)
        if not rank_txt.isdigit():
            # 中止・除外・取消は除外
            continue
        rank = int(rank_txt)

        uma_txt = tds[2].get_text(strip=True)
        if not uma_txt.isdigit():
            continue
        horse_num = int(uma_txt)

        h_a = tr.find("a", href=re.compile(r"/horse/"))
        hm = re.search(r"/horse/(\w+)", h_a.get("href", "")) if h_a else None
        horse_id = hm.group(1) if hm else "UNKNOWN"
        if horse_id == "UNKNOWN":
            continue

        j_a = tr.find("a", href=re.compile(r"/jockey/"))
        jm = re.search(r"/jockey/(?:result/recent/)?(\w+)", j_a.get("href", "")) if j_a else None
        jockey_id = jm.group(1) if jm else "UNKNOWN"

        t_a = tr.find("a", href=re.compile(r"/trainer/"))
        tm = re.search(r"/trainer/(?:result/recent/)?(\w+)", t_a.get("href", "")) if t_a else None
        trainer_id = tm.group(1) if tm else "UNKNOWN"

        # 斤量
        weight_carried = np.nan
        wc_el = tr.find(class_=re.compile(r"JockeyWeight"))
        if wc_el:
            try:
                weight_carried = float(wc_el.get_text(strip=True))
            except ValueError:
                pass
        if np.isnan(weight_carried):
            for td in tds[4:7]:
                txt = td.get_text(strip=True)
                if re.match(r"^\d{2}\.\d$", txt):
                    weight_carried = float(txt)
                    break

        # 走破タイム
        time_sec = np.nan
        rt_el = tr.find(class_=re.compile(r"RaceTime"))
        if rt_el:
            time_sec = parse_time_sec(rt_el.get_text(strip=True))
        if np.isnan(time_sec):
            for td in tds[7:10]:
                v = parse_time_sec(td.get_text(strip=True))
                if not np.isnan(v):
                    time_sec = v
                    break

        # 人気・単勝オッズ
        popularity = np.nan
        pop_td = tr.find("td", class_=re.compile(r"People"))
        if pop_td:
            pm = re.search(r"(\d+)", pop_td.get_text(strip=True))
            if pm:
                popularity = float(pm.group(1))

        win_odds = np.nan
        odds_td = tr.find("td", class_=re.compile(r"Odds.*Txt_R|Txt_R.*Odds"))
        if odds_td:
            om = re.search(r"(\d+(?:\.\d+)?)", odds_td.get_text(strip=True).replace(",", ""))
            if om:
                win_odds = float(om.group(1))
        if np.isnan(win_odds) and len(tds) > 10:
            om = re.search(r"(\d+(?:\.\d+)?)", tds[10].get_text(strip=True).replace(",", ""))
            if om:
                win_odds = float(om.group(1))

        # 上がり3F
        last3f = np.nan
        if len(tds) > 11:
            l3_txt = tds[11].get_text(strip=True)
            if re.match(r"^\d{2}\.\d$", l3_txt):
                val = float(l3_txt)
                if 30.0 <= val <= 50.0:
                    last3f = val

        # コーナー通過順
        pass_first, pass_last = np.nan, np.nan
        pr_td = tr.find("td", class_=re.compile(r"PassageRate"))
        pr_txt = pr_td.get_text(strip=True) if pr_td else (tds[12].get_text(strip=True) if len(tds) > 12 else "")
        p_nums = [int(x) for x in re.findall(r"\d+", pr_txt)]
        if p_nums:
            pass_first = float(p_nums[0])
            pass_last = float(p_nums[-1])

        # 馬体重
        horse_weight = np.nan
        w_td = tr.find("td", class_="Weight")
        w_txt = w_td.get_text(strip=True) if w_td else ""
        wm = re.search(r"(\d{3})\([+-]?\d+\)", w_txt)
        if wm:
            horse_weight = float(wm.group(1))

        runners.append({
            "rank": rank,
            "horse_num": horse_num,
            "horse_id": horse_id,
            "jockey_id": jockey_id,
            "trainer_id": trainer_id,
            "weight_carried": weight_carried,
            "time_sec": time_sec,
            "popularity": popularity,
            "win_odds": win_odds,
            "last3f": last3f,
            "pass_first": pass_first,
            "pass_last": pass_last,
            "horse_weight": horse_weight,
        })

    if len(runners) < 3:
        return None, []

    meta = {
        "race_id": str(race_id),
        "date": race_date,
        "place_code": place_code,
        "place_name": PLACE_MAP.get(place_code, "不明"),
        "race_num": int(race_id[10:12]),
        "race_name": race_name,
        "race_class": race_class,
        "surface": surface,
        "distance": distance,
        "ground_state": ground_state,
        "head_count": len(runners),
    }
    return meta, runners


def lookup_base_time(base_times: dict, place_c: int, surf_c: int, dist, ground_c: int, race_times: list):
    """base_times.json から基準タイム(mean, std)を取得"""
    if dist is not None:
        dist_i = int(dist)
        candidates = [
            ("lv1", f"{place_c}|{surf_c}|{dist_i}|{ground_c}"),
            ("lv2", f"{place_c}|{surf_c}|{dist_i}"),
            ("lv2", f"{surf_c}|{dist_i}|{ground_c}"),
            ("lv3", f"{surf_c}|{dist_i}"),
        ]
        for lv, key in candidates:
            val = base_times.get(lv, {}).get(key)
            if isinstance(val, list) and len(val) >= 2 and float(val[1]) > 0.05:
                return float(val[0]), float(val[1])
        # lv階層が違う場合のフォールバック検索
        for lv_dict in base_times.values():
            if isinstance(lv_dict, dict):
                for key in (f"{place_c}|{surf_c}|{dist_i}|{ground_c}", f"{surf_c}|{dist_i}|{ground_c}", f"{surf_c}|{dist_i}"):
                    val = lv_dict.get(key)
                    if isinstance(val, list) and len(val) >= 2 and float(val[1]) > 0.05:
                        return float(val[0]), float(val[1])

    valid_t = [t for t in race_times if not np.isnan(t)]
    if len(valid_t) >= 3:
        return float(np.mean(valid_t)), max(float(np.std(valid_t)), 0.5)
    return np.nan, np.nan


def detect_l5_conventions(df_l5: pd.DataFrame) -> dict:
    """既存の horse_last5.parquet の数値スケールを自動判定して学習時と完全一致させる"""
    conv = {
        "spd_dev_scale": True,      # True: 50 + 10*z, False: z
        "finish_zero_based": False, # True: (rank-1)/(n-1), False: rank/n
        "perf_norm": False,         # True: (pop-rank)/n, False: pop-rank
        "tdiff_positive": True,     # True: time - winner_time
        "l3f_from_min": False,      # True: l3f - min, False: l3f - mean
        "date_is_datetime": pd.api.types.is_datetime64_any_dtype(df_l5["date"]),
    }
    if "_cur_speed_idx" in df_l5.columns and df_l5["_cur_speed_idx"].notna().any():
        med = float(df_l5["_cur_speed_idx"].median())
        conv["spd_dev_scale"] = med > 15.0
    if "_cur_finish_ratio" in df_l5.columns and df_l5["_cur_finish_ratio"].notna().any():
        conv["finish_zero_based"] = float(df_l5["_cur_finish_ratio"].min()) < 0.01
    if "_cur_perf_vs_pop" in df_l5.columns and df_l5["_cur_perf_vs_pop"].notna().any():
        q95 = float(df_l5["_cur_perf_vs_pop"].abs().quantile(0.95))
        conv["perf_norm"] = q95 <= 1.5
    if "_cur_time_diff" in df_l5.columns and df_l5["_cur_time_diff"].notna().any():
        conv["tdiff_positive"] = float(df_l5["_cur_time_diff"].median()) >= 0.0
    if "_cur_last3f_diff" in df_l5.columns and df_l5["_cur_last3f_diff"].notna().any():
        conv["l3f_from_min"] = float(df_l5["_cur_last3f_diff"].quantile(0.05)) >= -0.05
    return conv


def bump_entity_stat(estats: dict, table: str, key: str, is_win: int, is_top3: int, prior_w: float, prior_t3: float, m: float = 10.0):
    """ベイズ平滑化を保ったままエンティティ統計を増分更新"""
    if table not in estats or not isinstance(estats[table], dict):
        return
    cur = estats[table].get(key)
    if cur is None:
        runs, wr, t3 = 0.0, prior_w, prior_t3
    else:
        runs, wr, t3 = float(cur[0]), float(cur[1]), float(cur[2])
    eff = runs + m
    new_runs = runs + 1.0
    new_wr = (wr * eff + is_win) / (new_runs + m)
    new_t3 = (t3 * eff + is_top3) / (new_runs + m)
    estats[table][key] = [int(round(new_runs)), round(new_wr, 6), round(new_t3, 6)]


def decay_recent_stats(estats: dict, table: str = "jockey_r60", factor: float = 0.88):
    """直近60日テーブルの古い重みを軽く減衰させ、最新週の勢いを反映しやすくする"""
    tbl = estats.get(table)
    if not isinstance(tbl, dict):
        return
    for k, v in tbl.items():
        if isinstance(v, list) and len(v) >= 3:
            v[0] = max(0, int(round(float(v[0]) * factor)))


def run_weekly_update(lookback_days: int = 10):
    current_dt = now_jst()
    print(f"🔄 JRA DB週次自動更新ロボット起動: {current_dt.strftime('%Y-%m-%d %H:%M:%S')} JST")

    with open("feature_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open("entity_stats.json", "r", encoding="utf-8") as f:
        estats = json.load(f)
    with open("base_times.json", "r", encoding="utf-8") as f:
        base_times = json.load(f)

    df_sum = pd.read_parquet("horse_summary.parquet")
    df_l5 = pd.read_parquet("horse_last5.parquet")

    conv = detect_l5_conventions(df_l5)
    print(f"🧭 既存DBスケール自動検出: {conv}")

    # すでに反映済みのレースID一覧（二重更新を完全防止）
    processed_ids = set(df_l5["race_id"].astype(str).tolist())
    processed_ids.update(str(x) for x in cfg.get("updated_race_ids", []))
    trained_until = str(cfg.get("trained_until", "2026-01-01"))

    # 過去 lookback_days 日分のうち、trained_until より後の開催日を走査
    target_races = []
    for d_ago in range(lookback_days, -1, -1):
        d = current_dt.date() - timedelta(days=d_ago)
        d_iso = d.strftime("%Y-%m-%d")
        if d_iso <= trained_until:
            continue
        races = fetch_kaisai_races(d.strftime("%Y%m%d"))
        for r in races:
            if str(r["race_id"]) not in processed_ids:
                target_races.append(r)
        if races:
            time.sleep(random.uniform(0.3, 0.6))

    if not target_races:
        print("✅ 未反映の確定レースはありませんでした（DBは最新状態です）。")
        return

    print(f"📥 未反映の候補レース: {len(target_races)}レースを取得開始...")

    cat_maps = cfg["cat_maps"]
    class_map = cfg["class_map"]
    prior_w = float(cfg["prior_win"])
    prior_t3 = float(cfg["prior_top3"])

    sum_cols = list(df_sum.columns)
    l5_cols = list(df_l5.columns)
    sum_map = {str(r["horse_id"]): dict(r) for r in df_sum.to_dict("records")}

    new_l5_rows = []
    newly_processed = []
    r60_decayed = False

    for r in target_races:
        rid = str(r["race_id"])
        meta, runners = fetch_race_result(rid, r["date"])
        time.sleep(random.uniform(0.4, 0.8))

        if not meta or not runners:
            continue
        if meta["surface"] == "障害":
            newly_processed.append(rid)
            continue

        if not r60_decayed:
            decay_recent_stats(estats, "jockey_r60", factor=0.88)
            r60_decayed = True

        n = len(runners)
        place_c = int(cat_maps["place_code"].get(meta["place_code"], -1))
        surf_c = int(cat_maps["surface"].get(meta["surface"], -1))
        ground_c = int(cat_maps["ground_state"].get(meta["ground_state"], -1))
        class_num = int(class_map.get(meta["race_class"], 3))
        dist = meta["distance"]
        dist_band = dist_to_band(dist)
        is_heavy = 1 if meta["ground_state"] in ("重", "不良") else 0

        times = [x["time_sec"] for x in runners]
        valid_times = [t for t in times if not np.isnan(t)]
        win_time = min(valid_times) if valid_times else np.nan
        base_mean, base_std = lookup_base_time(base_times, place_c, surf_c, dist, ground_c, times)

        # スピード指数算出
        spds = []
        for x in runners:
            t = x["time_sec"]
            if not np.isnan(t) and not np.isnan(base_mean) and base_std > 0:
                z = (base_mean - t) / base_std
                val = (50.0 + 10.0 * z) if conv["spd_dev_scale"] else z
                spds.append(float(np.clip(val, 0.0, 100.0) if conv["spd_dev_scale"] else np.clip(val, -5.0, 5.0)))
            else:
                spds.append(np.nan)

        valid_spds = [s for s in spds if not np.isnan(s)]
        race_spd_mean = float(np.mean(valid_spds)) if valid_spds else np.nan
        top3_spds = [spds[i] for i, x in enumerate(runners) if x["rank"] <= 3 and not np.isnan(spds[i])]
        race_top3_spd = float(np.mean(top3_spds)) if top3_spds else race_spd_mean

        # 上がり3F指標
        l3fs = [x["last3f"] for x in runners]
        valid_l3fs = [v for v in l3fs if not np.isnan(v)]
        l3f_ref = (min(valid_l3fs) if conv["l3f_from_min"] else float(np.mean(valid_l3fs))) if valid_l3fs else np.nan
        l3f_ranks = pd.Series(l3fs, dtype="float64").rank(method="min").to_numpy()

        # 人気が取れていない場合はオッズ順で補完
        odds_series = pd.Series([x["win_odds"] for x in runners], dtype="float64")
        odds_ranks = odds_series.rank(method="min").to_numpy()

        for i, x in enumerate(runners):
            hid = str(x["horse_id"])
            jid = str(x["jockey_id"])
            tid = str(x["trainer_id"])
            rank = x["rank"]
            is_win = 1 if rank == 1 else 0
            is_top3 = 1 if rank <= 3 else 0

            # 騎手現在勝率（更新前の値を記録）
            j_cur = estats.get("jockey", {}).get(jid)
            j_wr_now = float(j_cur[1]) if j_cur is not None else prior_w

            # 1) horse_last5 行作成
            pop = x["popularity"] if not np.isnan(x["popularity"]) else float(odds_ranks[i])
            fin_ratio = ((rank - 1) / max(n - 1, 1)) if conv["finish_zero_based"] else (rank / n)
            l3f_r = l3f_ranks[i]
            l3f_rank_ratio = (
                (((l3f_r - 1) / max(n - 1, 1)) if conv["finish_zero_based"] else (l3f_r / n))
                if not np.isnan(l3f_r) else np.nan
            )
            t_diff = np.nan
            if not np.isnan(x["time_sec"]) and not np.isnan(win_time):
                t_diff = (x["time_sec"] - win_time) if conv["tdiff_positive"] else (win_time - x["time_sec"])
            l3f_diff = (x["last3f"] - l3f_ref) if (not np.isnan(x["last3f"]) and not np.isnan(l3f_ref)) else np.nan
            perf_vs_pop = ((pop - rank) / n) if conv["perf_norm"] else (pop - rank)
            mkt_log_odds = float(np.log1p(np.clip(x["win_odds"], 1.0, 300.0))) if not np.isnan(x["win_odds"]) else np.nan

            row_raw = {
                "horse_id": hid,
                "date": pd.to_datetime(meta["date"]) if conv["date_is_datetime"] else meta["date"],
                "race_id": rid,
                "distance": float(dist) if dist is not None else np.nan,
                "race_class_num": float(class_num),
                "weight_carried": x["weight_carried"],
                "surface_code": float(surf_c),
                "jockey_id": jid,
                "jockey_win_rate": j_wr_now,
                "mkt_log_odds": mkt_log_odds,
                "_cur_speed_idx": spds[i],
                "_cur_race_spd_mean": race_spd_mean,
                "_cur_race_top3_spd": race_top3_spd,
                "_cur_finish_ratio": fin_ratio,
                "_cur_time_diff": t_diff,
                "_cur_last3f_diff": l3f_diff,
                "_cur_last3f_rank_ratio": l3f_rank_ratio,
                "_cur_pass_first_ratio": (x["pass_first"] / n) if not np.isnan(x["pass_first"]) else np.nan,
                "_cur_pass_last_ratio": (x["pass_last"] / n) if not np.isnan(x["pass_last"]) else np.nan,
                "_cur_perf_vs_pop": perf_vs_pop,
            }
            new_l5_rows.append({c: row_raw.get(c, np.nan) for c in l5_cols})

            # 2) horse_summary 更新
            hs = sum_map.get(hid)
            if hs is None:
                hs = {c: 0 for c in sum_cols}
                hs["horse_id"] = hid
                if "sire_id" in hs:
                    hs["sire_id"] = "UNKNOWN"
                if "bms_id" in hs:
                    hs["bms_id"] = "UNKNOWN"
                if "best_weight" in hs:
                    hs["best_weight"] = np.nan
                sum_map[hid] = hs

            hs["horse_past_runs"] = int(hs.get("horse_past_runs", 0) or 0) + 1
            hs["horse_wins"] = int(hs.get("horse_wins", 0) or 0) + is_win
            hs["horse_top3"] = int(hs.get("horse_top3", 0) or 0) + is_top3
            if surf_c == 0 and "turf_runs" in hs:
                hs["turf_runs"] = int(hs.get("turf_runs", 0) or 0) + 1
                hs["turf_top3"] = int(hs.get("turf_top3", 0) or 0) + is_top3
            elif surf_c == 1 and "dirt_runs" in hs:
                hs["dirt_runs"] = int(hs.get("dirt_runs", 0) or 0) + 1
                hs["dirt_top3"] = int(hs.get("dirt_top3", 0) or 0) + is_top3
            if dist_band in (0, 1, 2, 3) and f"db{dist_band}_runs" in hs:
                hs[f"db{dist_band}_runs"] = int(hs.get(f"db{dist_band}_runs", 0) or 0) + 1
                hs[f"db{dist_band}_top3"] = int(hs.get(f"db{dist_band}_top3", 0) or 0) + is_top3
            if is_top3 and not np.isnan(x["horse_weight"]) and "best_weight" in hs:
                old_bw = hs.get("best_weight", np.nan)
                hs["best_weight"] = x["horse_weight"] if pd.isna(old_bw) else float(0.6 * float(old_bw) + 0.4 * x["horse_weight"])

            # 3) entity_stats 増分更新
            hnum_ratio = x["horse_num"] / n
            gate_zone = 0 if hnum_ratio <= 0.34 else (1 if hnum_ratio <= 0.67 else 2)
            bump_entity_stat(estats, "jockey", jid, is_win, is_top3, prior_w, prior_t3, m=15.0)
            bump_entity_stat(estats, "jockey_surf", f"{jid}|{surf_c}", is_win, is_top3, prior_w, prior_t3, m=10.0)
            bump_entity_stat(estats, "jockey_place", f"{jid}|{place_c}", is_win, is_top3, prior_w, prior_t3, m=10.0)
            bump_entity_stat(estats, "jockey_r60", jid, is_win, is_top3, prior_w, prior_t3, m=8.0)
            bump_entity_stat(estats, "trainer", tid, is_win, is_top3, prior_w, prior_t3, m=15.0)
            bump_entity_stat(estats, "trainer_surf", f"{tid}|{surf_c}", is_win, is_top3, prior_w, prior_t3, m=10.0)
            bump_entity_stat(estats, "jt_combo", f"{jid}|{tid}", is_win, is_top3, prior_w, prior_t3, m=8.0)
            bump_entity_stat(estats, "gate_bias", f"{place_c}|{surf_c}|{dist_band}|{gate_zone}", is_win, is_top3, prior_w, prior_t3, m=30.0)

            sire_id = str(hs.get("sire_id", "UNKNOWN"))
            bms_id = str(hs.get("bms_id", "UNKNOWN"))
            if sire_id != "UNKNOWN":
                bump_entity_stat(estats, "sire_surf", f"{sire_id}|{surf_c}", is_win, is_top3, prior_w, prior_t3, m=20.0)
                bump_entity_stat(estats, "sire_dist", f"{sire_id}|{dist_band}", is_win, is_top3, prior_w, prior_t3, m=20.0)
                bump_entity_stat(estats, "sire_heavy", f"{sire_id}|{is_heavy}", is_win, is_top3, prior_w, prior_t3, m=20.0)
            if bms_id != "UNKNOWN":
                bump_entity_stat(estats, "bms_surf", f"{bms_id}|{surf_c}", is_win, is_top3, prior_w, prior_t3, m=20.0)
                bump_entity_stat(estats, "bms_dist", f"{bms_id}|{dist_band}", is_win, is_top3, prior_w, prior_t3, m=20.0)

        newly_processed.append(rid)
        print(f"  ✅ 反映済: {meta['date']} {meta['place_name']}{meta['race_num']}R ({n}頭)")

    if not new_l5_rows:
        print("ℹ️ 新しく反映できる確定レース結果がありませんでした。")
        return

    # horse_last5.parquet を結合し、各馬最新5走のみ保持して軽量化
    df_new = pd.DataFrame(new_l5_rows, columns=l5_cols)
    df_l5_all = pd.concat([df_l5, df_new], ignore_index=True)
    df_l5_all = df_l5_all.drop_duplicates(subset=["horse_id", "race_id"], keep="last")
    df_l5_all = df_l5_all.sort_values(["horse_id", "date", "race_id"])
    df_l5_all = df_l5_all.groupby("horse_id", sort=False).tail(5).reset_index(drop=True)
    df_l5_all.to_parquet("horse_last5.parquet", index=False)

    # horse_summary.parquet 保存
    df_sum_new = pd.DataFrame(list(sum_map.values()), columns=sum_cols)
    df_sum_new.to_parquet("horse_summary.parquet", index=False)

    # entity_stats.json 保存
    with open("entity_stats.json", "w", encoding="utf-8") as f:
        json.dump(estats, f, ensure_ascii=False)

    # feature_config.json に処理済みIDと最新データ日付を保存
    prev_ids = [str(x) for x in cfg.get("updated_race_ids", [])]
    merged_ids = list(dict.fromkeys(prev_ids + newly_processed))[-1000:]
    cfg["updated_race_ids"] = merged_ids
    latest_date = max(str(r["date"])[:10] for r in new_l5_rows)
    cfg["data_updated_until"] = max(str(cfg.get("data_updated_until", trained_until)), latest_date)
    with open("feature_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print(f"🎉 DB自動更新完了: {len(newly_processed)}レース / {len(new_l5_rows)}頭分を反映（最新日: {cfg['data_updated_until']}）")


if __name__ == "__main__":
    days = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 10
    run_weekly_update(lookback_days=days)
