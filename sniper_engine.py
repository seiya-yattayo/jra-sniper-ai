import os
import re
import json
import time
import zlib
import base64
import random
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
from scipy.special import logit, expit
from bs4 import BeautifulSoup
from curl_cffi import requests as cffi_requests

JST = timezone(timedelta(hours=9))

PLACE_MAP = {
    "01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
    "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉",
}

DEFAULT_SNIPER_RULES = {
    "ワイド": {"min_ev": 1.05, "max_ev": 1.65, "min_prob_sum": 0.25, "min_odds": 2.0, "max_odds": 15.0, "max_points": 2},
    "単勝":   {"min_ev": 1.00, "max_ev": 1.70, "min_prob_sum": 0.10, "min_odds": 2.0, "max_odds": 20.0, "max_points": 2},
    "馬連":   {"min_ev": 1.00, "max_ev": 1.75, "min_prob_sum": 0.15, "min_odds": 3.0, "max_odds": 35.0, "max_points": 2},
}

_SESSION = cffi_requests.Session(impersonate="chrome")
_HEADERS = {
    "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
    "Referer": "https://race.netkeiba.com/",
}
# v4.1: 単勝APIと同時に取得できた複勝オッズをレースIDごとに一時保持（既存呼び出しと完全互換）
_PLACE_ODDS_CACHE = {}


def now_jst() -> datetime:
    return datetime.now(JST)


def decode_html(content: bytes) -> str:
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("euc_jis_2004", errors="replace")


def safe_get(url: str, max_retries: int = 3, is_json: bool = False):
    for attempt in range(max_retries):
        try:
            resp = _SESSION.get(url, headers=_HEADERS, timeout=20)
            if resp.status_code == 200:
                if is_json:
                    return resp.json()
                return decode_html(resp.content)
            if resp.status_code in (403, 429, 500, 502, 503):
                time.sleep((attempt + 1) * 3 + random.uniform(0.5, 1.5))
            else:
                return {} if is_json else ""
        except Exception:
            time.sleep((attempt + 1) * 2 + random.uniform(0.5, 1.0))
    return {} if is_json else ""


def extract_race_class(text: str) -> str:
    for ks, label in [
        (["G1", "GⅠ", "(GI)"], "G1"),
        (["G2", "GⅡ", "(GII)"], "G2"),
        (["G3", "GⅢ", "(GIII)"], "G3"),
        (["新馬"], "新馬"),
        (["未勝利"], "未勝利"),
        (["1勝", "500万"], "1勝クラス"),
        (["2勝", "1000万"], "2勝クラス"),
        (["3勝", "1600万"], "3勝クラス"),
        (["オープン", "OP", "(L)", "リステッド"], "オープン"),
    ]:
        if any(k in text for k in ks):
            return label
    return "その他"


def dist_to_band(d) -> int:
    if d is None or (isinstance(d, float) and np.isnan(d)):
        return -1
    d = int(d)
    if d <= 1400:
        return 0
    if d <= 1800:
        return 1
    if d <= 2200:
        return 2
    return 3


def calc_harville(probs, gamma2: float = 1.0, gamma3: float = 1.0):
    """
    Harville式（v4.1: 2着・3着のべき乗割引補正 gamma2, gamma3 に対応）
    gamma2=1.0, gamma3=1.0 のときは標準Harville式と完全一致。
    gamma2<1.0, gamma3<1.0 にすると、人気馬の3着内過大評価と中穴の過小評価を補正する。
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 0.99)
    p = p / p.sum()
    n = len(p)
    if n < 3:
        return np.zeros((n, n)), np.zeros((n, n)), np.clip(p * 3.0, 1e-4, 0.99)

    q2 = np.power(p, gamma2)
    denom1 = np.maximum(q2.sum() - q2, 1e-9)
    P2 = (p[:, None] * q2[None, :]) / denom1[:, None]
    np.fill_diagonal(P2, 0.0)
    umaren_mat = P2 + P2.T

    q3 = np.power(p, gamma3)
    rem3 = q3.sum() - q3[:, None] - q3[None, :]
    denom2 = np.maximum(rem3, 1e-9)
    P3 = (P2[:, :, None] * q3[None, None, :]) / denom2[:, :, None]

    idx = np.arange(n)
    mask3 = (
        (idx[:, None, None] != idx[None, :, None])
        & (idx[:, None, None] != idx[None, None, :])
        & (idx[None, :, None] != idx[None, None, :])
    )
    P3 = np.where(mask3, P3, 0.0)
    W = P3.sum(axis=2) + P3.sum(axis=1) + P3.sum(axis=0)
    wide_mat = W + W.T
    np.fill_diagonal(wide_mat, 0.0)
    top3_prob = np.clip(wide_mat.sum(axis=1) / 2.0, 1e-4, 0.99)
    return umaren_mat, wide_mat, top3_prob


def allocate_equal_payout(odds_list, budget=10000):
    inv = np.array([1.0 / o for o in odds_list], dtype=np.float64)
    units = np.maximum(1, np.round((budget / 100) * (inv / inv.sum())).astype(int))
    diff = int(budget // 100) - int(units.sum())
    while diff != 0:
        if diff > 0:
            units[int(np.argmin(units * np.array(odds_list)))] += 1
            diff -= 1
        else:
            cands = np.where(units > 1)[0]
            if len(cands) == 0:
                break
            units[cands[int(np.argmax(units[cands] * np.array(odds_list)[cands]))]] -= 1
            diff += 1
    return (units * 100).tolist()


def fetch_kaisai_races(date_yyyymmdd: str) -> list:
    """指定日のJRA全レース一覧を取得"""
    url = f"https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={date_yyyymmdd}"
    html = safe_get(url)
    if not html:
        return []
    soup = BeautifulSoup(html, "lxml")
    races = []
    seen = set()

    for li in soup.find_all("li", class_=re.compile(r"RaceList_DataItem")):
        a = li.find("a", href=re.compile(r"race_id=\d{12}"))
        if not a:
            continue
        m = re.search(r"race_id=(\d{12})", a.get("href", ""))
        if not m:
            continue
        rid = m.group(1)
        if rid in seen or rid[4:6] not in PLACE_MAP:
            continue
        seen.add(rid)

        title_el = li.find(class_=re.compile(r"ItemTitle"))
        race_name = title_el.get_text(strip=True) if title_el else ""
        time_el = li.find(class_=re.compile(r"RaceList_Itemtime"))
        post_time = ""
        if time_el:
            tm = re.search(r"(\d{1,2}:\d{2})", time_el.get_text())
            if tm:
                post_time = tm.group(1)
        else:
            tm = re.search(r"(\d{1,2}:\d{2})", li.get_text())
            if tm:
                post_time = tm.group(1)

        races.append({
            "race_id": rid,
            "date": f"{date_yyyymmdd[:4]}-{date_yyyymmdd[4:6]}-{date_yyyymmdd[6:8]}",
            "place_code": rid[4:6],
            "place_name": PLACE_MAP[rid[4:6]],
            "race_num": int(rid[10:12]),
            "race_name": race_name,
            "post_time": post_time,
        })

    if not races:
        for rid in sorted(set(re.findall(r"race_id=(\d{12})", html))):
            if rid[4:6] in PLACE_MAP:
                races.append({
                    "race_id": rid,
                    "date": f"{date_yyyymmdd[:4]}-{date_yyyymmdd[4:6]}-{date_yyyymmdd[6:8]}",
                    "place_code": rid[4:6],
                    "place_name": PLACE_MAP[rid[4:6]],
                    "race_num": int(rid[10:12]),
                    "race_name": "",
                    "post_time": "",
                })

    races.sort(key=lambda x: (x["post_time"] or "99:99", x["place_code"], x["race_num"]))
    return races


def fetch_shutuba(race_id: str, race_date: str = "") -> tuple:
    """出馬表(shutuba.html)からレース条件と出走馬一覧を取得"""
    url = f"https://race.netkeiba.com/race/shutuba.html?race_id={race_id}"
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

    tm = re.search(r"(\d{1,2}:\d{2})発走", d1_txt)
    post_time = tm.group(1) if tm else ""

    if "障" in d1_txt or "障害" in race_name + d2_txt:
        surface = "障害"
    elif "芝" in d1_txt:
        surface = "芝"
    elif "ダ" in d1_txt:
        surface = "ダート"
    else:
        surface = "不明"

    if "直線" in d1_txt or "直" in d1_txt:
        direction = "直線"
    elif "右" in d1_txt:
        direction = "右"
    elif "左" in d1_txt:
        direction = "左"
    else:
        direction = "不明"

    dm = re.search(r"(\d{3,4})m", d1_txt)
    distance = int(dm.group(1)) if dm else None

    wm = re.search(r"天候:([^\s/]+)", d1_txt)
    weather = wm.group(1) if wm else "不明"

    gm = re.search(r"馬場:(良|稍重|重|不良|稍|不)", d1_txt)
    ground_state = {"稍": "稍重", "不": "不良"}.get(gm.group(1), gm.group(1)) if gm else "良"

    race_class = extract_race_class(f"{race_name} {d2_txt}")
    place_code = race_id[4:6]

    horses = []
    for tr in soup.find_all("tr", class_="HorseList"):
        classes = " ".join(tr.get("class", []))
        if "Cancel" in classes:
            continue
        tds = tr.find_all("td")
        if len(tds) < 8:
            continue

        waku_td = tr.find("td", class_=re.compile(r"Waku"))
        uma_td = tr.find("td", class_=re.compile(r"Umaban"))
        waku_txt = waku_td.get_text(strip=True) if waku_td else ""
        uma_txt = uma_td.get_text(strip=True) if uma_td else ""
        if not uma_txt.isdigit():
            continue

        h_td = tr.find("td", class_="HorseInfo")
        h_a = h_td.find("a", href=re.compile(r"/horse/")) if h_td else None
        horse_name = h_a.get_text(strip=True) if h_a else ""
        hm = re.search(r"/horse/(\w+)", h_a.get("href", "")) if h_a else None
        horse_id = hm.group(1) if hm else "UNKNOWN"

        barei_td = tr.find("td", class_="Barei")
        sa = barei_td.get_text(strip=True) if barei_td else ""
        sex = sa[0] if sa else ""
        am = re.search(r"(\d+)", sa)
        age = int(am.group(1)) if am else np.nan

        weight_carried = np.nan
        if barei_td:
            nxt = barei_td.find_next_sibling("td")
            if nxt:
                try:
                    weight_carried = float(nxt.get_text(strip=True))
                except ValueError:
                    pass
        if np.isnan(weight_carried):
            for td in tds:
                t = td.get_text(strip=True)
                if re.match(r"^\d{2}\.\d$", t):
                    weight_carried = float(t)
                    break

        j_td = tr.find("td", class_="Jockey")
        j_a = j_td.find("a") if j_td else None
        jockey_name = j_a.get_text(strip=True) if j_a else (j_td.get_text(strip=True) if j_td else "")
        jm = re.search(r"/jockey/(?:result/recent/)?(\w+)", j_a.get("href", "")) if j_a else None
        jockey_id = jm.group(1) if jm else "UNKNOWN"

        t_td = tr.find("td", class_="Trainer")
        t_a = t_td.find("a") if t_td else None
        trainer_name = t_a.get_text(strip=True) if t_a else (t_td.get_text(strip=True) if t_td else "")
        tm_id = re.search(r"/trainer/(?:result/recent/)?(\w+)", t_a.get("href", "")) if t_a else None
        trainer_id = tm_id.group(1) if tm_id else "UNKNOWN"

        w_td = tr.find("td", class_="Weight")
        w_txt = w_td.get_text(strip=True) if w_td else ""
        bw_m = re.search(r"(\d{3})\(([+-]?\d+)\)", w_txt)
        if bw_m:
            horse_weight = float(bw_m.group(1))
            weight_diff = float(bw_m.group(2))
        else:
            horse_weight = np.nan
            weight_diff = np.nan

        horses.append({
            "bracket": int(waku_txt) if waku_txt.isdigit() else np.nan,
            "horse_num": int(uma_txt),
            "horse_id": horse_id,
            "horse_name": horse_name,
            "sex": sex,
            "age": age,
            "weight_carried": weight_carried,
            "jockey_id": jockey_id,
            "jockey_name": jockey_name,
            "trainer_id": trainer_id,
            "trainer_name": trainer_name,
            "horse_weight": horse_weight,
            "weight_diff": weight_diff,
        })

    race_meta = {
        "race_id": str(race_id),
        "date": race_date or now_jst().strftime("%Y-%m-%d"),
        "place_code": place_code,
        "place_name": PLACE_MAP.get(place_code, "不明"),
        "race_num": int(race_id[10:12]),
        "race_name": race_name,
        "race_class": race_class,
        "surface": surface,
        "direction": direction,
        "distance": distance,
        "weather": weather,
        "ground_state": ground_state,
        "post_time": post_time,
        "head_count": len(horses),
    }
    return race_meta, horses


def _unpack_odds_data(resp_json: dict) -> dict:
    if not isinstance(resp_json, dict):
        return {}
    data = resp_json.get("data")
    if isinstance(data, dict):
        return data.get("odds", {}) if "odds" in data else data
    if isinstance(data, str) and data:
        try:
            raw = zlib.decompress(base64.b64decode(data))
            parsed = json.loads(raw.decode("utf-8"))
            if isinstance(parsed, dict):
                return parsed.get("odds", parsed)
        except Exception:
            return {}
    return {}


def _to_float_odds(val) -> float:
    try:
        v = float(str(val).replace(",", "").strip())
        return v if v > 0 else 0.0
    except Exception:
        return 0.0


def fetch_realtime_odds(race_id: str) -> tuple:
    """netkeiba公式APIから単勝(1)・複勝(2)・馬連(4)・ワイド(5)のリアルタイムオッズを取得"""
    win_map, place_map, umaren_map, wide_map = {}, {}, {}, {}

    j1 = safe_get(
        f"https://race.netkeiba.com/api/api_get_jra_odds.html?race_id={race_id}&type=1&action=init&compress=0",
        is_json=True,
    )
    unpacked1 = _unpack_odds_data(j1)
    o1 = unpacked1.get("1", {})
    if isinstance(o1, dict):
        for k, v in o1.items():
            if str(k).isdigit() and isinstance(v, list) and len(v) >= 1:
                ov = _to_float_odds(v[0])
                if ov > 0:
                    win_map[int(k)] = ov

    # v4.1: 同じAPIレスポンスに含まれる複勝オッズ("2")も同時取得してキャッシュ
    o2 = unpacked1.get("2", {})
    if isinstance(o2, dict):
        for k, v in o2.items():
            if str(k).isdigit() and isinstance(v, list) and len(v) >= 1:
                ov_min = _to_float_odds(v[0])
                ov_max = _to_float_odds(v[1]) if len(v) >= 2 else 0.0
                if ov_min > 0:
                    eff = (0.65 * ov_min + 0.35 * ov_max) if ov_max >= ov_min else ov_min
                    place_map[int(k)] = eff
    if place_map:
        _PLACE_ODDS_CACHE[str(race_id)] = place_map

    time.sleep(random.uniform(0.25, 0.5))

    j4 = safe_get(
        f"https://race.netkeiba.com/api/api_get_jra_odds.html?race_id={race_id}&type=4&action=init&compress=0",
        is_json=True,
    )
    o4 = _unpack_odds_data(j4).get("4", {})
    if isinstance(o4, dict):
        for k, v in o4.items():
            ks = str(k)
            if len(ks) == 4 and ks.isdigit() and isinstance(v, list) and len(v) >= 1:
                h1, h2 = int(ks[:2]), int(ks[2:])
                ov = _to_float_odds(v[0])
                if ov > 0:
                    umaren_map[f"{min(h1,h2)}-{max(h1,h2)}"] = ov

    time.sleep(random.uniform(0.25, 0.5))

    j5 = safe_get(
        f"https://race.netkeiba.com/api/api_get_jra_odds.html?race_id={race_id}&type=5&action=init&compress=0",
        is_json=True,
    )
    o5 = _unpack_odds_data(j5).get("5", {})
    if isinstance(o5, dict):
        for k, v in o5.items():
            ks = str(k)
            if len(ks) == 4 and ks.isdigit() and isinstance(v, list) and len(v) >= 1:
                h1, h2 = int(ks[:2]), int(ks[2:])
                ov_min = _to_float_odds(v[0])
                if ov_min > 0:
                    wide_map[f"{min(h1,h2)}-{max(h1,h2)}"] = ov_min

    return win_map, umaren_map, wide_map


def fetch_race_payoffs(race_id: str) -> dict:
    """確定払戻金を取得"""
    payoffs = {}

    html = safe_get(f"https://race.netkeiba.com/race/result.html?race_id={race_id}")
    if html:
        soup = BeautifulSoup(html, "lxml")
        for tbl in soup.find_all("table", class_="Payout_Detail_Table"):
            for tr in tbl.find_all("tr"):
                th = tr.find("th")
                res_td = tr.find("td", class_="Result")
                pay_td = tr.find("td", class_="Payout")
                if not (th and res_td and pay_td):
                    continue
                btype = th.get_text(strip=True)
                if btype not in ("単勝", "馬連", "ワイド"):
                    continue

                raw_pays = re.findall(r"[\d,]+円", pay_td.get_text(" "))
                amts = [int(p.replace(",", "").replace("円", "")) for p in raw_pays]

                combos = []
                if btype == "単勝":
                    for el in res_td.find_all(["div", "span"]):
                        t = el.get_text(strip=True)
                        if t.isdigit():
                            combos.append(str(int(t)))
                    if not combos:
                        combos = [str(int(x)) for x in re.findall(r"\d+", res_td.get_text(" "))]
                    combos = list(dict.fromkeys(combos))
                else:
                    uls = res_td.find_all("ul")
                    for ul in uls:
                        nums = [int(x) for x in re.findall(r"\d+", ul.get_text(" "))]
                        if len(nums) >= 2:
                            combos.append(f"{min(nums[0], nums[1])}-{max(nums[0], nums[1])}")

                for c, a in zip(combos, amts):
                    payoffs[(btype, c)] = a

    if payoffs:
        return payoffs

    html2 = safe_get(f"https://db.netkeiba.com/race/{race_id}/")
    if html2:
        soup2 = BeautifulSoup(html2, "lxml")
        for tbl in soup2.find_all("table", class_="pay_table_01"):
            for tr in tbl.find_all("tr"):
                th, tds = tr.find("th"), tr.find_all("td")
                if not th or len(tds) < 2:
                    continue
                btype = th.get_text(strip=True)
                if btype not in ("単勝", "馬連", "ワイド"):
                    continue
                combos = [x.strip() for x in tds[0].get_text("\n").split("\n") if x.strip()]
                amts = [x.strip().replace(",", "").replace("円", "") for x in tds[1].get_text("\n").split("\n") if x.strip()]
                for c, a in zip(combos, amts):
                    if not a.isdigit():
                        continue
                    nums = [int(x) for x in re.findall(r"\d+", c)]
                    if btype == "単勝" and len(nums) >= 1:
                        payoffs[(btype, str(nums[0]))] = int(a)
                    elif len(nums) >= 2:
                        payoffs[(btype, f"{min(nums[0], nums[1])}-{max(nums[0], nums[1])}")] = int(a)
    return payoffs


class JRASniperAI:
    def __init__(self, model_dir: str = "."):
        if os.path.exists(os.path.join(model_dir, "feature_config.json")):
            resolved_dir = model_dir
        elif os.path.exists("feature_config.json"):
            resolved_dir = "."
        elif os.path.exists(os.path.join("models", "feature_config.json")):
            resolved_dir = "models"
        else:
            resolved_dir = model_dir

        self.model_dir = resolved_dir
        with open(os.path.join(resolved_dir, "feature_config.json"), "r", encoding="utf-8") as f:
            self.cfg = json.load(f)
        with open(os.path.join(resolved_dir, "entity_stats.json"), "r", encoding="utf-8") as f:
            self.estats = json.load(f)

        self.feature_cols = self.cfg["feature_cols"]
        self.cat_features = self.cfg["cat_features"]
        self.class_map = self.cfg["class_map"]
        self.cat_maps = self.cfg["cat_maps"]
        self.prior_win = float(self.cfg["prior_win"])
        self.prior_top3 = float(self.cfg["prior_top3"])
        self.w_lgb_win = float(self.cfg["w_lgb_win"])
        self.w_lgb_top3 = float(self.cfg["w_lgb_top3"])

        self.lgb_win = lgb.Booster(model_file=os.path.join(resolved_dir, "model_lgb_win.txt"))
        self.lgb_top3 = lgb.Booster(model_file=os.path.join(resolved_dir, "model_lgb_top3.txt"))
        self.cb_win = CatBoostClassifier()
        self.cb_win.load_model(os.path.join(resolved_dir, "model_cb_win.cbm"))
        self.cb_top3 = CatBoostClassifier()
        self.cb_top3.load_model(os.path.join(resolved_dir, "model_cb_top3.cbm"))

        df_sum = pd.read_parquet(os.path.join(resolved_dir, "horse_summary.parquet"))
        self.horse_summary = {str(r["horse_id"]): r for r in df_sum.to_dict("records")}

        df_l5 = pd.read_parquet(os.path.join(resolved_dir, "horse_last5.parquet"))
        df_l5 = df_l5.sort_values(["horse_id", "date", "race_id"])
        self.horse_last5 = {}
        for hid, grp in df_l5.groupby("horse_id", sort=False):
            self.horse_last5[str(hid)] = grp.to_dict("records")

    def _get_stat(self, table_name: str, key: str):
        val = self.estats.get(table_name, {}).get(key)
        if val is not None:
            return float(val[0]), float(val[1]), float(val[2])
        return 0.0, self.prior_win, self.prior_top3

    @staticmethod
    def _nanmean(vals):
        arr = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
        return float(np.mean(arr)) if arr else np.nan

    @staticmethod
    def _nanmax(vals):
        arr = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
        return float(np.max(arr)) if arr else np.nan

    def predict_race(self, race_meta: dict, horses: list, win_odds_map: dict) -> pd.DataFrame:
        valid_horses = [h for h in horses if h["horse_num"] in win_odds_map and win_odds_map[h["horse_num"]] > 0]
        if len(valid_horses) < 5:
            return pd.DataFrame()

        n = len(valid_horses)
        odds_arr = np.array([win_odds_map[h["horse_num"]] for h in valid_horses], dtype=np.float64)
        raw_q = 0.80 / odds_arr
        mkt_win_prob = raw_q / raw_q.sum()
        # 学習時の特徴量スケールを維持するため、ここは標準Harville式を使用
        _, _, mkt_top3_prob = calc_harville(mkt_win_prob)
        mkt_ranks = pd.Series(odds_arr).rank(method="min").to_numpy()
        race_mkt_entropy = float(-np.sum(mkt_win_prob * np.log(np.clip(mkt_win_prob, 1e-6, 1.0))) / np.log(max(n, 2)))

        place_code_code = int(self.cat_maps["place_code"].get(race_meta["place_code"], -1))
        surface_code = int(self.cat_maps["surface"].get(race_meta["surface"], -1))
        direction_code = int(self.cat_maps["direction"].get(race_meta["direction"], -1))
        ground_state_code = int(self.cat_maps["ground_state"].get(race_meta["ground_state"], -1))
        weather_code = int(self.cat_maps["weather"].get(race_meta["weather"], -1))
        race_class_num = int(self.class_map.get(race_meta["race_class"], 3))
        distance = float(race_meta["distance"]) if race_meta["distance"] else np.nan
        dist_band = dist_to_band(race_meta["distance"])
        is_heavy = 1 if race_meta["ground_state"] in ("重", "不良") else 0
        race_dt = pd.to_datetime(race_meta["date"])

        rows = []
        for idx, h in enumerate(valid_horses):
            hid = str(h["horse_id"])
            jid = str(h["jockey_id"])
            tid = str(h["trainer_id"])
            hnum = int(h["horse_num"])
            hnum_ratio = hnum / n
            gate_zone = 0 if hnum_ratio <= 0.34 else (1 if hnum_ratio <= 0.67 else 2)
            sex_code = int(self.cat_maps["sex"].get(h["sex"], -1))
            w_odds = float(odds_arr[idx])
            mkt_log_odds = float(np.log1p(np.clip(w_odds, 1.0, 300.0)))

            j_runs, j_wr, j_t3 = self._get_stat("jockey", jid)
            _, js_wr, js_t3 = self._get_stat("jockey_surf", f"{jid}|{surface_code}")
            _, jp_wr, jp_t3 = self._get_stat("jockey_place", f"{jid}|{place_code_code}")
            _, jr60_wr, jr60_t3 = self._get_stat("jockey_r60", jid)
            t_runs, t_wr, t_t3 = self._get_stat("trainer", tid)
            _, ts_wr, ts_t3 = self._get_stat("trainer_surf", f"{tid}|{surface_code}")
            jt_runs, jt_wr, jt_t3 = self._get_stat("jt_combo", f"{jid}|{tid}")
            _, gb_wr, gb_t3 = self._get_stat("gate_bias", f"{place_code_code}|{surface_code}|{dist_band}|{gate_zone}")

            hsum = self.horse_summary.get(hid, {})
            sire_id = str(hsum.get("sire_id", "UNKNOWN"))
            bms_id = str(hsum.get("bms_id", "UNKNOWN"))
            _, ss_wr, ss_t3 = self._get_stat("sire_surf", f"{sire_id}|{surface_code}")
            _, sd_wr, sd_t3 = self._get_stat("sire_dist", f"{sire_id}|{dist_band}")
            _, sh_wr, sh_t3 = self._get_stat("sire_heavy", f"{sire_id}|{is_heavy}")
            _, bs_wr, bs_t3 = self._get_stat("bms_surf", f"{bms_id}|{surface_code}")
            _, _, bd_t3 = self._get_stat("bms_dist", f"{bms_id}|{dist_band}")

            h_runs = float(hsum.get("horse_past_runs", 0))
            h_wins = float(hsum.get("horse_wins", 0))
            h_t3s = float(hsum.get("horse_top3", 0))
            h_wr = (h_wins + 5 * self.prior_win) / (h_runs + 5)
            h_t3 = (h_t3s + 5 * self.prior_top3) / (h_runs + 5)

            if surface_code == 0:
                hs_runs = float(hsum.get("turf_runs", 0))
                hs_t3s = float(hsum.get("turf_top3", 0))
            elif surface_code == 1:
                hs_runs = float(hsum.get("dirt_runs", 0))
                hs_t3s = float(hsum.get("dirt_top3", 0))
            else:
                hs_runs, hs_t3s = 0.0, 0.0
            hs_t3 = (hs_t3s + 4 * self.prior_top3) / (hs_runs + 4)

            if dist_band in (0, 1, 2, 3):
                hd_runs = float(hsum.get(f"db{dist_band}_runs", 0))
                hd_t3s = float(hsum.get(f"db{dist_band}_top3", 0))
            else:
                hd_runs, hd_t3s = 0.0, 0.0
            hd_t3 = (hd_t3s + 4 * self.prior_top3) / (hd_runs + 4)

            best_w = hsum.get("best_weight", np.nan)
            hw = h["horse_weight"]
            best_w_diff = (hw - best_w) if (pd.notna(hw) and pd.notna(best_w)) else np.nan
            best_w_abs = abs(best_w_diff) if pd.notna(best_w_diff) else np.nan
            wc_ratio = (h["weight_carried"] / hw) if (pd.notna(hw) and hw > 0 and pd.notna(h["weight_carried"])) else np.nan

            hist = [r for r in self.horse_last5.get(hid, []) if str(r.get("date", "")) < race_meta["date"]]
            p1 = hist[-1] if len(hist) >= 1 else {}
            p2 = hist[-2] if len(hist) >= 2 else {}
            p3 = hist[-3] if len(hist) >= 3 else {}
            h3 = hist[-3:]
            h5 = hist[-5:]

            prev1_date = pd.to_datetime(p1["date"]) if p1.get("date") else None
            days_since = float(np.clip((race_dt - prev1_date).days, 0, 365)) if prev1_date is not None else np.nan
            dist_diff = (distance - float(p1["distance"])) if (pd.notna(distance) and p1.get("distance") is not None and pd.notna(p1.get("distance"))) else np.nan
            class_diff = (race_class_num - float(p1["race_class_num"])) if (p1.get("race_class_num") is not None and pd.notna(p1.get("race_class_num"))) else np.nan
            wc_diff = (h["weight_carried"] - float(p1["weight_carried"])) if (pd.notna(h["weight_carried"]) and p1.get("weight_carried") is not None and pd.notna(p1.get("weight_carried"))) else np.nan
            surf_chg = float(surface_code != int(p1["surface_code"])) if (p1.get("surface_code") is not None and pd.notna(p1.get("surface_code"))) else np.nan
            j_up = (j_wr - float(p1["jockey_win_rate"])) if (p1.get("jockey_win_rate") is not None and pd.notna(p1.get("jockey_win_rate"))) else np.nan
            j_same = float(jid == str(p1["jockey_id"])) if p1.get("jockey_id") else np.nan
            odds_chg = (mkt_log_odds - float(p1["mkt_log_odds"])) if (p1.get("mkt_log_odds") is not None and pd.notna(p1.get("mkt_log_odds"))) else np.nan

            row = {
                "horse_num": hnum,
                "horse_name": h["horse_name"],
                "jockey_name": h["jockey_name"],
                "win_odds": w_odds,
                "mkt_win_prob": float(mkt_win_prob[idx]),
                "mkt_top3_prob": float(mkt_top3_prob[idx]),
                "mkt_log_odds": mkt_log_odds,
                "mkt_rank": float(mkt_ranks[idx]),
                "mkt_pop_ratio": float(mkt_ranks[idx] / n),
                "odds_change_vs_prev1": odds_chg,
                "race_mkt_entropy": race_mkt_entropy,
                "place_code_code": place_code_code,
                "surface_code": surface_code,
                "direction_code": direction_code,
                "distance": distance,
                "dist_band": dist_band,
                "weather_code": weather_code,
                "ground_state_code": ground_state_code,
                "is_heavy": is_heavy,
                "race_class_num": race_class_num,
                "head_count": float(n),
                "bracket": h["bracket"],
                "horse_num_ratio": hnum_ratio,
                "gate_zone": gate_zone,
                "gate_bias_win_rate": gb_wr,
                "gate_bias_top3_rate": gb_t3,
                "sex_code": sex_code,
                "age": h["age"],
                "weight_carried": h["weight_carried"],
                "horse_weight": hw,
                "weight_diff": h["weight_diff"],
                "weight_carried_ratio": wc_ratio,
                "best_weight_diff": best_w_diff,
                "best_weight_abs_diff": best_w_abs,
                "prev1_speed_idx": p1.get("_cur_speed_idx", np.nan),
                "prev2_speed_idx": p2.get("_cur_speed_idx", np.nan),
                "prev3_speed_idx": p3.get("_cur_speed_idx", np.nan),
                "mean_speed_idx_3": self._nanmean([r.get("_cur_speed_idx") for r in h3]),
                "mean_speed_idx_5": self._nanmean([r.get("_cur_speed_idx") for r in h5]),
                "best_speed_idx_5": self._nanmax([r.get("_cur_speed_idx") for r in h5]),
                "prev1_race_level_spd": p1.get("_cur_race_spd_mean", np.nan),
                "prev1_race_top3_spd": p1.get("_cur_race_top3_spd", np.nan),
                "mean_race_level_3": self._nanmean([r.get("_cur_race_spd_mean") for r in h3]),
                "prev1_finish_ratio": p1.get("_cur_finish_ratio", np.nan),
                "prev1_time_diff": p1.get("_cur_time_diff", np.nan),
                "prev1_last3f_diff": p1.get("_cur_last3f_diff", np.nan),
                "prev1_last3f_rank": p1.get("_cur_last3f_rank_ratio", np.nan),
                "prev1_pass_last_ratio": p1.get("_cur_pass_last_ratio", np.nan),
                "prev1_class_num": p1.get("race_class_num", np.nan),
                "prev1_perf_vs_pop": p1.get("_cur_perf_vs_pop", np.nan),
                "prev2_finish_ratio": p2.get("_cur_finish_ratio", np.nan),
                "prev2_time_diff": p2.get("_cur_time_diff", np.nan),
                "prev2_last3f_diff": p2.get("_cur_last3f_diff", np.nan),
                "prev2_perf_vs_pop": p2.get("_cur_perf_vs_pop", np.nan),
                "prev3_finish_ratio": p3.get("_cur_finish_ratio", np.nan),
                "prev3_time_diff": p3.get("_cur_time_diff", np.nan),
                "mean_finish_ratio_3": self._nanmean([r.get("_cur_finish_ratio") for r in h3]),
                "mean_time_diff_3": self._nanmean([r.get("_cur_time_diff") for r in h3]),
                "mean_last3f_diff_3": self._nanmean([r.get("_cur_last3f_diff") for r in h3]),
                "mean_last3f_rank_3": self._nanmean([r.get("_cur_last3f_rank_ratio") for r in h3]),
                "mean_pass_first_3": self._nanmean([r.get("_cur_pass_first_ratio") for r in h3]),
                "mean_pass_last_3": self._nanmean([r.get("_cur_pass_last_ratio") for r in h3]),
                "mean_log_odds_3": self._nanmean([r.get("mkt_log_odds") for r in h3]),
                "mean_perf_vs_pop_3": self._nanmean([r.get("_cur_perf_vs_pop") for r in h3]),
                "days_since_last_race": days_since,
                "distance_diff": dist_diff,
                "class_diff": class_diff,
                "weight_carried_diff": wc_diff,
                "surface_changed": surf_chg,
                "jockey_upgrade": j_up,
                "jockey_same": j_same,
                "horse_past_runs": h_runs,
                "horse_win_rate": h_wr,
                "horse_top3_rate": h_t3,
                "horse_same_surface_runs": hs_runs,
                "horse_same_surface_top3_rate": hs_t3,
                "horse_same_dist_runs": hd_runs,
                "horse_same_dist_top3_rate": hd_t3,
                "jockey_runs": j_runs,
                "jockey_win_rate": j_wr,
                "jockey_top3_rate": j_t3,
                "jockey_surf_win_rate": js_wr,
                "jockey_surf_top3_rate": js_t3,
                "jockey_place_win_rate": jp_wr,
                "jockey_place_top3_rate": jp_t3,
                "jockey_r60_win": jr60_wr,
                "jockey_r60_top3": jr60_t3,
                "trainer_runs": t_runs,
                "trainer_win_rate": t_wr,
                "trainer_top3_rate": t_t3,
                "trainer_surf_win_rate": ts_wr,
                "trainer_surf_top3_rate": ts_t3,
                "jt_combo_runs": jt_runs,
                "jt_combo_win_rate": jt_wr,
                "jt_combo_top3_rate": jt_t3,
                "sire_surf_win_rate": ss_wr,
                "sire_surf_top3_rate": ss_t3,
                "sire_dist_win_rate": sd_wr,
                "sire_dist_top3_rate": sd_t3,
                "sire_heavy_win_rate": sh_wr,
                "sire_heavy_top3_rate": sh_t3,
                "bms_surf_win_rate": bs_wr,
                "bms_surf_top3_rate": bs_t3,
                "bms_dist_top3_rate": bd_t3,
            }
            rows.append(row)

        df_x = pd.DataFrame(rows)
        for col in [
            "mean_speed_idx_3", "best_speed_idx_5", "mean_race_level_3", "mean_time_diff_3",
            "mean_finish_ratio_3", "mean_last3f_diff_3", "jockey_win_rate", "jockey_r60_win",
            "trainer_win_rate", "jt_combo_top3_rate", "sire_surf_top3_rate", "horse_weight", "weight_carried",
        ]:
            df_x[f"rel_{col}"] = df_x[col] - df_x[col].mean()

        is_front = np.where(df_x["mean_pass_first_3"].notna(), (df_x["mean_pass_first_3"] <= 0.35).astype(float), np.nan)
        df_x["race_front_runner_ratio"] = float(np.nanmean(is_front)) if np.any(~np.isnan(is_front)) else np.nan

        for c in self.cat_features:
            df_x[c] = df_x[c].fillna(-1).astype(int)

        X = df_x[self.feature_cols]
        init_w = logit(np.clip(df_x["mkt_win_prob"].to_numpy(), 1e-5, 1 - 1e-5))
        init_t = logit(np.clip(df_x["mkt_top3_prob"].to_numpy(), 1e-5, 1 - 1e-5))

        lw_raw = expit(init_w + self.lgb_win.predict(X, raw_score=True))
        lt_raw = expit(init_t + self.lgb_top3.predict(X, raw_score=True))
        lw = np.clip(lw_raw / lw_raw.sum(), 1e-5, 0.99)
        lt = np.clip(lt_raw / lt_raw.sum() * 3.0, 1e-5, 0.99)

        cw_raw = self.cb_win.predict_proba(Pool(X, cat_features=self.cat_features, baseline=init_w))[:, 1]
        ct_raw = self.cb_top3.predict_proba(Pool(X, cat_features=self.cat_features, baseline=init_t))[:, 1]
        cw = np.clip(cw_raw / cw_raw.sum(), 1e-5, 0.99)
        ct = np.clip(ct_raw / ct_raw.sum() * 3.0, 1e-5, 0.99)

        p_win = self.w_lgb_win * lw + (1.0 - self.w_lgb_win) * cw
        p_win = p_win / p_win.sum()
        p_top3 = self.w_lgb_top3 * lt + (1.0 - self.w_lgb_top3) * ct
        p_top3 = np.clip(p_top3 / p_top3.sum() * 3.0, 1e-5, 0.99)

        # --- v4.1 精度強化ブロック ---
        # 1) キャリア0〜1戦のデータ不足馬は市場確率寄りへ安全に補正（誤爆防止）
        past_runs = df_x["horse_past_runs"].to_numpy(dtype=np.float64)
        low_data_mask = past_runs < 2.0
        if np.any(low_data_mask):
            p_win = np.where(low_data_mask, 0.55 * p_win + 0.45 * mkt_win_prob, p_win)
            p_top3 = np.where(low_data_mask, 0.55 * p_top3 + 0.45 * mkt_top3_prob, p_top3)

        # 2) 市場確率との極端な乖離（AIの過大・過小評価）を穏やかに抑制
        p_win = np.clip(p_win, mkt_win_prob * 0.45, mkt_win_prob * 2.20)
        p_win = p_win / p_win.sum()
        p_top3 = np.clip(p_top3, mkt_top3_prob * 0.50, np.minimum(0.98, mkt_top3_prob * 2.00))
        p_top3 = np.clip(p_top3 / p_top3.sum() * 3.0, 1e-5, 0.98)

        # 3) 複勝リアルオッズによるスマートマネー補正（8頭以上かつ全頭取得できた場合）
        place_map = _PLACE_ODDS_CACHE.get(str(race_meta.get("race_id", "")), {})
        if n >= 8 and all(int(h["horse_num"]) in place_map for h in valid_horses):
            pl_odds = np.array([place_map[int(h["horse_num"])] for h in valid_horses], dtype=np.float64)
            inv_pl = 1.0 / np.clip(pl_odds, 1.05, 300.0)
            mkt_place_top3 = np.clip(inv_pl / inv_pl.sum() * 3.0, 1e-4, 0.98)
            # 単勝人気に比べ複勝が買われている「3着内特化馬」のシグナルを15%ブレンド
            p_top3 = 0.85 * p_top3 + 0.15 * mkt_place_top3
            p_top3 = np.clip(p_top3 / p_top3.sum() * 3.0, 1e-5, 0.98)

        p_t3n = p_top3 / p_top3.sum()

        out = df_x[["horse_num", "horse_name", "jockey_name", "win_odds", "mkt_win_prob"]].copy()
        out["p_win"] = p_win
        out["p_top3"] = p_top3
        out["p_t3n"] = p_t3n
        out["win_ev"] = out["p_win"] * out["win_odds"]
        return out.sort_values("horse_num").reset_index(drop=True)

    def evaluate_sniper(
        self,
        df_pred: pd.DataFrame,
        umaren_odds_map: dict,
        wide_odds_map: dict,
        rules: dict = None,
        budget: int = 10000,
    ) -> list:
        if df_pred.empty or len(df_pred) < 5:
            return []
        rules = rules or DEFAULT_SNIPER_RULES

        hnums = df_pred["horse_num"].astype(int).to_numpy()
        win_odds = df_pred["win_odds"].to_numpy(dtype=np.float64)
        p_w = df_pred["p_win"].to_numpy(dtype=np.float64)
        p_t3n = df_pred["p_t3n"].to_numpy(dtype=np.float64)
        q_m = df_pred["mkt_win_prob"].to_numpy(dtype=np.float64)
        n = len(hnums)

        # v4.1: 補正Harville式（gamma2=0.85, gamma3=0.78）で人気馬の過大評価・中穴の過小評価を是正
        ai_u, _, _ = calc_harville(0.65 * p_w + 0.35 * p_t3n, gamma2=0.85, gamma3=0.78)
        _, ai_w, _ = calc_harville(0.30 * p_w + 0.70 * p_t3n, gamma2=0.85, gamma3=0.78)
        mk_u, mk_w, _ = calc_harville(q_m, gamma2=0.85, gamma3=0.78)

        cands_by_type = {"単勝": [], "ワイド": [], "馬連": []}
        for i in range(n):
            cands_by_type["単勝"].append((str(hnums[i]), float(p_w[i]), float(win_odds[i]), "REAL"))

        for i in range(n):
            for j in range(i + 1, n):
                combo = f"{hnums[i]}-{hnums[j]}"
                if combo in wide_odds_map and wide_odds_map[combo] > 0:
                    w_o, w_src = float(wide_odds_map[combo]), "REAL"
                else:
                    w_o, w_src = float(np.clip(0.775 / max(mk_w[i, j], 1e-6), 1.1, 300.0)), "THEORY"
                cands_by_type["ワイド"].append((combo, float(ai_w[i, j]), w_o, w_src))

                if combo in umaren_odds_map and umaren_odds_map[combo] > 0:
                    u_o, u_src = float(umaren_odds_map[combo]), "REAL"
                else:
                    u_o, u_src = float(np.clip(0.775 / max(mk_u[i, j], 1e-6), 1.1, 999.9)), "THEORY"
                cands_by_type["馬連"].append((combo, float(ai_u[i, j]), u_o, u_src))

        signals = []
        for btype, rule in rules.items():
            # v4.1: 異常オッズやパドック不調などの罠を弾くEV上限フィルター
            default_max_ev = DEFAULT_SNIPER_RULES.get(btype, {}).get("max_ev", 1.75)
            max_ev = float(rule.get("max_ev", default_max_ev))

            valid = []
            for combo, prob, odds, src in cands_by_type.get(btype, []):
                ev = prob * odds
                if rule["min_ev"] <= ev <= max_ev and rule["min_odds"] <= odds <= rule["max_odds"]:
                    valid.append((combo, prob, odds, ev, src))
            if not valid:
                continue

            valid.sort(key=lambda x: x[3], reverse=True)
            picked = valid[: int(rule["max_points"])]
            prob_sum = sum(x[1] for x in picked)
            if prob_sum < rule["min_prob_sum"]:
                continue

            odds_list = [x[2] for x in picked]
            syn_odds = 1.0 / sum(1.0 / o for o in odds_list)
            if syn_odds < 1.25:
                continue

            stakes = allocate_equal_payout(odds_list, budget=budget)
            total_cost = int(sum(stakes))
            real_ev = sum(s * o * p for s, o, p in zip(stakes, odds_list, [x[1] for x in picked])) / total_cost
            if not (rule["min_ev"] <= real_ev <= max_ev):
                continue

            odds_src = "REAL" if all(x[4] == "REAL" for x in picked) else "THEORY"
            bets = [
                {
                    "combo": x[0],
                    "prob": round(x[1], 4),
                    "odds": round(x[2], 1),
                    "ev": round(x[3], 3),
                    "stake": int(st),
                }
                for x, st in zip(picked, stakes)
            ]
            signals.append({
                "bet_type": btype,
                "bets": bets,
                "prob_sum": round(prob_sum, 4),
                "syn_odds": round(syn_odds, 2),
                "syn_ev": round(real_ev, 3),
                "total_stake": total_cost,
                "odds_source": odds_src,
            })
        return signals
