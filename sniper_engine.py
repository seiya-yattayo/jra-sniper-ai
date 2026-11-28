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
    "ワイド": {"min_ev": 1.05, "min_prob_sum": 0.25, "min_odds": 2.0, "max_odds": 15.0, "max_points": 2},
    "単勝":   {"min_ev": 1.00, "min_prob_sum": 0.10, "min_odds": 2.0, "max_odds": 20.0, "max_points": 2},
    "馬連":   {"min_ev": 1.00, "min_prob_sum": 0.15, "min_odds": 3.0, "max_odds": 35.0, "max_points": 2},
}

_SESSION = cffi_requests.Session(impersonate="chrome")
_HEADERS = {
    "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
    "Referer": "https://race.netkeiba.com/",
}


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


def calc_harville(probs):
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 0.99)
    p = p / p.sum()
    n = len(p)
    if n < 3:
        return np.zeros((n, n)), np.zeros((n, n)), np.clip(p * 3.0, 1e-4, 0.99)
    denom1 = np.where((1.0 - p) > 1e-9, 1.0 - p, 1.0)
    P2 = (p[:, None] * p[None, :]) / denom1[:, None]
    np.fill_diagonal(P2, 0.0)
    umaren_mat = P2 + P2.T
    rem = 1.0 - p[:, None] - p[None, :]
    denom2 = np.where(rem > 1e-9, rem, 1.0)
    P3 = (P2[:, :, None] * p[None, None, :]) / denom2[:, :, None]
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
            "race
