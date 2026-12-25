# ==============================================================================
# screen_prod_3strategies.py [Part 1 / 6]
# 本番用スクリーニングスクリプト（3本体制：DSC・MA25・RSI / TOPIX O2出口切替搭載版）
# ==============================================================================
import argparse
import csv
import datetime
import io
import logging
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from zoneinfo import ZoneInfo

for pkg in ("openpyxl", "xlrd", "jpholiday"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import jpholiday
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

JST = ZoneInfo("Asia/Tokyo")

CONFIG = {
    "MAX_BUDGET": 1_000_000,
    "MIN_TURNOVER_20D": 500_000_000,
    "MIN_VOL_SELLCLIMAX": 500_000,
    "MAX_DAYS_TO_COVER": 3.0,
    "MAX_KAIRI_5MA": 5.0,
    "MAX_DAILY_GAIN": 3.5,
    "MAX_DROP_30D_HIGH": -10.0,
    "MIN_RR_LIMIT": 1.35,
    "MIN_RR_DIRECT": 1.30,
    "MAX_GAP_UP_PCT": 1.5,
    "EARNINGS_WARN_DAYS": 7,
    "PANIC_ALERT_COUNT": 8,
    "PRE_PANIC_CRASH_COUNT": 15,
    "CHUNK_SIZE": 500,
    "HISTORY_PERIOD": "1y",
    "DISCORD_MAX_LEN": 1900,
    "LOG_CSV_PATH": "screening_log.csv",
    "ALLOW_DUPLICATE_SIGNALS": False,
    "ENABLE_BB": False,
    "MANUAL_EVENT_DATES": [],
}

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"
WEEKDAY_JP = ["月", "火", "水", "木", "金", "土", "日"]

def jst_now() -> datetime.datetime:
    return datetime.datetime.now(JST)

def jst_today() -> datetime.date:
    return jst_now().date()

def is_market_holiday(target_date: datetime.date) -> bool:
    if target_date.weekday() >= 5:
        return True
    if (target_date.month == 12 and target_date.day == 31) or (
        target_date.month == 1 and target_date.day <= 3
    ):
        return True
    return jpholiday.is_holiday(target_date)

def get_next_trading_day(base_date: datetime.date) -> datetime.date:
    d = base_date + datetime.timedelta(days=1)
    while is_market_holiday(d):
        d += datetime.timedelta(days=1)
    return d

def get_nth_trading_day(start_date: datetime.date, n: int) -> datetime.date:
    d = start_date
    for _ in range(n - 1):
        d = get_next_trading_day(d)
    return d

def round_to_tick(price: float, mode: str = "nearest") -> float:
    if price <= 0:
        return 0.0
    if price <= 3000:
        tick = 0.5
    elif price <= 5000:
        tick = 1.0
    elif price <= 30000:
        tick = 5.0
    elif price <= 50000:
        tick = 10.0
    else:
        tick = 50.0

    ratio = price / tick
    if mode == "floor":
        rounded = math.floor(ratio + 1e-9) * tick
    elif mode == "ceil":
        rounded = math.ceil(ratio - 1e-9) * tick
    else:
        rounded = round(ratio) * tick
    return round(rounded, 1)

def fmt_price(price: float) -> str:
    if price <= 3000 and (price % 1 != 0):
        return f"{price:,.1f}"
    return f"{price:,.0f}"

def fetch_today_market_events(target_date: datetime.date) -> tuple[list[str], bool]:
    keywords = ("FOMC", "日銀", "金融政策決定会合", "米雇用統計", "消費者物価指数", "CPI", "非農業部門雇用者数")
    detected: list[str] = []
    check_dates = [target_date, target_date + datetime.timedelta(days=1)]
    fetch_ok = False

    if target_date.isoformat() in CONFIG.get("MANUAL_EVENT_DATES", []):
        detected.append("手動指定イベント")
        fetch_ok = True

    browser_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
        "Referer": "https://" + "www." + "https://google.com",
    }

    # 1. みんかぶFX 経済指標カレンダー
    try:
        mk_url = "https://" + "fx.minkabu.jp" + "/indicators"
        res = requests.get(mk_url, headers=browser_headers, timeout=15)
        if res.status_code == 200 and len(res.text) > 1000:
            res.encoding = res.apparent_encoding
            soup = BeautifulSoup(res.text, "html.parser")
            text = soup.get_text(" ", strip=True)
            date_patterns = [
                f"{dt.month}/{dt.day}" for dt in check_dates
            ] + [
                f"{dt.month}月{dt.day}日" for dt in check_dates
            ]
            if any(pat in text for pat in date_patterns):
                fetch_ok = True
                for el in soup.find_all(["tr", "div", "section"]):
                    el_txt = el.get_text(" ", strip=True)
                    if any(pat in el_txt for pat in date_patterns) and len(el_txt) < 2000:
                        for kw in keywords:
                            if kw in el_txt:
                                detected.append(kw)
    except Exception as e:
        print(f"[Warn] みんかぶFXカレンダー取得失敗: {e}")

    # 2. バックアップ：Yahoo!ファイナンス 経済指標カレンダー
    if not fetch_ok:
        for dt in check_dates:
            try:
                yh_url = "https://" + "finance.yahoo.co.jp" + f"/fx/marketcalendar?d={dt.strftime('%Y%m%d')}"
                res = requests.get(yh_url, headers=browser_headers, timeout=15)
                if res.status_code == 200:
                    fetch_ok = True
                    text = BeautifulSoup(res.text, "html.parser").get_text(" ", strip=True)
                    for kw in keywords:
                        if kw in text:
                            detected.append(kw)
            except Exception as e:
                print(f"[Warn] Yahoo経済カレンダー取得失敗 ({dt}): {e}")

    return list(dict.fromkeys(detected)), fetch_ok

def is_major_sq_week(target_date: datetime.date) -> bool:
    if target_date.month not in (3, 6, 9, 12):
        return False
    first_day = target_date.replace(day=1)
    days_to_fri = (4 - first_day.weekday()) % 7
    second_fri = 1 + days_to_fri + 7
    return (second_fri - 2) <= target_date.day <= second_fri

def get_auto_market_regime(
    target_date: datetime.date,
    median_vol_ratio: float | None = None,
) -> dict[str, Any]:
    m, d = target_date.month, target_date.day
    reasons: list[str] = []
    max_slots = 3

    if (m == 12 and 23 <= d <= 25) or (m == 1 and 4 <= d <= 5):
        reasons.append("年末年始の薄商い・リバランス期")
        max_slots = min(max_slots, 2)
    elif m == 12 and 26 <= d <= 30:
        reasons.append("年末最終週〜大納会（超薄商い・年越し警戒）")
        max_slots = min(max_slots, 1)
    elif (m == 4 and d >= 28) or (m == 5 and d <= 6) or (m == 8 and 11 <= d <= 16):
        reasons.append("大型連休・お盆の薄商い期間")
        max_slots = min(max_slots, 2)

    if is_major_sq_week(target_date):
        reasons.append("メジャーSQ週（乱高下警戒）")
        max_slots = min(max_slots, 2)

    events, cal_ok = fetch_today_market_events(target_date)
    if events:
        reasons.append(f"重要イベント検知({','.join(events)})")
        max_slots = min(max_slots, 2)
    elif not cal_ok:
        reasons.append("指標カレンダー取得不可(要目視確認)")

    if median_vol_ratio is not None and median_vol_ratio <= 0.75:
        reasons.append(f"市場全体の出来高減少(中央値{median_vol_ratio:.2f}倍)")
        max_slots = min(max_slots, 2)

    return {
        "is_restricted": len(reasons) > 0,
        "reason": " / ".join(reasons) if reasons else "通常相場",
        "max_slots": max_slots,
    }

# ==============================================================================
# screen_prod_3strategies.py [Part 2 / 6]
# ==============================================================================
def normalize_ohlcv_df(raw_df: pd.DataFrame) -> pd.DataFrame | None:
    if raw_df is None or raw_df.empty:
        return None
    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        field_names = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        lvl0 = set(df.columns.get_level_values(0))
        lvl1 = set(df.columns.get_level_values(-1))
        if lvl0 & field_names:
            df.columns = df.columns.get_level_values(0)
        elif lvl1 & field_names:
            df.columns = df.columns.get_level_values(-1)

    df = df.loc[:, ~df.columns.duplicated()].copy()

    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in df.columns for col in required):
        return None

    for col in required:
        s = df[col]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        df[col] = pd.to_numeric(s, errors="coerce")

    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0.0)
    return df if not df.empty else None

def extract_ticker_df(data: pd.DataFrame, code: str, chunk_len: int) -> pd.DataFrame | None:
    if data is None or data.empty:
        return None
    try:
        if isinstance(data.columns, pd.MultiIndex):
            lvl0 = data.columns.get_level_values(0)
            lvl1 = data.columns.get_level_values(1)
            if code in lvl0:
                sub = data[code]
            elif code in lvl1:
                sub = data.xs(code, axis=1, level=1)
            elif chunk_len == 1:
                sub = data
            else:
                return None
        else:
            if chunk_len != 1:
                return None
            sub = data
        return normalize_ohlcv_df(sub)
    except Exception:
        return None

def get_nikkei_status() -> tuple[str, float]:
    try:
        nk = yf.download("^N225", period="3mo", progress=False)
        df = normalize_ohlcv_df(nk)
        if df is None or len(df) < 25:
            return "地合いデータ取得不可", 0.0
        close = df["Close"]
        nk_now = float(close.iloc[-1])
        nk_ma25 = float(close.rolling(25).mean().iloc[-1])
        kairi = ((nk_now - nk_ma25) / nk_ma25) * 100
        regime = "上昇トレンド" if nk_now > nk_ma25 else "調整・弱気相場"
        return f"日経平均:{nk_now:,.0f}円 (25MA比:{kairi:+.2f}% / {regime})", kairi
    except Exception as e:
        print(f"[Warn] 日経平均取得失敗: {e}")
        return "地合いデータ取得不可", 0.0

def get_topix_exit_regime() -> tuple[bool, str]:
    """TOPIX連動ETF(1306.T)の『終値 > MA5 > MA25 かつ 終値 < BB+1.5σ』(O2ルール)を判定"""
    try:
        raw = yf.download("1306.T", period="3mo", progress=False)
        df = normalize_ohlcv_df(raw)
        if df is None or len(df) < 25:
            return False, "TOPIXデータ取得不可 → 🎯 **通常出口モード（+3%指値利確 / 10日目満期）**"

        cl = df["Close"]
        c_now = float(cl.iloc[-1])
        m5_now = float(cl.rolling(5).mean().iloc[-1])
        m20_now = float(cl.rolling(20).mean().iloc[-1])
        std20_now = float(cl.rolling(20).std().iloc[-1])
        m25_now = float(cl.rolling(25).mean().iloc[-1])
        bb15_now = m20_now + std20_now * 1.5

        is_uptrend = (c_now > m5_now) and (m5_now > m25_now)
        is_not_overheated = c_now < bb15_now

        if is_uptrend and is_not_overheated:
            return (
                True,
                f"TOPIX適温上昇({c_now:,.1f} > MA5:{m5_now:,.1f} > MA25:{m25_now:,.1f} / BB+1.5σ:{bb15_now:,.1f}未満) "
                f"→ 🚀 **M4出口モード（5日目引け+0.5%未満撤退 / +2.5%超え高値-1.0%追従）**",
            )
        elif is_uptrend and not is_not_overheated:
            return (
                False,
                f"TOPIX過熱警戒({c_now:,.1f} ≧ BB+1.5σ:{bb15_now:,.1f}) "
                f"→ 🛡️ **通常出口モード（反落警戒のため+3%指値利確 / 10日目満期）**",
            )
        return (
            False,
            f"TOPIX調整/レンジ({c_now:,.1f} / MA5:{m5_now:,.1f} / MA25:{m25_now:,.1f}) "
            f"→ 🎯 **通常出口モード（+3%指値利確 / 10日目満期）**",
        )
    except Exception as e:
        print(f"[Warn] TOPIX取得失敗: {e}")
        return False, "TOPIXデータ取得不可 → 🎯 **通常出口モード（+3%指値利確 / 10日目満期）**"

def get_prime_tickers() -> dict[str, tuple[str, str]]:
    try:
        url = f"{JPX_BASE}/markets/statistics-equities/misc/01.html"
        res = requests.get(url, headers=HEADERS, timeout=25)
        res.raise_for_status()
        res.encoding = res.apparent_encoding
        soup = BeautifulSoup(res.text, "html.parser")

        xls_url = next(
            (
                a["href"] if a["href"].startswith("http") else JPX_BASE + a["href"]
                for a in soup.find_all("a", href=True)
                if "data_j" in a["href"] and a["href"].endswith((".xls", ".xlsx"))
            ),
            f"{JPX_BASE}/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xls",
        )

        xls_res = requests.get(xls_url, headers=HEADERS, timeout=25)
        xls_res.raise_for_status()
        df = pd.read_excel(io.BytesIO(xls_res.content))
        sector_col = next((c for c in df.columns if "33業種区分" in str(c)), None)

        tickers = {}
        for _, row in df.iterrows():
            vals = [str(v).strip() for v in row.values]
            if any("プライム" in v for v in vals):
                sector = str(row[sector_col]).strip() if sector_col and pd.notna(row[sector_col]) else ""
                if sector == "-":
                    sector = ""
                for i, v in enumerate(vals):
                    if len(v) == 4 and v.isdigit():
                        name = vals[i + 1] if i + 1 < len(vals) else ""
                        tickers[f"{v}.T"] = (name, sector)
                        break
        return tickers
    except Exception as e:
        print(f"[Error] 銘柄一覧取得失敗: {e}")
        return {}

def parse_margin_excel(file_url: str) -> dict[str, float]:
    res = requests.get(file_url, headers=HEADERS, timeout=25)
    res.raise_for_status()
    df = pd.read_excel(io.BytesIO(res.content), header=None)

    header_idx = next(
        (
            i
            for i, r in df.iterrows()
            if "コード" in " ".join(r.astype(str))
            and any(k in " ".join(r.astype(str)) for k in ("買残", "買い残"))
        ),
        None,
    )
    if header_idx is None:
        return {}

    row_main = df.iloc[header_idx].astype(str).str.strip().tolist()
    row_sub = (
        df.iloc[header_idx + 1].astype(str).str.strip().tolist()
        if header_idx + 1 < len(df)
        else [""] * len(row_main)
    )
    merged_cols = []
    last_main = ""
    for m_val, s_val in zip(row_main, row_sub):
        if m_val and m_val.lower() != "nan":
            last_main = m_val
        sub_clean = "" if (not s_val or s_val.lower() == "nan") else s_val
        merged_cols.append(f"{last_main}_{sub_clean}".strip("_"))

    df.columns = merged_cols
    df = df.iloc[header_idx + 1 :]

    code_col = next((c for c in df.columns if "コード" in c), None)
    exclude_words = ("前週", "前々週", "比", "増減", "売残", "売り残", "倍率")
    buy_col = next(
        (
            c
            for c in df.columns
            if ("買残" in c or "買い残" in c)
            and not any(w in c for w in exclude_words)
        ),
        None,
    )
    if not code_col or not buy_col:
        print(f"[Warn] 信用残Excelの列特定失敗: {file_url} -> cols={list(df.columns)}")
        return {}

    out = {}
    for _, r in df.iterrows():
        raw_code = re.sub(r"\.0$", "", str(r[code_col]).strip())
        if len(raw_code) == 4 and raw_code.isdigit():
            bv = pd.to_numeric(str(r[buy_col]).replace(",", ""), errors="coerce")
            if pd.notna(bv) and bv >= 0:
                out[f"{raw_code}.T"] = float(bv)
    return out

def get_margin_data() -> tuple[dict[str, float], dict[str, float]]:
    try:
        url = f"{JPX_BASE}/markets/statistics-equities/margin/04.html"
        res = requests.get(url, headers=HEADERS, timeout=25)
        res.raise_for_status()
        res.encoding = res.apparent_encoding
        soup = BeautifulSoup(res.text, "html.parser")

        all_xls = [
            a["href"] if a["href"].startswith("http") else JPX_BASE + a["href"]
            for a in soup.find_all("a", href=True)
            if a["href"].endswith((".xls", ".xlsx"))
        ]
        weekly_links = [u for u in all_xls if any(k in u.lower() for k in ("mtse", "margin", "zan"))]
        target_links = (weekly_links if len(weekly_links) >= 2 else all_xls)[:2]

        curr = parse_margin_excel(target_links[0]) if len(target_links) >= 1 else {}
        prev = parse_margin_excel(target_links[1]) if len(target_links) >= 2 else {}
        if not curr:
            print("[Warn] 当週の信用残データが0件です（買残消化フィルタはスキップされます）")
        return curr, prev
    except Exception as e:
        print(f"[Error] 信用残取得失敗: {e}")
        return {}, {}
# ==============================================================================
# screen_prod_3strategies.py [Part 3 / 6]
# ==============================================================================
def is_perfect_order(df: pd.DataFrame, reverse: bool = False) -> bool:
    if len(df) < 76:
        return False

    close = df["Close"]
    ma5 = close.rolling(5).mean()
    ma25 = close.rolling(25).mean()
    ma75 = close.rolling(75).mean()

    if not reverse:
        return bool(
            (close.iloc[-1] > ma5.iloc[-1] > ma25.iloc[-1] > ma75.iloc[-1])
            and (ma5.iloc[-1] > ma5.iloc[-2])
            and (ma25.iloc[-1] > ma25.iloc[-2])
            and (ma75.iloc[-1] > ma75.iloc[-2])
        )
    return bool(
        (close.iloc[-1] < ma5.iloc[-1] < ma25.iloc[-1] < ma75.iloc[-1])
        and (ma5.iloc[-1] < ma5.iloc[-2])
        and (ma25.iloc[-1] < ma25.iloc[-2])
        and (ma75.iloc[-1] < ma75.iloc[-2])
    )

def calc_indicators(
    df: pd.DataFrame,
    curr_buy: float | None,
    prev_buy: float | None,
) -> dict[str, Any] | None:
    if len(df) < 80:
        return None

    open_p = float(df["Open"].iloc[-1])
    high_p = float(df["High"].iloc[-1])
    close_p = float(df["Close"].iloc[-1])
    low_p = float(df["Low"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2])
    if close_p <= 0 or prev_close <= 0:
        return None

    vol = df["Volume"]
    vol_20d = float(vol.rolling(20).mean().iloc[-1])
    turnover_20d = float((df["Close"] * vol).rolling(20).mean().iloc[-1])

    if close_p * 100 > CONFIG["MAX_BUDGET"] or turnover_20d < CONFIG["MIN_TURNOVER_20D"]:
        return None

    days_to_cover = (curr_buy / vol_20d) if (curr_buy is not None and vol_20d > 0) else None
    buy_change_pct = (
        ((curr_buy - prev_buy) / prev_buy) * 100
        if (curr_buy is not None and prev_buy and prev_buy > 0)
        else None
    )

    close_s = df["Close"]
    ma5 = close_s.rolling(5).mean()
    ma20 = close_s.rolling(20).mean()
    ma25 = close_s.rolling(25).mean()
    ma75 = close_s.rolling(75).mean()
    std20 = close_s.rolling(20).std()

    bb_upper = ma20 + std20 * 2
    bb_lower = ma20 - std20 * 2
    bb_width = (bb_upper - bb_lower) / ma20.replace(0, float("nan"))

    macd = close_s.ewm(span=12, adjust=False).mean() - close_s.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()

    high_30d = float(df["High"].iloc[-30:].max())
    drop_from_30d = ((close_p - high_30d) / high_30d) * 100 if high_30d > 0 else -99.0

    delta = close_s.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))

    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - close_s.shift(1)).abs(),
            (df["Low"] - close_s.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = float(tr.rolling(14).mean().iloc[-1])
    recent_low_3d = float(df["Low"].iloc[-3:].min())

    raw_limit = close_p - (atr14 * 0.35)
    limit_buy = round_to_tick(min(max(raw_limit, close_p * 0.985), close_p * 0.994), mode="floor")
    limit_disc_pct = ((limit_buy - close_p) / close_p) * 100

    sl_support = recent_low_3d * 0.997
    sl_direct = round_to_tick(max(min(max(sl_support, close_p - atr14 * 1.5), close_p * 0.982), close_p * 0.94), mode="floor")
    sl_dsc = round_to_tick(min(max(sl_support, close_p * 0.92), close_p * 0.95), mode="floor")
    sl_limit = round_to_tick(max(min(max(sl_support, limit_buy - atr14 * 1.2), limit_buy * 0.982), limit_buy * 0.945), mode="floor")

    max_gap_open = round_to_tick(close_p * (1.0 + CONFIG["MAX_GAP_UP_PCT"] / 100.0), mode="floor")
    tp_from_limit = round_to_tick(limit_buy * 1.03, mode="ceil")
    tp_direct = round_to_tick(close_p * 1.03, mode="ceil")
    tp_dsc = round_to_tick(close_p * 1.07, mode="ceil")

    ma5_now = float(ma5.iloc[-1])
    ma5_prev = float(ma5.iloc[-2])
    ma25_now = float(ma25.iloc[-1])
    ma25_prev = float(ma25.iloc[-2])
    ma25_5d_ago = float(ma25.iloc[-6])
    ma75_now = float(ma75.iloc[-1])
    ma75_prev = float(ma75.iloc[-2])

    had_recent_gc = (ma5_now > ma25_now) and any(
        float(ma5.iloc[-1 - d]) <= float(ma25.iloc[-1 - d]) for d in range(1, 13)
    )

    bar_range = high_p - low_p
    close_pos = ((close_p - low_p) / bar_range) if bar_range > 0 else 0.5
    is_strong_bull = (close_p > open_p) and (close_pos >= 0.60)

    return {
        "open": open_p,
        "high": high_p,
        "close": close_p,
        "prev_close": prev_close,
        "daily_gain_pct": ((close_p - prev_close) / prev_close) * 100,
        "drop_from_30d": drop_from_30d,
        "low": low_p,
        "unit_cost_man": (close_p * 100) / 10000.0,
        "turnover_oku": turnover_20d / 100_000_000.0,
        "limit_buy": limit_buy,
        "limit_disc_pct": limit_disc_pct,
        "max_gap_open": max_gap_open,
        "tp_from_limit": tp_from_limit,
        "tp_direct": tp_direct,
        "tp_dsc": tp_dsc,
        "sl_direct": sl_direct,
        "sl_dsc": sl_dsc,
        "sl_limit": sl_limit,
        "vol_20d": vol_20d,
        "vol_today_ratio": float(vol.iloc[-1]) / vol_20d if vol_20d > 0 else 0.0,
        "vol_spike_3d": float(vol.iloc[-3:].max()) / vol_20d if vol_20d > 0 else 0.0,
        "buy_change_pct": buy_change_pct,
        "days_to_cover": days_to_cover,
        "ma5_now": ma5_now,
        "ma5_prev": ma5_prev,
        "ma20_now": float(ma20.iloc[-1]),
        "ma25_now": ma25_now,
        "ma25_prev": ma25_prev,
        "ma75_now": ma75_now,
        "ma75_prev": ma75_prev,
        "ma25_slope": ((ma25_now - ma25_prev) / ma25_prev) * 100 if ma25_prev > 0 else 0.0,
        "ma25_slope_5d": ((ma25_now - ma25_5d_ago) / ma25_5d_ago) * 100 if ma25_5d_ago > 0 else 0.0,
        "had_recent_gc": had_recent_gc,
        "kairi_5": ((close_p - ma5_now) / ma5_now) * 100 if ma5_now > 0 else 0.0,
        "kairi_25": ((close_p - ma25_now) / ma25_now) * 100 if ma25_now > 0 else 0.0,
        "bb_upper_now": float(bb_upper.iloc[-1]),
        "bb_lower_now": float(bb_lower.iloc[-1]),
        "bb_width_now": float(bb_width.iloc[-1]),
        "bb_width_q30": float(bb_width.rolling(60).quantile(0.30).iloc[-1]),
        "macd_now": float(macd.iloc[-1]),
        "macd_prev": float(macd.iloc[-2]),
        "macd_sig_now": float(macd_sig.iloc[-1]),
        "recent_low_3d": recent_low_3d,
        "is_rebound_bar": (close_p > open_p) or ((close_p - low_p) > (high_p - close_p)),
        "is_strong_bull": is_strong_bull,
        "rsi_now": float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else 50.0,
        "rsi_prev": float(rsi.iloc[-2]) if pd.notna(rsi.iloc[-2]) else 50.0,
    }
# ==============================================================================
# screen_prod_3strategies.py [Part 4 / 6]
# ==============================================================================
def format_trade_guide(
    ind: dict[str, Any],
    mode: str = "direct",
    is_m4_mode: bool = False,
) -> tuple[str, float, float]:
    cl = ind["close"]

    if mode == "limit":
        entry = ind["limit_buy"]
        disc = ind["limit_disc_pct"]
        tp = ind["tp_from_limit"]
        sl = ind["sl_limit"]
        denom = max(entry - sl, 0.01)
        sl_pct = ((sl - entry) / entry) * 100
        rr = (tp - entry) / denom
        if is_m4_mode:
            cut5_p = round_to_tick(entry * 1.005, mode="ceil")
            trail_p = round_to_tick(entry * 1.025, mode="ceil")
            return f"\n　┗ 指値({disc:.1f}%):{fmt_price(entry)} / 追従開始(+2.5%):{fmt_price(trail_p)} / 5日撤退:{fmt_price(cut5_p)} / 損切:{fmt_price(sl)}({sl_pct:.1f}%,RR:{rr:.2f})", rr, sl
        return f"\n　┗ 指値({disc:.1f}%):{fmt_price(entry)} / 利確:{fmt_price(tp)} / 損切:{fmt_price(sl)}({sl_pct:.1f}%,RR:{rr:.2f})", rr, sl
    elif mode == "dsc":
        tp = ind["tp_dsc"]
        sl = ind["sl_dsc"]
        denom = max(cl - sl, 0.01)
        sl_pct = ((sl - cl) / cl) * 100
        rr = (tp - cl) / denom
        if is_m4_mode:
            cut5_p = round_to_tick(cl * 1.005, mode="ceil")
            return f"\n　┗ 成行(上限{fmt_price(ind['max_gap_open'])}) / 追従開始(+7%):{fmt_price(tp)} / 5日撤退:{fmt_price(cut5_p)} / 深め損切:{fmt_price(sl)}({sl_pct:.1f}%,RR:{rr:.2f})", rr, sl
        return f"\n　┗ 成行(上限{fmt_price(ind['max_gap_open'])}) / +7%利確:{fmt_price(tp)} / 深め損切:{fmt_price(sl)}({sl_pct:.1f}%,RR:{rr:.2f})", rr, sl
    else:
        tp = ind["tp_direct"]
        sl = ind["sl_direct"]
        denom = max(cl - sl, 0.01)
        sl_pct = ((sl - cl) / cl) * 100
        rr = (tp - cl) / denom
        if is_m4_mode:
            cut5_p = round_to_tick(cl * 1.005, mode="ceil")
            trail_p = round_to_tick(cl * 1.025, mode="ceil")
            return f"\n　┗ 成行(上限{fmt_price(ind['max_gap_open'])}) / 追従開始(+2.5%):{fmt_price(trail_p)} / 5日撤退:{fmt_price(cut5_p)} / 損切:{fmt_price(sl)}({sl_pct:.1f}%,RR:{rr:.2f})", rr, sl
        return f"\n　┗ 成行(上限{fmt_price(ind['max_gap_open'])}) / +3%利確:{fmt_price(tp)} / 損切:{fmt_price(sl)}({sl_pct:.1f}%,RR:{rr:.2f})", rr, sl

def check_deep_sell_climax(
    df: pd.DataFrame,
    ind: dict[str, Any],
    label: str,
    tag: str,
    results: dict[str, list[dict[str, Any]]],
    market_stats: dict[str, Any],
    is_m4_mode: bool = False,
) -> bool:
    if not (
        ind["vol_20d"] >= CONFIG["MIN_VOL_SELLCLIMAX"]
        and is_perfect_order(df, reverse=True)
        and ind["low"] <= ind["bb_lower_now"]
        and ind["vol_spike_3d"] >= 1.8
        and ind["is_rebound_bar"]
        and ind["ma25_slope"] <= -0.5
        and ind["kairi_25"] <= -15.0
    ):
        return False

    market_stats["raw_dsc_count"] += 1

    dtc = ind["days_to_cover"]
    if dtc is not None:
        is_light = dtc <= CONFIG["MAX_DAYS_TO_COVER"]
        is_washed_out = (dtc <= 5.0) and (ind["vol_spike_3d"] >= 2.5)
        if not (is_light or is_washed_out):
            return False

    b_chg = ind["buy_change_pct"]
    m_info = f" / 買残{b_chg:.1f}%" if b_chg is not None else ""
    cl = ind["close"]
    kairi = ind["kairi_25"]
    slope = ind["ma25_slope"]

    guide, rr, sl = format_trade_guide(ind, "dsc", is_m4_mode=is_m4_mode)
    ind_copy = dict(ind)
    ind_copy["used_sl"] = sl
    text = f"・{label}：{fmt_price(cl)}円({ind['unit_cost_man']:.1f}万/代{ind['turnover_oku']:.0f}億) (乖離{kairi:.1f}% / 傾き{slope:.2f}%{m_info}){tag}{guide}"
    results["dsc"].append({"sort": kairi, "code": ind["code"], "text": text, "ind": ind_copy, "sub_tags": []})
    return True

def check_core_pullback_strategies(
    ind: dict[str, Any],
    label: str,
    tag: str,
    vol_sort: float,
    results: dict[str, list[dict[str, Any]]],
    is_m4_mode: bool = False,
) -> None:
    cl = ind["close"]
    min_rr_limit = CONFIG["MIN_RR_LIMIT"]
    min_rr_direct = CONFIG["MIN_RR_DIRECT"]
    matched: list[tuple[str, dict[str, Any]]] = []

    ma25 = ind["ma25_now"]
    if (
        ind["had_recent_gc"]
        and ind["macd_now"] > 0
        and ind["macd_now"] >= ind["macd_prev"]
        and ind["low"] < ma25
        and cl >= ma25
        and ind["is_strong_bull"]
        and ind["is_rebound_bar"]
        and ind["ma25_slope_5d"] >= -0.1
        and ma25 > ind["ma75_now"]
    ):
        guide, rr, sl = format_trade_guide(ind, "limit", is_m4_mode=is_m4_mode)
        if rr >= min_rr_limit:
            ind_copy = dict(ind)
            ind_copy["used_sl"] = sl
            text = f"・{label}：{fmt_price(cl)}円({ind['unit_cost_man']:.1f}万/代{ind['turnover_oku']:.0f}億) (MA25:{fmt_price(ma25)}){tag}{guide}"
            matched.append(("ma25", {"sort": vol_sort, "code": ind["code"], "text": text, "ind": ind_copy, "sub_tags": []}))

    if (
        ind["ma75_now"] > ind["ma75_prev"]
        and ind["ma25_now"] > ind["ma75_now"]
        and ind["rsi_prev"] <= 42.0
        and ind["rsi_now"] > ind["rsi_prev"]
        and ind["drop_from_30d"] >= CONFIG["MAX_DROP_30D_HIGH"]
        and cl > ind["open"]
        and ind["is_rebound_bar"]
    ):
        guide, rr, sl = format_trade_guide(ind, "direct", is_m4_mode=is_m4_mode)
        if rr >= min_rr_direct:
            ind_copy = dict(ind)
            ind_copy["used_sl"] = sl
            text = f"・{label}：{fmt_price(cl)}円({ind['unit_cost_man']:.1f}万/代{ind['turnover_oku']:.0f}億) (RSI:{ind['rsi_prev']:.1f}→{ind['rsi_now']:.1f}){tag}{guide}"
            matched.append(("rsi", {"sort": vol_sort, "code": ind["code"], "text": text, "ind": ind_copy, "sub_tags": []}))

    if (
        CONFIG.get("ENABLE_BB", False)
        and pd.notna(ind["bb_width_q30"])
        and ind["bb_width_now"] <= ind["bb_width_q30"]
        and ind["macd_now"] > ind["macd_sig_now"]
        and ind["macd_now"] > ind["macd_prev"]
        and 45.0 <= ind["rsi_now"] <= 65.0
        and ind["ma25_now"] >= ind["ma25_prev"] * 0.998
        and cl > ind["ma20_now"]
        and ind["vol_today_ratio"] >= 1.2
        and cl > ind["open"]
    ):
        guide, rr, sl = format_trade_guide(ind, "limit", is_m4_mode=is_m4_mode)
        if rr >= min_rr_limit:
            ind_copy = dict(ind)
            ind_copy["used_sl"] = sl
            text = f"・{label}：{fmt_price(cl)}円({ind['unit_cost_man']:.1f}万/代{ind['turnover_oku']:.0f}億) (RSI:{ind['rsi_now']:.1f}){tag}{guide}"
            matched.append(("bb", {"sort": vol_sort, "code": ind["code"], "text": text, "ind": ind_copy, "sub_tags": []}))

# ==============================================================================
# screen_prod_3strategies.py [Part 4 / 6]
# ==============================================================================
def format_trade_guide(
    ind: dict[str, Any],
    mode: str = "direct",
    is_m4_mode: bool = False,
) -> tuple[str, float, float]:
    cl = ind["close"]

    if mode == "limit":
        entry = ind["limit_buy"]
        disc = ind["limit_disc_pct"]
        tp = ind["tp_from_limit"]
        sl = ind["sl_limit"]
        denom = max(entry - sl, 0.01)
        sl_pct = ((sl - entry) / entry) * 100
        rr = (tp - entry) / denom
        if is_m4_mode:
            cut5_p = round_to_tick(entry * 1.005, mode="ceil")
            trail_p = round_to_tick(entry * 1.025, mode="ceil")
            trail_sl = round_to_tick(trail_p * 0.990, mode="floor")
            return (
                f"\n　┗ 指値({disc:.1f}%):{fmt_price(entry)} / 🔔アラート:{fmt_price(trail_p)}(鳴ったら逆指値{fmt_price(trail_sl)}へ) / "
                f"5日撤退:{fmt_price(cut5_p)} / 損切:{fmt_price(sl)}({sl_pct:.1f}%,RR:{rr:.2f})",
                rr,
                sl,
            )
        return f"\n　┗ 指値({disc:.1f}%):{fmt_price(entry)} / 🎯指値利確:{fmt_price(tp)} / 損切:{fmt_price(sl)}({sl_pct:.1f}%,RR:{rr:.2f})", rr, sl
    elif mode == "dsc":
        tp = ind["tp_dsc"]
        sl = ind["sl_dsc"]
        denom = max(cl - sl, 0.01)
        sl_pct = ((sl - cl) / cl) * 100
        rr = (tp - cl) / denom
        if is_m4_mode:
            cut5_p = round_to_tick(cl * 1.005, mode="ceil")
            trail_sl = round_to_tick(tp * 0.990, mode="floor")
            return (
                f"\n　┗ 成行(上限{fmt_price(ind['max_gap_open'])}) / 🔔アラート:{fmt_price(tp)}(鳴ったら逆指値{fmt_price(trail_sl)}へ) / "
                f"5日撤退:{fmt_price(cut5_p)} / 深め損切:{fmt_price(sl)}({sl_pct:.1f}%,RR:{rr:.2f})",
                rr,
                sl,
            )
        return f"\n　┗ 成行(上限{fmt_price(ind['max_gap_open'])}) / 🎯+7%指値利確:{fmt_price(tp)} / 深め損切:{fmt_price(sl)}({sl_pct:.1f}%,RR:{rr:.2f})", rr, sl
    else:
        tp = ind["tp_direct"]
        sl = ind["sl_direct"]
        denom = max(cl - sl, 0.01)
        sl_pct = ((sl - cl) / cl) * 100
        rr = (tp - cl) / denom
        if is_m4_mode:
            cut5_p = round_to_tick(cl * 1.005, mode="ceil")
            trail_p = round_to_tick(cl * 1.025, mode="ceil")
            trail_sl = round_to_tick(trail_p * 0.990, mode="floor")
            return (
                f"\n　┗ 成行(上限{fmt_price(ind['max_gap_open'])}) / 🔔アラート:{fmt_price(trail_p)}(鳴ったら逆指値{fmt_price(trail_sl)}へ) / "
                f"5日撤退:{fmt_price(cut5_p)} / 損切:{fmt_price(sl)}({sl_pct:.1f}%,RR:{rr:.2f})",
                rr,
                sl,
            )
        return f"\n　┗ 成行(上限{fmt_price(ind['max_gap_open'])}) / 🎯+3%指値利確:{fmt_price(tp)} / 損切:{fmt_price(sl)}({sl_pct:.1f}%,RR:{rr:.2f})", rr, sl

def check_deep_sell_climax(
    df: pd.DataFrame,
    ind: dict[str, Any],
    label: str,
    tag: str,
    results: dict[str, list[dict[str, Any]]],
    market_stats: dict[str, Any],
    is_m4_mode: bool = False,
) -> bool:
    if not (
        ind["vol_20d"] >= CONFIG["MIN_VOL_SELLCLIMAX"]
        and is_perfect_order(df, reverse=True)
        and ind["low"] <= ind["bb_lower_now"]
        and ind["vol_spike_3d"] >= 1.8
        and ind["is_rebound_bar"]
        and ind["ma25_slope"] <= -0.5
        and ind["kairi_25"] <= -15.0
    ):
        return False

    market_stats["raw_dsc_count"] += 1

    dtc = ind["days_to_cover"]
    if dtc is not None:
        is_light = dtc <= CONFIG["MAX_DAYS_TO_COVER"]
        is_washed_out = (dtc <= 5.0) and (ind["vol_spike_3d"] >= 2.5)
        if not (is_light or is_washed_out):
            return False

    b_chg = ind["buy_change_pct"]
    m_info = f" / 買残{b_chg:.1f}%" if b_chg is not None else ""
    cl = ind["close"]
    kairi = ind["kairi_25"]
    slope = ind["ma25_slope"]

    guide, rr, sl = format_trade_guide(ind, "dsc", is_m4_mode=is_m4_mode)
    ind_copy = dict(ind)
    ind_copy["used_sl"] = sl
    text = f"・{label}：{fmt_price(cl)}円({ind['unit_cost_man']:.1f}万/代{ind['turnover_oku']:.0f}億) (乖離{kairi:.1f}% / 傾き{slope:.2f}%{m_info}){tag}{guide}"
    results["dsc"].append({"sort": kairi, "code": ind["code"], "text": text, "ind": ind_copy, "sub_tags": []})
    return True

def check_core_pullback_strategies(
    ind: dict[str, Any],
    label: str,
    tag: str,
    vol_sort: float,
    results: dict[str, list[dict[str, Any]]],
    is_m4_mode: bool = False,
) -> None:
    cl = ind["close"]
    min_rr_limit = CONFIG["MIN_RR_LIMIT"]
    min_rr_direct = CONFIG["MIN_RR_DIRECT"]
    matched: list[tuple[str, dict[str, Any]]] = []

    ma25 = ind["ma25_now"]
    if (
        ind["had_recent_gc"]
        and ind["macd_now"] > 0
        and ind["macd_now"] >= ind["macd_prev"]
        and ind["low"] < ma25
        and cl >= ma25
        and ind["is_strong_bull"]
        and ind["is_rebound_bar"]
        and ind["ma25_slope_5d"] >= -0.1
        and ma25 > ind["ma75_now"]
    ):
        guide, rr, sl = format_trade_guide(ind, "limit", is_m4_mode=is_m4_mode)
        if rr >= min_rr_limit:
            ind_copy = dict(ind)
            ind_copy["used_sl"] = sl
            text = f"・{label}：{fmt_price(cl)}円({ind['unit_cost_man']:.1f}万/代{ind['turnover_oku']:.0f}億) (MA25:{fmt_price(ma25)}){tag}{guide}"
            matched.append(("ma25", {"sort": vol_sort, "code": ind["code"], "text": text, "ind": ind_copy, "sub_tags": []}))

    if (
        ind["ma75_now"] > ind["ma75_prev"]
        and ind["ma25_now"] > ind["ma75_now"]
        and ind["rsi_prev"] <= 42.0
        and ind["rsi_now"] > ind["rsi_prev"]
        and ind["drop_from_30d"] >= CONFIG["MAX_DROP_30D_HIGH"]
        and cl > ind["open"]
        and ind["is_rebound_bar"]
    ):
        guide, rr, sl = format_trade_guide(ind, "direct", is_m4_mode=is_m4_mode)
        if rr >= min_rr_direct:
            ind_copy = dict(ind)
            ind_copy["used_sl"] = sl
            text = f"・{label}：{fmt_price(cl)}円({ind['unit_cost_man']:.1f}万/代{ind['turnover_oku']:.0f}億) (RSI:{ind['rsi_prev']:.1f}→{ind['rsi_now']:.1f}){tag}{guide}"
            matched.append(("rsi", {"sort": vol_sort, "code": ind["code"], "text": text, "ind": ind_copy, "sub_tags": []}))

    if (
        CONFIG.get("ENABLE_BB", False)
        and pd.notna(ind["bb_width_q30"])
        and ind["bb_width_now"] <= ind["bb_width_q30"]
        and ind["macd_now"] > ind["macd_sig_now"]
        and ind["macd_now"] > ind["macd_prev"]
        and 45.0 <= ind["rsi_now"] <= 65.0
        and ind["ma25_now"] >= ind["ma25_prev"] * 0.998
        and cl > ind["ma20_now"]
        and ind["vol_today_ratio"] >= 1.2
        and cl > ind["open"]
    ):
        guide, rr, sl = format_trade_guide(ind, "limit", is_m4_mode=is_m4_mode)
        if rr >= min_rr_limit:
            ind_copy = dict(ind)
            ind_copy["used_sl"] = sl
            text = f"・{label}：{fmt_price(cl)}円({ind['unit_cost_man']:.1f}万/代{ind['turnover_oku']:.0f}億) (RSI:{ind['rsi_now']:.1f}){tag}{guide}"
            matched.append(("bb", {"sort": vol_sort, "code": ind["code"], "text": text, "ind": ind_copy, "sub_tags": []}))

    if not matched:
        return

    if CONFIG["ALLOW_DUPLICATE_SIGNALS"]:
        for key, item in matched:
            results[key].append(item)
    else:
        short_names = {"ma25": "MA25", "rsi": "RSI", "bb": "BB"}
        top_key, top_item = matched[0]
        if len(matched) > 1:
            top_item["sub_tags"] = [short_names[k] for k, _ in matched[1:]]
        results[top_key].append(top_item)

def analyze_stock(
    code: str,
    name_sector: tuple[str, str],
    df: pd.DataFrame,
    curr_m: dict[str, float],
    prev_m: dict[str, float],
    results: dict[str, list[dict[str, Any]]],
    market_stats: dict[str, Any],
    is_m4_mode: bool = False,
) -> None:
    ind = calc_indicators(df, curr_m.get(code), prev_m.get(code))
    if ind is None:
        return

    market_stats["valid_count"] += 1
    market_stats.setdefault("vol_ratios", []).append(ind["vol_today_ratio"])

    if is_perfect_order(df, reverse=True):
        market_stats["rpo_count"] += 1
        if ind["kairi_25"] <= -7.0 and ind["vol_20d"] >= CONFIG["MIN_VOL_SELLCLIMAX"]:
            market_stats["pre_panic_count"] += 1

    name, sector = name_sector
    short_code = code.replace(".T", "")
    ind["code"] = short_code
    ind["name"] = name
    ind["sector"] = sector

    sec_tag = f"[{sector}]" if sector else ""
    label = f"{name}({short_code}){sec_tag}"
    dtc = ind["days_to_cover"]
    vol_r = ind["vol_today_ratio"]
    dtc_str = f"消化{dtc:.1f}日/" if dtc is not None else ""
    tag = f" [{dtc_str}出来高{vol_r:.1f}倍]"
    vol_sort = -vol_r

    hit_dsc = check_deep_sell_climax(df, ind, label, tag, results, market_stats, is_m4_mode=is_m4_mode)
    if hit_dsc and not CONFIG["ALLOW_DUPLICATE_SIGNALS"]:
        return

    if ind["kairi_5"] >= CONFIG["MAX_KAIRI_5MA"] or ind["daily_gain_pct"] >= CONFIG["MAX_DAILY_GAIN"]:
        return

    if dtc is not None and dtc > CONFIG["MAX_DAYS_TO_COVER"]:
        return

    check_core_pullback_strategies(ind, label, tag, vol_sort, results, is_m4_mode=is_m4_mode)


# ==============================================================================
# screen_prod_3strategies.py [Part 5 / 6]
# ==============================================================================
def fetch_earnings_warning(short_code: str, base_date: datetime.date) -> str:
    try:
        t = yf.Ticker(f"{short_code}.T")
        cal = t.calendar
        if cal is None:
            return ""

        dates: list[Any] = []
        if isinstance(cal, dict):
            raw_d = cal.get("Earnings Date")
            if isinstance(raw_d, (list, tuple, pd.Series, np.ndarray)):
                dates = list(raw_d)
            elif raw_d is not None:
                dates = [raw_d]
        elif isinstance(cal, pd.DataFrame) and not cal.empty:
            if "Earnings Date" in cal.index:
                dates = list(cal.loc["Earnings Date"].dropna().values)
            elif "Earnings Date" in cal.columns:
                dates = list(cal["Earnings Date"].dropna().values)

        if not dates:
            return ""

        next_ed = dates[0]
        if isinstance(next_ed, pd.Timestamp):
            next_ed = next_ed.date()
        elif isinstance(next_ed, datetime.datetime):
            next_ed = next_ed.date()
        elif isinstance(next_ed, str):
            next_ed = datetime.date.fromisoformat(next_ed[:10])

        if not isinstance(next_ed, datetime.date):
            return ""

        diff = (next_ed - base_date).days
        if 0 <= diff <= CONFIG["EARNINGS_WARN_DAYS"]:
            return f" ⚠️決算({next_ed.month}/{next_ed.day})"
        return ""
    except Exception:
        return ""

def enrich_and_save_csv(
    results: dict[str, list[dict[str, Any]]],
    base_date: datetime.date,
    entry_date: datetime.date,
    exit_10d_date: datetime.date,
    is_m4_mode: bool = False,
    dry_run: bool = False,
) -> dict[str, str]:
    unique_codes = {
        item["code"]
        for items in results.values()
        for item in items
    }

    earnings_map: dict[str, str] = {}
    if unique_codes:
        with ThreadPoolExecutor(max_workers=2) as ex:
            futures = {c: ex.submit(fetch_earnings_warning, c, base_date) for c in unique_codes}
            for c, fut in futures.items():
                earnings_map[c] = fut.result()

    today_str = base_date.isoformat()
    now_time_str = jst_now().strftime("%H:%M:%S")
    csv_path = CONFIG["LOG_CSV_PATH"]
    file_exists = os.path.exists(csv_path)

    existing_keys: set[tuple[str, str, str]] = set()
    if file_exists and not dry_run:
        try:
            with open(csv_path, "r", encoding="utf-8-sig") as rf:
                reader = csv.DictReader(rf)
                for row in reader:
                    d_val = row.get("日付") or row.get("抽出日") or ""
                    s_val = row.get("戦略") or ""
                    c_val = row.get("コード") or ""
                    if d_val and s_val and c_val:
                        existing_keys.add((d_val, s_val, c_val))
        except Exception as e:
            print(f"[Warn] 既存CSV読み込みエラー: {e}")

    strategy_names = {
        "dsc": "ディープセリクラ(成行)",
        "ma25": "新MA25押し目(指値)",
        "rsi": "RSI押し目(成行)",
        "bb": "BBスクイーズ(指値)",
    }

    exit_mode_label = "M4(5日撤退+2.5%追従)" if is_m4_mode else "通常(+3%指値)"
    rows_to_write: list[list[Any]] = []
    for key, items in results.items():
        strat_label = strategy_names.get(key, key)
        for item in items:
            c = item["code"]
            ind = item["ind"]
            warn = earnings_map.get(c, "")
            sub_tags = item.get("sub_tags", [])
            sub_str = f" [+{','.join(sub_tags)}]" if sub_tags else ""
            url = "https://" + "kabutan.jp" + "/stock/chart?code=" + str(c)
            item["final_line"] = f"{item['text']}{sub_str}{warn} | {url}"

            if key in ("ma25", "bb"):
                entry_val = ind["limit_buy"]
                tp_val = ind["tp_from_limit"]
            elif key == "dsc":
                entry_val = ind["close"]
                tp_val = ind["tp_dsc"]
            else:
                entry_val = ind["close"]
                tp_val = ind["tp_direct"]

            if (today_str, strat_label, c) not in existing_keys:
                rows_to_write.append([
                    today_str,
                    now_time_str,
                    entry_date.isoformat(),
                    exit_10d_date.isoformat(),
                    strat_label,
                    ",".join(sub_tags),
                    c,
                    ind["name"],
                    ind["sector"],
                    fmt_price(ind["close"]),
                    fmt_price(entry_val),
                    fmt_price(tp_val),
                    fmt_price(ind.get("used_sl", ind["sl_direct"])),
                    round(ind["days_to_cover"], 2) if ind["days_to_cover"] is not None else "",
                    round(ind["vol_today_ratio"], 2),
                    f"{warn.strip()} [{exit_mode_label}]".strip(),
                ])

    if not dry_run and rows_to_write:
        with open(csv_path, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "抽出日", "実行時刻", "エントリー予定日", "10営業日目(強制決済)",
                    "戦略", "重複シグナル", "コード", "銘柄名", "業種",
                    "終値", "注文目安", "利確目安", "損切目安",
                    "買残消化日数", "出来高倍率", "決算警告"
                ])
            writer.writerows(rows_to_write)

    return earnings_map
# ==============================================================================
# screen_prod_3strategies.py [Part 6 / 6]
# ==============================================================================
def format_section(title: str, items: list[dict[str, Any]], limit: int = 15) -> str:
    sorted_items = sorted(items, key=lambda x: x["sort"])[:limit]
    if not sorted_items:
        return f"{title}（0件）\n・該当なし"
    lines = [x["final_line"] for x in sorted_items]
    extra = f"\n…ほか {len(items) - limit}件（CSV参照）" if len(items) > limit else ""
    return f"{title}（{len(items)}件）\n" + "\n".join(lines) + extra

def post_discord_with_retry(content: str) -> None:
    if not content.strip():
        return
    for attempt in range(3):
        try:
            res = requests.post(WEBHOOK_URL, json={"content": content}, timeout=15)
            if res.status_code == 429:
                retry_after = float(res.json().get("retry_after", 2.0))
                time.sleep(retry_after + 0.5)
                continue
            res.raise_for_status()
            time.sleep(0.6)
            return
        except Exception as e:
            print(f"[Warn] Discord送信リトライ({attempt+1}/3): {e}")
            time.sleep(1.5)

def send_discord_chunks(messages: list[str], dry_run: bool = False) -> None:
    if dry_run or not WEBHOOK_URL:
        mode_lbl = "DRY-RUNモード" if dry_run else "Discord未設定"
        print(f"\n--- [{mode_lbl}のためコンソール出力] ---")
        for m in messages:
            print(m)
            print("-" * 50)
        return

    buf = ""
    for block in messages:
        if len(buf) + len(block) + 2 > CONFIG["DISCORD_MAX_LEN"]:
            if buf:
                post_discord_with_retry(buf)
                buf = ""
        if len(block) > CONFIG["DISCORD_MAX_LEN"]:
            for line in block.splitlines():
                if len(buf) + len(line) + 1 > CONFIG["DISCORD_MAX_LEN"]:
                    post_discord_with_retry(buf)
                    buf = ""
                buf += (line + "\n")
        else:
            buf += (block + "\n\n")
    if buf.strip():
        post_discord_with_retry(buf.strip())

def main() -> None:
    parser = argparse.ArgumentParser(description="日本株スイングスクリーニング（3本体制・TOPIX O2出口切替搭載）")
    parser.add_argument("--dry-run", action="store_true", help="Discord送信・CSV保存を行わずコンソール出力のみ行う")
    args = parser.parse_args()

    today = jst_today()
    if not args.dry_run and is_market_holiday(today):
        print(f"{today} は休場日のためスキップします。")
        return

    next_td = get_next_trading_day(today)
    exit_5d = get_nth_trading_day(next_td, 5)
    exit_10d = get_nth_trading_day(next_td, 10)
    nk_status, _ = get_nikkei_status()
    is_m4_mode, topix_exit_status = get_topix_exit_regime()
    tickers = get_prime_tickers()
    if not tickers:
        print("銘柄一覧が取得できませんでした。")
        return

    curr_m, prev_m = get_margin_data()
    codes = list(tickers.keys())

    results: dict[str, list[dict[str, Any]]] = {
        "dsc": [],
        "ma25": [],
        "rsi": [],
        "bb": [],
    }
    market_stats: dict[str, Any] = {
        "valid_count": 0,
        "error_count": 0,
        "rpo_count": 0,
        "pre_panic_count": 0,
        "raw_dsc_count": 0,
        "vol_ratios": [],
    }

    for i in range(0, len(codes), CONFIG["CHUNK_SIZE"]):
        chunk = codes[i : i + CONFIG["CHUNK_SIZE"]]
        try:
            data = yf.download(
                chunk,
                period=CONFIG["HISTORY_PERIOD"],
                interval="1d",
                group_by="ticker",
                threads=True,
                progress=False,
            )
            if data is None or data.empty:
                market_stats["error_count"] += len(chunk)
                continue
            for code in chunk:
                try:
                    df = extract_ticker_df(data, code, len(chunk))
                    if df is None:
                        market_stats["error_count"] += 1
                        continue
                    analyze_stock(code, tickers[code], df, curr_m, prev_m, results, market_stats, is_m4_mode=is_m4_mode)
                except Exception as e:
                    market_stats["error_count"] += 1
                    if market_stats["error_count"] <= 5:
                        print(f"[Warn] 個別銘柄解析エラー ({code}): {e}")
        except Exception as e:
            market_stats["error_count"] += len(chunk)
            print(f"[Warn] データ取得チャンクエラー: {e}")
        time.sleep(0.5)

    vol_ratios = market_stats.get("vol_ratios", [])
    median_vr = float(np.median(vol_ratios)) if vol_ratios else None
    regime = get_auto_market_regime(next_td, median_vr)

    enrich_and_save_csv(results, today, next_td, exit_10d, is_m4_mode=is_m4_mode, dry_run=args.dry_run)

    raw_dsc = market_stats["raw_dsc_count"]
    pre_panic = market_stats["pre_panic_count"]
    rpo_cnt = market_stats["rpo_count"]
    valid_cnt = max(market_stats["valid_count"], 1)
    err_cnt = market_stats["error_count"]
    rpo_pct = (rpo_cnt / valid_cnt) * 100

    deadline_line = (
        f"・📅 **手仕舞い期限**：**5日目引け(+0.5%未満撤退): {exit_5d.month}/{exit_5d.day}({WEEKDAY_JP[exit_5d.weekday()]})** / 最終期限(10日目引け): **{exit_10d.month}/{exit_10d.day}({WEEKDAY_JP[exit_10d.weekday()]})**"
        if is_m4_mode
        else f"・📅 **手仕舞い期限（10営業日目引け）**：**{exit_10d.month}/{exit_10d.day}({WEEKDAY_JP[exit_10d.weekday()]})**"
    )

    header_lines = [
        f"📊 **【日本株スクリーニング｜3本体制】{next_td.month}/{next_td.day}({WEEKDAY_JP[next_td.weekday()]}) 発注用**",
        deadline_line,
        f"・{nk_status}",
        f"・{topix_exit_status}",
        f"・逆PO比率：{rpo_pct:.1f}% ({rpo_cnt}/{valid_cnt}銘柄 / 取得除外:{err_cnt}件) / 暴落予兆：{pre_panic}件 / セリクラ発生：{raw_dsc}件",
    ]

    if regime["is_restricted"]:
        header_lines.append(f"⚠️ **取引制限モード発動中**：{regime['reason']} → **推奨最大保有枠：{regime['max_slots']}枠**")
    else:
        header_lines.append(f"✅ **通常相場モード**：推奨最大保有枠 **{regime['max_slots']}枠**（優先順位：①DSC ＞ ②MA25 ＞ ③RSI）")

    if raw_dsc >= CONFIG["PANIC_ALERT_COUNT"]:
        header_lines.append(f"🚨 **【パニック暴落アラート】セリクラ{raw_dsc}件発生！①DSCの逆張りチャンス到来**")
    elif pre_panic >= CONFIG["PRE_PANIC_CRASH_COUNT"]:
        header_lines.append(f"🛑 **【暴落予兆ガード発動】予兆{pre_panic}件検知！②MA25・③RSIの新規エントリーは見送り推奨**")

    blocks = ["\n".join(header_lines)]
    blocks.append(format_section("① ディープセリクラ（成行）", results["dsc"]))

    if pre_panic >= CONFIG["PRE_PANIC_CRASH_COUNT"]:
        blocks.append("② 新MA25押し目（指値）：暴落予兆ガード発動中のため見送り")
        blocks.append("③ RSI押し目（成行）：暴落予兆ガード発動中のため見送り")
    else:
        blocks.append(format_section("② 新MA25押し目（指値）", results["ma25"]))
        blocks.append(format_section("③ RSI押し目（成行）", results["rsi"]))

    send_discord_chunks(blocks, dry_run=args.dry_run)
    print(f"[{today}] スクリーニング完了（有効:{market_stats['valid_count']} / 除外:{err_cnt} / DSC:{len(results['dsc'])} / MA25:{len(results['ma25'])} / RSI:{len(results['rsi'])} / M4モード:{is_m4_mode}）")

if __name__ == "__main__":
    main()
