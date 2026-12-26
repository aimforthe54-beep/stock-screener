# ==============================================================================
# screen.py [Part 1 / 12]
# 本番用スクリーニングスクリプト（新6本体制・Yahoo信用残前週比・優先発注表画像版）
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

for pkg in ("openpyxl", "xlrd", "jpholiday", "matplotlib", "japanize-matplotlib"):
    try:
        __import__(pkg.replace("-", "_"))
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import japanize_matplotlib
import jpholiday
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

JST = ZoneInfo("Asia/Tokyo")

# ★休日スキップ設定（True: 土日祝はスキップ / False: 土日祝でも強制実行）
SKIP_HOLIDAY = False

CONFIG = {
    # --- 資金・全体基本条件 ---
    "MAX_BUDGET": int(os.environ.get("MAX_BUDGET", 1_000_000)),
    "MIN_TURNOVER_20D": 500_000_000,         # 全体最低売買代金（5億円）
    "MIN_VOL_SELLCLIMAX": 500_000,           # セリクラ最低出来高
    "MAX_DAYS_TO_COVER": 3.0,                # 信用買残の最大消化日数（20日平均出来高の3.0日分超を自動除外）

    # --- 除外基準（自動フィルター設定：ここから外れる銘柄は最初から除外） ---
    "EXCLUDE_EARNINGS_DAYS": 7,              # 決算発表が○日以内の銘柄を自動除外（0で無効）
    "LIMIT_MIN_VOL_RATIO": 0.60,             # 指値戦略(MA25/MA5)の最低出来高倍率（0.6倍未満除外）
    "LIMIT_MIN_RR": 1.50,                    # 指値戦略(MA25/MA5)の最低リスクリワード（1.50未満除外）
    "LIMIT_MIN_TURNOVER_20D": 1_000_000_000, # 指値戦略(MA25/MA5)の最低売買代金（10億円未満除外）
    "MIN_RR_DIRECT": 1.30,                   # 成行戦略(RSI)の最低RR
    "MIN_RR_SQUEEZE": 1.35,                  # 逆指値戦略(三角保ち合い)の最低RR
    "MIN_RR_W_BOTTOM": 1.80,                 # 6位：[TOPIX連動]ダブルボトムの最低RR

    # --- 過熱・相場環境・システム設定 ---
    "MAX_KAIRI_5MA": 5.0,
    "MAX_DAILY_GAIN": 3.5,
    "MAX_DROP_30D_HIGH": -10.0,
    "MAX_GAP_UP_PCT": 1.5,
    "PANIC_ALERT_COUNT": 8,
    "PRE_PANIC_CRASH_COUNT": 15,
    "TOPIX_MAX_RSI": 70.0,                   # TOPIXのRSIが70超（上がりすぎ）の日はダブルボトム自重
    "CHUNK_SIZE": 500,
    "HISTORY_PERIOD": "1y",
    "DISCORD_MAX_LEN": 1900,
    "LOG_CSV_PATH": "screening_log.csv",
    "ALLOW_DUPLICATE_SIGNALS": False,
    "ENABLE_BB": False,
    "ENABLE_SQUEEZE": True,
    "ENABLE_DOUBLE_BOTTOM": True,
    "MANUAL_EVENT_DATES": [],
}

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
TABLE_WEBHOOK_URL = os.environ.get("DISCORD_TABLE_WEBHOOK_URL", "").strip()
BOT_TOKEN = os.environ.get("DISCORD_BOT_TOKEN", "").strip()
CONFIG_CHANNEL_ID = os.environ.get("DISCORD_CONFIG_CHANNEL_ID", "").strip()

HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"
WEEKDAY_JP = ["月", "火", "水", "木", "金", "土", "日"]
# ==============================================================================
# screen.py [Part 2 / 12]
# ==============================================================================
def parse_budget_text(text: str) -> int | None:
    cleaned = text.strip().replace(",", "").replace("円", "").replace(" ", "").replace("　", "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*(万)?", cleaned)
    if not m:
        return None
    val = float(m.group(1))
    if m.group(2) == "万":
        val *= 10_000
    budget = int(val)
    return budget if 10_000 <= budget <= 100_000_000 else None

def fetch_budget_from_discord(default_budget: int) -> tuple[int, str]:
    if not BOT_TOKEN or not CONFIG_CHANNEL_ID:
        return default_budget, "デフォルト設定"

    url = "https://" + "discord.com" + f"/api/v10/channels/{CONFIG_CHANNEL_ID}/messages?limit=1"
    headers = {"Authorization": f"Bot {BOT_TOKEN}"}
    try:
        res = requests.get(url, headers=headers, timeout=10)
        res.raise_for_status()
        msgs = res.json()
        if msgs and isinstance(msgs, list):
            raw_text = msgs[0].get("content", "")
            parsed = parse_budget_text(raw_text)
            if parsed is not None:
                return parsed, f"Discord設定('{raw_text.strip()}')"
            print(f"[Warn] Discord設定チャンネルの文字列を数値変換できませんでした: '{raw_text}'")
    except Exception as e:
        print(f"[Warn] Discord上限設定の取得に失敗（デフォルト値を使用）: {e}")

    return default_budget, "デフォルト設定(取得失敗)"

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
# ==============================================================================
# screen.py [Part 3 / 12]
# ==============================================================================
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
        "Referer": "https://" + "www." + "google.com",
    }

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
# screen.py [Part 4 / 12]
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

def get_nikkei_status() -> tuple[str, bool]:
    try:
        raw = yf.download("^N225", period="6mo", progress=False)
        df = normalize_ohlcv_df(raw)
        if df is None or len(df) < 80:
            return "日経平均: 取得不可", True
        c = df["Close"]
        ma5 = c.rolling(5).mean().iloc[-1]
        ma25 = c.rolling(25).mean().iloc[-1]
        ma75 = c.rolling(75).mean().iloc[-1]
        now = float(c.iloc[-1])
        is_bull = now > ma25
        if now > ma5 > ma25 > ma75:
            trend = "強い上昇トレンド（順張り・押し目有利）"
        elif is_bull:
            trend = "上昇基調（押し目買い有効）"
        elif now < ma5 < ma25 < ma75:
            trend = "強い下落トレンド（逆張り厳選・セリクラ待ち）"
        else:
            trend = "調整・レンジ相場（反転確認重視）"
        return f"日経平均: {now:,.0f}円（25MA:{ma25:,.0f}円 / {trend}）", is_bull
    except Exception:
        return "日経平均: 取得エラー", True
# ==============================================================================
# screen.py [Part 5 / 12]
# ==============================================================================
def get_topix_exit_regime() -> tuple[bool, bool, str]:
    try:
        raw = yf.download("1306.T", period="3mo", progress=False)
        df = normalize_ohlcv_df(raw)
        if df is None or len(df) < 30:
            return False, False, "売り方針: 固定利確 (+3.0%指値) [TOPIX取得不可]"

        c = df["Close"]
        now = float(c.iloc[-1])
        ma5 = float(c.rolling(5).mean().iloc[-1])
        ma20 = float(c.rolling(20).mean().iloc[-1])
        std20 = float(c.rolling(20).std().iloc[-1])
        ma25 = float(c.rolling(25).mean().iloc[-1])
        bb_upper_15 = ma20 + std20 * 1.5

        delta = c.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rsi14 = 100 - (100 / (1 + (gain / loss.replace(0, float("nan")))))
        topix_rsi = float(rsi14.iloc[-1]) if pd.notna(rsi14.iloc[-1]) else 50.0

        is_m4 = (now > ma5) and (ma5 > ma25) and (now < bb_upper_15)
        is_w_bottom_ok = is_m4 and (topix_rsi <= CONFIG["TOPIX_MAX_RSI"])

        if is_m4:
            wb_note = (
                f"ダブルボトム稼働(RSI:{topix_rsi:.1f})"
                if is_w_bottom_ok
                else f"ダブルボトム自重(RSI:{topix_rsi:.1f}>{CONFIG['TOPIX_MAX_RSI']:.0f})"
            )
            return (
                True,
                is_w_bottom_ok,
                f"売り方針: 🔥**利益追従**（+2.5%超えで高値-1.0%逆指値 / 5日目+0.5%未満撤退｜{wb_note}）",
            )
        reason = "過熱圏(BB+1.5σ超)" if now >= bb_upper_15 else "調整・非トレンド圏"
        return (
            False,
            False,
            f"売り方針: 🛡️**固定利確**（+3.0%指値売り｜{reason} / ダブルボトム停止）",
        )
    except Exception:
        return False, False, "売り方針: 固定利確 (+3.0%指値) [TOPIX取得エラー]"

def get_prime_tickers() -> dict[str, tuple[str, str]]:
    try:
        url = f"{JPX_BASE}/markets/statistics-equities/misc/01.html"
        res = requests.get(url, headers=HEADERS, timeout=25)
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
        xls_data = requests.get(xls_url, headers=HEADERS, timeout=25).content
        df = pd.read_excel(io.BytesIO(xls_data))
        tickers = {}
        for _, row in df.iterrows():
            vals = [str(v).strip() for v in row.values]
            if any("プライム" in v for v in vals):
                for i, v in enumerate(vals):
                    if len(v) == 4 and v.isdigit():
                        name = vals[i + 1] if i + 1 < len(vals) else ""
                        sector = vals[i + 3] if i + 3 < len(vals) else ""
                        if sector in ("-", "nan", "None"):
                            sector = ""
                        tickers[f"{v}.T"] = (name, sector)
                        break
        return tickers
    except Exception as e:
        print(f"銘柄一覧取得エラー: {e}")
        return {}

def fetch_yahoo_margin_for_ticker(ticker_code: str) -> tuple[float | None, float | None, float | None]:
    url = "https://" + "finance.yahoo.co.jp" + f"/quote/{ticker_code}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
    }
    try:
        res = requests.get(url, headers=headers, timeout=15)
        if res.status_code != 200:
            return None, None, None
        text = BeautifulSoup(res.text, "html.parser").get_text(" ", strip=True)
        m_sec = re.search(r"信用買残(.*?)信用売残", text)
        sec = m_sec.group(1) if m_sec else text[:300]

        m_buy = re.search(r"([\d,]+)\s*株", sec)
        m_diff = re.search(r"前週比\D{0,25}([+\-▲△]?[\d,]+)\s*株", sec)
        m_ratio = re.search(r"信用倍率\D{0,25}([\d.]+)\s*倍", sec)

        buy_bal = float(m_buy.group(1).replace(",", "")) if m_buy else None
        diff_val = None
        if m_diff:
            raw_d = m_diff.group(1).replace(",", "").replace("▲", "-").replace("△", "-")
            diff_val = float(raw_d)
        ratio_val = float(m_ratio.group(1)) if m_ratio else None
        return buy_bal, diff_val, ratio_val
    except Exception:
        return None, None, None

# ==============================================================================
# screen.py [Part 6 / 12]
# ==============================================================================
def is_perfect_order(df: pd.DataFrame, reverse: bool = False) -> bool:
    if len(df) < 80:
        return False
    c = df["Close"]
    ma5 = c.rolling(5).mean()
    ma25 = c.rolling(25).mean()
    ma75 = c.rolling(75).mean()

    c_now = float(c.iloc[-1])
    m5, m5_prev = float(ma5.iloc[-1]), float(ma5.iloc[-2])
    m25, m25_prev = float(ma25.iloc[-1]), float(ma25.iloc[-2])
    m75, m75_prev = float(ma75.iloc[-1]), float(ma75.iloc[-2])

    if reverse:
        return (c_now < m5 < m25 < m75) and (m5 < m5_prev) and (m25 < m25_prev) and (m75 < m75_prev)
    return (c_now > m5 > m25 > m75) and (m5 > m5_prev) and (m25 > m25_prev) and (m75 > m75_prev)

def calc_indicators(df: pd.DataFrame) -> dict[str, Any] | None:
    if len(df) < 100:
        return None

    close_s = df["Close"]
    open_s = df["Open"]
    high_s = df["High"]
    low_s = df["Low"]
    vol = df["Volume"]

    close_p = float(close_s.iloc[-1])
    prev_close = float(close_s.iloc[-2])
    open_p = float(open_s.iloc[-1])
    high_p = float(high_s.iloc[-1])
    low_p = float(low_s.iloc[-1])

    if close_p <= 0 or close_p * 100 > CONFIG["MAX_BUDGET"]:
        return None

    turnover_20d = float((close_s * vol).rolling(20).mean().iloc[-1])
    if turnover_20d < CONFIG["MIN_TURNOVER_20D"]:
        return None

    vol_20d = float(vol.rolling(20).mean().iloc[-1])
    vol_today = float(vol.iloc[-1])
    vol_today_ratio = (vol_today / vol_20d) if vol_20d > 0 else 0.0
    vol_spike_3d = float(vol.iloc[-3:].max()) / vol_20d if vol_20d > 0 else 0.0

    ma5 = close_s.rolling(5).mean()
    ma20 = close_s.rolling(20).mean()
    ma25 = close_s.rolling(25).mean()
    ma75 = close_s.rolling(75).mean()

    ma5_now, ma5_prev = float(ma5.iloc[-1]), float(ma5.iloc[-2])
    ma20_now = float(ma20.iloc[-1])
    ma25_now, ma25_prev = float(ma25.iloc[-1]), float(ma25.iloc[-2])
    ma25_5d_ago = float(ma25.iloc[-6])
    ma75_now, ma75_prev = float(ma75.iloc[-1]), float(ma75.iloc[-2])

    ma25_slope = ((ma25_now - ma25_prev) / ma25_prev) * 100
    ma25_slope_5d = ((ma25_now - ma25_5d_ago) / ma25_5d_ago) * 100
    kairi_5 = ((close_p - ma5_now) / ma5_now) * 100
    kairi_5_prev = ((prev_close - ma5_prev) / ma5_prev) * 100
    kairi_25 = ((close_p - ma25_now) / ma25_now) * 100

    daily_gain_pct = ((close_p - prev_close) / prev_close) * 100 if prev_close > 0 else 0.0
    high_30d = float(high_s.iloc[-30:].max())
    drop_from_30d = ((close_p - high_30d) / high_30d) * 100 if high_30d > 0 else -99.0

    had_recent_gc = (ma5_now > ma25_now) and bool((ma5.iloc[-13:-1] <= ma25.iloc[-13:-1]).any())

    std20 = close_s.rolling(20).std()
    bb_upper = ma20 + std20 * 2
    bb_lower = ma20 - std20 * 2
    bb_lower_now = float(bb_lower.iloc[-1])
    bb_width = (bb_upper - bb_lower) / ma20.replace(0, float("nan"))
    bb_width_now = float(bb_width.iloc[-1])
    bb_width_q30 = float(bb_width.rolling(60).quantile(0.30).iloc[-1])
    bb_width_q20 = float(bb_width.rolling(60).quantile(0.20).iloc[-1])

    tr = pd.concat(
        [
            high_s - low_s,
            (high_s - close_s.shift(1)).abs(),
            (low_s - close_s.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = float(tr.rolling(14).mean().iloc[-1])
    recent_low_3d = float(low_s.iloc[-3:].min())

# ==============================================================================
# screen.py [Part 7 / 12]
# ==============================================================================
    # --- 5位：急落後の三角保ち合い（スクイーズ）ブレイク用指標 ---
    high_60d = float(high_s.iloc[-60:].max())
    drop_from_60d = ((close_p - high_60d) / high_60d) * 100 if high_60d > 0 else 0.0

    range_pct = (high_s - low_s) / close_s.replace(0, float("nan"))
    recent_range_5d = float(range_pct.iloc[-5:].mean())
    past_range_5d = float(range_pct.iloc[-20:-15].mean())
    range_contraction_ratio = (recent_range_5d / past_range_5d) if (pd.notna(past_range_5d) and past_range_5d > 0) else 1.0

    vol_max_60d = float(vol.iloc[-60:].max())
    vol_mean_5d = float(vol.iloc[-5:].mean())
    vol_dry_ratio = (vol_mean_5d / vol_max_60d) if vol_max_60d > 0 else 1.0

    recent_high_10d = float(high_s.iloc[-10:].max())
    recent_low_10d = float(low_s.iloc[-10:].min())
    stop_buy_squeeze = round_to_tick(recent_high_10d + 0.1, mode="ceil")

    raw_sl_sq = max(recent_low_10d * 0.998, stop_buy_squeeze - (atr14 * 1.5))
    sl_squeeze = round_to_tick(
        min(max(raw_sl_sq, stop_buy_squeeze * 0.94), stop_buy_squeeze * 0.975),
        mode="floor",
    )
    risk_sq = max(stop_buy_squeeze - sl_squeeze, atr14 * 0.5)
    tp_squeeze = round_to_tick(stop_buy_squeeze + (risk_sq * 1.6), mode="ceil")
    dist_to_break_pct = ((stop_buy_squeeze - close_p) / close_p) * 100

    # --- 6位：[TOPIX連動] ダブルボトム（逆指値・高RR）用指標 ---
    w1_low_s = low_s.iloc[-36:-15]
    w2_low_s = low_s.iloc[-13:-1]
    w_bottom_shape_ok = False
    stop_buy_w = 0.0
    sl_w = 0.0
    tp_w = 0.0
    dist_w_pct = 99.0

    if len(w1_low_s) >= 10 and len(w2_low_s) >= 5:
        b1_val = float(w1_low_s.min())
        b2_val = float(w2_low_s.min())
        b1_idx = len(df) - 36 + int(np.argmin(w1_low_s.values))
        b2_idx = len(df) - 13 + int(np.argmin(w2_low_s.values))
        if b2_idx - b1_idx >= 4:
            neckline = float(high_s.iloc[b1_idx : b2_idx + 1].max())
            bottoms_aligned = (abs(b1_val - b2_val) / b1_val <= 0.020) and (b2_val >= b1_val * 0.985) if b1_val > 0 else False
            valid_neckline = (neckline >= max(b1_val, b2_val) * 1.04) if neckline > 0 else False
            stop_buy_w = round_to_tick(neckline + 0.1, mode="ceil")
            dist_w_pct = ((stop_buy_w - close_p) / close_p) * 100
            sl_w = round_to_tick(max(b2_val * 0.995, ma5_now * 0.995, stop_buy_w * 0.970), mode="floor")
            risk_w = max(stop_buy_w - sl_w, atr14 * 0.5)
            tp_w = round_to_tick(stop_buy_w + (risk_w * 2.0), mode="ceil")
            if bottoms_aligned and valid_neckline and (0.2 <= dist_w_pct <= 2.0):
                w_bottom_shape_ok = True

    # --- 既存押し目・セリクラ用注文価格 ---
    raw_limit = close_p - (atr14 * 0.35)
    limit_buy = round_to_tick(min(max(raw_limit, close_p * 0.985), close_p * 0.994), mode="floor")
    limit_disc_pct = ((limit_buy - close_p) / close_p) * 100

    tp_direct = round_to_tick(close_p * 1.03, mode="ceil")
    tp_from_limit = round_to_tick(limit_buy * 1.03, mode="ceil")
    tp_dsc = round_to_tick(close_p * 1.07, mode="ceil")
    max_gap_open = round_to_tick(close_p * (1.0 + CONFIG["MAX_GAP_UP_PCT"] / 100.0), mode="floor")

    sl_support = recent_low_3d * 0.997
    sl_direct = round_to_tick(max(min(max(sl_support, close_p - atr14 * 1.5), close_p * 0.982), close_p * 0.94), mode="floor")
    sl_limit = round_to_tick(max(min(max(sl_support, limit_buy - atr14 * 1.2), limit_buy * 0.982), limit_buy * 0.945), mode="floor")
    sl_dsc = round_to_tick(min(max(sl_support, close_p * 0.92), close_p * 0.95), mode="floor")

# ==============================================================================
# screen.py [Part 8 / 12]
# ==============================================================================
    bar_range = high_p - low_p
    close_pos = ((close_p - low_p) / bar_range) if bar_range > 0 else 0.5
    is_strong_bull = (close_p > open_p) and (close_pos >= 0.60)
    is_rebound_bar = (close_p > open_p) or ((close_p - low_p) > (high_p - close_p))

    ema12 = close_s.ewm(span=12, adjust=False).mean()
    ema26 = close_s.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    macd_now = float(macd_line.iloc[-1])
    macd_prev = float(macd_line.iloc[-2])
    macd_sig_now = float(macd_sig.iloc[-1])

    delta = close_s.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, float("nan"))
    rsi14 = 100 - (100 / (1 + rs))
    rsi_now = float(rsi14.iloc[-1]) if pd.notna(rsi14.iloc[-1]) else 50.0
    rsi_prev = float(rsi14.iloc[-2]) if pd.notna(rsi14.iloc[-2]) else 50.0

    return {
        "close": close_p, "prev_close": prev_close, "open": open_p, "high": high_p, "low": low_p,
        "daily_gain_pct": daily_gain_pct, "drop_from_30d": drop_from_30d, "drop_from_60d": drop_from_60d,
        "turnover_20d": turnover_20d, "vol_20d": vol_20d, "vol_today_ratio": vol_today_ratio,
        "vol_spike_3d": vol_spike_3d, "ma5": ma5_now, "ma5_prev": ma5_prev, "ma20": ma20_now,
        "ma25": ma25_now, "ma25_prev": ma25_prev, "ma25_slope": ma25_slope, "ma25_slope_5d": ma25_slope_5d,
        "ma75": ma75_now, "ma75_prev": ma75_prev, "had_recent_gc": had_recent_gc,
        "kairi_5": kairi_5, "kairi_5_prev": kairi_5_prev, "kairi_25": kairi_25,
        "bb_lower": bb_lower_now, "bb_width_now": bb_width_now, "bb_width_q30": bb_width_q30,
        "bb_width_q20": bb_width_q20, "range_contraction_ratio": range_contraction_ratio,
        "vol_dry_ratio": vol_dry_ratio, "stop_buy_squeeze": stop_buy_squeeze, "sl_squeeze": sl_squeeze,
        "tp_squeeze": tp_squeeze, "dist_to_break_pct": dist_to_break_pct,
        "w_bottom_shape_ok": w_bottom_shape_ok, "stop_buy_w": stop_buy_w, "sl_w": sl_w,
        "tp_w": tp_w, "dist_w_pct": dist_w_pct, "atr14": atr14, "limit_buy": limit_buy,
        "limit_disc_pct": limit_disc_pct, "tp_direct": tp_direct, "tp_from_limit": tp_from_limit,
        "tp_dsc": tp_dsc, "max_gap_open": max_gap_open, "sl_direct": sl_direct, "sl_limit": sl_limit,
        "sl_dsc": sl_dsc, "is_strong_bull": is_strong_bull, "is_rebound_bar": is_rebound_bar,
        "macd": macd_now, "macd_prev": macd_prev, "macd_sig": macd_sig_now,
        "rsi": rsi_now, "rsi_prev": rsi_prev,
        "is_po": is_perfect_order(df, reverse=False), "is_rpo": is_perfect_order(df, reverse=True),
    }

def fetch_next_earnings_date(ticker_code: str) -> datetime.date | None:
    try:
        t = yf.Ticker(ticker_code)
        cal = t.calendar
        if isinstance(cal, dict):
            ed = cal.get("Earnings Date")
            if isinstance(ed, list) and ed:
                first = ed[0]
                if hasattr(first, "date"):
                    return first.date()
                if isinstance(first, datetime.date):
                    return first
            elif hasattr(ed, "date"):
                return ed.date()
        elif isinstance(cal, pd.DataFrame) and not cal.empty:
            if "Earnings Date" in cal.index:
                val = cal.loc["Earnings Date"].iloc[0]
                if hasattr(val, "date"):
                    return val.date()
    except Exception:
        pass
    return None

# ==============================================================================
# screen.py [Part 9 / 12]
# ==============================================================================
def filter_out_upcoming_earnings(
    items: list[dict[str, Any]],
    base_date: datetime.date,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    max_days = CONFIG.get("EXCLUDE_EARNINGS_DAYS", 7)
    if not items or max_days <= 0:
        return items, []

    unique_tickers = sorted({it["ticker"] for it in items})
    earnings_map: dict[str, datetime.date | None] = {}

    def _worker(tk: str) -> tuple[str, datetime.date | None]:
        return tk, fetch_next_earnings_date(tk)

    with ThreadPoolExecutor(max_workers=8) as ex:
        for tk, ed in ex.map(_worker, unique_tickers):
            earnings_map[tk] = ed

    passed: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for it in items:
        ed = earnings_map.get(it["ticker"])
        if ed is not None:
            days_until = (ed - base_date).days
            if 0 <= days_until <= max_days:
                it["earnings_date"] = ed.strftime("%m/%d")
                it["days_until_earnings"] = days_until
                excluded.append(it)
                continue
            it["earnings_date"] = ed.strftime("%m/%d")
        else:
            it["earnings_date"] = "-"
        passed.append(it)

    return passed, excluded

def apply_margin_filter(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not items:
        return items, []

    unique_tickers = sorted({it["ticker"] for it in items})
    margin_map: dict[str, tuple[float | None, float | None, float | None]] = {}

    with ThreadPoolExecutor(max_workers=6) as ex:
        for tk, res_tuple in zip(unique_tickers, ex.map(fetch_yahoo_margin_for_ticker, unique_tickers)):
            margin_map[tk] = res_tuple

    passed: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    max_dtc = CONFIG["MAX_DAYS_TO_COVER"]

    for it in items:
        buy_bal, diff_val, ratio_val = margin_map.get(it["ticker"], (None, None, None))
        vol_20d = it.get("vol_20d", 0.0)
        if buy_bal is not None and vol_20d > 0:
            dtc = buy_bal / vol_20d
            prev_bal = (buy_bal - diff_val) if diff_val is not None else None
            chg_pct = ((diff_val / prev_bal) * 100) if (diff_val is not None and prev_bal and prev_bal > 0) else None
            it["curr_buy_bal"] = buy_bal
            it["days_to_cover"] = dtc
            it["buy_change_pct"] = chg_pct
            it["margin_ratio"] = ratio_val

            if dtc > max_dtc:
                excluded.append(it)
                continue
        else:
            it["days_to_cover"] = None
            it["buy_change_pct"] = None
            it["margin_ratio"] = None

        passed.append(it)

    return passed, excluded

def save_log_csv(date_str: str, items: list[dict[str, Any]]) -> None:
    if not items:
        return
    path = CONFIG["LOG_CSV_PATH"]
    file_exists = os.path.exists(path)
    fieldnames = [
        "date", "code", "name", "sector", "strategy", "close", "order_type",
        "entry_price", "tp_price", "sl_price", "rr", "rsi", "kairi_5", "kairi_25",
        "days_to_cover", "buy_change_pct", "earnings_date",
    ]
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        for it in items:
            writer.writerow({
                "date": date_str, "code": it["code"], "name": it["name"], "sector": it["sector"],
                "strategy": it["strategy_key"], "close": it["close"], "order_type": it["order_type"],
                "entry_price": it["entry_price"], "tp_price": it["tp_price"], "sl_price": it["sl_price"],
                "rr": round(it["rr"], 2), "rsi": round(it["rsi"], 1),
                "kairi_5": round(it["kairi_5"], 2), "kairi_25": round(it["kairi_25"], 2),
                "days_to_cover": round(it["days_to_cover"], 2) if it["days_to_cover"] is not None else "",
                "buy_change_pct": round(it["buy_change_pct"], 2) if it["buy_change_pct"] is not None else "",
                "earnings_date": it.get("earnings_date", "-"),
            })


# ==============================================================================
# screen.py [Part 10 / 12]
# ==============================================================================
def send_discord(messages: list[str]) -> None:
    if not WEBHOOK_URL:
        print("\n".join(messages))
        return
    chunks: list[str] = []
    cur = ""
    for line in messages:
        if len(cur) + len(line) + 1 > CONFIG["DISCORD_MAX_LEN"]:
            chunks.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        chunks.append(cur)
    for idx, chunk in enumerate(chunks):
        res = requests.post(WEBHOOK_URL, json={"content": chunk}, timeout=20)
        res.raise_for_status()
        if idx < len(chunks) - 1:
            time.sleep(0.8)

def send_discord_table_image(
    items: list[dict[str, Any]], date_str: str, next_str: str,
    day5_td: datetime.date, day10_td: datetime.date, is_m4_mode: bool, max_slots: int,
) -> None:
    target_items = items[:max_slots]
    if not TABLE_WEBHOOK_URL or not target_items:
        return
    out_path = "screening_table.png"
    day5_str = f"{day5_td.month}/{day5_td.day}"
    day10_str = f"{day10_td.month}/{day10_td.day}"
    headers = ["戦略", "銘柄", "前日終値", "信用残", "買い注文", "利確ライン", "損切り", "撤退 / 期限"]
    rows = []
    for idx, it in enumerate(target_items, 1):
        st = it["strategy_key"]
        tp_pct = ((it["tp_price"] - it["entry_price"]) / it["entry_price"]) * 100
        sl_pct = ((it["sl_price"] - it["entry_price"]) / it["entry_price"]) * 100
        trail_trig = round_to_tick(it["entry_price"] * 1.025, mode="ceil")
        cut5_line = round_to_tick(it["entry_price"] * 1.005, mode="ceil")
        st_short = it["strategy_label"].split(":", 1)[-1].replace("(指値)", "").replace("(成行)", "").replace("(逆指値)", "")
        col_st = f"{idx}. {st_short}"
        col_name = f"{it['name'][:8]}\n({it['code']})"
        col_close = f"{fmt_price(it['close'])}円\n({it['daily_gain_pct']:+.1f}%)"
        if it.get("days_to_cover") is not None:
            chg_txt = f"\n(前週比{it['buy_change_pct']:+.1f}%)" if it.get("buy_change_pct") is not None else ""
            col_margin = f"{it['days_to_cover']:.1f}日{chg_txt}"
        else:
            col_margin = "-"
        if st in ("squeeze", "w_bottom"):
            max_open = round_to_tick(it["entry_price"] * 1.03, mode="floor")
            col_buy = f"逆指値 {fmt_price(it['entry_price'])}円\n(上限 {fmt_price(max_open)}円)"
        elif it["order_type"] == "limit":
            col_buy = f"指値 {fmt_price(it['entry_price'])}円\n({it['limit_disc_pct']:+.1f}%)"
        else:
            col_buy = f"寄付指値\n{fmt_price(it['max_gap_open'])}円"
        if is_m4_mode:
            trig_p = it["tp_price"] if st == "dsc" else trail_trig
            trig_pct = tp_pct if st == "dsc" else 2.5
            col_tp = f"{fmt_price(trig_p)}円(+{trig_pct:.1f}%)\n超→高値-1%逆指"
            col_end = f"{day5_str} {fmt_price(cut5_line)}未満引成\n最終 {day10_str} 引成"
        else:
            col_tp = f"指値 {fmt_price(it['tp_price'])}円\n(+{tp_pct:.1f}%)"
            col_end = f"最終 {day10_str} 引成\n(RR 1:{it['rr']:.2f})"
        col_sl = f"{fmt_price(it['sl_price'])}円\n({sl_pct:.1f}%)"
        rows.append([col_st, col_name, col_close, col_margin, col_buy, col_tp, col_sl, col_end])

    fig_h = max(2.4, 1.15 + len(rows) * 0.78)
    fig, ax = plt.subplots(figsize=(14.5, fig_h), dpi=300)
    ax.axis("off")
    title_mode = "利益追従モード" if is_m4_mode else "固定利確モード"
    ax.set_title(f"優先発注リスト（推奨上限 {max_slots}枠） {date_str} → {next_str} 向け【{title_mode}】", fontsize=14, fontweight="bold", loc="left", pad=14)
    table = ax.table(cellText=rows, colLabels=headers, colWidths=[0.125, 0.125, 0.10, 0.10, 0.15, 0.155, 0.105, 0.14], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 2.4)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        cell.set_linewidth(0.8)
        if r == 0:
            cell.set_facecolor("#1E293B")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("#F8FAFC" if r % 2 == 1 else "#FFFFFF")

# ==============================================================================
# screen.py [Part 10 / 12]
# ==============================================================================
def send_discord(messages: list[str]) -> None:
    if not WEBHOOK_URL:
        print("\n".join(messages))
        return
    chunks: list[str] = []
    cur = ""
    for line in messages:
        if len(cur) + len(line) + 1 > CONFIG["DISCORD_MAX_LEN"]:
            chunks.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        chunks.append(cur)
    for idx, chunk in enumerate(chunks):
        res = requests.post(WEBHOOK_URL, json={"content": chunk}, timeout=20)
        res.raise_for_status()
        if idx < len(chunks) - 1:
            time.sleep(0.8)

def send_discord_table_image(
    items: list[dict[str, Any]], date_str: str, next_str: str,
    day5_td: datetime.date, day10_td: datetime.date, is_m4_mode: bool, max_slots: int,
) -> None:
    target_items = items[:max_slots]
    if not TABLE_WEBHOOK_URL or not target_items:
        return
    out_path = "screening_table.png"
    day5_str = f"{day5_td.month}/{day5_td.day}"
    day10_str = f"{day10_td.month}/{day10_td.day}"
    headers = ["優先", "コード", "銘柄名", "戦略", "前日終値", "信用残", "買い注文", "利確ライン", "損切り", "撤退 / 期限"]
    rows = []
    for idx, it in enumerate(target_items, 1):
        st = it["strategy_key"]
        tp_pct = ((it["tp_price"] - it["entry_price"]) / it["entry_price"]) * 100
        sl_pct = ((it["sl_price"] - it["entry_price"]) / it["entry_price"]) * 100
        trail_trig = round_to_tick(it["entry_price"] * 1.025, mode="ceil")
        cut5_line = round_to_tick(it["entry_price"] * 1.005, mode="ceil")
        st_short = it["strategy_label"].split(":", 1)[-1].replace("(指値)", "").replace("(成行)", "").replace("(逆指値)", "")
        col_prio = str(idx)
        col_code = str(it["code"])
        raw_name = str(it["name"])
        col_name = f"{raw_name[:11]}\n{raw_name[11:]}" if len(raw_name) > 11 else raw_name
        col_st = st_short
        col_close = f"{fmt_price(it['close'])}円\n({it['daily_gain_pct']:+.1f}%)"
        if it.get("days_to_cover") is not None:
            chg_txt = f"\n(前週比{it['buy_change_pct']:+.1f}%)" if it.get("buy_change_pct") is not None else ""
            col_margin = f"{it['days_to_cover']:.1f}日{chg_txt}"
        else:
            col_margin = "-"
        if st in ("squeeze", "w_bottom"):
            max_open = round_to_tick(it["entry_price"] * 1.03, mode="floor")
            col_buy = f"逆指値 {fmt_price(it['entry_price'])}円\n(上限 {fmt_price(max_open)}円)"
        elif it["order_type"] == "limit":
            col_buy = f"指値 {fmt_price(it['entry_price'])}円\n({it['limit_disc_pct']:+.1f}%)"
        else:
            col_buy = f"寄付指値\n{fmt_price(it['max_gap_open'])}円"
        if is_m4_mode:
            trig_p = it["tp_price"] if st == "dsc" else trail_trig
            trig_pct = tp_pct if st == "dsc" else 2.5
            col_tp = f"{fmt_price(trig_p)}円(+{trig_pct:.1f}%)\n超→高値-1%逆指"
            col_end = f"{day5_str} {fmt_price(cut5_line)}未満引成\n最終 {day10_str} 引成"
        else:
            col_tp = f"指値 {fmt_price(it['tp_price'])}円\n(+{tp_pct:.1f}%)"
            col_end = f"最終 {day10_str} 引成\n(RR 1:{it['rr']:.2f})"
        col_sl = f"{fmt_price(it['sl_price'])}円\n({sl_pct:.1f}%)"
        rows.append([col_prio, col_code, col_name, col_st, col_close, col_margin, col_buy, col_tp, col_sl, col_end])

    fig_h = max(2.4, 1.15 + len(rows) * 0.78)
    fig, ax = plt.subplots(figsize=(15.8, fig_h), dpi=300)
    ax.axis("off")
    title_mode = "利益追従モード" if is_m4_mode else "固定利確モード"
    ax.set_title(f"優先発注リスト（推奨上限 {max_slots}枠） {date_str} → {next_str} 向け【{title_mode}】", fontsize=14, fontweight="bold", loc="left", pad=14)
    table = ax.table(cellText=rows, colLabels=headers, colWidths=[0.045, 0.065, 0.145, 0.10, 0.095, 0.095, 0.135, 0.14, 0.095, 0.085], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9.0)
    table.scale(1.0, 2.4)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        cell.set_linewidth(0.8)
        if r == 0:
            cell.set_facecolor("#1E293B")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("#F8FAFC" if r % 2 == 1 else "#FFFFFF")
            if c in (0, 1, 2, 6):
                cell.get_text().set_weight("bold")
            if c == 5 and target_items[r - 1].get("days_to_cover") is not None and target_items[r - 1]["days_to_cover"] >= 2.0:
                cell.get_text().set_color("#B45309")
            elif c == 7:
                cell.get_text().set_color("#B91C1C")
            elif c == 8:
                cell.get_text().set_color("#1D4ED8")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    caption = f"📊 **{date_str} → {next_str} 向け 優先発注表（上位{len(target_items)}銘柄 / 推奨上限{max_slots}枠 / {title_mode}）**"
    with open(out_path, "rb") as f:
        res = requests.post(TABLE_WEBHOOK_URL, data={"content": caption}, files={"file": (out_path, f, "image/png")}, timeout=25)
        res.raise_for_status()

# ==============================================================================
# screen.py [Part 11 / 12]
# ==============================================================================
def build_trade_guide(item: dict[str, Any], day5_td: datetime.date, day10_td: datetime.date, is_m4_mode: bool) -> str:
    st = item["strategy_key"]
    day5_str = f"{day5_td.month}/{day5_td.day}({WEEKDAY_JP[day5_td.weekday()]})"
    day10_str = f"{day10_td.month}/{day10_td.day}({WEEKDAY_JP[day10_td.weekday()]})"
    tp_pct = ((item["tp_price"] - item["entry_price"]) / item["entry_price"]) * 100
    sl_pct = ((item["sl_price"] - item["entry_price"]) / item["entry_price"]) * 100
    trail_trig = round_to_tick(item["entry_price"] * 1.025, mode="ceil")
    cut5_line = round_to_tick(item["entry_price"] * 1.005, mode="ceil")
    if st in ("squeeze", "w_bottom"):
        max_stop_open = round_to_tick(item["entry_price"] * 1.03, mode="floor")
        entry_line = f"🛒 **買い**：**逆指値 {fmt_price(item['entry_price'])}円以上 成行**（上限 {fmt_price(max_stop_open)}円 / 当日限り）"
    elif item["order_type"] == "limit":
        entry_line = f"🛒 **買い**：**指値 {fmt_price(item['entry_price'])}円**（前日比 {item['limit_disc_pct']:+.2f}% / 当日限り）"
    else:
        entry_line = f"🛒 **買い**：**寄付指値 {fmt_price(item['max_gap_open'])}円**"
    if is_m4_mode:
        trig_p = item["tp_price"] if st == "dsc" else trail_trig
        trig_pct = tp_pct if st == "dsc" else 2.5
        exit_lines = (
            f"🎯 **利確**：**{fmt_price(trig_p)}円（+{trig_pct:.1f}%）** 超えたら、高値 **-1.0%** で**逆指値成売り**（上限なし）\n"
            f"🛑 **損切り**：**{fmt_price(item['sl_price'])}円（{sl_pct:.1f}%）** 割れで**逆指値成売り**\n"
            f"⏰ **撤退**：{day5_str} **{fmt_price(cut5_line)}円** 未満で引成｜最終 {day10_str} 引成"
        )
    else:
        exit_lines = (
            f"🎯 **利確**：**{fmt_price(item['tp_price'])}円（+{tp_pct:.1f}%）** で**指値売り**\n"
            f"🛑 **損切り**：**{fmt_price(item['sl_price'])}円（{sl_pct:.1f}%）** 割れで**逆指値成売り**\n"
            f"⏰ **期限**：{day10_str} 引成（RR 1:{item['rr']:.2f}）"
        )
    return f"{entry_line}\n{exit_lines}"

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="休日でも強制実行")
    args = parser.parse_args()

    now_jst = jst_now()
    today = now_jst.date()
    event_name = os.environ.get("GITHUB_EVENT_NAME", "")

    if SKIP_HOLIDAY and not args.force and event_name != "workflow_dispatch":
        if is_market_holiday(today):
            print(f"[{today}] 東証休場日（土日祝）のためスクリーニングをスキップします。")
            return

    active_budget, budget_src = fetch_budget_from_discord(CONFIG["MAX_BUDGET"])
    CONFIG["MAX_BUDGET"] = active_budget

    next_td = get_next_trading_day(today)
    day5_td = get_nth_trading_day(next_td, 5)
    day10_td = get_nth_trading_day(next_td, 10)
    date_str = f"{today.year}/{today.month:02d}/{today.day:02d}({WEEKDAY_JP[today.weekday()]})"
    next_str = f"{next_td.month:02d}/{next_td.day:02d}({WEEKDAY_JP[next_td.weekday()]})"

    nikkei_msg, _ = get_nikkei_status()
    is_m4_mode, is_w_bottom_ok, topix_exit_msg = get_topix_exit_regime()
    tickers = get_prime_tickers()
    if not tickers:
        send_discord([f"⚠️ **スクリーニング失敗** ({date_str}): 東証プライム銘柄リストを取得できませんでした。"])
        return

    codes = list(tickers.keys())
    chunk_size = CONFIG["CHUNK_SIZE"]

    analyzed: list[dict[str, Any]] = []
    vol_ratios: list[float] = []
    pre_panic_crash_count = 0

    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        try:
            data = yf.download(
                chunk,
                period=CONFIG["HISTORY_PERIOD"],
                group_by="ticker",
                threads=True,
                progress=False,
            )
            for code in chunk:
                df = extract_ticker_df(data, code, len(chunk))
                if df is None:
                    continue
                ind = calc_indicators(df)
                if ind is None:
                    continue

                vol_ratios.append(ind["vol_today_ratio"])
                if ind["is_rpo"] and ind["kairi_25"] <= -7.0 and ind["vol_20d"] >= CONFIG["MIN_VOL_SELLCLIMAX"]:
                    pre_panic_crash_count += 1

                name, sector = tickers[code]
                analyzed.append(
                    {
                        "ticker": code,
                        "code": code.replace(".T", ""),
                        "name": name,
                        "sector": sector,
                        **ind,
                    }
                )
        except Exception as e:
            print(f"[Warn] チャンク取得エラー ({i}〜): {e}")
        time.sleep(0.5)

    median_vr = float(np.median(vol_ratios)) if vol_ratios else None
    regime = get_auto_market_regime(next_td, median_vr)
    is_pre_panic_crash = pre_panic_crash_count >= CONFIG["PRE_PANIC_CRASH_COUNT"]


# ==============================================================================
# screen.py [Part 12 / 12]
# ==============================================================================
    strategy_priority = {
        "dsc": 1,
        "ma25": 2,
        "ma5": 3,
        "rsi": 4,
        "squeeze": 5,
        "w_bottom": 6,
    }
    raw_hits: list[dict[str, Any]] = []

    for ind in analyzed:
        cands: list[tuple[str, str, str, float, float, float, str]] = []

        # 1位：ディープセリクラ（DSC）
        if (
            ind["vol_20d"] >= CONFIG["MIN_VOL_SELLCLIMAX"]
            and ind["is_rpo"]
            and ind["low"] <= ind["bb_lower"]
            and ind["vol_spike_3d"] >= 1.8
            and ind["is_rebound_bar"]
            and ind["ma25_slope"] <= -0.5
            and ind["kairi_25"] <= -15.0
        ):
            cands.append(("dsc", "🔥1位:ディープセリクラ", "direct", ind["close"], ind["tp_dsc"], ind["sl_dsc"], f"25MA乖離:{ind['kairi_25']:.1f}%"))

        no_overheat = (ind["daily_gain_pct"] < CONFIG["MAX_DAILY_GAIN"]) and (ind["kairi_5"] < CONFIG["MAX_KAIRI_5MA"])
        limit_filter_ok = (
            ind["vol_today_ratio"] >= CONFIG["LIMIT_MIN_VOL_RATIO"]
            and ind["turnover_20d"] >= CONFIG["LIMIT_MIN_TURNOVER_20D"]
        )

        # 2位：新MA25押し目（指値）
        if (
            no_overheat
            and limit_filter_ok
            and ind["had_recent_gc"]
            and ind["macd"] > 0
            and ind["macd"] >= ind["macd_prev"]
            and ind["low"] < ind["ma25"]
            and ind["close"] >= ind["ma25"]
            and ind["is_strong_bull"]
            and ind["is_rebound_bar"]
            and ind["ma25_slope_5d"] >= -0.1
            and ind["ma25"] > ind["ma75"]
        ):
            cands.append(("ma25", "📈2位:新MA25押し目(指値)", "limit", ind["limit_buy"], ind["tp_from_limit"], ind["sl_limit"], f"出来高:{ind['vol_today_ratio']:.2f}倍"))

        # 3位：MA5乖離押し目（指値）
        min_k5 = min(ind["kairi_5"], ind["kairi_5_prev"])
        if (
            limit_filter_ok
            and ind["close"] > ind["ma25"] > ind["ma75"]
            and ind["ma25"] > ind["ma25_prev"]
            and ind["ma75"] > ind["ma75_prev"]
            and ind["rsi"] > 42.0
            and ind["close"] > ind["open"]
            and ind["close"] > ind["prev_close"]
            and ind["is_rebound_bar"]
            and min_k5 <= -3.0
        ):
            cands.append(("ma5", "📉3位:MA5乖離押し目(指値)", "limit", ind["limit_buy"], ind["tp_from_limit"], ind["sl_limit"], f"5MA乖離:{min_k5:.1f}%"))

        # 4位：RSI押し目（成行）
        if (
            no_overheat
            and ind["ma75"] > ind["ma75_prev"]
            and ind["ma25"] > ind["ma75"]
            and ind["rsi_prev"] <= 42.0
            and ind["rsi"] > ind["rsi_prev"]
            and ind["drop_from_30d"] >= CONFIG["MAX_DROP_30D_HIGH"]
            and ind["close"] > ind["open"]
            and ind["is_rebound_bar"]
        ):
            cands.append(("rsi", "⚡4位:RSI押し目(成行)", "direct", ind["close"], ind["tp_direct"], ind["sl_direct"], f"RSI:{ind['rsi_prev']:.1f}→{ind['rsi']:.1f}"))

        # 5位：三角保ち合いブレイク（逆指値）
        if (
            CONFIG.get("ENABLE_SQUEEZE", True)
            and pd.notna(ind["bb_width_q20"])
            and (-50.0 <= ind["drop_from_60d"] <= -15.0)
            and (ind["bb_width_now"] <= ind["bb_width_q20"])
            and (ind["range_contraction_ratio"] <= 0.55)
            and (-3.0 <= ind["kairi_25"] <= 3.0)
            and (ind["ma25_slope_5d"] >= -1.5)
            and (ind["vol_dry_ratio"] <= 0.40)
            and (ind["macd"] > ind["macd_sig"])
            and (0.2 <= ind["dist_to_break_pct"] <= 3.5)
        ):
            cands.append(("squeeze", "📐5位:三角保ち合い(逆指値)", "stop", ind["stop_buy_squeeze"], ind["tp_squeeze"], ind["sl_squeeze"], f"ブレイクまで+{ind['dist_to_break_pct']:.1f}%"))

        # 6位：[TOPIX連動] ダブルボトム（逆指値・高RR）
        if (
            is_w_bottom_ok
            and CONFIG.get("ENABLE_DOUBLE_BOTTOM", True)
            and ind["w_bottom_shape_ok"]
            and (ind["close"] > ind["ma5"])
            and (ind["close"] > ind["ma25"])
            and (ind["ma5"] > ind["ma5_prev"])
            and (ind["ma25_slope"] >= -0.15)
            and (ind["kairi_5"] <= 3.5)
            and (45.0 <= ind["rsi"] <= 65.0)
            and (ind["rsi"] > ind["rsi_prev"])
            and (ind["close"] > ind["open"])
        ):
            cands.append(("w_bottom", "💎6位:ダブルボトム(逆指値)", "stop", ind["stop_buy_w"], ind["tp_w"], ind["sl_w"], f"ネックラインまで+{ind['dist_w_pct']:.1f}%"))

        if not cands:
            continue

        cands.sort(key=lambda x: strategy_priority[x[0]])
        picked = cands if CONFIG["ALLOW_DUPLICATE_SIGNALS"] else [cands[0]]

        for st_key, st_label, o_type, ep, tp_p, sl_p, note in picked:
            rr = (tp_p - ep) / max(ep - sl_p, 0.01)
            if o_type == "limit" and rr < CONFIG["LIMIT_MIN_RR"]:
                continue
            if st_key == "rsi" and rr < CONFIG["MIN_RR_DIRECT"]:
                continue
            if st_key == "squeeze" and rr < CONFIG["MIN_RR_SQUEEZE"]:
                continue
            if st_key == "w_bottom" and rr < CONFIG["MIN_RR_W_BOTTOM"]:
                continue

            raw_hits.append({**ind, "strategy_key": st_key, "strategy_label": st_label, "order_type": o_type, "entry_price": ep, "tp_price": tp_p, "sl_price": sl_p, "rr": rr, "note": note})

    dsc_count = sum(1 for h in raw_hits if h["strategy_key"] == "dsc")
    is_panic_alert = dsc_count >= CONFIG["PANIC_ALERT_COUNT"]

    filtered_hits = [
        h for h in raw_hits
        if (h["strategy_key"] == "dsc" and is_panic_alert)
        or (h["strategy_key"] != "dsc" and not is_pre_panic_crash)
    ]

    ear_passed, excluded_earnings = filter_out_upcoming_earnings(filtered_hits, next_td)
    final_hits, excluded_margin = apply_margin_filter(ear_passed)
    final_hits.sort(key=lambda x: (strategy_priority[x["strategy_key"]], -x["vol_today_ratio"], -x["rr"]))

    save_log_csv(date_str, final_hits)

    lines = [
        f"📊 **日本株スイングスクリーニング（新6本体制）** `{date_str}` → 翌営業日 `{next_str}` 向け",
        f"・{nikkei_msg}",
        f"・{topix_exit_msg}",
        f"・相場判定: **{regime['reason']}**（推奨同時保有上限: **{regime['max_slots']}銘柄** / 予算上限: **{CONFIG['MAX_BUDGET']//10000:,}万円** [{budget_src}]）",
    ]
    if is_panic_alert:
        lines.append(f"🚨 **セリクラ警報発令中**（暴落検知 {dsc_count}銘柄）：ディープセリクラ成行買い解禁！")
    elif is_pre_panic_crash:
        lines.append(f"⚠️ **暴落警戒モード**（急落銘柄 {pre_panic_crash_count}件）：通常押し目・ブレイク新規見送り中")
    if excluded_earnings:
        ex_names = ", ".join(f"{e['code']}{e['name']}({e['earnings_date']})" for e in excluded_earnings)
        lines.append(f"🗓️ 決算直前除外（{CONFIG['EXCLUDE_EARNINGS_DAYS']}日以内）: {ex_names}")
    if excluded_margin:
        mg_names = ", ".join(f"{m['code']}{m['name']}({m['days_to_cover']:.1f}日)" for m in excluded_margin)
        lines.append(f"⚖️ 信用買残過多除外（{CONFIG['MAX_DAYS_TO_COVER']:.1f}日超）: {mg_names}")

    lines.append(f"\n🎯 **抽出結果: {len(final_hits)}銘柄**（自動除外フィルター通過済み）")
    if not final_hits:
        lines.append("・本日の条件合致銘柄はありません（無理なエントリーは見送り推奨）")
    else:
        for idx, it in enumerate(final_hits, 1):
            dtc_part = ""
            if it["days_to_cover"] is not None:
                chg_str = f" / 前週比{it['buy_change_pct']:+.1f}%" if it["buy_change_pct"] is not None else ""
                dtc_part = f"｜信用買残/出来高: {it['days_to_cover']:.1f}日{chg_str}"
            lines.append(
                f"\n**{idx}. [{it['code']}] {it['name']}**（{it['sector']}）｜{it['strategy_label']}\n"
                f"前日終値: **{fmt_price(it['close'])}円** ({it['daily_gain_pct']:+.1f}%)｜RSI: {it['rsi']:.1f}{dtc_part}｜{it['note']}\n"
                f"{build_trade_guide(it, day5_td, day10_td, is_m4_mode)}"
            )

    send_discord(lines)
    send_discord_table_image(final_hits, date_str, next_str, day5_td, day10_td, is_m4_mode, regime["max_slots"])
    print(f"[{date_str}] スクリーニング完了: {len(final_hits)}件通知")

if __name__ == "__main__":
    main()

