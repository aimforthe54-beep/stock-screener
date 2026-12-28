# ==============================================================================
# screen.py [Part 1 / 12]
# 本番用スクリーニングスクリプト（厳選5本体制・パターンD＋DSC建値ガード確定版）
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
from collections import Counter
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
    # --- 資金・流動性基本条件（MAX_BUDGETに自動連動する倍率式） ---
    "MAX_BUDGET": int(os.environ.get("MAX_BUDGET", 1_000_000)),
    "UNIVERSE_MIN_TURNOVER_20D": 500_000_000,# 全市場急落率の分母用（プライム流動性基準：5億円固定）
    "MIN_TURNOVER_MULT": 500,                # 全体最低売買代金 ＝ MAX_BUDGET × 500倍（100万円時＝5億円）
    "DSC_MIN_VOL_MULT": 300,                 # セリクラ最低20日平均出来高 ＝ 自分の買付予定株数 × 300倍
    "MAX_DAYS_TO_COVER": 3.0,                # 信用買残の最大消化日数（20日平均出来高の3.0日分超を自動除外）

    # --- 除外基準・戦略別RR基準（パターンD確定値＋DSC建値ガード） ---
    "EXCLUDE_EARNINGS_DAYS": 7,              # 決算発表が○日以内の銘柄を自動除外（0で無効）
    "MIN_RR_LIMIT": 1.35,                    # 指値戦略(MA25/MA5)の最低RR（パターンD確定値）
    "MIN_RR_DIRECT": 1.30,                   # 4位：RSI押し目の最低RR
    "MIN_RR_SQUEEZE": 1.35,                  # 5位：三角保ち合いの最低RR
    "DSC_BE_TRIGGER_PCT": 3.0,               # 1位DSC：建値ガード発動トリガー（+3.0%到達）
    "DSC_BE_LOCK_PCT": 0.2,                  # 1位DSC：建値ガード引き上げ先（買値+0.2%）

    # --- 過熱・相場環境・システム設定 ---
    "MAX_KAIRI_5MA": 5.0,
    "MAX_DAILY_GAIN": 3.5,
    "MAX_DROP_30D_HIGH": -10.0,
    "MAX_GAP_UP_PCT": 1.5,
    "PANIC_ALERT_PCT": 1.0,                  # セリクラ警報：プライム全流動性銘柄の1.0%以上でDSC解禁
    "PRE_PANIC_CRASH_PCT": 2.5,              # 暴落警戒モード：プライム全流動性銘柄の2.5%以上で新規買い停止
    "CHUNK_SIZE": 500,
    "HISTORY_PERIOD": "1y",
    "DISCORD_MAX_LEN": 1900,
    "LOG_CSV_PATH": "screening_log.csv",
    "ALLOW_DUPLICATE_SIGNALS": False,
    "ENABLE_SQUEEZE": True,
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

def get_latest_trading_day(base_date: datetime.date) -> datetime.date:
    d = base_date
    while is_market_holiday(d):
        d -= datetime.timedelta(days=1)
    return d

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
        "calendar_ok": cal_ok,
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

def get_nikkei_status() -> tuple[str, bool, bool]:
    try:
        raw = yf.download("^N225", period="6mo", progress=False)
        df = normalize_ohlcv_df(raw)
        if df is None or len(df) < 80:
            return "日経平均: 取得不可", True, False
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
        return f"日経平均: {now:,.0f}円（25MA:{ma25:,.0f}円 / {trend}）", is_bull, True
    except Exception:
        return "日経平均: 取得エラー", True, False

# ==============================================================================
# screen.py [Part 5 / 12]（業種名の日本語表示修正版）
# ==============================================================================
def get_topix_exit_regime() -> tuple[bool, str, bool]:
    try:
        raw = yf.download("1306.T", period="3mo", progress=False)
        df = normalize_ohlcv_df(raw)
        if df is None or len(df) < 30:
            return False, "売り方針: 固定利確 (+3.0%指値) [TOPIX取得不可]", False

        c = df["Close"]
        now = float(c.iloc[-1])
        ma5 = float(c.rolling(5).mean().iloc[-1])
        ma20 = float(c.rolling(20).mean().iloc[-1])
        std20 = float(c.rolling(20).std().iloc[-1])
        ma25 = float(c.rolling(25).mean().iloc[-1])
        bb_upper_15 = ma20 + std20 * 1.5

        is_m4 = (now > ma5) and (ma5 > ma25) and (now < bb_upper_15)
        if is_m4:
            return (
                True,
                "売り方針: 🔥**利益追従**（+2.5%超えで高値-1.0%逆指値 / 5日目+0.5%未満撤退）",
                True,
            )
        reason = "過熱圏(BB+1.5σ超)" if now >= bb_upper_15 else "調整・非トレンド圏"
        return (
            False,
            f"売り方針: 🛡️**固定利確**（+3.0%指値売り｜{reason}）",
            True,
        )
    except Exception:
        return False, "売り方針: 固定利確 (+3.0%指値) [TOPIX取得エラー]", False

def get_prime_tickers() -> dict[str, tuple[str, str]]:
    cache_path = "prime_tickers_cache.csv"
    url = f"{JPX_BASE}/markets/statistics-equities/misc/01.html"
    fallback_xls = f"{JPX_BASE}/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xls"

    for attempt in range(3):
        try:
            res = requests.get(url, headers=HEADERS, timeout=25)
            res.encoding = res.apparent_encoding
            soup = BeautifulSoup(res.text, "html.parser")
            xls_url = next(
                (
                    a["href"] if a["href"].startswith("http") else JPX_BASE + a["href"]
                    for a in soup.find_all("a", href=True)
                    if "data_j" in a["href"] and a["href"].endswith((".xls", ".xlsx"))
                ),
                fallback_xls,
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
                            sector = vals[i + 4] if i + 4 < len(vals) else ""
                            if sector.isdigit() and i + 5 < len(vals):
                                sector = vals[i + 5]
                            if sector in ("-", "nan", "None") or sector.isdigit():
                                sector = ""
                            tickers[f"{v}.T"] = (name, sector)
                            break
            if tickers:
                pd.DataFrame(
                    [(k, v[0], v[1]) for k, v in tickers.items()],
                    columns=["ticker", "name", "sector"],
                ).to_csv(cache_path, index=False, encoding="utf-8-sig")
                return tickers
        except Exception as e:
            print(f"[Warn] 銘柄一覧取得リトライ ({attempt + 1}/3): {e}")
            time.sleep(2.0 * (attempt + 1))

    if os.path.exists(cache_path):
        print("[Warn] JPX取得失敗のため前回キャッシュを使用します")
        cdf = pd.read_csv(cache_path, encoding="utf-8-sig").fillna("")
        return {str(r["ticker"]): (str(r["name"]), str(r["sector"])) for _, r in cdf.iterrows()}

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

    if close_p <= 0:
        return None

    turnover_20d = float((close_s * vol).rolling(20).mean().iloc[-1])
    if turnover_20d < CONFIG["UNIVERSE_MIN_TURNOVER_20D"]:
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

    # --- 押し目・セリクラ用注文価格 ---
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

# ==============================================================================
# screen.py [Part 8 / 12]
# ==============================================================================
    delta = close_s.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, float("nan"))
    rsi14 = 100 - (100 / (1 + rs))
    rsi_now = float(rsi14.iloc[-1]) if pd.notna(rsi14.iloc[-1]) else 50.0
    rsi_prev = float(rsi14.iloc[-2]) if pd.notna(rsi14.iloc[-2]) else 50.0

    budget = CONFIG["MAX_BUDGET"]
    unit_cost = close_p * 100
    est_shares = max(100, math.floor(budget / unit_cost) * 100) if unit_cost <= budget else 100
    min_turnover_req = budget * CONFIG["MIN_TURNOVER_MULT"]
    is_tradable = (unit_cost <= budget) and (turnover_20d >= min_turnover_req)

    return {
        "close": close_p, "prev_close": prev_close, "open": open_p, "high": high_p, "low": low_p,
        "within_budget": (unit_cost <= budget), "is_tradable": is_tradable, "est_shares": est_shares,
        "daily_gain_pct": daily_gain_pct, "drop_from_30d": drop_from_30d, "drop_from_60d": drop_from_60d,
        "turnover_20d": turnover_20d, "vol_20d": vol_20d, "vol_today_ratio": vol_today_ratio,
        "vol_spike_3d": vol_spike_3d, "ma5": ma5_now, "ma5_prev": ma5_prev, "ma20": ma20_now,
        "ma25": ma25_now, "ma25_prev": ma25_prev, "ma25_slope": ma25_slope, "ma25_slope_5d": ma25_slope_5d,
        "ma75": ma75_now, "ma75_prev": ma75_prev, "had_recent_gc": had_recent_gc,
        "kairi_5": kairi_5, "kairi_5_prev": kairi_5_prev, "kairi_25": kairi_25,
        "bb_lower": bb_lower_now, "bb_width_now": bb_width_now, "bb_width_q20": bb_width_q20,
        "range_contraction_ratio": range_contraction_ratio, "vol_dry_ratio": vol_dry_ratio,
        "stop_buy_squeeze": stop_buy_squeeze, "sl_squeeze": sl_squeeze, "tp_squeeze": tp_squeeze,
        "dist_to_break_pct": dist_to_break_pct, "atr14": atr14, "limit_buy": limit_buy,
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
# screen.py [Part 9 / 12]（決算・配当落ち直前・信用買残フィルター）
# ==============================================================================
def fetch_next_ex_dividend_date(ticker_code: str) -> datetime.date | None:
    try:
        t = yf.Ticker(ticker_code)
        cal = t.calendar
        if isinstance(cal, dict):
            ex_d = cal.get("Ex-Dividend Date")
            if isinstance(ex_d, list) and ex_d:
                first = ex_d[0]
                if hasattr(first, "date"):
                    return first.date()
                if isinstance(first, datetime.date):
                    return first
            elif hasattr(ex_d, "date"):
                return ex_d.date()
            elif isinstance(ex_d, datetime.date):
                return ex_d
        info = t.info
        ts = info.get("exDividendDate")
        if isinstance(ts, (int, float)) and ts > 0:
            return datetime.datetime.fromtimestamp(ts, tz=JST).date()
    except Exception:
        pass
    return None

def filter_out_upcoming_ex_dividend(
    items: list[dict[str, Any]],
    base_date: datetime.date,
    exclude_days: int = 7,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not items or exclude_days <= 0:
        return items, []

    unique_tickers = sorted({it["ticker"] for it in items})
    ex_div_map: dict[str, datetime.date | None] = {}

    def _worker(tk: str) -> tuple[str, datetime.date | None]:
        return tk, fetch_next_ex_dividend_date(tk)

    with ThreadPoolExecutor(max_workers=8) as ex:
        for tk, ed in ex.map(_worker, unique_tickers):
            ex_div_map[tk] = ed

    passed: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for it in items:
        ed = ex_div_map.get(it["ticker"])
        if ed is not None:
            days_until = (ed - base_date).days
            if 0 <= days_until <= exclude_days:
                it["ex_div_date"] = ed.strftime("%m/%d")
                excluded.append(it)
                continue
        passed.append(it)

    return passed, excluded

def filter_out_upcoming_earnings(
    items: list[dict[str, Any]],
    base_date: datetime.date,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    max_days = CONFIG.get("EXCLUDE_EARNINGS_DAYS", 7)
    if not items or max_days <= 0:
        return items, [], 0

    unique_tickers = sorted({it["ticker"] for it in items})
    earnings_map: dict[str, datetime.date | None] = {}

    def _worker(tk: str) -> tuple[str, datetime.date | None]:
        return tk, fetch_next_earnings_date(tk)

    with ThreadPoolExecutor(max_workers=8) as ex:
        for tk, ed in ex.map(_worker, unique_tickers):
            earnings_map[tk] = ed

    ok_tickers = sum(1 for v in earnings_map.values() if v is not None)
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

    return passed, excluded, ok_tickers

def apply_margin_filter(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    if not items:
        return items, [], 0

    unique_tickers = sorted({it["ticker"] for it in items})
    margin_map: dict[str, tuple[float | None, float | None, float | None]] = {}

    with ThreadPoolExecutor(max_workers=6) as ex:
        for tk, res_tuple in zip(unique_tickers, ex.map(fetch_yahoo_margin_for_ticker, unique_tickers)):
            margin_map[tk] = res_tuple

    ok_tickers = sum(1 for v in margin_map.values() if v[0] is not None)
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

    return passed, excluded, ok_tickers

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
# screen.py [Part 10 / 12]（三角保ち合い買い上限 +1.0% 修正版）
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
    day5_td: datetime.date, day10_td: datetime.date, is_m4_mode: bool,
    max_slots: int, has_health_alert: bool = False,
) -> None:
    target_items = items[:max_slots]
    if not TABLE_WEBHOOK_URL or not target_items:
        return
    out_path = "screening_table.png"
    day5_str = f"{day5_td.month}/{day5_td.day}"
    day10_str = f"{day10_td.month}/{day10_td.day}"
    headers = ["優先", "コード", "銘柄名", "戦略", "前日終値", "信用残", "買い注文", "利確ライン", "損切り / ガード", "撤退 / 期限"]
    rows = []
    for idx, it in enumerate(target_items, 1):
        st = it["strategy_key"]
        tp_pct = ((it["tp_price"] - it["entry_price"]) / it["entry_price"]) * 100
        sl_pct = ((it["sl_price"] - it["entry_price"]) / it["entry_price"]) * 100
        trail_trig = round_to_tick(it["entry_price"] * 1.025, mode="ceil")
        cut5_line = round_to_tick(it["entry_price"] * 1.005, mode="ceil")
        st_short = it["strategy_label"].split(":", 1)[-1].replace("(指値)", "").replace("(成行)", "").replace("(逆指値)", "")
        raw_name = str(it["name"])
        col_name = f"{raw_name[:11]}\n{raw_name[11:]}" if len(raw_name) > 11 else raw_name
        col_close = f"{fmt_price(it['close'])}円\n({it['daily_gain_pct']:+.1f}%)"
        if it.get("days_to_cover") is not None:
            chg_txt = f"\n(前週比{it['buy_change_pct']:+.1f}%)" if it["buy_change_pct"] is not None else ""
            col_margin = f"{it['days_to_cover']:.1f}日{chg_txt}"
        else:
            col_margin = "-"
        if st == "squeeze":
            max_open = round_to_tick(it["entry_price"] * 1.01, mode="floor")
            col_buy = f"逆指値 {fmt_price(it['entry_price'])}円\n(上限 {fmt_price(max_open)}円指)"
        elif it["order_type"] == "limit":
            col_buy = f"指値 {fmt_price(it['entry_price'])}円\n({it['limit_disc_pct']:+.1f}%)"
        else:
            col_buy = f"寄付指値\n{fmt_price(it['max_gap_open'])}円"

        if st == "dsc":
            be_trig = round_to_tick(it["entry_price"] * (1.0 + CONFIG["DSC_BE_TRIGGER_PCT"] / 100.0), mode="ceil")
            be_stop = round_to_tick(it["entry_price"] * (1.0 + CONFIG["DSC_BE_LOCK_PCT"] / 100.0), mode="ceil")
            col_sl = f"{fmt_price(it['sl_price'])}円({sl_pct:.1f}%)\n🛡️+{CONFIG['DSC_BE_TRIGGER_PCT']:.0f}%({fmt_price(be_trig)})→{fmt_price(be_stop)}"
        else:
            col_sl = f"{fmt_price(it['sl_price'])}円\n({sl_pct:.1f}%)"

        if is_m4_mode:
            trig_p = it["tp_price"] if st == "dsc" else trail_trig
            trig_pct = tp_pct if st == "dsc" else 2.5
            col_tp = f"{fmt_price(trig_p)}円(+{trig_pct:.1f}%)\n超→高値-1%逆指"
            col_end = f"最終 {day10_str} 引成\n(DSC10日保有)" if st == "dsc" else f"{day5_str} {fmt_price(cut5_line)}未満引成\n最終 {day10_str} 引成"
        else:
            col_tp = f"指値 {fmt_price(it['tp_price'])}円\n(+{tp_pct:.1f}%)"
            col_end = f"最終 {day10_str} 引成\n(RR 1:{it['rr']:.2f})"
        rows.append([str(idx), str(it["code"]), col_name, st_short, col_close, col_margin, col_buy, col_tp, col_sl, col_end])

    fig_h = max(2.4, 1.15 + len(rows) * 0.78)
    fig, ax = plt.subplots(figsize=(16.2, fig_h), dpi=300)
    ax.axis("off")
    title_mode = "利益追従モード" if is_m4_mode else "固定利確モード"
    ax.set_title(f"優先発注リスト（推奨上限 {max_slots}枠） {date_str} → {next_str} 向け【{title_mode}】", fontsize=14, fontweight="bold", loc="left", pad=14)
    table = ax.table(cellText=rows, colLabels=headers, colWidths=[0.04, 0.06, 0.14, 0.095, 0.09, 0.09, 0.13, 0.135, 0.135, 0.085], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8.8)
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
    warn_badge = " 🚨**要システム点検（詳細はテキストチャンネル確認）**" if has_health_alert else ""
    caption = f"📊 **{date_str} → {next_str} 向け 優先発注表（上位{len(target_items)}銘柄 / 推奨上限{max_slots}枠 / {title_mode}）**{warn_badge}"
    with open(out_path, "rb") as f:
        res = requests.post(TABLE_WEBHOOK_URL, data={"content": caption}, files={"file": (out_path, f, "image/png")}, timeout=25)
        res.raise_for_status()

# ==============================================================================
# screen.py [Part 11 / 12]
# ==============================================================================
import json

POSITION_STATE_FILE = "positions.json"
POSITION_INPUT_CHANNEL_ID = os.environ.get("DISCORD_POSITION_CHANNEL_ID", "").strip()

def load_and_sync_positions(today: datetime.date) -> list[dict[str, Any]]:
    state: dict[str, Any] = {"processed_msg_ids": [], "positions": []}
    if os.path.exists(POSITION_STATE_FILE):
        try:
            with open(POSITION_STATE_FILE, "r", encoding="utf-8") as f:
                state = json.load(f)
        except Exception as e:
            print(f"[Warn] positions.json 読み込みエラー: {e}")

    positions: list[dict[str, Any]] = state.get("positions", [])
    processed = set(state.get("processed_msg_ids", []))

    if BOT_TOKEN and POSITION_INPUT_CHANNEL_ID:
        try:
            host = "discord.com"
            url = f"https://{host}/api/v10/channels/{POSITION_INPUT_CHANNEL_ID}/messages?limit=20"
            res = requests.get(url, headers={"Authorization": f"Bot {BOT_TOKEN}"}, timeout=15)
            res.raise_for_status()
            msgs = res.json()
            msgs.reverse()
            for msg in msgs:
                msg_id = msg["id"]
                if msg_id in processed or msg.get("author", {}).get("bot"):
                    continue
                text = msg.get("content", "").strip()
                ts = datetime.datetime.fromisoformat(msg["timestamp"]).astimezone(JST)
                default_date_str = ts.strftime("%Y-%m-%d")
                for line in text.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    del_m = re.search(r"\b([0-9A-Za-z]{4})\b.*(?:決済|売却|利確|損切|del|close)", line, re.IGNORECASE)
                    del_m2 = re.search(r"(?:del|close|決済|売却)\s*\b([0-9A-Za-z]{4})\b", line, re.IGNORECASE)
                    if del_m or del_m2:
                        c_del = (del_m or del_m2).group(1).upper()
                        positions = [p for p in positions if p["code"] != c_del]
                        continue
                    m = re.match(r"^([0-9A-Za-z]{4})\s+([0-9]+(?:\.[0-9]+)?)(.*)$", line)
                    if m:
                        c_add = m.group(1).upper()
                        ep = float(m.group(2))
                        rest = m.group(3).strip()
                        ed_str = default_date_str
                        d_md = re.search(r"(\d{1,2})/(\d{1,2})", rest)
                        if d_md:
                            ed_str = datetime.date(today.year, int(d_md.group(1)), int(d_md.group(2))).strftime("%Y-%m-%d")
                        positions = [p for p in positions if p["code"] != c_add]
                        positions.append({"code": c_add, "entry_price": ep, "entry_date": ed_str, "mode": "通常"})
        except Exception as e:
            print(f"[Warn] Discord保有チャンネル同期スキップ: {e}")

    return positions

def evaluate_held_positions(
    positions: list[dict[str, Any]],
    analyzed_map: dict[str, dict[str, Any]],
) -> list[str]:
    if not positions:
        return ["📌 **【保有銘柄 確定終値診断】** 現在保有中の銘柄はありません（空き枠あり）"]

    lines = [f"📌 **【保有銘柄 確定終値診断】**（現在 **{len(positions)}銘柄** 保有中）"]
    for p in positions:
        code = str(p["code"]).upper()
        entry = float(p["entry_price"])
        ind = analyzed_map.get(code)

        if ind is None:
            try:
                raw = yf.download(f"{code}.T", period="6mo", progress=False)
                df = normalize_ohlcv_df(raw)
                if df is not None and len(df) >= 26:
                    c_s = df["Close"]
                    close_p = float(c_s.iloc[-1])
                    ma5_p = float(c_s.rolling(5).mean().iloc[-1])
                    ma25_p = float(c_s.rolling(25).mean().iloc[-1])
                    delta = c_s.diff()
                    gain = delta.clip(lower=0).rolling(14).mean()
                    loss = (-delta.clip(upper=0)).rolling(14).mean()
                    rs = gain / loss.replace(0, float("nan"))
                    rsi_s = 100 - (100 / (1 + rs))
                    rsi_p = float(rsi_s.iloc[-1]) if pd.notna(rsi_s.iloc[-1]) else 50.0
                    ind = {"name": code, "close": close_p, "ma5": ma5_p, "ma25": ma25_p, "rsi": rsi_p}
            except Exception:
                pass

        if ind is None:
            lines.append(f"・**[{code}]** 買値: {fmt_price(entry)}円 → 終値データ取得失敗")
            continue

        name = ind.get("name", code)
        close_p = float(ind["close"])
        ma5_p = float(ind["ma5"])
        ma25_p = float(ind["ma25"])
        rsi_p = float(ind["rsi"])
        pnl_pct = ((close_p - entry) / entry) * 100.0
        pnl_100 = (close_p - entry) * 100.0

        reasons: list[str] = []
        if pnl_pct <= -3.0:
            reasons.append(f"含み損{pnl_pct:.1f}%")
        if close_p < ma25_p:
            reasons.append("25MA割れ")
        if rsi_p <= 32.0:
            reasons.append(f"RSI低下({rsi_p:.1f})")

        if reasons:
            status_badge = f"🔴 **要監視**（{', '.join(reasons)}）"
        else:
            warn_reasons: list[str] = []
            if pnl_pct <= -1.5:
                warn_reasons.append(f"含み損{pnl_pct:.1f}%")
            if close_p < ma5_p:
                warn_reasons.append("5MA割れ")
            if rsi_p <= 40.0:
                warn_reasons.append(f"RSI弱含み({rsi_p:.1f})")
            status_badge = f"🟡 **注意**（{', '.join(warn_reasons)}）" if warn_reasons else "🟢 **順調**"

        lines.append(
            f"・**[{code}] {name}**｜{status_badge}\n"
            f"　買値: `{fmt_price(entry)}円` → 終値: **`{fmt_price(close_p)}円`**｜"
            f"損益: **`{pnl_pct:+.2f}%` ({pnl_100:+,.0f}円/100株)**｜RSI(14): `{rsi_p:.1f}`"
        )
    return lines
def send_no_new_buy_to_table_channel() -> None:
    if not TABLE_WEBHOOK_URL:
        return
    res = requests.post(TABLE_WEBHOOK_URL, json={"content": "新規買いなし"}, timeout=20)
    res.raise_for_status()

def build_trade_guide(item: dict[str, Any], day5_td: datetime.date, day10_td: datetime.date, is_m4_mode: bool) -> str:
    st = item["strategy_key"]
    day5_str = f"{day5_td.month}/{day5_td.day}({WEEKDAY_JP[day5_td.weekday()]})"
    day10_str = f"{day10_td.month}/{day10_td.day}({WEEKDAY_JP[day10_td.weekday()]})"
    tp_pct = ((item["tp_price"] - item["entry_price"]) / item["entry_price"]) * 100
    sl_pct = ((item["sl_price"] - item["entry_price"]) / item["entry_price"]) * 100
    trail_trig = round_to_tick(item["entry_price"] * 1.025, mode="ceil")
    cut5_line = round_to_tick(item["entry_price"] * 1.005, mode="ceil")

    if st == "squeeze":
        max_stop_open = round_to_tick(item["entry_price"] * 1.01, mode="floor")
        entry_line = f"🛒 **買い**：**逆指値 {fmt_price(item['entry_price'])}円以上（上限 {fmt_price(max_stop_open)}円指値）**（当日限り）"
    elif item["order_type"] == "limit":
        entry_line = f"🛒 **買い**：**指値 {fmt_price(item['entry_price'])}円**（前日比 {item['limit_disc_pct']:+.2f}% / 当日限り）"
    else:
        entry_line = f"🛒 **買い**：**寄付指値 {fmt_price(item['max_gap_open'])}円**"

    guard_line = ""
    if st == "dsc":
        be_trig = round_to_tick(item["entry_price"] * (1.0 + CONFIG["DSC_BE_TRIGGER_PCT"] / 100.0), mode="ceil")
        be_stop = round_to_tick(item["entry_price"] * (1.0 + CONFIG["DSC_BE_LOCK_PCT"] / 100.0), mode="ceil")
        guard_line = (
            f"\n🛡️ **建値ガード**：目安 **+{CONFIG['DSC_BE_TRIGGER_PCT']:.1f}%（{fmt_price(be_trig)}円）** 到達で、"
            f"逆指値を **買値+{CONFIG['DSC_BE_LOCK_PCT']:.1f}%（{fmt_price(be_stop)}円）** へ引上（※実際は約定値基準で設定）"
        )

    if is_m4_mode:
        trig_p = item["tp_price"] if st == "dsc" else trail_trig
        trig_pct = tp_pct if st == "dsc" else 2.5
        end_line = f"⏰ **期限**：最終 {day10_str} 引成（DSCは5日撤退なし）" if st == "dsc" else f"⏰ **撤退**：{day5_str} **{fmt_price(cut5_line)}円** 未満で引成｜最終 {day10_str} 引成"
        exit_lines = (
            f"🎯 **利確**：**{fmt_price(trig_p)}円（+{trig_pct:.1f}%）** 超えたら、高値 **-1.0%** で**逆指値成売り**（上限なし）\n"
            f"🛑 **損切り**：**{fmt_price(item['sl_price'])}円（{sl_pct:.1f}%）** 割れで**逆指値成売り**{guard_line}\n"
            f"{end_line}"
        )
    else:
        exit_lines = (
            f"🎯 **利確**：**{fmt_price(item['tp_price'])}円（+{tp_pct:.1f}%）** で**指値売り**\n"
            f"🛑 **損切り**：**{fmt_price(item['sl_price'])}円（{sl_pct:.1f}%）** 割れで**逆指値成売り**{guard_line}\n"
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

    expected_latest_td = get_latest_trading_day(today)
    next_td = get_next_trading_day(today)
    day5_td = get_nth_trading_day(next_td, 5)
    day10_td = get_nth_trading_day(next_td, 10)
    date_str = f"{today.year}/{today.month:02d}/{today.day:02d}({WEEKDAY_JP[today.weekday()]})"
    next_str = f"{next_td.month:02d}/{next_td.day:02d}({WEEKDAY_JP[next_td.weekday()]})"

    held_positions = load_and_sync_positions(today)

    nikkei_msg, _, nikkei_ok = get_nikkei_status()
    is_m4_mode, topix_exit_msg, topix_ok = get_topix_exit_regime()
    tickers = get_prime_tickers()
    if not tickers:
        send_discord([f"⚠️ **スクリーニング失敗** ({date_str}): 東証プライム銘柄リストを取得できませんでした。"])
        return

    codes = list(tickers.keys())
    chunk_size = CONFIG["CHUNK_SIZE"]
    analyzed: list[dict[str, Any]] = []
    vol_ratios: list[float] = []
    latest_bar_dates: list[datetime.date] = []
    pre_panic_crash_count = 0

    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        try:
            data = yf.download(chunk, period=CONFIG["HISTORY_PERIOD"], group_by="ticker", threads=True, progress=False)
            for code in chunk:
                df = extract_ticker_df(data, code, len(chunk))
                if df is None:
                    continue
                if hasattr(df.index[-1], "date"):
                    latest_bar_dates.append(df.index[-1].date())
                ind = calc_indicators(df)
                if ind is None:
                    continue
                vol_ratios.append(ind["vol_today_ratio"])
                if ind["is_rpo"] and ind["kairi_25"] <= -7.0 and ind["vol_20d"] >= ind["est_shares"] * CONFIG["DSC_MIN_VOL_MULT"]:
                    pre_panic_crash_count += 1
                name, sector = tickers[code]
                analyzed.append({"ticker": code, "code": code.replace(".T", ""), "name": name, "sector": sector, **ind})
        except Exception as e:
            print(f"[Warn] チャンク取得エラー ({i}〜): {e}")
        time.sleep(0.5)

    market_universe_count = len(analyzed)
    pre_panic_crash_pct = (pre_panic_crash_count / market_universe_count * 100.0) if market_universe_count > 0 else 0.0
    median_vr = float(np.median(vol_ratios)) if vol_ratios else None
    regime = get_auto_market_regime(next_td, median_vr)
    is_pre_panic_crash = pre_panic_crash_pct >= CONFIG["PRE_PANIC_CRASH_PCT"]

    analyzed_map = {it["code"]: it for it in analyzed}
    position_diag_lines = evaluate_held_positions(held_positions, analyzed_map)
    is_full_positions = len(held_positions) >= regime["max_slots"]

# ==============================================================================
# screen.py [Part 12 / 12]
# ==============================================================================
    strategy_priority = {"dsc": 1, "ma25": 2, "ma5": 3, "rsi": 4, "squeeze": 5}
    market_dsc_count = 0
    raw_hits: list[dict[str, Any]] = []

    for ind in analyzed:
        is_dsc_hit = (
            ind["vol_20d"] >= ind["est_shares"] * CONFIG["DSC_MIN_VOL_MULT"] and ind["is_rpo"] and ind["low"] <= ind["bb_lower"]
            and ind["vol_spike_3d"] >= 1.8 and ind["is_rebound_bar"] and ind["ma25_slope"] <= -0.5 and ind["kairi_25"] <= -15.0
        )
        if is_dsc_hit:
            market_dsc_count += 1
        if not ind["is_tradable"]:
            continue

        cands: list[tuple[str, str, str, float, float, float, str]] = []
        if is_dsc_hit:
            cands.append(("dsc", "🔥1位:ディープセリクラ", "direct", ind["close"], ind["tp_dsc"], ind["sl_dsc"], f"25MA乖離:{ind['kairi_25']:.1f}%"))

        no_overheat = (ind["daily_gain_pct"] < CONFIG["MAX_DAILY_GAIN"]) and (ind["kairi_5"] < CONFIG["MAX_KAIRI_5MA"])

        if no_overheat and ind["had_recent_gc"] and ind["macd"] > 0 and ind["macd"] >= ind["macd_prev"] and ind["low"] < ind["ma25"] and ind["close"] >= ind["ma25"] and ind["is_strong_bull"] and ind["is_rebound_bar"] and ind["ma25_slope_5d"] >= -0.1 and ind["ma25"] > ind["ma75"]:
            cands.append(("ma25", "📈2位:新MA25押し目(指値)", "limit", ind["limit_buy"], ind["tp_from_limit"], ind["sl_limit"], f"出来高:{ind['vol_today_ratio']:.2f}倍"))

        min_k5 = min(ind["kairi_5"], ind["kairi_5_prev"])
        if ind["close"] > ind["ma25"] > ind["ma75"] and ind["ma25"] > ind["ma25_prev"] and ind["ma75"] > ind["ma75_prev"] and ind["rsi"] > 42.0 and ind["close"] > ind["open"] and ind["close"] > ind["prev_close"] and ind["is_rebound_bar"] and min_k5 <= -3.0:
            cands.append(("ma5", "📉3位:MA5乖離押し目(指値)", "limit", ind["limit_buy"], ind["tp_from_limit"], ind["sl_limit"], f"5MA乖離:{min_k5:.1f}%"))

        if no_overheat and ind["ma75"] > ind["ma75_prev"] and ind["ma25"] > ind["ma75"] and ind["rsi_prev"] <= 42.0 and ind["rsi"] > ind["rsi_prev"] and ind["drop_from_30d"] >= CONFIG["MAX_DROP_30D_HIGH"] and ind["close"] > ind["open"] and ind["is_rebound_bar"]:
            cands.append(("rsi", "⚡4位:RSI押し目(成行)", "direct", ind["close"], ind["tp_direct"], ind["sl_direct"], f"RSI:{ind['rsi_prev']:.1f}→{ind['rsi']:.1f}"))

        if CONFIG.get("ENABLE_SQUEEZE", True) and pd.notna(ind["bb_width_q20"]) and (-50.0 <= ind["drop_from_60d"] <= -15.0) and (ind["bb_width_now"] <= ind["bb_width_q20"]) and (ind["range_contraction_ratio"] <= 0.55) and (-3.0 <= ind["kairi_25"] <= 3.0) and (ind["ma25_slope_5d"] >= -1.5) and (ind["vol_dry_ratio"] <= 0.40) and (ind["macd"] > ind["macd_sig"]) and (0.2 <= ind["dist_to_break_pct"] <= 3.5):
            cands.append(("squeeze", "📐5位:三角保ち合い(逆指値)", "stop", ind["stop_buy_squeeze"], ind["tp_squeeze"], ind["sl_squeeze"], f"ブレイクまで+{ind['dist_to_break_pct']:.1f}%"))

        if not cands:
            continue
        cands.sort(key=lambda x: strategy_priority[x[0]])
        picked = cands if CONFIG["ALLOW_DUPLICATE_SIGNALS"] else [cands[0]]
        for st_key, st_label, o_type, ep, tp_p, sl_p, note in picked:
            rr = (tp_p - ep) / max(ep - sl_p, 0.01)
            if (o_type == "limit" and rr < CONFIG["MIN_RR_LIMIT"]) or (st_key == "rsi" and rr < CONFIG["MIN_RR_DIRECT"]) or (st_key == "squeeze" and rr < CONFIG["MIN_RR_SQUEEZE"]):
                continue
            raw_hits.append({**ind, "strategy_key": st_key, "strategy_label": st_label, "order_type": o_type, "entry_price": ep, "tp_price": tp_p, "sl_price": sl_p, "rr": rr, "note": note})

    market_dsc_pct = (market_dsc_count / market_universe_count * 100.0) if market_universe_count > 0 else 0.0
    is_panic_alert = market_dsc_pct >= CONFIG["PANIC_ALERT_PCT"]
    filtered_hits = [h for h in raw_hits if (h["strategy_key"] == "dsc" and is_panic_alert) or (h["strategy_key"] != "dsc" and not is_pre_panic_crash)]

    ear_passed, excluded_earnings, ear_ok_cnt = filter_out_upcoming_earnings(filtered_hits, next_td)
    exdiv_passed, excluded_ex_div = filter_out_upcoming_ex_dividend(ear_passed, next_td, exclude_days=7)
    final_hits, excluded_margin, margin_ok_cnt = apply_margin_filter(exdiv_passed)
    final_hits.sort(key=lambda x: (strategy_priority[x["strategy_key"]], -x["vol_today_ratio"], -x["rr"]))
    save_log_csv(date_str, final_hits)

    health_alerts: list[str] = []
    mode_bar_date = Counter(latest_bar_dates).most_common(1)[0][0] if latest_bar_dates else None
    bar_date_str = f"{mode_bar_date.month}/{mode_bar_date.day}" if mode_bar_date else "不明"
    if not nikkei_ok or not topix_ok:
        health_alerts.append("指数データ(^N225 / 1306.T)の取得に失敗 → yfinance仕様変更・通信障害を確認")
    if mode_bar_date is None or mode_bar_date < expected_latest_td:
        health_alerts.append(f"株価データが古い可能性（取得最新足: {bar_date_str} / 期待営業日: {expected_latest_td.month}/{expected_latest_td.day}）→ API遅延または休場日判定を確認")
    if not regime.get("calendar_ok", True):
        health_alerts.append("経済指標カレンダー(みんかぶFX/Yahoo)取得失敗 → HTML構造変更の可能性あり")
    if len(filtered_hits) >= 3 and ear_ok_cnt == 0:
        health_alerts.append(f"決算日データの取得が0件（0/{len(filtered_hits)}件）→ yfinance決算仕様変更の可能性あり")
    if len(exdiv_passed) >= 2 and margin_ok_cnt < (len(exdiv_passed) * 0.5):
        health_alerts.append(f"Yahoo信用残の取得率が低下（{margin_ok_cnt}/{len(exdiv_passed)}件）→ HTML仕様変更の可能性あり")

    lines = [
        f"📊 **日本株スイングスクリーニング（厳選5本体制・確定版）** `{date_str}` → 翌営業日 `{next_str}` 向け",
        f"・{nikkei_msg}",
        f"・{topix_exit_msg}",
        f"・相場判定: **{regime['reason']}**（推奨同時保有上限: **{regime['max_slots']}銘柄** / 予算上限: **{CONFIG['MAX_BUDGET']//10000:,}万円** [{budget_src}]）",
        f"・全市場急落率: 暴落警戒 **{pre_panic_crash_pct:.2f}%** ({pre_panic_crash_count}/{market_universe_count}社, 閾値{CONFIG['PRE_PANIC_CRASH_PCT']:.1f}%)｜セリクラ **{market_dsc_pct:.2f}%** ({market_dsc_count}/{market_universe_count}社, 閾値{CONFIG['PANIC_ALERT_PCT']:.1f}%)",
    ]
    if health_alerts:
        lines.append("🚨 **【要システム点検】外部データ取得・鮮度アラート**")
        for ha in health_alerts:
            lines.append(f"　└ ⚠️ {ha}")
    else:
        lines.append(f"・取得データ点検: ✅ 全ソース最新・正常（株価基準日: `{bar_date_str}` / 決算取得: `{ear_ok_cnt}/{len(filtered_hits)}件` / 信用残取得: `{margin_ok_cnt}/{len(exdiv_passed)}件`）")

    lines.append("")
    lines.extend(position_diag_lines)

    if is_panic_alert:
        lines.append(f"\n🚨 **セリクラ警報発令中**（全市場 {market_dsc_pct:.2f}% / {market_dsc_count}社）：ディープセリクラ成行買い解禁！")
    elif is_pre_panic_crash:
        lines.append(f"\n⚠️ **暴落警戒モード**（全市場 {pre_panic_crash_pct:.2f}% / {pre_panic_crash_count}社）：2〜5位の新規エントリー見送り中")
    if excluded_earnings:
        lines.append(f"🗓️ 決算直前除外（{CONFIG['EXCLUDE_EARNINGS_DAYS']}日以内）: " + ", ".join(f"{e['code']}{e['name']}({e['earnings_date']})" for e in excluded_earnings))
    if excluded_ex_div:
        lines.append("💰 配当落ち直前除外（7日以内）: " + ", ".join(f"{d['code']}{d['name']}({d['ex_div_date']}落)" for d in excluded_ex_div))
    if excluded_margin:
        lines.append(f"⚖️ 信用買残過多除外（{CONFIG['MAX_DAYS_TO_COVER']:.1f}日超）: " + ", ".join(f"{m['code']}{m['name']}({m['days_to_cover']:.1f}日)" for m in excluded_margin))

    slot_note = f"保有上限到達中: {len(held_positions)}/{regime['max_slots']}枠" if is_full_positions else f"残り空き枠: {regime['max_slots'] - len(held_positions)}枠"
    lines.append(f"\n🎯 **抽出結果: {len(final_hits)}銘柄**（自動除外フィルター通過済み / **{slot_note}**）")
    if not final_hits:
        lines.append("・本日の条件合致銘柄はありません（無理なエントリーは見送り推奨）")
    else:
        for idx, it in enumerate(final_hits, 1):
            dtc_part = f"｜信用買残/出来高: {it['days_to_cover']:.1f}日" + (f" / 前週比{it['buy_change_pct']:+.1f}%" if it["buy_change_pct"] is not None else "") if it["days_to_cover"] is not None else ""
            lines.append(f"\n**{idx}. [{it['code']}] {it['name']}**（{it['sector']}）｜{it['strategy_label']}\n前日終値: **{fmt_price(it['close'])}円** ({it['daily_gain_pct']:+.1f}%)｜RSI: {it['rsi']:.1f}{dtc_part}｜{it['note']}\n{build_trade_guide(it, day5_td, day10_td, is_m4_mode)}")

    send_discord(lines)

    if is_full_positions:
        send_no_new_buy_to_table_channel()
        print(f"[{date_str}] スクリーニング完了: {len(final_hits)}件通知（保有上限 {len(held_positions)}/{regime['max_slots']}枠 のため画像チャンネルは「新規買いなし」投稿）")
    else:
        send_discord_table_image(final_hits, date_str, next_str, day5_td, day10_td, is_m4_mode, regime["max_slots"], has_health_alert=bool(health_alerts))
        print(f"[{date_str}] スクリーニング完了: {len(final_hits)}件通知 (点検アラート: {len(health_alerts)}件)")

if __name__ == "__main__":
    main()
