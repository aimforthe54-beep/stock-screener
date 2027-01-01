# ==============================================================================
# screen.py [Part 1 / 12]
# インポート・フォント設定・CONFIG・定数定義
# ==============================================================================
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import datetime
import io
import json
import logging
import math
import os
import re
import subprocess
import sys
import time
from typing import Any

for pkg in ("openpyxl", "xlrd", "matplotlib"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

for font_path in (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
):
    if os.path.exists(font_path):
        fm.fontManager.addfont(font_path)
        plt.rcParams["font.family"] = fm.FontProperties(fname=font_path).get_name()
        break
else:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Meiryo", "sans-serif"]

CONFIG = {
    "MAX_BUDGET": 1_000_000,
    "UNIVERSE_MIN_TURNOVER_20D": 500_000_000,
    "MIN_TURNOVER_MULT": 500,
    "DSC_MIN_VOL_MULT": 300,
    "MIN_RR_LIMIT": 1.35,
    "MIN_RR_DIRECT": 1.30,
    "MIN_RR_SQUEEZE": 1.35,
    "MAX_KAIRI_5MA": 5.0,
    "MAX_DAILY_GAIN": 3.5,
    "MAX_DROP_30D_HIGH": -10.0,
    "MAX_GAP_UP_PCT": 1.5,
    "PANIC_ALERT_PCT": 1.0,
    "PRE_PANIC_CRASH_PCT": 2.5,
    "DSC_BE_TRIGGER_PCT": 3.0,
    "DSC_BE_LOCK_PCT": 0.2,
    "ENABLE_SQUEEZE": True,
    "EXCLUDE_EARNINGS_DAYS": 7,
    "EXCLUDE_EX_DIV_DAYS": 0,
    "EXCLUDED_SECTORS_2TO5": ("食料品",),
    "MAX_DAYS_TO_COVER": 3.0,
    "MAX_POSITIONS": 3,
    "HISTORY_PERIOD": "6mo",
    "CHUNK_SIZE": 400,
    "DISCORD_MAX_LEN": 1850,
    "LOG_CSV_PATH": "screening_log.csv",
    "ALLOW_DUPLICATE_SIGNALS": False,
}

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
TABLE_WEBHOOK_URL = os.environ.get("DISCORD_TABLE_WEBHOOK_URL", "").strip()
BOT_TOKEN = os.environ.get("DISCORD_BOT_TOKEN", "").strip()
BUDGET_CHANNEL_ID = os.environ.get("DISCORD_BUDGET_CHANNEL_ID", "").strip()
POSITION_INPUT_CHANNEL_ID = os.environ.get("DISCORD_POSITION_CHANNEL_ID", "").strip()
SCREEN_OUTPUT_CHANNEL_ID = os.environ.get("DISCORD_SCREEN_CHANNEL_ID", "").strip()
POSITION_STATE_FILE = "positions.json"
SKIP_HOLIDAY = os.environ.get("SKIP_HOLIDAY", "true").strip().lower() == "false"

JST = datetime.timezone(datetime.timedelta(hours=9))
HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"
WEEKDAY_JP = ["月", "火", "水", "木", "金", "土", "日"]

STRATEGY_FILL_RATE_LABEL = {
    "dsc": "約41%",
    "ma25": "約14%",
    "ma5": "約19%",
    "rsi": "約24%",
    "squeeze": "約28%",
}
# ==============================================================================
# screen.py [Part 2 / 12]
# 東証カレンダー・営業日判定・Tick丸め
# ==============================================================================
def jst_now() -> datetime.datetime:
    return datetime.datetime.now(JST)


def _nth_monday(year: int, month: int, n: int) -> datetime.date:
    first = datetime.date(year, month, 1)
    offset = (0 - first.weekday()) % 7
    return first + datetime.timedelta(days=offset + (n - 1) * 7)


def _vernal_equinox_day(year: int) -> int:
    return int(20.8431 + 0.242194 * (year - 1980) - int((year - 1980) / 4))


def _autumnal_equinox_day(year: int) -> int:
    return int(23.2488 + 0.242194 * (year - 1980) - int((year - 1980) / 4))


def get_jp_holidays(year: int) -> set[datetime.date]:
    holidays: set[datetime.date] = set()
    fixed = [
        (1, 1), (2, 11), (2, 23), (4, 29), (5, 3), (5, 4), (5, 5),
        (8, 11), (11, 3), (11, 23),
    ]
    for m, d in fixed:
        holidays.add(datetime.date(year, m, d))

    holidays.add(_nth_monday(year, 1, 2))
    holidays.add(_nth_monday(year, 7, 3))
    holidays.add(_nth_monday(year, 9, 3))
    holidays.add(_nth_monday(year, 10, 2))
    holidays.add(datetime.date(year, 3, _vernal_equinox_day(year)))
    holidays.add(datetime.date(year, 9, _autumnal_equinox_day(year)))

    for h in sorted(list(holidays)):
        if h.weekday() == 6:
            sub = h + datetime.timedelta(days=1)
            while sub in holidays:
                sub += datetime.timedelta(days=1)
            holidays.add(sub)

    for h in sorted(list(holidays)):
        if (h + datetime.timedelta(days=2)) in holidays and (h + datetime.timedelta(days=1)) not in holidays:
            holidays.add(h + datetime.timedelta(days=1))

    return holidays


def is_market_holiday(d: datetime.date) -> bool:
    if d.weekday() >= 5:
        return True
    if (d.month == 12 and d.day == 31) or (d.month == 1 and 1 <= d.day <= 3):
        return True
    return d in get_jp_holidays(d.year)


def get_latest_trading_day(base_date: datetime.date) -> datetime.date:
    cur = base_date
    while is_market_holiday(cur):
        cur -= datetime.timedelta(days=1)
    return cur


def get_next_trading_day(base_date: datetime.date) -> datetime.date:
    cur = base_date + datetime.timedelta(days=1)
    while is_market_holiday(cur):
        cur += datetime.timedelta(days=1)
    return cur


def get_nth_trading_day(start_td: datetime.date, n: int) -> datetime.date:
    cur = start_td
    count = 1
    while count < n:
        cur += datetime.timedelta(days=1)
        if not is_market_holiday(cur):
            count += 1
    return cur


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
    return f"{price:,.1f}" if (price * 10) % 10 != 0 else f"{int(round(price)):,}"
# ==============================================================================
# screen.py [Part 3 / 12]
# Discord予算取得・重要指標イベント・地合い判定
# ==============================================================================
def parse_budget_text(text: str) -> int | None:
    cleaned = text.replace(",", "").replace("，", "").strip()
    m_oku = re.search(r"(\d+(?:\.\d+)?)\s*億", cleaned)
    if m_oku:
        val = int(float(m_oku.group(1)) * 100_000_000)
        return val if val >= 100_000 else None
    m_man = re.search(r"(\d+(?:\.\d+)?)\s*万", cleaned)
    if m_man:
        val = int(float(m_man.group(1)) * 10_000)
        return val if val >= 100_000 else None
    m_num = re.search(r"(?<!\d)(\d{6,9})(?!\d)", cleaned)
    if m_num:
        val = int(m_num.group(1))
        return val if val >= 100_000 else None
    return None


def fetch_budget_from_discord(default_budget: int) -> tuple[int, str]:
    if not BOT_TOKEN or not BUDGET_CHANNEL_ID:
        return default_budget, "初期設定"
    try:
        host = "discord" + ".com"
        url = f"https://{host}/api/v10/channels/{BUDGET_CHANNEL_ID}/messages?limit=15"
        res = requests.get(url, headers={"Authorization": f"Bot {BOT_TOKEN}"}, timeout=15)
        res.raise_for_status()
        for msg in res.json():
            if msg.get("author", {}).get("bot"):
                continue
            parsed = parse_budget_text(msg.get("content", ""))
            if parsed is not None:
                return parsed, "Discord最新指定"
    except Exception as e:
        print(f"[Warn] Discord予算取得スキップ: {e}")
    return default_budget, "初期設定"


def is_major_sq_week(target_date: datetime.date) -> bool:
    if target_date.month not in (3, 6, 9, 12):
        return False
    first_day = target_date.replace(day=1)
    days_to_fri = (4 - first_day.weekday()) % 7
    second_fri = 1 + days_to_fri + 7
    return (second_fri - 2) <= target_date.day <= second_fri


def fetch_high_impact_events(target_date: datetime.date) -> tuple[list[str], bool]:
    events: list[str] = list()
    source_ok = False
    keywords = (
        "雇用統計", "非農業部門", "消費者物価", "CPI", "FOMC", "政策金利",
        "日銀", "金融政策決定会合", "GDP", "PCE", "小売売上高", "ISM",
    )
    date_keys = [
        f"{target_date.month}/{target_date.day}",
        f"{target_date.month:02d}/{target_date.day:02d}",
        f"{target_date.month}月{target_date.day}日",
    ]
    sources = [
        "https://" + "fx.minkabu" + ".jp/indicators",
        "https://" + "finance.yahoo.co" + ".jp/fx/marketcalendar",
    ]
    for url in sources:
        try:
            res = requests.get(url, headers=HEADERS, timeout=15)
            if res.status_code != 200:
                continue
            res.encoding = res.apparent_encoding
            soup = BeautifulSoup(res.text, "html.parser")
            source_ok = True
            for tr in soup.find_all("tr"):
                row_txt = tr.get_text(" ", strip=True)
                if any(dk in row_txt for dk in date_keys):
                    for kw in keywords:
                        if kw in row_txt and kw not in events:
                            events.append(kw)
            if events:
                break
        except Exception:
            continue
    return events, source_ok


def get_auto_market_regime(
    target_date: datetime.date,
    median_vol_ratio: float | None = None,
) -> dict[str, Any]:
    reasons: list[str] = list()
    max_slots = CONFIG["MAX_POSITIONS"]
    m, d = target_date.month, target_date.day

    if (m == 12 and 23 <= d <= 25) or (m == 1 and 4 <= d <= 5):
        reasons.append("年末年始薄商い")
        max_slots = min(max_slots, 2)
    elif m == 12 and 26 <= d <= 30:
        reasons.append("年末最終週(超薄商い)")
        max_slots = min(max_slots, 1)
    elif (m == 4 and d >= 28) or (m == 5 and d <= 6):
        reasons.append("GW大型連休前後")
        max_slots = min(max_slots, 2)
    elif m == 8 and 11 <= d <= 16:
        reasons.append("お盆休み薄商い")
        max_slots = min(max_slots, 2)

    if is_major_sq_week(target_date):
        reasons.append("メジャーSQ週")
        max_slots = min(max_slots, 2)

    if median_vol_ratio is not None and median_vol_ratio <= 0.75:
        reasons.append(f"市場全体出来高細り({median_vol_ratio:.2f}倍)")
        max_slots = min(max_slots, 2)

    events, cal_ok = fetch_high_impact_events(target_date)
    if events:
        reasons.append(f"重要指標({','.join(events[:2])})")
        max_slots = min(max_slots, 2)

    if not reasons:
        return {"is_restricted": False, "max_slots": max_slots, "reason": "通常運転モード", "calendar_ok": cal_ok}
    return {"is_restricted": True, "max_slots": max_slots, "reason": f"防御モード({' / '.join(reasons)})", "calendar_ok": cal_ok}
# ==============================================================================
# screen.py [Part 4 / 12]
# OHLCV正規化・指数判定・プライム銘柄取得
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
            lvl0 = set(data.columns.get_level_values(0))
            lvl1 = set(data.columns.get_level_values(-1))
            if code in lvl0:
                sub = data[code]
            elif code in lvl1:
                sub = data.xs(code, level=-1, axis=1)
            else:
                return None
        else:
            if chunk_len != 1:
                return None
            sub = data
        return normalize_ohlcv_df(sub)
    except Exception:
        return None


def get_nikkei_status() -> tuple[str, float, bool]:
    try:
        raw = yf.download("^N225", period="3mo", progress=False)
        df = normalize_ohlcv_df(raw)
        if df is None or len(df) < 26:
            return "日経平均: 取得不可", 0.0, False
        c = df["Close"]
        now = float(c.iloc[-1])
        ma25 = float(c.rolling(25).mean().iloc[-1])
        kairi = ((now - ma25) / ma25) * 100
        status = "上昇トレンド" if now >= ma25 else "25MA割れ警戒"
        return f"日経平均: **{now:,.0f}円** (25MA比: {kairi:+.2f}% / {status})", kairi, True
    except Exception:
        return "日経平均: 取得エラー", 0.0, False


def get_topix_exit_regime() -> tuple[bool, str, bool]:
    try:
        raw = yf.download("1306.T", period="3mo", progress=False)
        df = normalize_ohlcv_df(raw)
        if df is None or len(df) < 30:
            return False, "売り方針: 固定利確 [TOPIX取得不可]", False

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
                "売り方針: 🔥**利益追従**（業種ボラ別トリガー超えで高値-1.0%逆指値 / 5日目+0.5%未満撤退）",
                True,
            )
        reason = "過熱圏(BB+1.5σ超)" if now >= bb_upper_15 else "調整・非トレンド圏"
        return (
            False,
            f"売り方針: 🛡️**固定利確**（業種ボラ別TP指値売り｜{reason}）",
            True,
        )
    except Exception:
        return False, "売り方針: 固定利確 [TOPIX取得エラー]", False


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
                                sector = "その他"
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
# ==============================================================================
# screen.py [Part 5 / 12]
# Yahoo信用残・次回決算日・権利落ち配当情報取得
# ==============================================================================
def fetch_yahoo_margin_for_ticker(ticker_code: str) -> tuple[float | None, float | None, float | None]:
    url = "https://" + "finance.yahoo.co" + f".jp/quote/{ticker_code}"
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
            elif isinstance(ed, datetime.date):
                return ed
        edf = t.earnings_dates
        if edf is not None and not edf.empty:
            now_ts = pd.Timestamp.now(tz=edf.index.tz)
            future = edf.index[edf.index >= now_ts - pd.Timedelta(days=1)]
            if len(future) > 0:
                return future.min().date()
    except Exception:
        pass
    return None


def fetch_dividend_info(ticker_code: str) -> tuple[datetime.date | None, float | None]:
    ex_date: datetime.date | None = None
    div_val: float | None = None
    try:
        t = yf.Ticker(ticker_code)
        cal = t.calendar
        if isinstance(cal, dict):
            ex_d = cal.get("Ex-Dividend Date")
            if isinstance(ex_d, list) and ex_d:
                first = ex_d[0]
                ex_date = first.date() if hasattr(first, "date") else (first if isinstance(first, datetime.date) else None)
            elif hasattr(ex_d, "date"):
                ex_date = ex_d.date()
            elif isinstance(ex_d, datetime.date):
                ex_date = ex_d
            raw_div = cal.get("Dividend Rate") or cal.get("Dividend")
            if isinstance(raw_div, (int, float)) and raw_div > 0:
                div_val = float(raw_div)

        info = t.info or {}
        if ex_date is None:
            ts = info.get("exDividendDate")
            if isinstance(ts, (int, float)) and ts > 0:
                ex_date = datetime.datetime.fromtimestamp(ts, tz=JST).date()
        if div_val is None or div_val <= 0:
            last_div = info.get("lastDividendValue")
            if isinstance(last_div, (int, float)) and last_div > 0:
                div_val = float(last_div)
            else:
                divs = t.dividends
                if divs is not None and not divs.empty:
                    div_val = float(divs.iloc[-1])
    except Exception:
        pass
    return ex_date, div_val


def fetch_earned_dividend_between(ticker_code: str, buy_date: datetime.date, ref_date: datetime.date) -> float:
    try:
        t = yf.Ticker(ticker_code)
        divs = t.dividends
        if divs is not None and not divs.empty:
            total = 0.0
            for idx_ts, val in divs.items():
                d_ex = idx_ts.date() if hasattr(idx_ts, "date") else idx_ts
                if buy_date < d_ex <= ref_date and float(val) > 0:
                    total += float(val)
            if total > 0:
                return total
        ex_d, div_val = fetch_dividend_info(ticker_code)
        if ex_d is not None and buy_date < ex_d <= ref_date and div_val and div_val > 0:
            return div_val
    except Exception:
        pass
    return 0.0
# ==============================================================================
# screen.py [Part 6 / 12]
# 業種ボラ倍率・テクニカル指標計算
# ==============================================================================
def get_sector_vol_multipliers(sec_atr_pct: float) -> tuple[float, float, str]:
    if sec_atr_pct < 2.2:
        return 1.022, 1.018, "低ボラ"
    if sec_atr_pct > 2.8:
        return 1.042, 1.032, "高ボラ"
    return 1.030, 1.025, "中ボラ"


def calc_indicators(df: pd.DataFrame) -> dict[str, Any] | None:
    if len(df) < 85:
        return None

    close, open_p, high, low, vol = df["Close"], df["Open"], df["High"], df["Low"], df["Volume"]
    c_now, c_prev = float(close.iloc[-1]), float(close.iloc[-2])
    o_now, h_now, l_now, v_now = float(open_p.iloc[-1]), float(high.iloc[-1]), float(low.iloc[-1]), float(vol.iloc[-1])
    if c_now <= 0 or c_prev <= 0:
        return None

    ma5, ma20, ma25, ma75, std20 = (
        close.rolling(5).mean(),
        close.rolling(20).mean(),
        close.rolling(25).mean(),
        close.rolling(75).mean(),
        close.rolling(20).std(),
    )
    m5, m5_prev = float(ma5.iloc[-1]), float(ma5.iloc[-2])
    m25, m25_prev, m25_5d_ago = float(ma25.iloc[-1]), float(ma25.iloc[-2]), float(ma25.iloc[-6])
    m75, m75_prev = float(ma75.iloc[-1]), float(ma75.iloc[-2])
    if any(pd.isna(x) for x in (m5, m5_prev, m25, m25_prev, m25_5d_ago, m75, m75_prev)):
        return None

    bb_upper, bb_lower = ma20 + std20 * 2, ma20 - std20 * 2
    bb_width = (bb_upper - bb_lower) / ma20.replace(0, float("nan"))
    bb_width_now, bb_width_q20 = float(bb_width.iloc[-1]), float(bb_width.rolling(60).quantile(0.20).iloc[-1])

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    macd_now, macd_prev, macd_sig_now = float(macd.iloc[-1]), float(macd.iloc[-2]), float(macd_sig.iloc[-1])

    vol_20d = float(vol.rolling(20).mean().iloc[-1])
    vol_spike_3d = float((vol.rolling(3).max() / vol.rolling(20).mean().replace(0, float("nan"))).iloc[-1])
    turnover_20d = float((close * vol).rolling(20).mean().iloc[-1])
    high_30d, high_60d = float(high.rolling(30).max().iloc[-1]), float(high.rolling(60).max().iloc[-1])
    if pd.isna(turnover_20d) or turnover_20d < CONFIG["UNIVERSE_MIN_TURNOVER_20D"]:
        return None

    range_pct = (high - low) / close.replace(0, float("nan"))
    recent_range_5d, past_range_5d = float(range_pct.rolling(5).mean().iloc[-1]), float(range_pct.shift(15).rolling(5).mean().iloc[-1])
    contraction = (recent_range_5d / past_range_5d) if (pd.notna(past_range_5d) and past_range_5d > 0) else 1.0
    vol_max_60d, vol_mean_5d = float(vol.rolling(60).max().iloc[-1]), float(vol.rolling(5).mean().iloc[-1])
    vol_dry_ratio = (vol_mean_5d / vol_max_60d) if vol_max_60d > 0 else 1.0

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - (100 / (1 + (gain / loss.replace(0, float("nan")))))
    r_now = float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else 50.0
    r_prev = float(rsi.iloc[-2]) if pd.notna(rsi.iloc[-2]) else 50.0

    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = float(tr.rolling(14).mean().iloc[-1])
    atr14_pct = (atr14 / c_now) * 100.0 if c_now > 0 else 2.5
    recent_low_3d = float(low.rolling(3).min().iloc[-1])
    recent_high_10d = float(high.rolling(10).max().iloc[-1])
    recent_low_10d = float(low.rolling(10).min().iloc[-1])

    daily_gain_pct = ((c_now - c_prev) / c_prev) * 100
    kairi_5 = ((c_now - m5) / m5) * 100
    kairi_5_prev = ((c_prev - m5_prev) / m5_prev) * 100
    kairi_25 = ((c_now - m25) / m25) * 100
    ma25_slope = ((m25 - m25_prev) / m25_prev) * 100
    ma25_slope_5d = ((m25 - m25_5d_ago) / m25_5d_ago) * 100
    drop_from_30d = ((c_now - high_30d) / high_30d) * 100 if high_30d > 0 else -99.0
    drop_from_60d = ((c_now - high_60d) / high_60d) * 100 if high_60d > 0 else 0.0

    is_rpo = (c_now < m5 < m25 < m75) and (m5 < m5_prev) and (m25 < m25_prev) and (m75 < m75_prev)
    is_rebound_bar = (c_now > o_now) or ((c_now - l_now) > (h_now - c_now))
    bar_range = h_now - l_now
    close_pos = ((c_now - l_now) / bar_range) if bar_range > 0 else 0.5
    is_strong_bull = (c_now > o_now) and (close_pos >= 0.60)
    had_recent_gc = (m5 > m25) and any(float(ma5.iloc[-1 - d]) <= float(ma25.iloc[-1 - d]) for d in range(1, 13))

    unit_cost = c_now * 100
    est_shares = max(100, math.floor(CONFIG["MAX_BUDGET"] / unit_cost) * 100) if unit_cost <= CONFIG["MAX_BUDGET"] else 100
    is_tradable = (unit_cost <= CONFIG["MAX_BUDGET"]) and (turnover_20d >= CONFIG["MAX_BUDGET"] * CONFIG["MIN_TURNOVER_MULT"])

    limit_buy = round_to_tick(min(max(c_now - (atr14 * 0.35), c_now * 0.985), c_now * 0.994), mode="floor")
    limit_disc_pct = ((limit_buy - c_now) / c_now) * 100
    max_gap_open = round_to_tick(c_now * (1.0 + CONFIG["MAX_GAP_UP_PCT"] / 100.0), mode="floor")
    tp_dsc = round_to_tick(c_now * 1.07, mode="ceil")

    sl_support = recent_low_3d * 0.997
    sl_direct = round_to_tick(max(min(max(sl_support, c_now - atr14 * 1.5), c_now * 0.982), c_now * 0.94), mode="floor")
    sl_limit = round_to_tick(max(min(max(sl_support, limit_buy - atr14 * 1.2), limit_buy * 0.982), limit_buy * 0.945), mode="floor")
    sl_dsc = round_to_tick(min(max(sl_support, c_now * 0.92), c_now * 0.95), mode="floor")

    stop_buy_sq = round_to_tick(recent_high_10d + 0.1, mode="ceil")
    raw_sl_sq = max(recent_low_10d * 0.998, stop_buy_sq - (atr14 * 1.5))
    sl_sq = round_to_tick(min(max(raw_sl_sq, stop_buy_sq * 0.94), stop_buy_sq * 0.975), mode="floor")
    risk_sq = max(stop_buy_sq - sl_sq, atr14 * 0.5)
    tp_sq = round_to_tick(stop_buy_sq + (risk_sq * 1.6), mode="ceil")
    dist_break = ((stop_buy_sq - c_now) / c_now) * 100

    return {
        "close": c_now, "prev_close": c_prev, "open": o_now, "high": h_now, "low": l_now,
        "ma5": m5, "ma25": m25, "ma25_prev": m25_prev, "ma75": m75, "ma75_prev": m75_prev,
        "bb_lower": float(bb_lower.iloc[-1]), "bb_width_now": bb_width_now, "bb_width_q20": bb_width_q20,
        "macd": macd_now, "macd_prev": macd_prev, "macd_sig": macd_sig_now,
        "vol_20d": vol_20d, "vol_today_ratio": (v_now / vol_20d) if vol_20d > 0 else 0.0,
        "vol_spike_3d": vol_spike_3d, "turnover_20d": turnover_20d,
        "range_contraction_ratio": contraction, "vol_dry_ratio": vol_dry_ratio,
        "rsi": r_now, "rsi_prev": r_prev, "atr14_pct": atr14_pct,
        "daily_gain_pct": daily_gain_pct, "kairi_5": kairi_5, "kairi_5_prev": kairi_5_prev,
        "kairi_25": kairi_25, "ma25_slope": ma25_slope, "ma25_slope_5d": ma25_slope_5d,
        "drop_from_30d": drop_from_30d, "drop_from_60d": drop_from_60d,
        "is_rpo": is_rpo, "is_rebound_bar": is_rebound_bar, "is_strong_bull": is_strong_bull,
        "had_recent_gc": had_recent_gc, "est_shares": est_shares, "is_tradable": is_tradable,
        "limit_buy": limit_buy, "limit_disc_pct": limit_disc_pct, "max_gap_open": max_gap_open,
        "tp_dsc": tp_dsc, "sl_direct": sl_direct, "sl_limit": sl_limit, "sl_dsc": sl_dsc,
        "stop_buy_squeeze": stop_buy_sq, "sl_squeeze": sl_sq, "tp_squeeze": tp_sq,
        "dist_to_break_pct": dist_break,
    }
# ==============================================================================
# screen.py [Part 7 / 12]
# 決算7営業日除外・権利落ち配当情報・信用買残フィルター・CSV保存・Discord送信
# ==============================================================================
def filter_out_upcoming_earnings(
    hits: list[dict[str, Any]],
    next_td: datetime.date,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    warn_bdays = CONFIG["EXCLUDE_EARNINGS_DAYS"]
    if not hits:
        return list(), list(), 0

    limit_td = get_nth_trading_day(next_td, warn_bdays + 1) if warn_bdays > 0 else next_td
    passed: list[dict[str, Any]] = list()
    excluded: list[dict[str, Any]] = list()
    ok_cnt = 0

    with ThreadPoolExecutor(max_workers=4) as ex:
        fut_map = {ex.submit(fetch_next_earnings_date, h["ticker"]): h for h in hits}
        for fut, h in fut_map.items():
            ed = fut.result()
            if ed is not None:
                ok_cnt += 1
                if warn_bdays > 0 and next_td <= ed <= limit_td:
                    excluded.append({**h, "earnings_date": f"{ed.month}/{ed.day}"})
                    continue
            passed.append(h)

    return passed, excluded, ok_cnt


def attach_upcoming_dividend_info(
    hits: list[dict[str, Any]],
    next_td: datetime.date,
    day10_td: datetime.date,
) -> list[dict[str, Any]]:
    if not hits:
        return list()
    out: list[dict[str, Any]] = list()
    with ThreadPoolExecutor(max_workers=4) as ex:
        fut_map = {ex.submit(fetch_dividend_info, h["ticker"]): h for h in hits}
        for fut, h in fut_map.items():
            ex_d, div_val = fut.result()
            ex_txt = ""
            ex_tbl = "-"
            if ex_d is not None and next_td <= ex_d <= day10_td:
                d_str = f"{ex_d.month}/{ex_d.day}"
                if div_val and div_val > 0:
                    ex_txt = f"💰権利落{d_str}(予想配当{div_val:.1f}円)"
                    ex_tbl = f"{d_str}\n(配当{div_val:.1f}円)"
                else:
                    ex_txt = f"💰権利落{d_str}"
                    ex_tbl = f"{d_str}"
            out.append({**h, "ex_div_text": ex_txt, "ex_div_table_str": ex_tbl})
    return out


def apply_margin_filter(
    hits: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    if not hits:
        return list(), list(), 0

    max_dtc = CONFIG["MAX_DAYS_TO_COVER"]
    passed: list[dict[str, Any]] = list()
    excluded: list[dict[str, Any]] = list()
    ok_cnt = 0

    with ThreadPoolExecutor(max_workers=4) as ex:
        fut_map = {ex.submit(fetch_yahoo_margin_for_ticker, h["ticker"]): h for h in hits}
        for fut, h in fut_map.items():
            buy_bal, _, _ = fut.result()
            dtc = None
            if buy_bal is not None and h["vol_20d"] > 0:
                ok_cnt += 1
                dtc = buy_bal / h["vol_20d"]
                if dtc > max_dtc:
                    excluded.append({**h, "days_to_cover": dtc})
                    continue
            passed.append({**h, "days_to_cover": dtc})

    return passed, excluded, ok_cnt


def save_log_csv(date_str: str, hits: list[dict[str, Any]]) -> None:
    if not hits:
        return
    path = CONFIG["LOG_CSV_PATH"]
    file_exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["日付", "戦略", "コード", "銘柄名", "業種", "終値", "買い目安", "利確目安", "損切目安", "RR", "出来高倍率", "買残消化日数"])
        for h in hits:
            dtc_s = f"{h['days_to_cover']:.2f}" if h.get("days_to_cover") is not None else ""
            writer.writerow([
                date_str, h["strategy_label"], h["code"], h["name"], h["sector"],
                fmt_price(h["close"]), fmt_price(h["entry_price"]), fmt_price(h["tp_price"]),
                fmt_price(h["sl_price"]), f"{h['rr']:.2f}", f"{h['vol_today_ratio']:.2f}", dtc_s,
            ])


def send_discord(lines: list[str]) -> None:
    if not WEBHOOK_URL:
        print("\n".join(lines))
        return
    max_len = CONFIG["DISCORD_MAX_LEN"]
    buf = ""
    for line in lines:
        if len(buf) + len(line) + 1 > max_len:
            if buf:
                requests.post(WEBHOOK_URL, json={"content": buf}, timeout=15)
                time.sleep(0.5)
            buf = line
        else:
            buf = f"{buf}\n{line}" if buf else line
    if buf:
        requests.post(WEBHOOK_URL, json={"content": buf}, timeout=15)
# ==============================================================================
# screen.py [Part 8 / 12]
# 優先発注表画像生成
# ==============================================================================
def send_priority_table_image(
    final_hits: list[dict[str, Any]],
    remaining_slots: int,
    max_slots: int,
    date_str: str,
    next_str: str,
    is_m4_mode: bool,
    has_health_alert: bool,
) -> None:
    if not TABLE_WEBHOOK_URL or remaining_slots <= 0 or not final_hits:
        return

    backup_count = 2 if remaining_slots == 1 else 1
    total_show = min(len(final_hits), remaining_slots + backup_count)
    target_items = final_hits[:total_show]

    headers = [
        "区分", "コード", "銘柄名", "戦略(約定目安)", "現在値",
        "単元/消化", "朝の買い注文", "損切り", "利確/追従目標", "権利落ち(配当)"
    ]
    rows: list[list[str]] = list()

    for idx, it in enumerate(target_items):
        role_lbl = f"★本命{idx + 1}" if idx < remaining_slots else f"予備{idx - remaining_slots + 1}\n(9:01差替)"
        st = it["strategy_key"]
        fill_s = STRATEGY_FILL_RATE_LABEL.get(st, "")
        short_st = {
            "dsc": f"1位:DSC\n({fill_s})",
            "ma25": f"2位:新MA25\n({fill_s})",
            "ma5": f"3位:MA5乖離\n({fill_s})",
            "rsi": f"4位:RSI\n({fill_s})",
            "squeeze": f"5位:保ち合い\n({fill_s})",
        }.get(st, st)

        ep = it["entry_price"]
        tp_p = it["tp_price"]
        sl_p = it["sl_price"]
        tp_pct = ((tp_p - ep) / ep) * 100.0
        sl_pct = ((sl_p - ep) / ep) * 100.0

        if st == "squeeze":
            max_open = round_to_tick(ep * 1.01, mode="floor")
            buy_s = f"逆指値 {fmt_price(ep)}円\n(上限{fmt_price(max_open)})"
        elif it["order_type"] == "limit":
            buy_s = f"指値 {fmt_price(ep)}円\n({it['limit_disc_pct']:+.1f}%)"
        else:
            buy_s = f"寄付指値\n{fmt_price(it['max_gap_open'])}円"

        if it["order_type"] == "direct":
            if st == "dsc":
                tp_s = f"約定始値 +7.0%\n(目安{fmt_price(tp_p)}円〜)"
            elif is_m4_mode:
                m4_pct = float(it.get("trail_trig_pct", 2.5))
                tp_s = f"追従:始値+{m4_pct:.1f}%\n(高値-1%逆指値)"
            else:
                tp_s = f"約定始値 +{tp_pct:.1f}%\n(目安{fmt_price(tp_p)}円〜)"
        else:
            if is_m4_mode:
                m4_pct = float(it.get("trail_trig_pct", 2.5))
                trig_p = round_to_tick(ep * (1.0 + m4_pct / 100.0), mode="ceil")
                tp_s = f"追従 {fmt_price(trig_p)}円\n(+{m4_pct:.1f}%超)"
            else:
                tp_s = f"指値 {fmt_price(tp_p)}円\n(+{tp_pct:.1f}%)"

        sl_s = f"{fmt_price(sl_p)}円\n(終値比{sl_pct:.1f}%)"
        dtc = it.get("days_to_cover")
        dtc_s = f"{dtc:.1f}日" if dtc is not None else "-"
        cost_man = (it["close"] * 100) / 10000.0
        unit_s = f"{cost_man:.1f}万\n({dtc_s})"

        ex_div_s = it.get("ex_div_table_str", "-")
        rows.append([
            role_lbl, str(it["code"]), str(it["name"])[:10], short_st,
            f"{fmt_price(it['close'])}円", unit_s, buy_s, sl_s, tp_s, ex_div_s
        ])

    out_path = "priority_orders.png"
    fig_h = max(2.4, 1.15 + len(rows) * 0.85)
    fig, ax = plt.subplots(figsize=(16.2, fig_h), dpi=300)
    ax.axis("off")
    title_mode = "利益追従モード" if is_m4_mode else "固定利確モード"
    ax.set_title(
        f"優先発注リスト（本命{remaining_slots}枠＋9:01失効時予備） {date_str} → {next_str} 向け【{title_mode}】",
        fontsize=14, fontweight="bold", loc="left", pad=14
    )
    table = ax.table(
        cellText=rows, colLabels=headers,
        colWidths=[0.065, 0.055, 0.135, 0.095, 0.085, 0.085, 0.13, 0.13, 0.135, 0.085],
        loc="center", cellLoc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 2.5)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        cell.set_linewidth(0.8)
        if r == 0:
            cell.set_facecolor("#1E293B")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            is_backup = (r - 1) >= remaining_slots
            if is_backup:
                cell.set_facecolor("#FEFCE8")
            else:
                cell.set_facecolor("#F8FAFC" if r % 2 == 1 else "#FFFFFF")
            if c in (0, 1, 2, 6):
                cell.get_text().set_weight("bold")
            if c == 0:
                cell.get_text().set_color("#B45309" if is_backup else "#0F172A")
            elif c == 5 and target_items[r - 1].get("days_to_cover") is not None and target_items[r - 1]["days_to_cover"] >= 2.0:
                cell.get_text().set_color("#B45309")
            elif c == 7:
                cell.get_text().set_color("#B91C1C")
            elif c == 8:
                cell.get_text().set_color("#1D4ED8")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    warn_badge = " 🚨**要システム点検（詳細はテキストチャンネル確認）**" if has_health_alert else ""
    caption = (
        f"📊 **{date_str} → {next_str} 向け 優先発注表（★本命{min(remaining_slots, len(final_hits))}枠 ＋ 予備{max(0, len(target_items) - remaining_slots)}件 / {title_mode}）**{warn_badge}\n"
        f"💡 現物100%サイズ維持のため、朝8:55までは **★本命** のみ発注 → 9:01に寄付失効で余力が戻ったら **予備** へ即差し替え"
    )
    with open(out_path, "rb") as f:
        res = requests.post(TABLE_WEBHOOK_URL, data={"content": caption}, files={"file": (out_path, f, "image/png")}, timeout=25)
        res.raise_for_status()
# ==============================================================================
# screen.py [Part 9 / 12]
# トレードガイド文生成・スクリーニング通知チャンネルからの戦略自動取得
# ==============================================================================
def build_trade_guide(it: dict[str, Any], day5_td: datetime.date, day10_td: datetime.date, is_m4_mode: bool) -> str:
    st = it["strategy_key"]
    ep = it["entry_price"]
    tp_pct = ((it["tp_price"] - ep) / ep) * 100
    sl_pct = ((it["sl_price"] - ep) / ep) * 100
    m4_trig_pct = float(it.get("trail_trig_pct", 2.5))
    trail_trig = round_to_tick(ep * (1.0 + m4_trig_pct / 100.0), mode="ceil")
    cut5_line = round_to_tick(ep * 1.005, mode="ceil")
    day5_str = f"{day5_td.month}/{day5_td.day}({WEEKDAY_JP[day5_td.weekday()]})"
    day10_str = f"{day10_td.month}/{day10_td.day}({WEEKDAY_JP[day10_td.weekday()]})"
    vol_tag = f"[{it.get('sec_vol_label', '中ボラ')}]" if st in ("ma25", "rsi") else ""

    if st == "squeeze":
        max_open = round_to_tick(ep * 1.01, mode="floor")
        buy_txt = f"逆指値 **{fmt_price(ep)}円** (上限 **{fmt_price(max_open)}円** 指値)"
    elif it["order_type"] == "limit":
        buy_txt = f"指値 **{fmt_price(ep)}円** ({it['limit_disc_pct']:+.1f}%)"
    else:
        buy_txt = f"寄付指値 **{fmt_price(it['max_gap_open'])}円**"

    if st == "dsc":
        be_trig = CONFIG["DSC_BE_TRIGGER_PCT"]
        be_lock = CONFIG["DSC_BE_LOCK_PCT"]
        sl_txt = f"損切 **{fmt_price(it['sl_price'])}円** (終値比{sl_pct:.1f}%)｜🛡️**約定始値 +{be_trig:.1f}%** 到達→逆指値 **約定始値 +{be_lock:.1f}%** へ引上"
    elif it["order_type"] == "direct":
        sl_txt = f"損切 **{fmt_price(it['sl_price'])}円** (終値比{sl_pct:.1f}% / 始値-1.8%も目安)"
    else:
        sl_txt = f"損切 **{fmt_price(it['sl_price'])}円** ({sl_pct:.1f}%)"

    if it["order_type"] == "direct":
        if st == "dsc":
            if is_m4_mode:
                exit_txt = f"利確 **約定始値 +7.0%** (終値目安{fmt_price(it['tp_price'])}円) 超えで高値-1%逆指値へ切替｜最終 **{day10_str}** 引成"
            else:
                exit_txt = f"利確指値 **約定始値 +7.0%** (終値目安{fmt_price(it['tp_price'])}円〜)｜最終 **{day10_str}** 引成"
        else:
            if is_m4_mode:
                exit_txt = f"{vol_tag}**約定始値 +{m4_trig_pct:.1f}%** 超えで高値-1%逆指値へ切替｜**{day5_str}** 始値+0.5%未満なら引成｜最終 **{day10_str}** 引成"
            else:
                exit_txt = f"{vol_tag}利確指値 **約定始値 +{tp_pct:.1f}%** (終値目安{fmt_price(it['tp_price'])}円〜)｜最終 **{day10_str}** 引成"
    else:
        if is_m4_mode:
            exit_txt = f"{vol_tag}**{fmt_price(trail_trig)}円** (+{m4_trig_pct:.1f}%) 超えで高値-1%逆指値へ切替｜**{day5_str}** {fmt_price(cut5_line)}円未満なら引成｜最終 **{day10_str}** 引成"
        else:
            exit_txt = f"{vol_tag}利確指値 **{fmt_price(it['tp_price'])}円** (+{tp_pct:.1f}%)｜最終 **{day10_str}** 引成 (RR 1:{it['rr']:.2f})"
    return f"　┗ 買い: {buy_txt} / {exit_txt} / {sl_txt}"


def _detect_strategy_from_text(text: str) -> str | None:
    low_s = text.lower()
    if any(k in low_s for k in ("dsc", "セリクラ", "1位")):
        return "dsc"
    if any(k in low_s for k in ("ma25", "25ma", "2位")):
        return "ma25"
    if any(k in low_s for k in ("ma5", "5ma", "3位")):
        return "ma5"
    if any(k in low_s for k in ("保ち合い", "squeeze", "5位")):
        return "squeeze"
    if any(k in low_s for k in ("rsi", "4位")):
        return "rsi"
    return None


def fetch_recent_screened_strategies() -> dict[str, str]:
    strategy_map: dict[str, str] = {}
    if not BOT_TOKEN:
        return strategy_map
    channel_id = SCREEN_OUTPUT_CHANNEL_ID
    try:
        if not channel_id and WEBHOOK_URL:
            wh_res = requests.get(WEBHOOK_URL, timeout=10)
            if wh_res.status_code == 200:
                channel_id = str(wh_res.json().get("channel_id", "")).strip()
        if not channel_id:
            return strategy_map

        host = "discord" + ".com"
        url = f"https://{host}/api/v10/channels/{channel_id}/messages?limit=20"
        res = requests.get(url, headers={"Authorization": f"Bot {BOT_TOKEN}"}, timeout=15)
        res.raise_for_status()
        for msg in res.json():
            for line in msg.get("content", "").splitlines():
                m_code = re.search(r"\((\d{4})\)", line)
                if m_code:
                    code = m_code.group(1)
                    if code not in strategy_map:
                        st = _detect_strategy_from_text(line)
                        if st:
                            strategy_map[code] = st
    except Exception as e:
        print(f"[Warn] 通知チャンネルからの戦略自動取得スキップ: {e}")
    return strategy_map
# ==============================================================================
# screen.py [Part 10 / 12]
# 保有銘柄同期（戦略自動紐付け・投稿時刻ベース約定日補正）・確定終値診断
# ==============================================================================
def _parse_shares_from_line(line_s: str, code: str, buy_price: float) -> int | None:
    m_kabu = re.search(r"(\d+)\s*株", line_s)
    if m_kabu:
        val = int(m_kabu.group(1))
        if val > 0:
            return val
    cleaned = re.sub(r"\d{1,4}/\d{1,2}(?:/\d{1,2})?", " ", line_s)
    skipped_code = False
    skipped_price = False
    for tok in cleaned.split():
        if not skipped_code and tok == code:
            skipped_code = True
            continue
        if not skipped_price:
            try:
                if abs(float(tok) - buy_price) < 1e-6:
                    skipped_price = True
                    continue
            except ValueError:
                pass
        if tok.isdigit():
            val = int(tok)
            if 100 <= val <= 10000 and val % 100 == 0:
                return val
    return None


def sync_and_diagnose_positions_at_close(
    tickers_map: dict[str, tuple[str, str]],
    b_td: datetime.date,
    m4_flag: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
    state: dict[str, Any] = {"last_message_id": None, "positions": list()}
    if os.path.exists(POSITION_STATE_FILE):
        try:
            with open(POSITION_STATE_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict) and "positions" in loaded:
                    state = loaded
        except Exception:
            pass

    if BOT_TOKEN and POSITION_INPUT_CHANNEL_ID:
        try:
            host = "discord" + ".com"
            url = f"https://{host}/api/v10/channels/{POSITION_INPUT_CHANNEL_ID}/messages?limit=30"
            res = requests.get(url, headers={"Authorization": f"Bot {BOT_TOKEN}"}, timeout=15)
            res.raise_for_status()
            msgs = list(reversed(res.json()))
            last_id = state.get("last_message_id")
            positions = state.get("positions", list())
            started = last_id is None
            recent_strategies: dict[str, str] | None = None

            for msg in msgs:
                mid = str(msg.get("id", ""))
                if not started:
                    if mid == str(last_id):
                        started = True
                    continue
                if msg.get("author", {}).get("bot"):
                    state["last_message_id"] = mid
                    continue

                msg_buy_date = b_td
                ts_raw = msg.get("timestamp", "")
                if ts_raw:
                    try:
                        dt_jst = datetime.datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).astimezone(JST)
                        m_d = dt_jst.date()
                        if is_market_holiday(m_d) or (dt_jst.hour > 15 or (dt_jst.hour == 15 and dt_jst.minute >= 30)):
                            msg_buy_date = get_next_trading_day(m_d)
                        else:
                            msg_buy_date = m_d
                    except Exception:
                        pass

                for line in msg.get("content", "").splitlines():
                    ls = line.strip()
                    if not ls:
                        continue
                    if any(w in ls for w in ("全売却", "全部売却", "リセット", "ノーポジ")):
                        positions = list()
                        continue
                    m_sell = re.search(r"(\d{4})\D{0,10}(?:売|決済|利確|損切|手仕舞|撤退)", ls)
                    if m_sell:
                        positions = [p for p in positions if str(p.get("code")) != m_sell.group(1)]
                        continue
                    ls_no_date = re.sub(r"\d{1,4}/\d{1,2}(?:/\d{1,2})?", " ", ls)
                    m_buy = re.search(r"(\d{4})\D{1,12}?(\d+(?:\.\d+)?)", ls_no_date)
                    if m_buy and float(m_buy.group(2)) >= 10.0:
                        c_add = m_buy.group(1)
                        price_add = float(m_buy.group(2))
                        shares_add = _parse_shares_from_line(ls, c_add, price_add)
                        name, sec = tickers_map.get(f"{c_add}.T", ("", "その他"))

                        st_h = _detect_strategy_from_text(ls)
                        if st_h is None:
                            if recent_strategies is None:
                                recent_strategies = fetch_recent_screened_strategies()
                            st_h = recent_strategies.get(c_add, "rsi")

                        positions = [p for p in positions if str(p.get("code")) != c_add]
                        positions.append({
                            "code": c_add, "ticker": f"{c_add}.T", "name": name,
                            "sector": sec, "buy_price": price_add,
                            "buy_date": msg_buy_date.isoformat(), "strategy": st_h,
                            "shares": shares_add,
                        })
                state["last_message_id"] = mid
            state["positions"] = positions
            with open(POSITION_STATE_FILE, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[Warn] 18:00保有同期スキップ: {e}")

    held = state.get("positions", list())
    if not held:
        return list(), list()

    diag_lines = [f"\n💼 **保有銘柄の確定終値診断（現在 {len(held)}銘柄保有中）**"]
    for p in held:
        code = str(p["code"])
        tk = f"{code}.T"
        name, _ = tickers_map.get(tk, (p.get("name", ""), p.get("sector", "その他")))
        buy_p = float(p["buy_price"])
        try:
            b_dt = datetime.date.fromisoformat(str(p["buy_date"]))
        except Exception:
            b_dt = b_td
        days = 0
        cur = b_dt
        while cur <= b_td:
            if not is_market_holiday(cur):
                days += 1
            cur += datetime.timedelta(days=1)

        try:
            df_q = normalize_ohlcv_df(yf.download(tk, period="5d", progress=False))
            close_p = float(df_q["Close"].iloc[-1]) if df_q is not None else None
        except Exception:
            close_p = None

        earned_div_ps = fetch_earned_dividend_between(tk, b_dt, b_td)
        saved_shares = p.get("shares")
        if isinstance(saved_shares, int) and saved_shares > 0:
            est_shares = saved_shares
            sh_tag = f"{est_shares}株"
        else:
            est_shares = max(100, math.floor(CONFIG["MAX_BUDGET"] / (buy_p * 100)) * 100) if buy_p * 100 <= CONFIG["MAX_BUDGET"] else 100
            sh_tag = f"推定{est_shares}株"

        if close_p:
            cap_pct = ((close_p - buy_p) / buy_p) * 100.0
            cap_yen = (close_p - buy_p) * est_shares
            if earned_div_ps > 0:
                div_yen = earned_div_ps * est_shares
                tot_yen = cap_yen + div_yen
                tot_pct = ((close_p + earned_div_ps - buy_p) / buy_p) * 100.0
                judge_tag = "実質プラス圏" if tot_yen >= 0 else "配当込みでもマイナス"
                pnl_s = (
                    f"株価のみ {cap_pct:+.2f}%({cap_yen:+,.0f}円) ＋ 💰配当 +{earned_div_ps:.1f}円/株(+{div_yen:,.0f}円) "
                    f"＝ **実質 {tot_pct:+.2f}%({tot_yen:+,.0f}円｜{judge_tag})**"
                )
            else:
                pnl_s = f"{cap_pct:+.2f}% ({cap_yen:+,.0f}円 / {sh_tag})"
        else:
            pnl_s = f"取得不可 ({sh_tag})"

        c_s = f"{fmt_price(close_p)}円" if close_p else "-"
        note = ""
        if days >= 10:
            note = " → 🚨**10営業日目満期（翌営業日寄付で手仕舞い推奨）**"
        elif days == 5 and m4_flag and p.get("strategy") != "dsc" and close_p and close_p < round_to_tick(buy_p * 1.005, mode="ceil"):
            note = " → ⚠️**5営業日目+0.5%未満（翌営業日寄付で資金効率撤退推奨）**"
        diag_lines.append(f"・**[{code}] {name}**（{days}営業日目）買値 {fmt_price(buy_p)}円 → 確定終値 **{c_s}** ({pnl_s}){note}")

    return held, diag_lines

# ==============================================================================
# screen.py [Part 11 / 12]
# メイン前半（全銘柄データ取得・5戦略抽出・フィルター処理まで）
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="日本株スイングスクリーニング（確定版5戦略・業種ボラ別TP最適化）")
    parser.add_argument("--force", action="store_true", help="休場日でも強制実行する")
    args = parser.parse_args()

    now_jst = jst_now()
    today_date = now_jst.date()
    if SKIP_HOLIDAY and not args.force and is_market_holiday(today_date):
        print(f"[{today_date}] 東証休場日のためスキップします。")
        return

    base_td = get_latest_trading_day(today_date)
    next_td = get_next_trading_day(base_td)
    day5_td = get_nth_trading_day(next_td, 5)
    day10_td = get_nth_trading_day(next_td, 10)
    date_str = f"{base_td.year}-{base_td.month:02d}-{base_td.day:02d}({WEEKDAY_JP[base_td.weekday()]})"
    next_str = f"{next_td.month:02d}/{next_td.day:02d}({WEEKDAY_JP[next_td.weekday()]})"

    budget, budget_src = fetch_budget_from_discord(CONFIG["MAX_BUDGET"])
    CONFIG["MAX_BUDGET"] = budget
    nikkei_msg, _, nikkei_ok = get_nikkei_status()
    is_m4_mode, topix_exit_msg, topix_ok = get_topix_exit_regime()
    tickers = get_prime_tickers()
    if not tickers:
        send_discord(["⚠️ 東証プライム銘柄リストの取得に失敗したため中断しました。"])
        return

    codes = list(tickers.keys())
    analyzed: list[dict[str, Any]] = list()
    latest_bar_dates: list[datetime.date] = list()
    expected_latest_td = get_latest_trading_day(today_date if now_jst.hour >= 16 else today_date - datetime.timedelta(days=1))

    for i in range(0, len(codes), CONFIG["CHUNK_SIZE"]):
        chunk = codes[i : i + CONFIG["CHUNK_SIZE"]]
        try:
            data = yf.download(chunk, period=CONFIG["HISTORY_PERIOD"], group_by="ticker", threads=True, progress=False)
            for code in chunk:
                df = extract_ticker_df(data, code, len(chunk))
                if df is None:
                    continue
                latest_bar_dates.append(df.index[-1].date())
                ind = calc_indicators(df)
                if ind is not None:
                    name, sector = tickers[code]
                    analyzed.append({"ticker": code, "code": code.replace(".T", ""), "name": name, "sector": sector, **ind})
        except Exception as e:
            print(f"[Warn] チャンク取得エラー: {e}")
        time.sleep(0.6)

    market_universe_count = len(analyzed)
    median_vol_ratio = float(np.median([x["vol_today_ratio"] for x in analyzed])) if analyzed else None
    regime = get_auto_market_regime(next_td, median_vol_ratio)
    pre_panic_crash_count = sum(1 for x in analyzed if x["is_rpo"] and x["kairi_25"] <= -7.0 and x["vol_20d"] >= x["est_shares"] * CONFIG["DSC_MIN_VOL_MULT"])
    pre_panic_crash_pct = (pre_panic_crash_count / market_universe_count * 100.0) if market_universe_count > 0 else 0.0

    sector_atr_groups: dict[str, list[float]] = {}
    for x in analyzed:
        sector_atr_groups.setdefault(x["sector"], list()).append(x["atr14_pct"])
    sector_atr_map: dict[str, float] = {sec: float(np.mean(vals)) for sec, vals in sector_atr_groups.items() if vals}

    held_positions, pos_diag_lines = sync_and_diagnose_positions_at_close(tickers, base_td, is_m4_mode)
    held_codes = {str(p["code"]) for p in held_positions}
    remaining_slots = max(0, regime["max_slots"] - len(held_positions))

    strategy_priority = {"dsc": 1, "ma25": 2, "ma5": 3, "rsi": 4, "squeeze": 5}
    market_dsc_count = 0
    raw_hits: list[dict[str, Any]] = list()
    excluded_sectors = set(CONFIG.get("EXCLUDED_SECTORS_2TO5", ("食料品",)))

    for ind in analyzed:
        is_dsc_hit = (
            ind["vol_20d"] >= ind["est_shares"] * CONFIG["DSC_MIN_VOL_MULT"] and ind["is_rpo"] and ind["low"] <= ind["bb_lower"]
            and ind["vol_spike_3d"] >= 1.8 and ind["is_rebound_bar"] and ind["ma25_slope"] <= -0.5 and ind["kairi_25"] <= -15.0
        )
        if is_dsc_hit:
            market_dsc_count += 1
        if not ind["is_tradable"] or str(ind["code"]) in held_codes:
            continue

        sec_atr = sector_atr_map.get(ind["sector"], 2.5)
        tp_mult, trig_mult, sec_vol_label = get_sector_vol_multipliers(sec_atr)
        trail_trig_pct = round((trig_mult - 1.0) * 100.0, 1)
        tp_limit_sec = round_to_tick(ind["limit_buy"] * tp_mult, mode="ceil")
        tp_limit_base = round_to_tick(ind["limit_buy"] * 1.030, mode="ceil")
        tp_direct_sec = round_to_tick(ind["close"] * tp_mult, mode="ceil")

        cands: list[tuple[str, str, str, float, float, float, float, str]] = list()
        if is_dsc_hit:
            cands.append(("dsc", "🔥1位:ディープセリクラ", "direct", ind["close"], ind["tp_dsc"], ind["sl_dsc"], 7.0, f"25MA乖離:{ind['kairi_25']:.1f}%"))

        if ind["sector"] not in excluded_sectors:
            no_overheat = (ind["daily_gain_pct"] < CONFIG["MAX_DAILY_GAIN"]) and (ind["kairi_5"] < CONFIG["MAX_KAIRI_5MA"])
            if no_overheat and ind["had_recent_gc"] and ind["macd"] > 0 and ind["macd"] >= ind["macd_prev"] and ind["low"] < ind["ma25"] and ind["close"] >= ind["ma25"] and ind["is_strong_bull"] and ind["is_rebound_bar"] and ind["ma25_slope_5d"] >= -0.1 and ind["ma25"] > ind["ma75"]:
                cands.append(("ma25", "📈2位:新MA25押し目(指値)", "limit", ind["limit_buy"], tp_limit_sec, ind["sl_limit"], trail_trig_pct, f"出来高:{ind['vol_today_ratio']:.2f}倍"))
            min_k5 = min(ind["kairi_5"], ind["kairi_5_prev"])
            if ind["close"] > ind["ma25"] > ind["ma75"] and ind["ma25"] > ind["ma25_prev"] and ind["ma75"] > ind["ma75_prev"] and ind["rsi"] > 42.0 and ind["close"] > ind["open"] and ind["close"] > ind["prev_close"] and ind["is_rebound_bar"] and min_k5 <= -3.0:
                cands.append(("ma5", "📉3位:MA5乖離押し目(指値)", "limit", ind["limit_buy"], tp_limit_base, ind["sl_limit"], 2.5, f"5MA乖離:{min_k5:.1f}%"))
            if no_overheat and ind["ma75"] > ind["ma75_prev"] and ind["ma25"] > ind["ma75"] and ind["rsi_prev"] <= 42.0 and ind["rsi"] > ind["rsi_prev"] and ind["drop_from_30d"] >= CONFIG["MAX_DROP_30D_HIGH"] and ind["close"] > ind["open"] and ind["is_rebound_bar"]:
                cands.append(("rsi", "⚡4位:RSI押し目(成行)", "direct", ind["close"], tp_direct_sec, ind["sl_direct"], trail_trig_pct, f"RSI:{ind['rsi_prev']:.1f}→{ind['rsi']:.1f}"))
            if CONFIG.get("ENABLE_SQUEEZE", True) and pd.notna(ind["bb_width_q20"]) and (-50.0 <= ind["drop_from_60d"] <= -15.0) and (ind["bb_width_now"] <= ind["bb_width_q20"]) and (ind["range_contraction_ratio"] <= 0.55) and (-3.0 <= ind["kairi_25"] <= 3.0) and (ind["ma25_slope_5d"] >= -1.5) and (ind["vol_dry_ratio"] <= 0.40) and (ind["macd"] > ind["macd_sig"]) and (0.2 <= ind["dist_to_break_pct"] <= 3.5):
                cands.append(("squeeze", "📐5位:三角保ち合い(逆指値)", "stop", ind["stop_buy_squeeze"], ind["tp_squeeze"], ind["sl_squeeze"], 2.5, f"ブレイクまで+{ind['dist_to_break_pct']:.1f}%"))

        if not cands:
            continue
        cands.sort(key=lambda x: strategy_priority[x[0]])
        picked = cands if CONFIG["ALLOW_DUPLICATE_SIGNALS"] else [cands[0]]
        for st_key, st_label, o_type, ep, tp_p, sl_p, t_trig_pct, note in picked:
            rr = (tp_p - ep) / max(ep - sl_p, 0.01)
            if (o_type == "limit" and rr < CONFIG["MIN_RR_LIMIT"]) or (st_key == "rsi" and rr < CONFIG["MIN_RR_DIRECT"]) or (st_key == "squeeze" and rr < CONFIG["MIN_RR_SQUEEZE"]):
                continue
            raw_hits.append({
                **ind, "strategy_key": st_key, "strategy_label": st_label, "order_type": o_type,
                "entry_price": ep, "tp_price": tp_p, "sl_price": sl_p, "rr": rr, "note": note,
                "trail_trig_pct": t_trig_pct, "sec_vol_label": sec_vol_label,
            })

    market_dsc_pct = (market_dsc_count / market_universe_count * 100.0) if market_universe_count > 0 else 0.0
    is_panic_alert = market_dsc_pct >= CONFIG["PANIC_ALERT_PCT"]
    is_pre_panic_crash = pre_panic_crash_pct >= CONFIG["PRE_PANIC_CRASH_PCT"]
    filtered_hits = [h for h in raw_hits if (h["strategy_key"] == "dsc" and is_panic_alert) or (h["strategy_key"] != "dsc" and not is_pre_panic_crash)]

    ear_passed, excluded_earnings, ear_ok_cnt = filter_out_upcoming_earnings(filtered_hits, next_td)
    exdiv_passed = attach_upcoming_dividend_info(ear_passed, next_td, day10_td)
    final_hits, excluded_margin, margin_ok_cnt = apply_margin_filter(exdiv_passed)
    final_hits.sort(key=lambda x: (strategy_priority[x["strategy_key"]], -x["vol_today_ratio"], -x["rr"]))
    save_log_csv(date_str, final_hits)

# ==============================================================================
# screen.py [Part 12 / 12]
# メイン後半（ヘルスチェック・Discordテキスト送信・優先発注表画像出力）
# ==============================================================================
    health_alerts: list[str] = list()
    mode_bar_date = Counter(latest_bar_dates).most_common(1)[0][0] if latest_bar_dates else None
    bar_date_str = f"{mode_bar_date.month}/{mode_bar_date.day}" if mode_bar_date else "不明"
    if not nikkei_ok or not topix_ok:
        health_alerts.append("指数データ(^N225 / 1306.T)の取得に失敗")
    if mode_bar_date is None or mode_bar_date < expected_latest_td:
        health_alerts.append(f"株価データが古い可能性（取得最新足: {bar_date_str}）")
    if not regime.get("calendar_ok", True):
        health_alerts.append("経済指標カレンダー取得失敗")
    if len(filtered_hits) >= 3 and ear_ok_cnt == 0:
        health_alerts.append("決算日データの取得が0件")
    if len(exdiv_passed) >= 2 and margin_ok_cnt < (len(exdiv_passed) * 0.5):
        health_alerts.append(f"Yahoo信用残の取得率が低下（{margin_ok_cnt}/{len(exdiv_passed)}件）")

    lines = [
        f"📊 **日本株スイングスクリーニング（確定版5戦略・業種ボラ別TP最適化）** `{date_str}` → 翌営業日 `{next_str}` 向け",
        f"・{nikkei_msg}",
        f"・{topix_exit_msg}",
        f"・相場判定: **{regime['reason']}**（推奨同時保有上限: **{regime['max_slots']}銘柄** / 残り新規枠: **{remaining_slots}枠** / 予算: **{CONFIG['MAX_BUDGET']//10000:,}万円** [{budget_src}]）",
        f"・全市場急落率: 暴落警戒 **{pre_panic_crash_pct:.2f}%** ({pre_panic_crash_count}/{market_universe_count}社)｜セリクラ **{market_dsc_pct:.2f}%** ({market_dsc_count}/{market_universe_count}社)",
    ]
    if pos_diag_lines:
        lines.extend(pos_diag_lines)
    if health_alerts:
        lines.append("🚨 **【要システム点検】外部データ取得・鮮度アラート**")
        for ha in health_alerts:
            lines.append(f"　└ ⚠️ {ha}")
    else:
        lines.append(f"・取得データ点検: ✅ 全ソース最新・正常（株価基準日: `{bar_date_str}` / 決算取得: `{ear_ok_cnt}/{len(filtered_hits)}件` / 信用残取得: `{margin_ok_cnt}/{len(exdiv_passed)}件`）")

    if is_panic_alert:
        lines.append(f"\n🚨 **セリクラ警報発令中**（全市場 {market_dsc_pct:.2f}%）：ディープセリクラ成行買い解禁！")
    elif is_pre_panic_crash:
        lines.append(f"\n⚠️ **暴落警戒モード**（全市場 {pre_panic_crash_pct:.2f}%）：2〜5位の新規エントリー見送り中")
    if excluded_earnings:
        lines.append(f"🗓️ 決算直前除外（{CONFIG['EXCLUDE_EARNINGS_DAYS']}営業日以内）: " + ", ".join(f"{e['code']}{e['name']}({e['earnings_date']})" for e in excluded_earnings))
    if excluded_margin:
        lines.append(f"⚖️ 信用買残過多除外（{CONFIG['MAX_DAYS_TO_COVER']:.1f}日超）: " + ", ".join(f"{m['code']}{m['name']}({m['days_to_cover']:.1f}日)" for m in excluded_margin))

    lines.append(f"\n🎯 **抽出結果: {len(final_hits)}銘柄**（残り新規枠: **{remaining_slots}枠**｜100%サイズ維持のため朝は上位**{remaining_slots}銘柄**まで発注→9:01失効時は次点へ差替）")
    if remaining_slots == 0:
        lines.append("🛑 **新規買いなし**（保有銘柄数が推奨上限に達しています）")
    elif not final_hits:
        lines.append("・本日の条件合致銘柄はありませんでした。")
    else:
        for idx, it in enumerate(final_hits):
            if idx < remaining_slots:
                badge = f"★**【本命{idx + 1}】**"
            elif idx < remaining_slots + 2:
                badge = f"🔄【予備{idx - remaining_slots + 1}・9:01差替】"
            else:
                badge = f"・【候補{idx + 1}】"

            fill_s = STRATEGY_FILL_RATE_LABEL.get(it["strategy_key"], "")
            dtc_s = f"買残消化{it['days_to_cover']:.1f}日" if it.get("days_to_cover") is not None else "買残不明"
            ex_s = f" / {it['ex_div_text']}" if it.get("ex_div_text") else ""
            lines.append(
                f"{badge} {it['strategy_label']}(約定目安{fill_s}) **{it['name']}({it['code']})** [{it['sector']}] "
                f"終値 **{fmt_price(it['close'])}円** ({it['note']} / 出来高{it['vol_today_ratio']:.1f}倍 / {dtc_s}{ex_s})"
            )
            lines.append(build_trade_guide(it, day5_td, day10_td, is_m4_mode))

    send_discord(lines)
    try:
        send_priority_table_image(
            final_hits, remaining_slots, regime["max_slots"],
            date_str, next_str, is_m4_mode, len(health_alerts) > 0
        )
    except Exception as e:
        print(f"[Warn] 優先発注表画像の送信失敗: {e}")


if __name__ == "__main__":
    main()

