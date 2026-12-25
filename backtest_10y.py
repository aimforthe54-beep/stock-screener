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
    detected: list[str] = []
    check_dates = {target_date.isoformat(), (target_date + datetime.timedelta(days=1)).isoformat()}
    fetch_ok = False

    if target_date.isoformat() in CONFIG.get("MANUAL_EVENT_DATES", []):
        detected.append("手動指定イベント")
        fetch_ok = True

    event_map = [
        (("FOMC", "Federal Funds Rate"), "FOMC"),
        (("BOJ", "Monetary Policy Statement", "Policy Rate"), "日銀金融政策決定会合"),
        (("Non-Farm Employment Change", "Non-Farm Payrolls"), "米雇用統計"),
        (("CPI m/m", "CPI y/y", "Core CPI", "Consumer Price Index"), "CPI(消費者物価指数)"),
    ]

    try:
        ff_url = "https://" + "nfs.faireconomy.media" + "/ff_calendar_thisweek.json"
        res = requests.get(ff_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        if res.status_code == 200:
            data = res.json()
            if isinstance(data, list) and len(data) > 0:
                fetch_ok = True
                for item in data:
                    country = str(item.get("country", "")).upper()
                    if country not in ("USD", "JPY"):
                        continue
                    title = str(item.get("title", ""))
                    date_raw = str(item.get("date", ""))
                    if not date_raw:
                        continue
                    try:
                        dt_jst = datetime.datetime.fromisoformat(date_raw).astimezone(JST)
                        ev_date_str = dt_jst.date().isoformat()
                    except Exception:
                        ev_date_str = date_raw[:10]

                    if ev_date_str in check_dates:
                        for en_keys, jp_label in event_map:
                            if any(k.lower() in title.lower() for k in en_keys):
                                detected.append(jp_label)
    except Exception as e:
        print(f"[Warn] 経済カレンダー(FF)取得失敗: {e}")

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
# backtest_rsi_period.py [Part 2 / 6]
# ==============================================================================
def extract_clean_ohlcv(data: pd.DataFrame, code: str, chunk_len: int) -> pd.DataFrame | None:
    if data is None or data.empty:
        return None
    try:
        if isinstance(data.columns, pd.MultiIndex):
            lvl0 = data.columns.get_level_values(0)
            lvl1 = data.columns.get_level_values(1)
            if code in lvl0:
                df = data[code].copy()
            elif code in lvl1:
                df = data.xs(code, axis=1, level=1).copy()
            elif chunk_len == 1:
                df = data.copy()
                df.columns = df.columns.get_level_values(0)
            else:
                return None
        else:
            if chunk_len != 1:
                return None
            df = data.copy()

        df = df.loc[:, ~df.columns.duplicated()].copy()
        req = ["Open", "High", "Low", "Close", "Volume"]
        if not all(c in df.columns for c in req):
            return None
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        return df if not df.empty else None
    except Exception:
        return None

def get_prime_tickers() -> dict[str, str]:
    try:
        url = f"{JPX_BASE}/markets/statistics-equities/misc/01.html"
        res = requests.get(url, headers=HEADERS, timeout=20)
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
        xls_data = requests.get(xls_url, headers=HEADERS, timeout=20).content
        df = pd.read_excel(io.BytesIO(xls_data))
        tickers = {}
        for _, row in df.iterrows():
            vals = [str(v).strip() for v in row.values]
            if any("プライム" in v for v in vals):
                for i, v in enumerate(vals):
                    if is_valid_tse_code(v):
                        tickers[f"{v}.T"] = vals[i + 1] if i + 1 < len(vals) else ""
                        break
        return tickers
    except Exception as e:
        print(f"[Error] 銘柄取得失敗: {e}")
        return {}

def fetch_index_regimes(period_str: str) -> dict[datetime.date, dict[str, bool]]:
    idx_map: dict[datetime.date, dict[str, bool]] = {}
    try:
        raw_tpx = yf.download("1306.T", period=period_str, interval="1d", progress=False)
        df_tpx = extract_clean_ohlcv(raw_tpx, "1306.T", 1)
        if df_tpx is not None and not df_tpx.empty:
            cl = df_tpx["Close"]
            ma5 = cl.rolling(5).mean()
            ma20 = cl.rolling(20).mean()
            std20 = cl.rolling(20).std()
            ma25 = cl.rolling(25).mean()
            bb15 = ma20 + std20 * 1.5
            for ts in df_tpx.index:
                c_val = float(cl.loc[ts])
                m5_val = float(ma5.loc[ts]) if pd.notna(ma5.loc[ts]) else c_val
                m25_val = float(ma25.loc[ts]) if pd.notna(ma25.loc[ts]) else c_val
                bb15_val = float(bb15.loc[ts]) if pd.notna(bb15.loc[ts]) else 999999.0
                idx_map[ts.date()] = {
                    "o2_m4": (c_val > m5_val) and (m5_val > m25_val) and (c_val < bb15_val),
                }
    except Exception as e:
        print(f"[Warn] 指数データ取得失敗: {e}")
    return idx_map

def fetch_intraday_data(
    codes: list[str],
    period_str: str,
    interval_str: str,
    chunk_size: int = 150,
) -> dict[str, pd.DataFrame]:
    intraday_map: dict[str, pd.DataFrame] = {}
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        try:
            data = yf.download(
                chunk,
                period=period_str,
                interval=interval_str,
                group_by="ticker",
                threads=True,
                progress=False,
            )
            if data is None or data.empty:
                continue
            for code in chunk:
                df_m = extract_clean_ohlcv(data, code, len(chunk))
                if df_m is not None and not df_m.empty:
                    if df_m.index.tz is None:
                        df_m.index = df_m.index.tz_localize("UTC").tz_convert("Asia/Tokyo")
                    else:
                        df_m.index = df_m.index.tz_convert("Asia/Tokyo")
                    intraday_map[code] = df_m
        except Exception:
            continue
        time.sleep(0.4)
    return intraday_map
# ==============================================================================
# backtest_rsi_period.py [Part 3 / 6]
# ==============================================================================
def simulate_trade_outcome_intraday(
    df_daily: pd.DataFrame,
    df_intra: pd.DataFrame | None,
    sig_idx: int,
    strategy: str,
    mode: str,
    c_now: float,
    limit_buy: float,
    sl: float,
    is_m4_mode: bool,
    rng: random.Random,
) -> dict[str, Any] | None:
    if df_intra is None or df_intra.empty or sig_idx + 1 >= len(df_daily):
        return None

    sig_date = df_daily.index[sig_idx].date()
    end_date = df_daily.index[min(sig_idx + BT_CONFIG["MAX_HOLD_DAYS"], len(df_daily) - 1)].date()
    sub_m = df_intra.loc[(df_intra.index.date > sig_date) & (df_intra.index.date <= end_date)]
    if sub_m.empty:
        return None

    day1_bars = sub_m[sub_m.index.date == sub_m.index.date[0]]
    if day1_bars.empty:
        return None

    actual_entry = None
    entry_time = None
    tick_limit = round_to_tse_tick(limit_buy, mode="floor")
    tick_sl_init = round_to_tse_tick(sl, mode="floor")

    for ts, bar in day1_bars.iterrows():
        b_open = float(bar["Open"])
        b_low = float(bar["Low"])
        if mode == "limit":
            if ts == day1_bars.index[0] and b_open <= tick_sl_init:
                return None
            if b_open <= tick_limit or b_low < tick_limit - 1e-6:
                actual_entry = min(b_open, tick_limit)
                entry_time = ts
                break
            elif abs(b_low - tick_limit) <= 1e-6 and rng.random() < BT_CONFIG["TOUCH_FILL_PROB"]:
                actual_entry = tick_limit
                entry_time = ts
                break
        else:
            max_gap = 2.5 if strategy == "dsc" else BT_CONFIG["MAX_GAP_UP_PCT"]
            max_allowed = round_to_tse_tick(c_now * (1.0 + max_gap / 100.0), mode="floor")
            if b_open <= tick_sl_init or b_open > max_allowed:
                return None
            actual_entry = b_open
            entry_time = ts
            break

    if actual_entry is None or entry_time is None:
        return None

    if strategy == "dsc":
        cur_tp = round_to_tse_tick(actual_entry * 1.07, mode="ceil")
        cur_sl = round_to_tse_tick(min(sl, actual_entry * 0.95), mode="floor")
    else:
        cur_tp = round_to_tse_tick(actual_entry * 1.03, mode="ceil")
        cur_sl = round_to_tse_tick(min(sl, actual_entry * 0.982), mode="floor")

    after_entry = sub_m.loc[sub_m.index >= entry_time]
    if after_entry.empty:
        return None

    unique_days = sorted({ts.date() for ts in after_entry.index})
    day_num_map = {d: idx + 1 for idx, d in enumerate(unique_days)}
    last_ts_of_day = {ts.date(): ts for ts in after_entry.index}
    trail_active = False
    highest = actual_entry
    trail_trig = 0.070 if strategy == "dsc" else 0.025
    max_days = BT_CONFIG["MAX_HOLD_DAYS"]
    exit_price, exit_date, exit_reason = None, None, "TIME"

    for ts, bar in after_entry.iterrows():
        b_date = ts.date()
        day_n = day_num_map.get(b_date, 1)
        if day_n > max_days:
            break
        b_open, b_high, b_low, b_close = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"])
        if ts > entry_time:
            if b_open <= cur_sl:
                exit_price, exit_date, exit_reason = b_open, pd.Timestamp(b_date), "SL"
                break
            if (not is_m4_mode) and b_open >= cur_tp:
                exit_price, exit_date, exit_reason = b_open, pd.Timestamp(b_date), "TP"
                break
        if b_low <= cur_sl:
            exit_price, exit_date, exit_reason = cur_sl, pd.Timestamp(b_date), ("TRAIL" if trail_active else "SL")
            break
        if (not is_m4_mode) and b_high >= cur_tp:
            exit_price, exit_date, exit_reason = cur_tp, pd.Timestamp(b_date), "TP"
            break
        if is_m4_mode:
            if b_high > highest:
                highest = b_high
            if highest >= actual_entry * (1.0 + trail_trig):
                trail_active = True
                cur_sl = max(cur_sl, round_to_tse_tick(highest * 0.990, mode="floor"))
            if day_n == 5 and ts == last_ts_of_day.get(b_date) and b_close < actual_entry * 1.005:
                exit_price, exit_date, exit_reason = b_close, pd.Timestamp(b_date), "EARLY5"
                break
        if day_n == max_days and ts == last_ts_of_day.get(b_date):
            exit_price, exit_date, exit_reason = b_close, pd.Timestamp(b_date), "TIME"
            break

    if exit_price is None:
        valid_bars = after_entry[after_entry.index.date <= unique_days[min(max_days - 1, len(unique_days) - 1)]]
        last_bar = valid_bars.iloc[-1] if not valid_bars.empty else after_entry.iloc[-1]
        exit_price = float(last_bar["Close"])
        exit_date = pd.Timestamp((valid_bars.index[-1] if not valid_bars.empty else after_entry.index[-1]).date())

    return {
        "entry_date": pd.Timestamp(entry_time.date()),
        "exit_date": exit_date,
        "entry_price": actual_entry,
        "ret_pct": ((exit_price - actual_entry) / actual_entry) * 100,
        "exit_reason": exit_reason,
    }
# ==============================================================================
# backtest_rsi_period.py [Part 4 / 6]
# ==============================================================================
def calc_rsi_series(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    return 100 - (100 / (1 + (gain / loss.replace(0, float("nan")))))

def extract_raw_candidates(
    code: str,
    name: str,
    df: pd.DataFrame,
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    vol_ratios_by_date: dict[Any, list[float]],
    cutoff_date: datetime.date,
) -> list[dict[str, Any]]:
    if len(df) < 100:
        return []

    close, open_p, high, low, vol = df["Close"], df["Open"], df["High"], df["Low"], df["Volume"]
    ma5 = close.rolling(5).mean()
    ma20 = close.rolling(20).mean()
    ma25 = close.rolling(25).mean()
    ma75 = close.rolling(75).mean()
    ma25_5d_ago = ma25.shift(5)
    ma25_slope_5d = ((ma25 - ma25_5d_ago) / ma25_5d_ago) * 100
    std20 = close.rolling(20).std()

    bb_lower = ma20 - std20 * 2
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()

    vol_20d = vol.rolling(20).mean()
    vol_spike_3d = vol.rolling(3).max() / vol_20d.replace(0, float("nan"))
    turnover_20d = (close * vol).rolling(20).mean()
    high_30d = high.rolling(30).max()

    rsi14 = calc_rsi_series(close, 14)
    rsi9 = calc_rsi_series(close, 9)
    rsi5 = calc_rsi_series(close, 5)

    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr14, recent_low_3d = tr.rolling(14).mean(), low.rolling(3).min()

    raw_signals, dates, short_code = [], df.index, code.replace(".T", "")
    for i in range(80, len(df) - 1):
        d_key = dates[i]
        if d_key.date() < cutoff_date:
            continue

        c_now, c_prev = float(close.iloc[i]), float(close.iloc[i - 1])
        o_now, h_now, l_now = float(open_p.iloc[i]), float(high.iloc[i]), float(low.iloc[i])
        v_now, v_20 = float(vol.iloc[i]), float(vol_20d.iloc[i])

        if c_now * 100 > BT_CONFIG["MAX_BUDGET"] or float(turnover_20d.iloc[i]) < BT_CONFIG["MIN_TURNOVER_20D"]:
            continue

        vol_ratio = v_now / v_20 if v_20 > 0 else 0.0
        vol_ratios_by_date.setdefault(d_key.date(), []).append(vol_ratio)

        m5, m5_prev = float(ma5.iloc[i]), float(ma5.iloc[i - 1])
        m25, m25_prev = float(ma25.iloc[i]), float(ma25.iloc[i - 1])
        m75, m75_prev = float(ma75.iloc[i]), float(ma75.iloc[i - 1])

        is_rpo = (c_now < m5 < m25 < m75) and (m5 < m5_prev) and (m25 < m25_prev) and (m75 < m75_prev)
        kairi_25 = ((c_now - m25) / m25) * 100
        ma25_slope = ((m25 - m25_prev) / m25_prev) * 100
        ma25_s5 = float(ma25_slope_5d.iloc[i]) if pd.notna(ma25_slope_5d.iloc[i]) else 0.0
        is_rebound = (c_now > o_now) or ((c_now - l_now) > (h_now - c_now))
        bar_range = h_now - l_now
        is_strong_bull = (c_now > o_now) and (((c_now - l_now) / bar_range if bar_range > 0 else 0.5) >= 0.60)

        if is_rpo and kairi_25 <= -7.0 and v_20 >= BT_CONFIG["MIN_VOL_SELLCLIMAX"]:
            pre_panic_by_date[d_key] = pre_panic_by_date.get(d_key, 0) + 1

        atr = float(atr14.iloc[i])
        limit_buy = round_to_tse_tick(min(max(c_now - atr * 0.35, c_now * 0.985), c_now * 0.994), mode="floor")
        tp_limit = round_to_tse_tick(limit_buy * 1.03, mode="ceil")
        tp_direct = round_to_tse_tick(c_now * 1.03, mode="ceil")
        tp_dsc = round_to_tse_tick(c_now * 1.07, mode="ceil")

        sl_support = float(recent_low_3d.iloc[i]) * 0.997
        sl_direct = round_to_tse_tick(max(min(max(sl_support, c_now - atr * 1.5), c_now * 0.982), c_now * 0.94), mode="floor")
        sl_limit = round_to_tse_tick(max(min(max(sl_support, limit_buy - atr * 1.2), limit_buy * 0.982), limit_buy * 0.945), mode="floor")
        sl_dsc = round_to_tse_tick(min(max(sl_support, c_now * 0.92), c_now * 0.95), mode="floor")

        rr_limit = (tp_limit - limit_buy) / max(limit_buy - sl_limit, 0.01)
        rr_direct = (tp_direct - c_now) / max(c_now - sl_direct, 0.01)
        rr_dsc = (tp_dsc - c_now) / max(c_now - sl_dsc, 0.01)

        candidates: list[tuple[str, str, float, float, float]] = []

        if (
            v_20 >= BT_CONFIG["MIN_VOL_SELLCLIMAX"]
            and is_rpo
            and l_now <= float(bb_lower.iloc[i])
            and float(vol_spike_3d.iloc[i]) >= 1.8
            and is_rebound
            and ma25_slope <= -0.5
            and kairi_25 <= -15.0
        ):
            dsc_count_by_date[d_key] = dsc_count_by_date.get(d_key, 0) + 1
            candidates.append(("dsc", "direct", c_now, sl_dsc, rr_dsc))

        daily_gain = ((c_now - c_prev) / c_prev) * 100 if c_prev > 0 else 0.0
        kairi_5 = ((c_now - m5) / m5) * 100 if m5 > 0 else 99.0
        r14_now, r14_prev = float(rsi14.iloc[i]), float(rsi14.iloc[i - 1])
        r9_now, r9_prev = float(rsi9.iloc[i]), float(rsi9.iloc[i - 1])
        r5_now, r5_prev = float(rsi5.iloc[i]), float(rsi5.iloc[i - 1])

        rsi_variants_hit: set[str] = set()

        if daily_gain < BT_CONFIG["MAX_DAILY_GAIN"] and kairi_5 < BT_CONFIG["MAX_KAIRI_5MA"]:
            macd_now, macd_prev = float(macd.iloc[i]), float(macd.iloc[i - 1])

            had_recent_gc = (m5 > m25) and any(float(ma5.iloc[i - d]) <= float(ma25.iloc[i - d]) for d in range(1, 13))
            if (
                had_recent_gc and macd_now > 0 and macd_now >= macd_prev
                and l_now < m25 and c_now >= m25 and is_strong_bull and is_rebound
                and ma25_s5 >= -0.1 and m25 > m75
                and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
            ):
                candidates.append(("ma25", "limit", limit_buy, sl_limit, rr_limit))

            h30 = float(high_30d.iloc[i])
            drop_from_30d = ((c_now - h30) / h30) * 100 if h30 > 0 else -99.0
            common_rsi_ok = (
                m75 > m75_prev and m25 > m75
                and drop_from_30d >= BT_CONFIG["MAX_DROP_30D_HIGH"]
                and c_now > o_now and is_rebound and rr_direct >= BT_CONFIG["MIN_RR_DIRECT"]
            )
            if common_rsi_ok:
                if r14_prev <= 42.0 and r14_now > r14_prev:
                    rsi_variants_hit.add("base")
                if r9_prev <= 38.0 and r9_now > r9_prev:
                    rsi_variants_hit.add("r9_38")
                if r9_prev <= 35.0 and r9_now > r9_prev:
                    rsi_variants_hit.add("r9_35")
                if r5_prev <= 30.0 and r5_now > r5_prev:
                    rsi_variants_hit.add("r5_30")
                if r5_prev <= 25.0 and r5_now > r5_prev:
                    rsi_variants_hit.add("r5_25")

                if rsi_variants_hit:
                    candidates.append(("rsi", "direct", c_now, sl_direct, rr_direct))

        if candidates:
            raw_signals.append({
                "ticker": code,
                "code": short_code,
                "name": name,
                "signal_date": d_key,
                "sig_idx": i,
                "c_now": c_now,
                "vol_ratio": vol_ratio,
                "rsi_variants_hit": rsi_variants_hit,
                "candidates": candidates,
            })

    return raw_signals
# ==============================================================================
# backtest_rsi_period.py [Part 5 / 6]
# ==============================================================================
def run_simulation_for_rsi_period(
    raw_signals: list[dict[str, Any]],
    resolved_map: dict[tuple[str, Any, str], dict[str, Any]],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    median_vr_map: dict[datetime.date, float],
    variant_key: str,
) -> dict[str, Any]:
    prio_map = {"dsc": 1, "ma25": 2, "rsi": 3}
    filtered_sigs = []

    for s in raw_signals:
        valid_cands = []
        for c in s["candidates"]:
            st = c[0]
            if st == "rsi" and variant_key not in s["rsi_variants_hit"]:
                continue
            valid_cands.append(c)

        if not valid_cands:
            continue
        valid_cands.sort(key=lambda x: prio_map[x[0]])
        st_key = valid_cands[0][0]

        if st_key == "dsc":
            if dsc_count_by_date.get(s["signal_date"], 0) < BT_CONFIG["PANIC_ALERT_COUNT"]:
                continue
        else:
            if pre_panic_by_date.get(s["signal_date"], 0) >= BT_CONFIG["PRE_PANIC_CRASH_COUNT"]:
                continue

        outcome = resolved_map.get((s["ticker"], s["signal_date"], st_key))
        if not outcome:
            continue

        filtered_sigs.append({
            "ticker": s["ticker"],
            "code": s["code"],
            "signal_date": s["signal_date"],
            "vol_ratio": s["vol_ratio"],
            "strategy": st_key,
            **outcome,
        })

    sorted_sigs = sorted(filtered_sigs, key=lambda x: (x["entry_date"], prio_map[x["strategy"]], -x["vol_ratio"]))
    all_dates = sorted(list({s["entry_date"] for s in sorted_sigs} | {s["exit_date"] for s in sorted_sigs}))
    sigs_by_entry: dict[Any, list[dict[str, Any]]] = {}
    for s in sorted_sigs:
        sigs_by_entry.setdefault(s["entry_date"], []).append(s)

    cash = float(BT_CONFIG["INITIAL_CAPITAL"])
    base_max_pos, tax_rate = BT_CONFIG["MAX_POSITIONS"], BT_CONFIG["TAX_RATE"]
    active_positions: list[dict[str, Any]] = []
    executed_trades: list[dict[str, Any]] = []
    peak_equity, max_dd_pct = cash, 0.0

    for current_date in all_dates:
        remaining = []
        for pos in active_positions:
            if pos["exit_date"] <= current_date:
                gross_pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
                cash += pos["invested"] + gross_pnl
                executed_trades.append({**pos, "gross_pnl": gross_pnl})
            else:
                remaining.append(pos)
        active_positions = remaining

        if current_date in sigs_by_entry:
            sig_d = sigs_by_entry[current_date][0]["signal_date"].date()
            max_pos = get_backtest_regime(sig_d, median_vr_map.get(sig_d))["max_slots"]
        else:
            max_pos = base_max_pos

        total_equity = cash + sum(p["invested"] for p in active_positions)
        if len(active_positions) < max_pos and current_date in sigs_by_entry:
            for sig in sigs_by_entry[current_date]:
                if len(active_positions) >= max_pos:
                    break
                if any(p["code"] == sig["code"] for p in active_positions):
                    continue
                unit_cost = sig["entry_price"] * 100
                lots = int(min(total_equity / base_max_pos, cash) // unit_cost)
                if lots >= 1:
                    invested = lots * unit_cost
                    cash -= invested
                    active_positions.append({**sig, "lots": lots, "invested": invested})

        current_equity = cash + sum(p["invested"] for p in active_positions)
        peak_equity = max(peak_equity, current_equity)
        max_dd_pct = min(max_dd_pct, ((current_equity - peak_equity) / peak_equity) * 100)

    for pos in active_positions:
        gross_pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
        cash += pos["invested"] + gross_pnl
        executed_trades.append({**pos, "gross_pnl": gross_pnl})

    total_pnl = cash - BT_CONFIG["INITIAL_CAPITAL"]
    wins = [t for t in executed_trades if t["gross_pnl"] > 0]
    losses = [t for t in executed_trades if t["gross_pnl"] <= 0]
    gp, gl = sum(t["gross_pnl"] for t in wins), abs(sum(t["gross_pnl"] for t in losses))

    rsi_trades = [t for t in executed_trades if t["strategy"] == "rsi"]
    rsi_w = [t for t in rsi_trades if t["gross_pnl"] > 0]
    rsi_l = [t for t in rsi_trades if t["gross_pnl"] <= 0]
    rsi_wr = (len(rsi_w) / len(rsi_trades) * 100) if rsi_trades else 0.0
    rsi_gp = sum(t["gross_pnl"] for t in rsi_w)
    rsi_gl = abs(sum(t["gross_pnl"] for t in rsi_l))
    rsi_pf = (rsi_gp / rsi_gl) if rsi_gl > 0 else 99.9
    rsi_avg_w = float(np.mean([t["ret_pct"] for t in rsi_w])) if rsi_w else 0.0
    rsi_avg_l = float(np.mean([t["ret_pct"] for t in rsi_l])) if rsi_l else 0.0
    rsi_rr = (rsi_avg_w / abs(rsi_avg_l)) if rsi_avg_l < 0 else 99.9
    rsi_pnl = sum(t["gross_pnl"] for t in rsi_trades) / 10000

    strat_summary = {
        st: f"{sum(t['gross_pnl'] for t in executed_trades if t['strategy'] == st)/10000:>+6.1f}万({len([t for t in executed_trades if t['strategy'] == st]):>3})"
        for st in ("dsc", "ma25", "rsi")
    }

    return {
        "total_trades": len(executed_trades),
        "win_rate": (len(wins) / len(executed_trades)) * 100 if executed_trades else 0.0,
        "pf": (gp / gl) if gl > 0 else 99.9,
        "max_dd": max_dd_pct,
        "final_gross": cash,
        "final_net": cash - max(0.0, total_pnl) * tax_rate,
        "dsc_str": strat_summary["dsc"],
        "ma25_str": strat_summary["ma25"],
        "rsi_cnt": len(rsi_trades),
        "rsi_wr": rsi_wr,
        "rsi_pf": rsi_pf,
        "rsi_rr": rsi_rr,
        "rsi_pnl": rsi_pnl,
    }
# ==============================================================================
# backtest_rsi_period.py [Part 6 / 6]
# ==============================================================================
def evaluate_timeframe_rsi_period(
    tf_label: str,
    period_str: str,
    interval_str: str,
    days_back: int,
    daily_map: dict[str, pd.DataFrame],
    raw_signals: list[dict[str, Any]],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    median_vr_map: dict[datetime.date, float],
    idx_regime_map: dict[datetime.date, dict[str, bool]],
) -> None:
    t_sub = time.time()
    cutoff_d = datetime.date.today() - datetime.timedelta(days=days_back)
    sub_signals = [s for s in raw_signals if s["signal_date"].date() >= cutoff_d]
    target_codes = sorted({s["ticker"] for s in sub_signals})

    print(f"直近{days_back}日「{tf_label}」③RSI期間（14・9・5）比較検証（対象: {len(target_codes)}銘柄）-> データ取得中...")
    intra_map = fetch_intraday_data(target_codes, period_str, interval_str, chunk_size=(150 if interval_str == "1h" else 50))
    rng = random.Random(BT_CONFIG["RANDOM_SEED"])
    resolved_map: dict[tuple[str, Any, str], dict[str, Any]] = {}

    for s in sub_signals:
        df_d, df_i = daily_map.get(s["ticker"]), intra_map.get(s["ticker"])
        if df_d is None or df_i is None:
            continue
        is_m4 = idx_regime_map.get(s["signal_date"].date(), {}).get("o2_m4", False)
        for st_key, mode, lb, sl_p, _ in s["candidates"]:
            outcome = simulate_trade_outcome_intraday(df_d, df_i, s["sig_idx"], st_key, mode, s["c_now"], lb, sl_p, is_m4, rng)
            if outcome:
                resolved_map[(s["ticker"], s["signal_date"], st_key)] = outcome

    print("=" * 150)
    print(f"■ {tf_label}({days_back}日)：③RSI押し目 RSI期間（14日・9日・5日）× しきい値 比較検証")
    print("=" * 150)

    variant_results = [
        (v_label, run_simulation_for_rsi_period(sub_signals, resolved_map, pre_panic_by_date, dsc_count_by_date, median_vr_map, v_key))
        for v_key, v_label in RSI_PERIOD_VARIANTS
    ]

    h1 = f"  {'RSI期間 × しきい値パターン':<52} | {'総約定':>5} | {'全体勝率':>7} | {'全体PF':>6} | {'最大DD':>6} | {'税引前資産':>9} | {'総損益':>8} | {'税引後資産':>9}"
    print("【全体ポートフォリオ成績（初期300万円・税引前/後）】\n" + h1 + "\n  " + "-" * (len(h1) + 12))
    for v_label, res in variant_results:
        pnl_man = (res["final_gross"] - 3_000_000) / 10000
        print(
            f"  {v_label:<52} | {res['total_trades']:>4}回 | {res['win_rate']:>6.1f}% | "
            f"{res['pf']:>6.2f} | {res['max_dd']:>5.1f}% | {res['final_gross']/10000:>7.1f}万 | "
            f"{pnl_man:>+6.1f}万 | {res['final_net']/10000:>7.1f}万"
        )

    h2 = f"  {'RSI期間 × しきい値パターン':<52} | {'③RSI回数':>8} | {'③RSI勝率':>8} | {'③RSI PF':>8} | {'③RSI RR':>8} | {'③RSI損益':>9} | {'①DSC':>12} | {'②MA25':>12}"
    print("\n【③RSI単体の成績変化 ＆ 戦略別損益】\n" + h2 + "\n  " + "-" * (len(h2) + 10))
    for v_label, res in variant_results:
        print(
            f"  {v_label:<52} | {res['rsi_cnt']:>6}回 | {res['rsi_wr']:>7.1f}% | {res['rsi_pf']:>8.2f} | "
            f"{res['rsi_rr']:>8.2f} | {res['rsi_pnl']:>+7.1f}万 | {res['dsc_str']:>12} | {res['ma25_str']:>12}"
        )
    print("=" * 150 + f"\n完了（処理時間: {time.time() - t_sub:.1f}秒）\n")

def main() -> None:
    t_start = time.time()
    tickers = get_prime_tickers()
    codes = list(tickers.keys())
    idx_regime_map = fetch_index_regimes(BT_CONFIG["DAILY_PERIOD"])
    daily_map: dict[str, pd.DataFrame] = {}

    for i in range(0, len(codes), BT_CONFIG["CHUNK_SIZE"]):
        chunk = codes[i : i + BT_CONFIG["CHUNK_SIZE"]]
        try:
            data = yf.download(chunk, period=BT_CONFIG["DAILY_PERIOD"], interval="1d", group_by="ticker", threads=True, progress=False)
            if data is not None and not data.empty:
                for code in chunk:
                    df = extract_clean_ohlcv(data, code, len(chunk))
                    if df is not None and len(df) >= 100:
                        daily_map[code] = df
        except Exception:
            continue
        time.sleep(0.3)

    pre_panic_by_date, dsc_count_by_date, vol_ratios_by_date, raw_signals = {}, {}, {}, []
    cutoff_730 = datetime.date.today() - datetime.timedelta(days=735)
    for code, df in daily_map.items():
        raw_signals.extend(extract_raw_candidates(code, tickers.get(code, ""), df, pre_panic_by_date, dsc_count_by_date, vol_ratios_by_date, cutoff_730))

    median_vr_map = {d: float(np.median(vrs)) for d, vrs in vol_ratios_by_date.items() if vrs}
    evaluate_timeframe_rsi_period("1時間足", "730d", "1h", 730, daily_map, raw_signals, pre_panic_by_date, dsc_count_by_date, median_vr_map, idx_regime_map)
    evaluate_timeframe_rsi_period("5分足", "60d", "5m", 60, daily_map, raw_signals, pre_panic_by_date, dsc_count_by_date, median_vr_map, idx_regime_map)
    print(f"全工程完了（合計処理時間: {time.time() - t_start:.1f}秒）")

if __name__ == "__main__":
    main()
