# ==============================================================================
# backtest_4strategies_detail.py [Part 1 / 6]
# 新4本体制（①DSC・②MA25・③MA5乖離・④RSI）全体＆戦略別単体成績バックテスト
# ==============================================================================
import datetime
import io
import logging
import math
import random
import re
import subprocess
import sys
import time
from typing import Any
from zoneinfo import ZoneInfo

for pkg in ("openpyxl", "xlrd"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

JST = ZoneInfo("Asia/Tokyo")
HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"

BT_CONFIG = {
    "INITIAL_CAPITAL": 3_000_000,
    "MAX_POSITIONS": 3,
    "TAX_RATE": 0.20315,
    "MAX_HOLD_DAYS": 10,
    "TOUCH_FILL_PROB": 0.20,
    "RANDOM_SEED": 42,
    "MAX_BUDGET": 1_000_000,
    "COMPOUND_MODE": True,
    "MIN_TURNOVER_20D": 500_000_000,
    "MIN_VOL_SELLCLIMAX": 500_000,
    "MAX_KAIRI_5MA": 5.0,
    "MAX_DAILY_GAIN": 3.5,
    "MAX_DROP_30D_HIGH": -10.0,
    "MIN_RR_LIMIT": 1.35,
    "MIN_RR_DIRECT": 1.30,
    "MAX_GAP_UP_PCT": 1.5,
    "PANIC_ALERT_COUNT": 8,
    "PRE_PANIC_CRASH_COUNT": 15,
    "PERIOD_DAILY": "3y",
    "CHUNK_SIZE": 200,
}

TIMEFRAMES = [
    {"name": "730日 1時間足", "period": "730d", "interval": "1h", "days": 730},
    {"name": "60日 5分足", "period": "60d", "interval": "5m", "days": 60},
]

def is_valid_tse_code(code_str: str) -> bool:
    return bool(re.match(r"^[0-9]{4}$|^[0-9][A-Z0-9][0-9][A-Z0-9]$", code_str))

def round_to_tse_tick(price: float, mode: str = "nearest") -> float:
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

def is_major_sq_week(target_date: datetime.date) -> bool:
    if target_date.month not in (3, 6, 9, 12):
        return False
    first_day = target_date.replace(day=1)
    days_to_fri = (4 - first_day.weekday()) % 7
    second_fri = 1 + days_to_fri + 7
    return (second_fri - 2) <= target_date.day <= second_fri

def get_backtest_regime(
    target_date: datetime.date,
    median_vol_ratio: float | None = None,
) -> dict[str, Any]:
    m, d = target_date.month, target_date.day
    max_slots = BT_CONFIG["MAX_POSITIONS"]

    if (m == 12 and 23 <= d <= 25) or (m == 1 and 4 <= d <= 5):
        max_slots = min(max_slots, 2)
    elif m == 12 and 26 <= d <= 30:
        max_slots = min(max_slots, 1)
    elif (m == 4 and d >= 28) or (m == 5 and d <= 6) or (m == 8 and 11 <= d <= 16):
        max_slots = min(max_slots, 2)

    if is_major_sq_week(target_date):
        max_slots = min(max_slots, 2)

    if median_vol_ratio is not None and median_vol_ratio <= 0.75:
        max_slots = min(max_slots, 2)

    return {"max_slots": max_slots}

def calc_rsi_series(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    return 100 - (100 / (1 + (gain / loss.replace(0, float("nan")))))
# ==============================================================================
# backtest_4strategies_detail.py [Part 2 / 6]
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

def fetch_ohlcv_bulk(
    codes: list[str],
    period_str: str,
    interval_str: str,
    chunk_size: int = 200,
    to_jst: bool = False,
) -> dict[str, pd.DataFrame]:
    result_map: dict[str, pd.DataFrame] = {}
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
                df_c = extract_clean_ohlcv(data, code, len(chunk))
                if df_c is not None and not df_c.empty:
                    if to_jst:
                        if df_c.index.tz is None:
                            df_c.index = df_c.index.tz_localize("UTC").tz_convert("Asia/Tokyo")
                        else:
                            df_c.index = df_c.index.tz_convert("Asia/Tokyo")
                    result_map[code] = df_c
        except Exception:
            continue
        time.sleep(0.3)
    return result_map
# ==============================================================================
# backtest_4strategies_detail.py [Part 3 / 6]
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
        b_open, b_high, b_low, b_close = (
            float(bar["Open"]),
            float(bar["High"]),
            float(bar["Low"]),
            float(bar["Close"]),
        )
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
        "ret_pct": ((exit_price - actual_entry) / actual_entry) * 100.0,
        "exit_reason": exit_reason,
    }
# ==============================================================================
# backtest_4strategies_detail.py [Part 4 / 6]
# ==============================================================================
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
        lower_wick_ratio = (c_now - l_now) / bar_range if bar_range > 0 else 0.0
        is_strong_bull = (c_now > o_now) and (lower_wick_ratio >= 0.60)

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

        daily_ret = ((c_now - c_prev) / c_prev) * 100 if c_prev > 0 else 0.0
        kairi_5 = ((c_now - m5) / m5) * 100 if m5 > 0 else 99.0
        kairi_5_prev = ((c_prev - m5_prev) / m5_prev) * 100 if m5_prev > 0 else 99.0
        r14_now, r14_prev = float(rsi14.iloc[i]), float(rsi14.iloc[i - 1])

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

        if daily_ret < BT_CONFIG["MAX_DAILY_GAIN"] and kairi_5 < BT_CONFIG["MAX_KAIRI_5MA"]:
            macd_now, macd_prev = float(macd.iloc[i]), float(macd.iloc[i - 1])
            had_recent_gc = (m5 > m25) and any(float(ma5.iloc[i - d]) <= float(ma25.iloc[i - d]) for d in range(1, 13))
            if (
                had_recent_gc
                and macd_now > 0
                and macd_now >= macd_prev
                and l_now < m25
                and c_now >= m25
                and is_strong_bull
                and is_rebound
                and ma25_s5 >= -0.1
                and m25 > m75
                and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
            ):
                candidates.append(("ma25", "limit", limit_buy, sl_limit, rr_limit))

            h30 = float(high_30d.iloc[i])
            drop_from_30d = ((c_now - h30) / h30) * 100 if h30 > 0 else -99.0
            if (
                m75 > m75_prev
                and m25 > m75
                and drop_from_30d >= BT_CONFIG["MAX_DROP_30D_HIGH"]
                and c_now > o_now
                and is_rebound
                and rr_direct >= BT_CONFIG["MIN_RR_DIRECT"]
                and r14_prev <= 42.0
                and r14_now > r14_prev
            ):
                candidates.append(("rsi", "direct", c_now, sl_direct, rr_direct))

        min_k5 = min(kairi_5, kairi_5_prev)
        if (
            c_now > m25 > m75
            and m25 > m25_prev
            and m75 > m75_prev
            and r14_now > 42.0
            and c_now > o_now
            and is_rebound
            and min_k5 <= -3.0
            and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
        ):
            candidates.append(("ma5", "limit", limit_buy, sl_limit, rr_limit))

        if candidates:
            raw_signals.append({
                "ticker": code,
                "code": short_code,
                "name": name,
                "signal_date": d_key,
                "sig_idx": i,
                "c_now": c_now,
                "vol_ratio": vol_ratio,
                "candidates": candidates,
            })

    return raw_signals
# ==============================================================================
# backtest_4strategies_detail.py [Part 5 / 6]
# ==============================================================================
def calc_strategy_stats(trades: list[dict[str, Any]], st_key: str) -> dict[str, Any]:
    st_trades = [t for t in trades if t["strategy"] == st_key]
    cnt = len(st_trades)
    if cnt == 0:
        return {"cnt": 0, "wr": 0.0, "pf": 0.0, "pnl_man": 0.0}
    wins = [t for t in st_trades if t["gross_pnl"] > 0]
    losses = [t for t in st_trades if t["gross_pnl"] <= 0]
    wr = (len(wins) / cnt) * 100.0
    gp = sum(t["gross_pnl"] for t in wins)
    gl = abs(sum(t["gross_pnl"] for t in losses))
    pf = (gp / gl) if gl > 0 else 99.99
    pnl_man = sum(t["gross_pnl"] for t in st_trades) / 10000.0
    return {"cnt": cnt, "wr": wr, "pf": pf, "pnl_man": pnl_man}

def run_detailed_sim(
    label: str,
    raw_signals: list[dict[str, Any]],
    resolved_map: dict[tuple[str, Any, str], dict[str, Any]],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    median_vr_map: dict[datetime.date, float],
    active_strategies: set[str],
) -> dict[str, Any]:
    prio_map = {"dsc": 1, "ma25": 2, "ma5": 3, "rsi": 4}
    filtered_sigs = []

    for s in raw_signals:
        valid_cands = [c for c in s["candidates"] if c[0] in active_strategies]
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
        if total_equity > peak_equity:
            peak_equity = total_equity
        dd = ((total_equity - peak_equity) / peak_equity) * 100.0
        if dd < max_dd_pct:
            max_dd_pct = dd

        if current_date in sigs_by_entry and len(active_positions) < max_pos:
            held_codes = {p["code"] for p in active_positions}
            for sig in sigs_by_entry[current_date]:
                if len(active_positions) >= max_pos:
                    break
                if sig["code"] in held_codes:
                    continue
                slot_budget = (
                    total_equity / base_max_pos
                    if BT_CONFIG.get("COMPOUND_MODE", True)
                    else min(total_equity / base_max_pos, BT_CONFIG["MAX_BUDGET"])
                )
                unit_cost = sig["entry_price"] * 100.0
                if unit_cost <= 0 or unit_cost > slot_budget:
                    continue
                shares = int(slot_budget // unit_cost) * 100
                invested = shares * sig["entry_price"]
                if shares <= 0 or invested > cash:
                    continue
                cash -= invested
                active_positions.append({**sig, "shares": shares, "invested": invested})
                held_codes.add(sig["code"])

    for pos in active_positions:
        gross_pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
        cash += pos["invested"] + gross_pnl
        executed_trades.append({**pos, "gross_pnl": gross_pnl})

    if cash > peak_equity:
        peak_equity = cash
    dd = ((cash - peak_equity) / peak_equity) * 100.0
    if dd < max_dd_pct:
        max_dd_pct = dd

    total_trades = len(executed_trades)
    wins = [t for t in executed_trades if t["gross_pnl"] > 0]
    losses = [t for t in executed_trades if t["gross_pnl"] <= 0]
    win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    gp = sum(t["gross_pnl"] for t in wins)
    gl = abs(sum(t["gross_pnl"] for t in losses))
    pf = (gp / gl) if gl > 0 else 99.99

    gross_pnl_total = cash - BT_CONFIG["INITIAL_CAPITAL"]
    net_profit = gross_pnl_total * (1.0 - tax_rate) if gross_pnl_total > 0 else gross_pnl_total
    net_equity = BT_CONFIG["INITIAL_CAPITAL"] + net_profit

    return {
        "label": label,
        "trades": total_trades,
        "win_rate": win_rate,
        "pf": pf,
        "max_dd": max_dd_pct,
        "gross_equity_man": cash / 10000.0,
        "gross_pnl_man": gross_pnl_total / 10000.0,
        "net_equity_man": net_equity / 10000.0,
        "by_strategy": {
            st: calc_strategy_stats(executed_trades, st)
            for st in ("dsc", "ma25", "ma5", "rsi")
        },
    }
# ==============================================================================
# backtest_4strategies_detail.py [Part 6 / 6]
# ==============================================================================
def main() -> None:
    t0 = time.time()
    print("=== 新4本体制（①DSC・②MA25・③MA5乖離・④RSI）全体＆戦略別単体成績バックテスト開始 ===")

    tickers = get_prime_tickers()
    if not tickers:
        print("[Abort] 銘柄一覧の取得に失敗しました。")
        return
    print(f"[共通] 東証プライム銘柄数: {len(tickers)}件")

    idx_regime_map = fetch_index_regimes(BT_CONFIG["PERIOD_DAILY"])
    all_codes = sorted(tickers.keys())
    daily_map = fetch_ohlcv_bulk(
        all_codes,
        period_str=BT_CONFIG["PERIOD_DAILY"],
        interval_str="1d",
        chunk_size=BT_CONFIG["CHUNK_SIZE"],
        to_jst=False,
    )
    print(f"[共通] 日足データ取得完了: {len(daily_map)}銘柄\n")

    cutoff_all = datetime.date.today() - datetime.timedelta(days=740)
    raw_signals: list[dict[str, Any]] = []
    pre_panic_by_date: dict[Any, int] = {}
    dsc_count_by_date: dict[Any, int] = {}
    vol_ratios_by_date: dict[Any, list[float]] = {}

    for code, df_d in daily_map.items():
        sigs = extract_raw_candidates(
            code=code,
            name=tickers[code],
            df=df_d,
            pre_panic_by_date=pre_panic_by_date,
            dsc_count_by_date=dsc_count_by_date,
            vol_ratios_by_date=vol_ratios_by_date,
            cutoff_date=cutoff_all,
        )
        raw_signals.extend(sigs)

    median_vr_map = {
        d: float(np.median(vrs))
        for d, vrs in vol_ratios_by_date.items()
        if vrs
    }

    patterns = [
        ("0. 旧3本体制（DSC・MA25・RSI）", {"dsc", "ma25", "rsi"}),
        ("1. 新4本体制（+③MA5乖離-3.0%指値）", {"dsc", "ma25", "ma5", "rsi"}),
    ]

    strat_labels = [
        ("dsc", "① ディープセリクラ (成行・+7%)"),
        ("ma25", "② 新MA25押し目    (指値・+3%)"),
        ("ma5", "③ MA5乖離-3.0%   (指値・+3%)"),
        ("rsi", "④ RSI(14)押し目   (成行・+3%)"),
    ]

    for tf in TIMEFRAMES:
        t_tf = time.time()
        tf_name = tf["name"]
        cutoff_tf = datetime.date.today() - datetime.timedelta(days=tf["days"])
        sub_signals = [s for s in raw_signals if s["signal_date"].date() >= cutoff_tf]
        target_codes = sorted({s["ticker"] for s in sub_signals})

        print(f"直近{tf['days']}日「{tf_name}」検証（対象: {len(target_codes)}銘柄）-> データ取得中...")
        intra_map = fetch_ohlcv_bulk(
            target_codes,
            period_str=tf["period"],
# ==============================================================================
# backtest_4strategies_detail.py [Part 5 / 6]
# ==============================================================================
def calc_strategy_stats(
    trades: list[dict[str, Any]],
    signal_counts: dict[str, int],
    st_key: str,
) -> dict[str, Any]:
    sig_cnt = signal_counts.get(st_key, 0)
    st_trades = [t for t in trades if t["strategy"] == st_key]
    cnt = len(st_trades)
    fill_rate = (cnt / sig_cnt * 100.0) if sig_cnt > 0 else 0.0
    if cnt == 0:
        return {"sig_cnt": sig_cnt, "cnt": 0, "fill_rate": 0.0, "wr": 0.0, "pf": 0.0, "pnl_man": 0.0}
    wins = [t for t in st_trades if t["gross_pnl"] > 0]
    losses = [t for t in st_trades if t["gross_pnl"] <= 0]
    wr = (len(wins) / cnt) * 100.0
    gp = sum(t["gross_pnl"] for t in wins)
    gl = abs(sum(t["gross_pnl"] for t in losses))
    pf = (gp / gl) if gl > 0 else 99.99
    pnl_man = sum(t["gross_pnl"] for t in st_trades) / 10000.0
    return {
        "sig_cnt": sig_cnt,
        "cnt": cnt,
        "fill_rate": fill_rate,
        "wr": wr,
        "pf": pf,
        "pnl_man": pnl_man,
    }

def run_detailed_sim(
    label: str,
    raw_signals: list[dict[str, Any]],
    resolved_map: dict[tuple[str, Any, str], dict[str, Any]],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    median_vr_map: dict[datetime.date, float],
    active_strategies: set[str],
) -> dict[str, Any]:
    prio_map = {"dsc": 1, "ma25": 2, "ma5": 3, "rsi": 4}
    filtered_sigs = []
    signal_counts: dict[str, int] = {"dsc": 0, "ma25": 0, "ma5": 0, "rsi": 0}

    for s in raw_signals:
        valid_cands = [c for c in s["candidates"] if c[0] in active_strategies]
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

        # フィルター通過後の純粋なシグナル発生数をカウント
        signal_counts[st_key] += 1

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
        if total_equity > peak_equity:
            peak_equity = total_equity
        dd = ((total_equity - peak_equity) / peak_equity) * 100.0
        if dd < max_dd_pct:
            max_dd_pct = dd

        if current_date in sigs_by_entry and len(active_positions) < max_pos:
            held_codes = {p["code"] for p in active_positions}
            for sig in sigs_by_entry[current_date]:
                if len(active_positions) >= max_pos:
                    break
                if sig["code"] in held_codes:
                    continue
                slot_budget = (
                    total_equity / base_max_pos
                    if BT_CONFIG.get("COMPOUND_MODE", True)
                    else min(total_equity / base_max_pos, BT_CONFIG["MAX_BUDGET"])
                )
                unit_cost = sig["entry_price"] * 100.0
                if unit_cost <= 0 or unit_cost > slot_budget:
                    continue
                shares = int(slot_budget // unit_cost) * 100
                invested = shares * sig["entry_price"]
                if shares <= 0 or invested > cash:
                    continue
                cash -= invested
                active_positions.append({**sig, "shares": shares, "invested": invested})
                held_codes.add(sig["code"])

    for pos in active_positions:
        gross_pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
        cash += pos["invested"] + gross_pnl
        executed_trades.append({**pos, "gross_pnl": gross_pnl})

    if cash > peak_equity:
        peak_equity = cash
    dd = ((cash - peak_equity) / peak_equity) * 100.0
    if dd < max_dd_pct:
        max_dd_pct = dd

    total_trades = len(executed_trades)
    wins = [t for t in executed_trades if t["gross_pnl"] > 0]
    losses = [t for t in executed_trades if t["gross_pnl"] <= 0]
    win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    gp = sum(t["gross_pnl"] for t in wins)
    gl = abs(sum(t["gross_pnl"] for t in losses))
    pf = (gp / gl) if gl > 0 else 99.99

    gross_pnl_total = cash - BT_CONFIG["INITIAL_CAPITAL"]
    net_profit = gross_pnl_total * (1.0 - tax_rate) if gross_pnl_total > 0 else gross_pnl_total
    net_equity = BT_CONFIG["INITIAL_CAPITAL"] + net_profit

    return {
        "label": label,
        "trades": total_trades,
        "win_rate": win_rate,
        "pf": pf,
        "max_dd": max_dd_pct,
        "gross_equity_man": cash / 10000.0,
        "gross_pnl_man": gross_pnl_total / 10000.0,
        "net_equity_man": net_equity / 10000.0,
        "by_strategy": {
            st: calc_strategy_stats(executed_trades, signal_counts, st)
            for st in ("dsc", "ma25", "ma5", "rsi")
        },
    }
# ==============================================================================
# backtest_4strategies_detail.py [Part 6 / 6]
# ==============================================================================
def main() -> None:
    t0 = time.time()
    print("=== 新4本体制（①DSC・②MA25・③MA5乖離・④RSI）約定率＆戦略別単体成績バックテスト開始 ===")

    tickers = get_prime_tickers()
    if not tickers:
        print("[Abort] 銘柄一覧の取得に失敗しました。")
        return
    print(f"[共通] 東証プライム銘柄数: {len(tickers)}件")

    idx_regime_map = fetch_index_regimes(BT_CONFIG["PERIOD_DAILY"])
    all_codes = sorted(tickers.keys())
    daily_map = fetch_ohlcv_bulk(
        all_codes,
        period_str=BT_CONFIG["PERIOD_DAILY"],
        interval_str="1d",
        chunk_size=BT_CONFIG["CHUNK_SIZE"],
        to_jst=False,
    )
    print(f"[共通] 日足データ取得完了: {len(daily_map)}銘柄\n")

    cutoff_all = datetime.date.today() - datetime.timedelta(days=740)
    raw_signals: list[dict[str, Any]] = []
    pre_panic_by_date: dict[Any, int] = {}
    dsc_count_by_date: dict[Any, int] = {}
    vol_ratios_by_date: dict[Any, list[float]] = {}

    for code, df_d in daily_map.items():
        sigs = extract_raw_candidates(
            code=code,
            name=tickers[code],
            df=df_d,
            pre_panic_by_date=pre_panic_by_date,
            dsc_count_by_date=dsc_count_by_date,
            vol_ratios_by_date=vol_ratios_by_date,
            cutoff_date=cutoff_all,
        )
        raw_signals.extend(sigs)

    median_vr_map = {
        d: float(np.median(vrs))
        for d, vrs in vol_ratios_by_date.items()
        if vrs
    }

    patterns = [
        ("0. 旧3本体制（DSC・MA25・RSI）", {"dsc", "ma25", "rsi"}),
        ("1. 新4本体制（+③MA5乖離-3.0%指値）", {"dsc", "ma25", "ma5", "rsi"}),
    ]

    strat_labels = [
        ("dsc", "① ディープセリクラ (成行・+7%)"),
        ("ma25", "② 新MA25押し目    (指値・+3%)"),
        ("ma5", "③ MA5乖離-3.0%   (指値・+3%)"),
        ("rsi", "④ RSI(14)押し目   (成行・+3%)"),
    ]

    for tf in TIMEFRAMES:
        t_tf = time.time()
# ==============================================================================
# backtest_ma5_filter.py [Part 4 / 6]
# ==============================================================================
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
        close_pos = (c_now - l_now) / bar_range if bar_range > 0 else 0.0
        is_strong_bull = (c_now > o_now) and (close_pos >= 0.60)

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

        daily_ret = ((c_now - c_prev) / c_prev) * 100 if c_prev > 0 else 0.0
        kairi_5 = ((c_now - m5) / m5) * 100 if m5 > 0 else 99.0
        kairi_5_prev = ((c_prev - m5_prev) / m5_prev) * 100 if m5_prev > 0 else 99.0
        r14_now, r14_prev = float(rsi14.iloc[i]), float(rsi14.iloc[i - 1])

        candidates: list[tuple[str, str, float, float, float]] = []
        ma5_tags: set[str] = set()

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

        if daily_ret < BT_CONFIG["MAX_DAILY_GAIN"] and kairi_5 < BT_CONFIG["MAX_KAIRI_5MA"]:
            macd_now, macd_prev = float(macd.iloc[i]), float(macd.iloc[i - 1])
            had_recent_gc = (m5 > m25) and any(float(ma5.iloc[i - d]) <= float(ma25.iloc[i - d]) for d in range(1, 13))
            if (
                had_recent_gc
                and macd_now > 0
                and macd_now >= macd_prev
                and l_now < m25
                and c_now >= m25
                and is_strong_bull
                and is_rebound
                and ma25_s5 >= -0.1
                and m25 > m75
                and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
            ):
                candidates.append(("ma25", "limit", limit_buy, sl_limit, rr_limit))

            h30 = float(high_30d.iloc[i])
            drop_from_30d = ((c_now - h30) / h30) * 100 if h30 > 0 else -99.0
            if (
                m75 > m75_prev
                and m25 > m75
                and drop_from_30d >= BT_CONFIG["MAX_DROP_30D_HIGH"]
                and c_now > o_now
                and is_rebound
                and rr_direct >= BT_CONFIG["MIN_RR_DIRECT"]
                and r14_prev <= 42.0
                and r14_now > r14_prev
            ):
                candidates.append(("rsi", "direct", c_now, sl_direct, rr_direct))

        min_k5 = min(kairi_5, kairi_5_prev)
        if (
            c_now > m25 > m75
            and m25 > m25_prev
            and m75 > m75_prev
            and r14_now > 42.0
            and c_now > o_now
            and is_rebound
            and min_k5 <= -3.0
            and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
        ):
            ma5_tags.add("base")
            if vol_ratio >= 1.0:
                ma5_tags.add("m1_vol")
            if is_strong_bull:
                ma5_tags.add("m2_bull")
            if c_now > c_prev:
                ma5_tags.add("m3_plus")
            if vol_ratio >= 1.0 and c_now > c_prev:
                ma5_tags.add("m4_both")
            candidates.append(("ma5", "limit", limit_buy, sl_limit, rr_limit))

        if candidates:
            raw_signals.append({
                "ticker": code,
                "code": short_code,
                "name": name,
                "signal_date": d_key,
                "sig_idx": i,
                "c_now": c_now,
                "vol_ratio": vol_ratio,
                "ma5_tags": ma5_tags,
                "candidates": candidates,
            })

    return raw_signals
# ==============================================================================
# backtest_ma5_filter.py [Part 5 / 6]
# ==============================================================================
def calc_strategy_stats(
    trades: list[dict[str, Any]],
    signal_counts: dict[str, int],
    st_key: str,
) -> dict[str, Any]:
    sig_cnt = signal_counts.get(st_key, 0)
    st_trades = [t for t in trades if t["strategy"] == st_key]
    cnt = len(st_trades)
    fill_rate = (cnt / sig_cnt * 100.0) if sig_cnt > 0 else 0.0
    if cnt == 0:
        return {"sig_cnt": sig_cnt, "cnt": 0, "fill_rate": 0.0, "wr": 0.0, "pf": 0.0, "pnl_man": 0.0}
    wins = [t for t in st_trades if t["gross_pnl"] > 0]
    losses = [t for t in st_trades if t["gross_pnl"] <= 0]
    wr = (len(wins) / cnt) * 100.0
    gp = sum(t["gross_pnl"] for t in wins)
    gl = abs(sum(t["gross_pnl"] for t in losses))
    pf = (gp / gl) if gl > 0 else 99.99
    pnl_man = sum(t["gross_pnl"] for t in st_trades) / 10000.0
    return {
        "sig_cnt": sig_cnt,
        "cnt": cnt,
        "fill_rate": fill_rate,
        "wr": wr,
        "pf": pf,
        "pnl_man": pnl_man,
    }

def run_ma5_filter_sim(
    label: str,
    raw_signals: list[dict[str, Any]],
    resolved_map: dict[tuple[str, Any, str], dict[str, Any]],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    median_vr_map: dict[datetime.date, float],
    ma5_tag_req: str,
) -> dict[str, Any]:
    prio_map = {"dsc": 1, "ma25": 2, "ma5": 3, "rsi": 4}
    filtered_sigs = []
    signal_counts: dict[str, int] = {"dsc": 0, "ma25": 0, "ma5": 0, "rsi": 0}

    for s in raw_signals:
        valid_cands = []
        for c in s["candidates"]:
            st = c[0]
            if st == "ma5" and ma5_tag_req not in s.get("ma5_tags", set()):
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

        signal_counts[st_key] += 1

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
        if total_equity > peak_equity:
            peak_equity = total_equity
        dd = ((total_equity - peak_equity) / peak_equity) * 100.0
        if dd < max_dd_pct:
            max_dd_pct = dd

        if current_date in sigs_by_entry and len(active_positions) < max_pos:
            held_codes = {p["code"] for p in active_positions}
            for sig in sigs_by_entry[current_date]:
                if len(active_positions) >= max_pos:
                    break
                if sig["code"] in held_codes:
                    continue
                slot_budget = (
                    total_equity / base_max_pos
                    if BT_CONFIG.get("COMPOUND_MODE", True)
                    else min(total_equity / base_max_pos, BT_CONFIG["MAX_BUDGET"])
                )
                unit_cost = sig["entry_price"] * 100.0
                if unit_cost <= 0 or unit_cost > slot_budget:
                    continue
                shares = int(slot_budget // unit_cost) * 100
                invested = shares * sig["entry_price"]
                if shares <= 0 or invested > cash:
                    continue
                cash -= invested
                active_positions.append({**sig, "shares": shares, "invested": invested})
                held_codes.add(sig["code"])

    for pos in active_positions:
        gross_pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
        cash += pos["invested"] + gross_pnl
        executed_trades.append({**pos, "gross_pnl": gross_pnl})

    if cash > peak_equity:
        peak_equity = cash
    dd = ((cash - peak_equity) / peak_equity) * 100.0
    if dd < max_dd_pct:
        max_dd_pct = dd

    total_trades = len(executed_trades)
    wins = [t for t in executed_trades if t["gross_pnl"] > 0]
    losses = [t for t in executed_trades if t["gross_pnl"] <= 0]
    win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    gp = sum(t["gross_pnl"] for t in wins)
    gl = abs(sum(t["gross_pnl"] for t in losses))
    pf = (gp / gl) if gl > 0 else 99.99

    gross_pnl_total = cash - BT_CONFIG["INITIAL_CAPITAL"]
    net_profit = gross_pnl_total * (1.0 - tax_rate) if gross_pnl_total > 0 else gross_pnl_total
    net_equity = BT_CONFIG["INITIAL_CAPITAL"] + net_profit

    return {
        "label": label,
        "trades": total_trades,
        "win_rate": win_rate,
        "pf": pf,
        "max_dd": max_dd_pct,
        "gross_equity_man": cash / 10000.0,
        "gross_pnl_man": gross_pnl_total / 10000.0,
        "net_equity_man": net_equity / 10000.0,
        "by_strategy": {
            st: calc_strategy_stats(executed_trades, signal_counts, st)
            for st in ("dsc", "ma25", "ma5", "rsi")
        },
    }
# ==============================================================================
# backtest_ma5_filter.py [Part 6 / 6]
# ==============================================================================
def main() -> None:
    t0 = time.time()
    print("=== 新4本体制：③MA5乖離 勝率改善フィルター比較 ＆ 約定率バックテスト開始 ===")

    tickers = get_prime_tickers()
    if not tickers:
        print("[Abort] 銘柄一覧の取得に失敗しました。")
        return
    print(f"[共通] 東証プライム銘柄数: {len(tickers)}件")

    idx_regime_map = fetch_index_regimes(BT_CONFIG["PERIOD_DAILY"])
    all_codes = sorted(tickers.keys())
    daily_map = fetch_ohlcv_bulk(
        all_codes,
        period_str=BT_CONFIG["PERIOD_DAILY"],
        interval_str="1d",
        chunk_size=BT_CONFIG["CHUNK_SIZE"],
        to_jst=False,
    )
    print(f"[共通] 日足データ取得完了: {len(daily_map)}銘柄\n")

    cutoff_all = datetime.date.today() - datetime.timedelta(days=740)
    raw_signals: list[dict[str, Any]] = []
    pre_panic_by_date: dict[Any, int] = {}
    dsc_count_by_date: dict[Any, int] = {}
    vol_ratios_by_date: dict[Any, list[float]] = {}

    for code, df_d in daily_map.items():
        sigs = extract_raw_candidates(
            code=code,
            name=tickers[code],
            df=df_d,
            pre_panic_by_date=pre_panic_by_date,
            dsc_count_by_date=dsc_count_by_date,
            vol_ratios_by_date=vol_ratios_by_date,
            cutoff_date=cutoff_all,
        )
        raw_signals.extend(sigs)

    median_vr_map = {
        d: float(np.median(vrs))
        for d, vrs in vol_ratios_by_date.items()
        if vrs
    }

    ma5_patterns = [
        ("0. 現行③ベース（追加フィルターなし）", "base"),
        ("M1. ③に「出来高1.0倍以上」追加", "m1_vol"),
        ("M2. ③に「強い陽線(上位40%)」追加", "m2_bull"),
        ("M3. ③に「前日比プラス(終値>前日)」追加", "m3_plus"),
        ("M4. ③に「出来高1.0倍 ＆ 前日比プラス」追加", "m4_both"),
    ]

    strat_labels = [
        ("dsc", "① ディープセリクラ (成行・+7%)"),
        ("ma25", "② 新MA25押し目    (指値・+3%)"),
        ("ma5", "③ MA5乖離-3.0%   (指値・+3%)"),
        ("rsi", "④ RSI(14)押し目   (成行・+3%)"),
    ]

    for tf in TIMEFRAMES:
        t_tf = time.time()
        tf_name = tf["name"]
        cutoff_tf = datetime.date.today() - datetime.timedelta(days=tf["days"])
        sub_signals = [s for s in raw_signals if s["signal_date"].date() >= cutoff_tf]
        target_codes = sorted({s["ticker"] for s in sub_signals})

        print(f"直近{tf['days']}日「{tf_name}」検証（対象: {len(target_codes)}銘柄）-> データ取得中...")
        intra_map = fetch_ohlcv_bulk(
            target_codes,
            period_str=tf["period"],
            interval_str=tf["interval"],
            chunk_size=150,
            to_jst=True,
        )

        resolved_map: dict[tuple[str, Any, str], dict[str, Any]] = {}
        for s in sub_signals:
            code = s["ticker"]
            df_d = daily_map.get(code)
            df_m = intra_map.get(code)
            if df_d is None or df_m is None:
                continue

            sig_d = s["signal_date"].date()
            is_m4 = idx_regime_map.get(sig_d, {}).get("o2_m4", True)

            for cand in s["candidates"]:
                st_key, mode, limit_buy, sl, _ = cand
                key = (code, s["signal_date"], st_key)
                if key in resolved_map:
                    continue
                rng = random.Random(BT_CONFIG["RANDOM_SEED"] + hash(key))
                out = simulate_trade_outcome_intraday(
                    df_daily=df_d,
                    df_intra=df_m,
                    sig_idx=s["sig_idx"],
                    strategy=st_key,
                    mode=mode,
                    c_now=s["c_now"],
                    limit_buy=limit_buy,
                    sl=sl,
                    is_m4_mode=is_m4,
                    rng=rng,
                )
                if out is not None:
                    resolved_map[key] = out

        sim_results = [
            run_ma5_filter_sim(
                label=p_lbl,
                raw_signals=sub_signals,
                resolved_map=resolved_map,
                pre_panic_by_date=pre_panic_by_date,
                dsc_count_by_date=dsc_count_by_date,
                median_vr_map=median_vr_map,
                ma5_tag_req=tag_k,
            )
            for p_lbl, tag_k in ma5_patterns
        ]

        print("=" * 124)
        print(f"■ {tf_name}：③MA5乖離 勝率改善フィルター比較（新4本体制・TOPIX O2出口切替）")
        print("=" * 124)
        print("【1. 全体ポートフォリオ成績（初期300万円・税引前/後）】")
        print(f"  {'フィルターパターン':<40} | {'総約定':>6} | {'全体勝率':>7} | {'全体PF':>6} | {'最大DD':>6} | {'税引前資産':>9} | {'総損益':>9} | {'税引後資産':>9}")
        print("  " + "-" * 116)
        for r in sim_results:
            print(
                f"  {r['label']:<40} | {r['trades']:>4}回 | {r['win_rate']:>6.1f}% | {r['pf']:>6.2f} | "
                f"{r['max_dd']:>5.1f}% | {r['gross_equity_man']:>7.1f}万 | {r['gross_pnl_man']:>+7.1f}万 | {r['net_equity_man']:>7.1f}万"
            )

        print("\n【2. ③MA5乖離 単体の成績変化（シグナル数・約定率・勝率・PF・損益）】")
        print(f"  {'フィルターパターン':<40} | {'シグナル':>6} | {'実約定':>6} | {'約定率':>7} | {'③勝率':>7} | {'③PF':>6} | {'③損益':>9}")
        print("  " + "-" * 102)
        for r in sim_results:
            m5 = r["by_strategy"]["ma5"]
            print(
                f"  {r['label']:<40} | {m5['sig_cnt']:>4}件 | {m5['cnt']:>4}回 | {m5['fill_rate']:>6.1f}% | "
                f"{m5['wr']:>6.1f}% | {m5['pf']:>6.2f} | {m5['pnl_man']:>+7.1f}万"
            )

        base4 = sim_results[0]
        print("\n【3. 参考：現行③ベース時の全4戦略 約定率一覧】")
        print(f"  {'戦略名':<34} | {'シグナル数':>8} | {'実約定':>6} | {'約定率':>7} | {'単体勝率':>8} | {'単体PF':>7} | {'単体損益':>10}")
        print("  " + "-" * 102)
        for st_k, st_name in strat_labels:
            st = base4["by_strategy"][st_k]
            print(
                f"  {st_name:<34} | {st['sig_cnt']:>6}件 | {st['cnt']:>4}回 | {st['fill_rate']:>6.1f}% | "
                f"{st['wr']:>7.1f}% | {st['pf']:>7.2f} | {st['pnl_man']:>+8.1f}万"
            )
        print("=" * 124)
        print(f"完了（処理時間: {time.time() - t_tf:.1f}秒）\n")

    print(f"全工程完了（合計処理時間: {time.time() - t0:.1f}秒）")

if __name__ == "__main__":
    main()

