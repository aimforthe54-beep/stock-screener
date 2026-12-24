# ==============================================================================
# backtest_1h_5m_compare.py [Part 1 / 6]
# 3本体制（DSC・MA25・RSI / TOPIX O2出口切替搭載）1時間足(730日)＆5分足(60日) 約定率＆決済内訳検証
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

BT_CONFIG = {
    "INITIAL_CAPITAL": 3_000_000,
    "MAX_POSITIONS": 3,
    "DAILY_PERIOD": "3y",
    "MAX_BUDGET": 1_000_000,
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
    "MAX_HOLD_DAYS": 10,
    "TAX_RATE": 0.20315,
    "CHUNK_SIZE": 500,
    "TOUCH_FILL_PROB": 0.20,
    "RANDOM_SEED": 42,
}

HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + ".".join(["www", "jpx", "co", "jp"])

STRATEGY_PRIORITY = {
    "dsc": 1,
    "ma25": 2,
    "rsi": 3,
}

STRATEGY_LABELS = {
    "dsc": "1位:ディープセリクラ(成行)",
    "ma25": "2位:新MA25押し目(指値)",
    "rsi": "3位:RSI押し目(成行)",
}

def is_valid_tse_code(val: str) -> bool:
    return bool(re.fullmatch(r"[0-9][0-9A-Z]{2}[0-9]", val))

def round_to_tse_tick(price: float, mode: str = "floor") -> float:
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
    if mode == "ceil":
        rounded = math.ceil(ratio - 1e-9) * tick
    elif mode == "nearest":
        rounded = round(ratio) * tick
    else:
        rounded = math.floor(ratio + 1e-9) * tick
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

# ==============================================================================
# backtest_1h_5m_compare.py [Part 2 / 6]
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
    """TOPIX(1306.T) の O2出口切替レジームを日次で取得"""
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
# backtest_1h_5m_compare.py [Part 3 / 6]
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
    if df_intra is None or df_intra.empty:
        return None

    n = len(df_daily)
    if sig_idx + 1 >= n:
        return None

    sig_date = df_daily.index[sig_idx].date()
    end_idx = min(sig_idx + BT_CONFIG["MAX_HOLD_DAYS"], n - 1)
    end_date = df_daily.index[end_idx].date()

    mask = (df_intra.index.date > sig_date) & (df_intra.index.date <= end_date)
    sub_m = df_intra.loc[mask]
    if sub_m.empty:
        return None

    first_day = sub_m.index.date[0]
    day1_bars = sub_m[sub_m.index.date == first_day]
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
            elif abs(b_low - tick_limit) <= 1e-6:
                if rng.random() < BT_CONFIG["TOUCH_FILL_PROB"]:
                    actual_entry = tick_limit
                    entry_time = ts
                    break
        else:
            max_gap = 2.5 if strategy == "dsc" else BT_CONFIG["MAX_GAP_UP_PCT"]
            max_allowed_open = round_to_tse_tick(c_now * (1.0 + max_gap / 100.0), mode="floor")
            if b_open <= tick_sl_init or b_open > max_allowed_open:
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

    entry_d = entry_time.date()
    unique_days = sorted({ts.date() for ts in after_entry.index})
    day_num_map = {d: idx + 1 for idx, d in enumerate(unique_days)}
    last_ts_of_day = {ts.date(): ts for ts in after_entry.index}

    trail_active = False
    highest_since_entry = actual_entry
    trail_trigger_pct = 0.070 if strategy == "dsc" else 0.025
    max_days = BT_CONFIG["MAX_HOLD_DAYS"]

    exit_price = None
    exit_date = None
    exit_reason = "TIME"

    for ts, bar in after_entry.iterrows():
        b_date = ts.date()
        day_n = day_num_map.get(b_date, 1)
        if day_n > max_days:
            break

        b_open = float(bar["Open"])
        b_high = float(bar["High"])
        b_low = float(bar["Low"])
        b_close = float(bar["Close"])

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
            if b_high > highest_since_entry:
                highest_since_entry = b_high
            if highest_since_entry >= actual_entry * (1.0 + trail_trigger_pct):
                trail_active = True
                new_trail_sl = round_to_tse_tick(highest_since_entry * 0.990, mode="floor")
                cur_sl = max(cur_sl, new_trail_sl)

            if day_n == 5 and ts == last_ts_of_day.get(b_date):
                if b_close < actual_entry * 1.005:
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
        exit_reason = "TIME"

    exit_d = exit_date.date()
    trading_days = [d for d in df_daily.index.date if entry_d <= d <= exit_d]
    hold_days = max(1, len(trading_days))

    ret_pct = ((exit_price - actual_entry) / actual_entry) * 100
    return {
        "entry_date": pd.Timestamp(entry_d),
        "exit_date": exit_date,
        "entry_price": actual_entry,
        "ret_pct": ret_pct,
        "exit_reason": exit_reason,
        "hold_days": hold_days,
    }

# ==============================================================================
# backtest_1h_5m_compare.py [Part 4 / 6]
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

    close = df["Close"]
    open_p = df["Open"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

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

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - (100 / (1 + (gain / loss.replace(0, float("nan")))))

    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()
    recent_low_3d = low.rolling(3).min()

    raw_signals = []
    dates = df.index
    n = len(df)
    short_code = code.replace(".T", "")

    for i in range(80, n - 1):
        d_key = dates[i]
        if d_key.date() < cutoff_date:
            continue

        c_now = float(close.iloc[i])
        c_prev = float(close.iloc[i - 1])
        o_now = float(open_p.iloc[i])
        h_now = float(high.iloc[i])
        l_now = float(low.iloc[i])
        v_now = float(vol.iloc[i])
        v_20 = float(vol_20d.iloc[i])

        if c_now * 100 > BT_CONFIG["MAX_BUDGET"] or float(turnover_20d.iloc[i]) < BT_CONFIG["MIN_TURNOVER_20D"]:
            continue

        vol_ratio = v_now / v_20 if v_20 > 0 else 0.0
        vol_ratios_by_date.setdefault(d_key.date(), []).append(vol_ratio)

        m5 = float(ma5.iloc[i])
        m5_prev = float(ma5.iloc[i - 1])
        m25 = float(ma25.iloc[i])
        m25_prev = float(ma25.iloc[i - 1])
        m75 = float(ma75.iloc[i])
        m75_prev = float(ma75.iloc[i - 1])

        is_rpo = (c_now < m5 < m25 < m75) and (m5 < m5_prev) and (m25 < m25_prev) and (m75 < m75_prev)
        kairi_25 = ((c_now - m25) / m25) * 100
        ma25_slope = ((m25 - m25_prev) / m25_prev) * 100
        is_rebound = (c_now > o_now) or ((c_now - l_now) > (h_now - c_now))
        bar_range = h_now - l_now
        close_pos = ((c_now - l_now) / bar_range) if bar_range > 0 else 0.5
        is_strong_bull_ma25 = (c_now > o_now) and (close_pos >= 0.60)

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
        if daily_gain < BT_CONFIG["MAX_DAILY_GAIN"] and kairi_5 < BT_CONFIG["MAX_KAIRI_5MA"]:
            r_now = float(rsi.iloc[i])
            r_prev = float(rsi.iloc[i - 1])
            macd_now = float(macd.iloc[i])
            macd_prev = float(macd.iloc[i - 1])

            had_recent_gc = (m5 > m25) and any(
                float(ma5.iloc[i - d]) <= float(ma25.iloc[i - d]) for d in range(1, 13)
            )
            if (
                had_recent_gc
                and macd_now > 0
                and macd_now >= macd_prev
                and l_now < m25
                and c_now >= m25
                and is_strong_bull_ma25
                and is_rebound
                and float(ma25_slope_5d.iloc[i]) >= -0.1
                and m25 > m75
                and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
            ):
                candidates.append(("ma25", "limit", limit_buy, sl_limit, rr_limit))

            h30 = float(high_30d.iloc[i])
            drop_from_30d = ((c_now - h30) / h30) * 100 if h30 > 0 else -99.0
            if (
                m75 > m75_prev and m25 > m75 and r_prev <= 42.0 and r_now > r_prev
                and drop_from_30d >= BT_CONFIG["MAX_DROP_30D_HIGH"]
                and c_now > o_now and is_rebound and rr_direct >= BT_CONFIG["MIN_RR_DIRECT"]
            ):
                candidates.append(("rsi", "direct", c_now, sl_direct, rr_direct))

        if candidates:
            candidates.sort(key=lambda x: STRATEGY_PRIORITY[x[0]])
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
# backtest_1h_5m_compare.py [Part 5 / 6]
# ==============================================================================
def calc_breakdown_metrics(trades: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {
            "count": 0, "win_rate": 0.0, "pnl": 0.0,
            "tp_rate": 0.0, "sl_rate": 0.0, "early5_rate": 0.0, "time_rate": 0.0,
            "avg_tp_days": 0.0,
        }
    wins = [t for t in trades if t["gross_pnl"] > 0]
    tp_trades = [t for t in trades if t.get("exit_reason") in ("TP", "TRAIL")]
    sl_trades = [t for t in trades if t.get("exit_reason") == "SL"]
    e5_trades = [t for t in trades if t.get("exit_reason") == "EARLY5"]
    tm_trades = [t for t in trades if t.get("exit_reason") == "TIME"]

    return {
        "count": n,
        "win_rate": (len(wins) / n) * 100,
        "pnl": sum(t["gross_pnl"] for t in trades),
        "tp_rate": (len(tp_trades) / n) * 100,
        "sl_rate": (len(sl_trades) / n) * 100,
        "early5_rate": (len(e5_trades) / n) * 100,
        "time_rate": (len(tm_trades) / n) * 100,
        "avg_tp_days": (sum(t["hold_days"] for t in tp_trades) / len(tp_trades)) if tp_trades else 0.0,
    }

def run_simulation_intraday(
    raw_signals: list[dict[str, Any]],
    resolved_map: dict[tuple[str, Any, str], dict[str, Any]],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    median_vr_map: dict[datetime.date, float],
) -> dict[str, Any]:
    if not raw_signals:
        return {}

    order_placed_counts: dict[str, int] = {"dsc": 0, "ma25": 0, "rsi": 0}
    filled_counts: dict[str, int] = {"dsc": 0, "ma25": 0, "rsi": 0}

    filtered_sigs = []
    skipped_by_guard = 0

    for s in raw_signals:
        if not s["candidates"]:
            continue
        st_key, mode, lb, sl_p, rr_val = s["candidates"][0]

        if st_key == "dsc":
            if dsc_count_by_date.get(s["signal_date"], 0) < BT_CONFIG["PANIC_ALERT_COUNT"]:
                continue
        else:
            if pre_panic_by_date.get(s["signal_date"], 0) >= BT_CONFIG["PRE_PANIC_CRASH_COUNT"]:
                skipped_by_guard += 1
                continue

        order_placed_counts[st_key] += 1

        outcome = resolved_map.get((s["ticker"], s["signal_date"], st_key))
        if not outcome:
            continue

        filled_counts[st_key] += 1
        filtered_sigs.append({
            "ticker": s["ticker"],
            "code": s["code"],
            "name": s["name"],
            "signal_date": s["signal_date"],
            "vol_ratio": s["vol_ratio"],
            "strategy": st_key,
            "mode": mode,
            "limit_buy": lb,
            "sl": sl_p,
            "rr": rr_val,
            **outcome,
        })

    sorted_sigs = sorted(
        filtered_sigs,
        key=lambda x: (x["entry_date"], STRATEGY_PRIORITY[x["strategy"]], -x["vol_ratio"]),
    )

    all_dates = sorted(
        list({s["entry_date"] for s in sorted_sigs} | {s["exit_date"] for s in sorted_sigs})
    )

    sigs_by_entry: dict[Any, list[dict[str, Any]]] = {}
    for s in sorted_sigs:
        sigs_by_entry.setdefault(s["entry_date"], []).append(s)

    cash = float(BT_CONFIG["INITIAL_CAPITAL"])
    base_max_pos = BT_CONFIG["MAX_POSITIONS"]
    tax_rate = BT_CONFIG["TAX_RATE"]

    active_positions: list[dict[str, Any]] = []
    executed_trades: list[dict[str, Any]] = []
    peak_equity = cash
    max_dd_pct = 0.0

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

                slot_budget = total_equity / base_max_pos
                unit_cost = sig["entry_price"] * 100
                lots = int(min(slot_budget, cash) // unit_cost)
                if lots >= 1:
                    invested = lots * unit_cost
                    cash -= invested
                    active_positions.append({**sig, "lots": lots, "invested": invested})

        current_equity = cash + sum(p["invested"] for p in active_positions)
        if current_equity > peak_equity:
            peak_equity = current_equity
        dd = ((current_equity - peak_equity) / peak_equity) * 100
        if dd < max_dd_pct:
            max_dd_pct = dd

    for pos in active_positions:
        gross_pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
        cash += pos["invested"] + gross_pnl
        executed_trades.append({**pos, "gross_pnl": gross_pnl})

    total_pnl = cash - BT_CONFIG["INITIAL_CAPITAL"]
    final_gross = cash
    final_net = cash - max(0.0, total_pnl) * tax_rate

    wins = [t for t in executed_trades if t["gross_pnl"] > 0]
    losses = [t for t in executed_trades if t["gross_pnl"] <= 0]
    win_rate = (len(wins) / len(executed_trades)) * 100 if executed_trades else 0.0
    avg_win = sum(t["ret_pct"] for t in wins) / len(wins) if wins else 0.0
    avg_loss = sum(t["ret_pct"] for t in losses) / len(losses) if losses else 0.0

    gp = sum(t["gross_pnl"] for t in wins)
    gl = abs(sum(t["gross_pnl"] for t in losses))
    pf = (gp / gl) if gl > 0 else 99.9

    by_strategy: dict[str, dict[str, Any]] = {}
    for k in STRATEGY_PRIORITY.keys():
        st_trades = [t for t in executed_trades if t["strategy"] == k]
        metrics = calc_breakdown_metrics(st_trades)
        metrics["placed"] = order_placed_counts[k]
        metrics["filled"] = filled_counts[k]
        metrics["fill_rate"] = (filled_counts[k] / order_placed_counts[k] * 100) if order_placed_counts[k] > 0 else 0.0
        by_strategy[k] = metrics

    overall_breakdown = calc_breakdown_metrics(executed_trades)
    total_placed = sum(order_placed_counts.values())
    total_filled = sum(filled_counts.values())
    overall_breakdown["placed"] = total_placed
    overall_breakdown["filled"] = total_filled
    overall_breakdown["fill_rate"] = (total_filled / total_placed * 100) if total_placed > 0 else 0.0

    return {
        "executed_count": len(executed_trades),
        "skipped_by_guard": skipped_by_guard,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "pf": pf,
        "final_gross": final_gross,
        "final_net": final_net,
        "max_dd_pct": max_dd_pct,
        "by_strategy": by_strategy,
        "overall_breakdown": overall_breakdown,
    }


# ==============================================================================
# backtest_1h_5m_compare.py [Part 6 / 6]
# ==============================================================================
def print_summary(title: str, tf_label: str, res: dict[str, Any]) -> None:
    print("=" * 116)
    print(f"■ {title}")
    print("=" * 116)
    if not res:
        print("・約定なし")
        return
    print(f"・実約定数：{res['executed_count']:,}回（暴落予兆回避：{res['skipped_by_guard']}回）")
    print(f"・全体勝率：{res['win_rate']:.1f}%（平均勝ち:{res['avg_win']:+.2f}% / 平均負け:{res['avg_loss']:+.2f}% / PF:{res['pf']:.2f}）")
    print(f"・最大ドローダウン：{res['max_dd_pct']:.1f}%")
    print(f"・最終資産（税引前）：{res['final_gross']/10000:,.1f}万円（損益: {(res['final_gross']-3000000)/10000:+.1f}万円）")
    print(f"・最終資産（税引後）：{res['final_net']/10000:,.1f}万円")
    print(f"\n【戦略別・注文約定率＆決済内訳（{tf_label}・3本体制・TOPIX O2出口切替）】")
    header = (
        f"  {'戦略':<24} | {'発注数':>5} | {'約定数':>5} | {'約定率':>6} | {'枠採用':>5} | "
        f"{'利確/追従':>8} | {'損切率':>6} | {'5日撤退':>6} | {'平均利確日':>8} | {'合計損益':>8}"
    )
    print(header)
    print("  " + "-" * (len(header) + 12))

    rows = list(res["by_strategy"].items()) + [("ALL", res["overall_breakdown"])]
    for k, st in rows:
        label = "全体合計" if k == "ALL" else STRATEGY_LABELS[k]
        if k == "ALL":
            print("  " + "-" * (len(header) + 12))
        print(
            f"  {label:<24} | {st['placed']:>4}件 | {st['filled']:>4}件 | {st['fill_rate']:>5.1f}% | "
            f"{st['count']:>4}回 | {st['tp_rate']:>7.1f}% | {st['sl_rate']:>5.1f}% | "
            f"{st['early5_rate']:>5.1f}% | {st['avg_tp_days']:>6.1f}日 | {st['pnl']/10000:>+6.1f}万"
        )
    print("=" * 116 + "\n")

def evaluate_timeframe(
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
    today = datetime.date.today()
    cutoff_d = today - datetime.timedelta(days=days_back)

    sub_signals = [s for s in raw_signals if s["signal_date"].date() >= cutoff_d]
    target_codes = sorted({s["ticker"] for s in sub_signals})

    print(f"直近{days_back}日「{tf_label}」3本体制 約定率集計（候補: {len(sub_signals)}件 / 対象: {len(target_codes)}銘柄）-> {tf_label}取得中...")

    chunk_sz = 150 if interval_str == "1h" else 50
    intra_map = fetch_intraday_data(target_codes, period_str, interval_str, chunk_size=chunk_sz)

    rng = random.Random(BT_CONFIG["RANDOM_SEED"])
    resolved_map: dict[tuple[str, Any, str], dict[str, Any]] = {}

    for s in sub_signals:
        ticker = s["ticker"]
        df_d = daily_map.get(ticker)
        df_i = intra_map.get(ticker)
        if df_d is None or df_i is None:
            continue
        is_m4 = idx_regime_map.get(s["signal_date"].date(), {}).get("o2_m4", False)
        for st_key, mode, lb, sl_p, _ in s["candidates"]:
            outcome = simulate_trade_outcome_intraday(
                df_d, df_i, s["sig_idx"], st_key, mode, s["c_now"], lb, sl_p, is_m4, rng
            )
            if outcome:
                resolved_map[(ticker, s["signal_date"], st_key)] = outcome

    res = run_simulation_intraday(
        sub_signals,
        resolved_map,
        pre_panic_by_date,
        dsc_count_by_date,
        median_vr_map,
    )
    print_summary(
        f"{tf_label}({days_back}日)：3本体制（DSC・MA25・RSI / TOPIX O2出口切替）注文約定率＆決済内訳",
        tf_label,
        res,
    )
    print(f"完了（処理時間: {time.time() - t_sub:.1f}秒）\n")

def main() -> None:
    t0 = time.time()
    tickers = get_prime_tickers()
    if not tickers:
        print("[Abort] 銘柄リストが取得できませんでした。")
        return

    idx_regime_map = fetch_index_regimes(BT_CONFIG["DAILY_PERIOD"])
    codes = list(tickers.keys())
    daily_map: dict[str, pd.DataFrame] = {}

    for i in range(0, len(codes), BT_CONFIG["CHUNK_SIZE"]):
        chunk = codes[i : i + BT_CONFIG["CHUNK_SIZE"]]
        try:
            data = yf.download(
                chunk,
                period=BT_CONFIG["DAILY_PERIOD"],
                interval="1d",
                group_by="ticker",
                threads=True,
                progress=False,
            )
            if data is None or data.empty:
                continue
            for code in chunk:
                df_c = extract_clean_ohlcv(data, code, len(chunk))
                if df_c is not None and len(df_c) >= 100:
                    daily_map[code] = df_c
        except Exception:
            continue
        time.sleep(0.4)

    cutoff_730 = datetime.date.today() - datetime.timedelta(days=730)
    raw_signals: list[dict[str, Any]] = []
    pre_panic_by_date: dict[Any, int] = {}
    dsc_count_by_date: dict[Any, int] = {}
    vol_ratios_by_date: dict[Any, list[float]] = {}

    for code, df_d in daily_map.items():
        sigs = extract_raw_candidates(
            code,
            tickers.get(code, ""),
            df_d,
            pre_panic_by_date,
            dsc_count_by_date,
            vol_ratios_by_date,
            cutoff_730,
        )
        raw_signals.extend(sigs)

    median_vr_map = {
        d: float(np.median(vrs))
        for d, vrs in vol_ratios_by_date.items()
        if vrs
    }

    evaluate_timeframe(
        "1時間足",
        "730d",
        "1h",
        730,
        daily_map,
        raw_signals,
        pre_panic_by_date,
        dsc_count_by_date,
        median_vr_map,
        idx_regime_map,
    )

    evaluate_timeframe(
        "5分足",
        "60d",
        "5m",
        60,
        daily_map,
        raw_signals,
        pre_panic_by_date,
        dsc_count_by_date,
        median_vr_map,
        idx_regime_map,
    )

    print(f"全工程完了（合計処理時間: {time.time() - t0:.1f}秒）")

if __name__ == "__main__":
    main()


