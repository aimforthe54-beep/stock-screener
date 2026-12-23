# ==============================================================================
# backtest_topix_bear_guard.py [Part 1 / 6]
# 3本体制「TOPIX(1306.T) 下落局面（MA75割れ・MA25<MA75）の入口・保有枠制限検証」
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

BEAR_VARIANTS = [
    ("base_o2",        "0. 現行O2ベース（出口のみ切替 / 入口・枠制限なし）"),
    ("tpx75_slot2",    "B1. TOPIX<MA75：最大2枠に制限（②③は継続）"),
    ("tpx75_slot1",    "B2. TOPIX<MA75：最大1枠に制限（②③は継続）"),
    ("tpx75_block23",  "B3. TOPIX<MA75：②MA25・③RSIを停止（①DSCのみ）"),
    ("tpx_dc_block23", "B4. TOPIX MA25<MA75：②MA25・③RSIを停止（①DSCのみ）"),
    ("w_bear_block23", "B5. TOPIX<MA75 かつ 日経<25MA：②③を停止"),
]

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
# backtest_topix_bear_guard.py [Part 2 / 6]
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
    """TOPIX(1306.T) と 日経平均(^N225) のレジーム情報を日次で取得"""
    idx_map: dict[datetime.date, dict[str, bool]] = {}
    try:
        raw_tpx = yf.download("1306.T", period=period_str, interval="1d", progress=False)
        df_tpx = extract_clean_ohlcv(raw_tpx, "1306.T", 1)

        raw_nk = yf.download("^N225", period=period_str, interval="1d", progress=False)
        df_nk = extract_clean_ohlcv(raw_nk, "^N225", 1)

        nk_below25_map: dict[datetime.date, bool] = {}
        if df_nk is not None and not df_nk.empty:
            nk_ma25 = df_nk["Close"].rolling(25).mean()
            for ts in df_nk.index:
                if pd.notna(nk_ma25.loc[ts]):
                    nk_below25_map[ts.date()] = float(df_nk["Close"].loc[ts]) < float(nk_ma25.loc[ts])

        if df_tpx is not None and not df_tpx.empty:
            cl = df_tpx["Close"]
            ma5 = cl.rolling(5).mean()
            ma20 = cl.rolling(20).mean()
            std20 = cl.rolling(20).std()
            ma25 = cl.rolling(25).mean()
            ma75 = cl.rolling(75).mean()
            bb15 = ma20 + std20 * 1.5

            for ts in df_tpx.index:
                d = ts.date()
                c_val = float(cl.loc[ts])
                m5_val = float(ma5.loc[ts]) if pd.notna(ma5.loc[ts]) else c_val
                m25_val = float(ma25.loc[ts]) if pd.notna(ma25.loc[ts]) else c_val
                m75_val = float(ma75.loc[ts]) if pd.notna(ma75.loc[ts]) else c_val
                bb15_val = float(bb15.loc[ts]) if pd.notna(bb15.loc[ts]) else 999999.0

                idx_map[d] = {
                    "o2_m4": (c_val > m5_val) and (m5_val > m25_val) and (c_val < bb15_val),
                    "tpx_below75": c_val < m75_val,
                    "tpx_ma25_below75": m25_val < m75_val,
                    "nk_below25": nk_below25_map.get(d, False),
                }
    except Exception as e:
        print(f"[Warn] 指数データ取得失敗: {e}")
    return idx_map
# ==============================================================================
# backtest_topix_bear_guard.py [Part 3 / 6]
# ==============================================================================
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

def resolve_base_and_m4_for_signal(
    df_daily: pd.DataFrame,
    df_intra: pd.DataFrame | None,
    sig_idx: int,
    strategy: str,
    mode: str,
    c_now: float,
    limit_buy: float,
    sl: float,
    rng: random.Random,
) -> dict[str, dict[str, Any]] | None:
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
        base_tp = round_to_tse_tick(actual_entry * 1.07, mode="ceil")
        base_sl = round_to_tse_tick(min(sl, actual_entry * 0.95), mode="floor")
    else:
        base_tp = round_to_tse_tick(actual_entry * 1.03, mode="ceil")
        base_sl = round_to_tse_tick(min(sl, actual_entry * 0.982), mode="floor")

    after_entry = sub_m.loc[sub_m.index >= entry_time]
    if after_entry.empty:
        return None

    entry_d = entry_time.date()
    unique_days = sorted({ts.date() for ts in after_entry.index})
    day_num_map = {d: idx + 1 for idx, d in enumerate(unique_days)}

    last_ts_of_day: dict[datetime.date, pd.Timestamp] = {}
    for ts in after_entry.index:
        last_ts_of_day[ts.date()] = ts

    outcomes: dict[str, dict[str, Any]] = {}

    for mode_key in ("base", "m4"):
        cur_sl = base_sl
        cur_tp = base_tp
        trail_active = False
        highest_since_entry = actual_entry

        is_m4 = (mode_key == "m4")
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
                if (not is_m4) and b_open >= cur_tp:
                    exit_price, exit_date, exit_reason = b_open, pd.Timestamp(b_date), "TP"
                    break

            if b_low <= cur_sl:
                exit_price, exit_date, exit_reason = cur_sl, pd.Timestamp(b_date), ("TRAIL" if trail_active else "SL")
                break

            if (not is_m4) and b_high >= cur_tp:
                exit_price, exit_date, exit_reason = cur_tp, pd.Timestamp(b_date), "TP"
                break

            if is_m4:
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

        ret_pct = ((exit_price - actual_entry) / actual_entry) * 100
        outcomes[mode_key] = {
            "entry_date": pd.Timestamp(entry_d),
            "exit_date": exit_date,
            "entry_price": actual_entry,
            "ret_pct": ret_pct,
            "exit_reason": exit_reason,
        }

    return outcomes
# ==============================================================================
# backtest_topix_bear_guard.py [Part 4 / 6]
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
                and is_strong_bull
                and is_rebound
                and float(ma25_slope_5d.iloc[i]) >= -0.1
                and m25 > m75
                and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
            ):
                candidates.append(("ma25", "limit", limit_buy, sl_limit, rr_limit))

            h30 = float(high_30d.iloc[i])
            drop_from_30d = ((c_now - h30) / h30) * 100 if h30 > 0 else -99.0
            if (
                m75 > m75_prev
                and m25 > m75
                and r_prev <= 42.0
                and r_now > r_prev
                and drop_from_30d >= BT_CONFIG["MAX_DROP_30D_HIGH"]
                and c_now > o_now
                and is_rebound
                and rr_direct >= BT_CONFIG["MIN_RR_DIRECT"]
            ):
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
                "candidates": candidates,
            })

    return raw_signals
# ==============================================================================
# backtest_topix_bear_guard.py [Part 5 / 6]
# ==============================================================================
def run_simulation_for_bear_guard(
    raw_signals: list[dict[str, Any]],
    resolved_map: dict[tuple[str, Any, str], dict[str, dict[str, Any]]],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    median_vr_map: dict[datetime.date, float],
    idx_regime_map: dict[datetime.date, dict[str, bool]],
    variant_key: str,
) -> dict[str, Any]:
    prio_map = {"dsc": 1, "ma25": 2, "rsi": 3}
    filtered_sigs = []

    for s in raw_signals:
        valid_cands = [c for c in s["candidates"] if c[0] in prio_map]
        if not valid_cands:
            continue
        valid_cands.sort(key=lambda x: prio_map[x[0]])
        st_key, mode, lb, sl_p, rr_val = valid_cands[0]

        sig_d = s["signal_date"].date()
        idx_info = idx_regime_map.get(
            sig_d,
            {"o2_m4": False, "tpx_below75": False, "tpx_ma25_below75": False, "nk_below25": False},
        )

        if st_key == "dsc":
            if dsc_count_by_date.get(s["signal_date"], 0) < BT_CONFIG["PANIC_ALERT_COUNT"]:
                continue
        else:
            if pre_panic_by_date.get(s["signal_date"], 0) >= BT_CONFIG["PRE_PANIC_CRASH_COUNT"]:
                continue
            if variant_key == "tpx75_block23" and idx_info["tpx_below75"]:
                continue
            if variant_key == "tpx_dc_block23" and idx_info["tpx_ma25_below75"]:
                continue
            if variant_key == "w_bear_block23" and idx_info["tpx_below75"] and idx_info["nk_below25"]:
                continue

        exit_dict = resolved_map.get((s["ticker"], s["signal_date"], st_key))
        if not exit_dict:
            continue

        chosen_mode = "m4" if idx_info["o2_m4"] else "base"
        outcome = exit_dict[chosen_mode]

        filtered_sigs.append({
            "ticker": s["ticker"],
            "code": s["code"],
            "signal_date": s["signal_date"],
            "vol_ratio": s["vol_ratio"],
            "strategy": st_key,
            "tpx_below75": idx_info["tpx_below75"],
            "tpx_ma25_below75": idx_info["tpx_ma25_below75"],
            **outcome,
        })

    sorted_sigs = sorted(
        filtered_sigs,
        key=lambda x: (x["entry_date"], prio_map[x["strategy"]], -x["vol_ratio"]),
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
            idx_info = idx_regime_map.get(sig_d, {"tpx_below75": False})
            if variant_key == "tpx75_slot2" and idx_info["tpx_below75"]:
                max_pos = min(max_pos, 2)
            elif variant_key == "tpx75_slot1" and idx_info["tpx_below75"]:
                max_pos = min(max_pos, 1)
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
    gp = sum(t["gross_pnl"] for t in wins)
    gl = abs(sum(t["gross_pnl"] for t in losses))
    pf = (gp / gl) if gl > 0 else 99.9

    strat_summary = {}
    for st in ("dsc", "ma25", "rsi"):
        st_trades = [t for t in executed_trades if t["strategy"] == st]
        st_pnl = sum(t["gross_pnl"] for t in st_trades) / 10000
        strat_summary[st] = f"{st_pnl:>+6.1f}万({len(st_trades):>3})"

    return {
        "total_trades": len(executed_trades),
        "win_rate": win_rate,
        "pf": pf,
        "max_dd": max_dd_pct,
        "final_gross": final_gross,
        "final_net": final_net,
        "dsc_str": strat_summary["dsc"],
        "ma25_str": strat_summary["ma25"],
        "rsi_str": strat_summary["rsi"],
        "executed_trades": executed_trades,
    }

def print_bear_regime_diagnosis(executed_trades: list[dict[str, Any]]) -> None:
    print("【診断：TOPIX下落局面における ②MA25・③RSI 単体の実力（PF 1.20 基準）】")
    for label, cond_fn in [
        ("TOPIX 終値 < MA75 局面（②MA25・③RSI合計）", lambda t: t["strategy"] in ("ma25", "rsi") and t["tpx_below75"]),
        ("TOPIX MA25 < MA75 局面（②MA25・③RSI合計）", lambda t: t["strategy"] in ("ma25", "rsi") and t["tpx_ma25_below75"]),
        ("TOPIX 終値 >= MA75 上昇局面（参考比較）",     lambda t: t["strategy"] in ("ma25", "rsi") and not t["tpx_below75"]),
    ]:
        sub = [t for t in executed_trades if cond_fn(t)]
        cnt = len(sub)
        if cnt == 0:
            print(f"  ・{label:<38} | 約定:   0回")
            continue
        w = [t for t in sub if t["gross_pnl"] > 0]
        l = [t for t in sub if t["gross_pnl"] <= 0]
        wr = len(w) / cnt * 100
        gp = sum(t["gross_pnl"] for t in w)
        gl = abs(sum(t["gross_pnl"] for t in l))
        pf = (gp / gl) if gl > 0 else 99.9
        pnl = sum(t["gross_pnl"] for t in sub) / 10000
        verdict = "⚠️ 要制限(PF<1.2)" if pf < 1.20 else "✅ 勝てている(制限不要)"
        print(f"  ・{label:<38} | 約定:{cnt:>4}回 | 勝率:{wr:>5.1f}% | PF:{pf:>5.2f} | 損益:{pnl:>+6.1f}万 -> {verdict}")
    print("-" * 134)
# ==============================================================================
# backtest_topix_bear_guard.py [Part 6 / 6]
# ==============================================================================
def evaluate_timeframe_bear(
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

    print(f"直近{days_back}日「{tf_label}」TOPIX下落局面ガード検証（対象: {len(target_codes)}銘柄）-> データ取得中...")

    chunk_sz = 150 if interval_str == "1h" else 50
    intra_map = fetch_intraday_data(target_codes, period_str, interval_str, chunk_size=chunk_sz)

    rng = random.Random(BT_CONFIG["RANDOM_SEED"])
    resolved_map: dict[tuple[str, Any, str], dict[str, dict[str, Any]]] = {}

    for s in sub_signals:
        ticker = s["ticker"]
        df_d = daily_map.get(ticker)
        df_i = intra_map.get(ticker)
        if df_d is None or df_i is None:
            continue
        for st_key, mode, lb, sl_p, _ in s["candidates"]:
            exit_dict = resolve_base_and_m4_for_signal(
                df_d, df_i, s["sig_idx"], st_key, mode, s["c_now"], lb, sl_p, rng
            )
            if exit_dict:
                resolved_map[(ticker, s["signal_date"], st_key)] = exit_dict

    print("=" * 134)
    print(f"■ {tf_label}({days_back}日)：TOPIX(1306.T) 下落相場・入口＆保有枠制限 検証（3本体制）")
    print("=" * 134)

    variant_results: list[tuple[str, dict[str, Any]]] = []
    for v_key, v_label in BEAR_VARIANTS:
        res = run_simulation_for_bear_guard(
            sub_signals,
            resolved_map,
            pre_panic_by_date,
            dsc_count_by_date,
            median_vr_map,
            idx_regime_map,
            v_key,
        )
        variant_results.append((v_label, res))

    print_bear_regime_diagnosis(variant_results[0][1]["executed_trades"])

    print("【全体ポートフォリオ成績（初期300万円・税引前/後）】")
    h1 = f"  {'パターン':<48} | {'総約定':>5} | {'全体勝率':>7} | {'PF':>5} | {'最大DD':>6} | {'税引前資産':>9} | {'総損益':>8} | {'税引後資産':>9}"
    print(h1)
    print("  " + "-" * (len(h1) + 12))

    for v_label, res in variant_results:
        pnl_man = (res["final_gross"] - 3_000_000) / 10000
        print(
            f"  {v_label:<48} | {res['total_trades']:>4}回 | {res['win_rate']:>6.1f}% | "
            f"{res['pf']:>5.2f} | {res['max_dd']:>5.1f}% | {res['final_gross']/10000:>7.1f}万 | "
            f"{pnl_man:>+6.1f}万 | {res['final_net']/10000:>7.1f}万"
        )

    print("\n【戦略別単体損益（DSC / MA25 / RSI）】")
    h2 = f"  {'パターン':<48} | {'DSC損益(回数)':>14} | {'MA25損益(回数)':>14} | {'RSI損益(回数)':>14}"
    print(h2)
    print("  " + "-" * (len(h2) + 8))
    for v_label, res in variant_results:
        print(
            f"  {v_label:<48} | {res['dsc_str']:>14} | {res['ma25_str']:>14} | {res['rsi_str']:>14}"
        )
    print("=" * 134)
    print(f"完了（処理時間: {time.time() - t_sub:.1f}秒）\n")

def main() -> None:
    t_start = time.time()
    tickers = get_prime_tickers()
    codes = list(tickers.keys())

    idx_regime_map = fetch_index_regimes(BT_CONFIG["DAILY_PERIOD"])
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
                df = extract_clean_ohlcv(data, code, len(chunk))
                if df is not None and len(df) >= 100:
                    daily_map[code] = df
        except Exception:
            continue
        time.sleep(0.3)

    pre_panic_by_date: dict[Any, int] = {}
    dsc_count_by_date: dict[Any, int] = {}
    vol_ratios_by_date: dict[Any, list[float]] = {}
    raw_signals: list[dict[str, Any]] = []

    cutoff_730 = datetime.date.today() - datetime.timedelta(days=735)
    for code, df in daily_map.items():
        name = tickers.get(code, "")
        sigs = extract_raw_candidates(
            code, name, df, pre_panic_by_date, dsc_count_by_date, vol_ratios_by_date, cutoff_730
        )
        raw_signals.extend(sigs)

    median_vr_map = {
        d: float(np.median(vrs)) for d, vrs in vol_ratios_by_date.items() if vrs
    }

    evaluate_timeframe_bear(
        "1時間足", "730d", "1h", 730,
        daily_map, raw_signals, pre_panic_by_date, dsc_count_by_date, median_vr_map, idx_regime_map
    )

    evaluate_timeframe_bear(
        "5分足", "60d", "5m", 60,
        daily_map, raw_signals, pre_panic_by_date, dsc_count_by_date, median_vr_map, idx_regime_map
    )

    print(f"全工程完了（合計処理時間: {time.time() - t_start:.1f}秒）")

if __name__ == "__main__":
    main()
