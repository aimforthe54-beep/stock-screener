# ==============================================================================
# backtest_fill_rate_5st.py [Part 1 / 6]
# 5戦略対応：手法別「実測約定率」算出 ＆ 網張り推奨数（枠ウェイト）比較検証
# ==============================================================================
import datetime
import io
import logging
import math
import os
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
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

BT_CONFIG = {
    "TIMEFRAME_MODE": "1h",                  # "1h"（730日・1時間足） or "5m"（60日・5分足）
    "INITIAL_CAPITAL": 3_000_000,
    "MAX_POSITIONS": 3,
    "DAILY_PERIOD": "3y",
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
    "DSC_BE_TRIG_MULT": 1.030,
    "DSC_BE_LOCK_MULT": 1.002,
    "MAX_HOLD_DAYS": 10,
    "TAX_RATE": 0.20315,
    "CHUNK_SIZE": 500,
    "EXACT_TOUCH_FILL_PROB": 0.20,
}

if BT_CONFIG["TIMEFRAME_MODE"] == "5m":
    BT_CONFIG["INTRADAY_PERIOD"] = "60d"
    BT_CONFIG["INTRADAY_INTERVAL"] = "5m"
    BT_CONFIG["LOOKBACK_DAYS"] = 58
    BT_CONFIG["INTRADAY_CHUNK"] = 60
    BT_CONFIG["TF_LABEL"] = "5M (60d)"
    BT_CONFIG["OUT_PNG"] = "backtest_fill_rate_5st_5m.png"
else:
    BT_CONFIG["INTRADAY_PERIOD"] = "730d"
    BT_CONFIG["INTRADAY_INTERVAL"] = "1h"
    BT_CONFIG["LOOKBACK_DAYS"] = 730
    BT_CONFIG["INTRADAY_CHUNK"] = 200
    BT_CONFIG["TF_LABEL"] = "1H (730d)"
    BT_CONFIG["OUT_PNG"] = "backtest_fill_rate_5st_1h.png"

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"

KEYS_5 = ("dsc", "ma25", "ma5", "rsi", "squeeze")
PRIO_5 = {"dsc": 1, "ma25": 2, "ma5": 3, "rsi": 4, "squeeze": 5}
STRATEGY_LABELS_5 = {
    "dsc": "1位:ディープセリクラ(成行)",
    "ma25": "2位:新MA25押し目(指値)",
    "ma5": "3位:MA5乖離押し目(指値)",
    "rsi": "4位:RSI押し目(成行)",
    "squeeze": "5位:三角保ち合い(逆指値)",
}

CAST_KEYS = ("STRICT_1X", "ADAPTIVE_FILL", "CAST_2X", "UNLIMITED")
CAST_CONFIGS: dict[str, dict[str, Any]] = {
    "STRICT_1X":     {"mode": "strict_1x", "label": "現行表仕様（空き1枠＝上位1銘柄のみ発注）",         "short": "1x Only (Current)"},
    "ADAPTIVE_FILL": {"mode": "adaptive",  "label": "提案仕様（実測約定率に応じた最適網張り発注）",     "short": "Adaptive Fill-Rate"},
    "CAST_2X":       {"mode": "cast_2x",   "label": "固定2倍網張り（空き1枠＝上位2銘柄まで発注）",     "short": "Fixed 2x Cast"},
    "UNLIMITED":     {"mode": "unlimited", "label": "理論上限（抽出全銘柄に網張り・枠埋まり次第終了）", "short": "Unlimited (Ideal)"},
}

# ==============================================================================
# backtest_fill_rate_5st.py [Part 2 / 6]
# Tick丸め・地合い判定・データ正規化・TOPIX・銘柄・日中足取得
# ==============================================================================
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

def is_major_sq_week(target_date: datetime.date) -> bool:
    if target_date.month not in (3, 6, 9, 12):
        return False
    first_day = target_date.replace(day=1)
    days_to_fri = (4 - first_day.weekday()) % 7
    second_fri = 1 + days_to_fri + 7
    return (second_fri - 2) <= target_date.day <= second_fri

def get_backtest_regime(target_date: datetime.date, median_vol_ratio: float | None = None) -> dict[str, Any]:
    m, d = target_date.month, target_date.day
    max_slots = BT_CONFIG["MAX_POSITIONS"]
    is_restricted = False
    if (m == 12 and 23 <= d <= 25) or (m == 1 and 4 <= d <= 5):
        max_slots, is_restricted = min(max_slots, 2), True
    elif m == 12 and 26 <= d <= 30:
        max_slots, is_restricted = min(max_slots, 1), True
    elif (m == 4 and d >= 28) or (m == 5 and d <= 6) or (m == 8 and 11 <= d <= 16):
        max_slots, is_restricted = min(max_slots, 2), True
    if is_major_sq_week(target_date):
        max_slots, is_restricted = min(max_slots, 2), True
    if median_vol_ratio is not None and median_vol_ratio <= 0.75:
        max_slots, is_restricted = min(max_slots, 2), True
    return {"is_restricted": is_restricted, "max_slots": max_slots}

def normalize_ohlcv_df(raw_df: pd.DataFrame) -> pd.DataFrame | None:
    if raw_df is None or raw_df.empty:
        return None
    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        field_names = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        lvl0, lvl1 = set(df.columns.get_level_values(0)), set(df.columns.get_level_values(-1))
        df.columns = df.columns.get_level_values(0) if (lvl0 & field_names) else df.columns.get_level_values(-1)
    df = df.loc[:, ~df.columns.duplicated()].copy()
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in df.columns for col in required):
        return None
    for col in required:
        s = df[col].iloc[:, 0] if isinstance(df[col], pd.DataFrame) else df[col]
        df[col] = pd.to_numeric(s, errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0.0)
    return df if not df.empty else None

def build_topix_m4_map() -> dict[datetime.date, bool]:
    m4_map: dict[datetime.date, bool] = {}
    try:
        df = normalize_ohlcv_df(yf.download("1306.T", period=BT_CONFIG["DAILY_PERIOD"], progress=False))
        if df is None or len(df) < 30:
            return m4_map
        cl = df["Close"]
        m5, m20, std20, m25 = cl.rolling(5).mean(), cl.rolling(20).mean(), cl.rolling(20).std(), cl.rolling(25).mean()
        bb15 = m20 + std20 * 1.5
        for idx, dt in enumerate(df.index):
            if idx < 25:
                m4_map[dt.date()] = False
            else:
                m4_map[dt.date()] = bool((float(cl.iloc[idx]) > float(m5.iloc[idx])) and (float(m5.iloc[idx]) > float(m25.iloc[idx])) and (float(cl.iloc[idx]) < float(bb15.iloc[idx])))
    except Exception:
        pass
    return m4_map

def get_prime_tickers() -> dict[str, tuple[str, str]]:
    try:
        url = f"{JPX_BASE}/markets/statistics-equities/misc/01.html"
        res = requests.get(url, headers=HEADERS, timeout=25)
        res.encoding = res.apparent_encoding
        soup = BeautifulSoup(res.text, "html.parser")
        xls_url = next(
            (a["href"] if a["href"].startswith("http") else JPX_BASE + a["href"] for a in soup.find_all("a", href=True) if "data_j" in a["href"] and a["href"].endswith((".xls", ".xlsx"))),
            f"{JPX_BASE}/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xls",
        )
        df = pd.read_excel(io.BytesIO(requests.get(xls_url, headers=HEADERS, timeout=25).content))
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
                        tickers[f"{v}.T"] = (name, "その他" if sector in ("-", "nan", "None") or sector.isdigit() else sector)
                        break
        return tickers
    except Exception:
        return {}

def fetch_intraday_data(codes: list[str]) -> dict[str, pd.DataFrame]:
    intraday_map: dict[str, pd.DataFrame] = {}
    chunk_size = BT_CONFIG["INTRADAY_CHUNK"]
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        try:
            data = yf.download(chunk, period=BT_CONFIG["INTRADAY_PERIOD"], interval=BT_CONFIG["INTRADAY_INTERVAL"], group_by="ticker", threads=True, progress=False)
            if data is None or data.empty:
                continue
            is_multi = isinstance(data.columns, pd.MultiIndex)
            for code in chunk:
                try:
                    df_m = normalize_ohlcv_df(data[code] if is_multi else data)
                    if df_m is not None and not df_m.empty:
                        df_m.index = df_m.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df_m.index.tz is None else df_m.index.tz_convert("Asia/Tokyo")
                        intraday_map[code] = df_m
                except Exception:
                    continue
        except Exception:
            continue
        time.sleep(0.5)
    return intraday_map

# ==============================================================================
# backtest_fill_rate_5st.py [Part 3 / 6]
# 約定・出口シミュレーション（5戦略対応・約定成否＆理由記録）
# ==============================================================================
def get_sector_vol_multipliers(sec_atr_pct: float, adj_tp: bool) -> tuple[float, float]:
    if not adj_tp:
        return 1.030, 1.025
    if sec_atr_pct < 2.2:
        return 1.022, 1.018
    if sec_atr_pct > 2.8:
        return 1.042, 1.032
    return 1.030, 1.025

def simulate_trade_outcome_intraday(
    df_daily: pd.DataFrame,
    df_intra: pd.DataFrame | None,
    sig_idx: int,
    strategy: str,
    mode: str,
    c_now: float,
    limit_buy: float,
    sl: float,
    use_m4: bool,
    sec_atr_pct: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """約定成否に関わらず結果を返す（filled=True/False）"""
    if df_intra is None or df_intra.empty or sig_idx + 1 >= len(df_daily):
        return {"filled": False, "unfilled_reason": "no_data"}

    sig_date = df_daily.index[sig_idx].date()
    end_idx = min(sig_idx + BT_CONFIG["MAX_HOLD_DAYS"], len(df_daily) - 1)
    end_date = df_daily.index[end_idx].date()

    sub_m = df_intra.loc[(df_intra.index.date > sig_date) & (df_intra.index.date <= end_date)]
    if sub_m.empty:
        return {"filled": False, "unfilled_reason": "no_data"}

    first_day = sub_m.index.date[0]
    day1_bars = sub_m[sub_m.index.date == first_day]
    if day1_bars.empty:
        return {"filled": False, "unfilled_reason": "no_data"}

    actual_entry = None
    entry_time = None
    unfilled_reason = "not_reached"

    for ts, bar in day1_bars.iterrows():
        b_open, b_high, b_low = float(bar["Open"]), float(bar["High"]), float(bar["Low"])
        if mode == "limit":
            if ts == day1_bars.index[0] and b_open <= sl:
                unfilled_reason = "gap_down_sl"
                break
            if b_low < limit_buy or (abs(b_low - limit_buy) <= 1e-6 and rng.random() < BT_CONFIG["EXACT_TOUCH_FILL_PROB"]):
                actual_entry, entry_time = round_to_tick(min(b_open, limit_buy), mode="floor"), ts
                break
        elif mode == "stop":
            max_stop_open = round_to_tick(limit_buy * 1.01, mode="floor")
            if b_open <= sl:
                unfilled_reason = "gap_down_sl"
                break
            if b_open > max_stop_open:
                unfilled_reason = "gap_up_skip"
                break
            if b_high >= limit_buy:
                actual_entry, entry_time = round_to_tick(max(b_open, limit_buy), mode="ceil"), ts
                break
        else:
            max_allowed_open = round_to_tick(c_now * (1.0 + BT_CONFIG["MAX_GAP_UP_PCT"] / 100.0), mode="floor")
            if b_open <= sl:
                unfilled_reason = "gap_down_sl"
                break
            if b_open > max_allowed_open:
                unfilled_reason = "gap_up_skip"
                break
            actual_entry, entry_time = round_to_tick(b_open, mode="nearest"), ts
            break

    if actual_entry is None or entry_time is None:
        return {
            "filled": False,
            "unfilled_reason": unfilled_reason,
            "entry_date": pd.Timestamp(first_day),
        }

    use_adj_tp = strategy in ("ma25", "rsi")
    tp_m, trig_m = get_sector_vol_multipliers(sec_atr_pct, use_adj_tp)

    if strategy == "dsc":
        actual_tp = round_to_tick(actual_entry * 1.07, mode="ceil")
        actual_sl = round_to_tick(min(sl, actual_entry * 0.95), mode="floor")
        trail_trigger = actual_tp
    elif strategy == "squeeze":
        risk_sq = max(actual_entry - sl, actual_entry * 0.02)
        actual_tp = round_to_tick(actual_entry + (risk_sq * 1.6), mode="ceil")
        actual_sl = round_to_tick(sl, mode="floor")
        trail_trigger = round_to_tick(actual_entry * 1.025, mode="ceil")
    else:
        actual_tp = round_to_tick(actual_entry * tp_m, mode="ceil")
        actual_sl = round_to_tick(min(sl, actual_entry * 0.982), mode="floor")
        trail_trigger = round_to_tick(actual_entry * trig_m, mode="ceil")

    be_trigger = round_to_tick(actual_entry * BT_CONFIG["DSC_BE_TRIG_MULT"], mode="ceil")
    be_stop = round_to_tick(actual_entry * BT_CONFIG["DSC_BE_LOCK_MULT"], mode="ceil")
    cut5_price = round_to_tick(actual_entry * 1.005, mode="ceil")

    after_entry = sub_m.loc[sub_m.index >= entry_time]
    hold_dates = sorted(list({ts.date() for ts in after_entry.index}))
    day5_date = hold_dates[4] if len(hold_dates) >= 5 else None

    exit_price, exit_date = None, None
    trailing_active, guard_triggered = False, False
    peak_high = actual_entry

    for bar_idx, (ts, bar) in enumerate(after_entry.iterrows()):
        b_open, b_high, b_low, b_close = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"])
        cur_d = ts.date()
        peak_high = max(peak_high, b_high)

        if ts > entry_time:
            if b_open <= actual_sl:
                exit_price, exit_date = b_open, pd.Timestamp(cur_d)
                break
            if not use_m4 and b_open >= actual_tp:
                exit_price, exit_date = b_open, pd.Timestamp(cur_d)
                break

        if b_low <= actual_sl:
            exit_price, exit_date = actual_sl, pd.Timestamp(cur_d)
            break

        if strategy == "dsc" and b_high >= be_trigger:
            guard_triggered = True
            actual_sl = max(actual_sl, be_stop)

        if use_m4:
            if not trailing_active and b_high >= trail_trigger:
                trailing_active = True
                actual_sl = max(actual_sl, round_to_tick(peak_high * 0.990, mode="floor"))
            elif trailing_active:
                actual_sl = max(actual_sl, round_to_tick(peak_high * 0.990, mode="floor"))
                if b_low <= actual_sl:
                    exit_price, exit_date = actual_sl, pd.Timestamp(cur_d)
                    break

            is_last = (bar_idx == len(after_entry) - 1) or (after_entry.index[bar_idx + 1].date() != cur_d)
            if day5_date is not None and cur_d == day5_date and is_last and b_close < cut5_price:
                exit_price, exit_date = b_close, pd.Timestamp(cur_d)
                break
        elif b_high >= actual_tp:
            exit_price, exit_date = actual_tp, pd.Timestamp(cur_d)
            break

    if exit_price is None:
        exit_price = float(after_entry.iloc[-1]["Close"])
        exit_date = pd.Timestamp(after_entry.index[-1].date())

    ret_pct = ((exit_price - actual_entry) / actual_entry) * 100.0
    return {
        "filled": True,
        "entry_date": pd.Timestamp(entry_time.date()),
        "exit_date": exit_date,
        "entry_price": actual_entry,
        "ret_pct": ret_pct,
    }

# ==============================================================================
# backtest_fill_rate_5st.py [Part 4 / 6]
# 5戦略（DSC・MA25・MA5・RSI・三角保ち合い）シグナル抽出
# ==============================================================================
KEYS_5 = ("dsc", "ma25", "ma5", "rsi", "squeeze")
PRIO_5 = {"dsc": 1, "ma25": 2, "ma5": 3, "rsi": 4, "squeeze": 5}
STRATEGY_LABELS_5 = {
    "dsc": "1位:ディープセリクラ(成行)",
    "ma25": "2位:新MA25押し目(指値)",
    "ma5": "3位:MA5乖離押し目(指値)",
    "rsi": "4位:RSI押し目(成行)",
    "squeeze": "5位:三角保ち合い(逆指値)",
}

def extract_raw_candidates(
    code: str,
    name: str,
    sector: str,
    df: pd.DataFrame,
    universe_count_by_date: dict[Any, int],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    sector_atr_list_by_date: dict[tuple[Any, str], list[float]],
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
    ma25_slope_5d = ((ma25 - ma25.shift(5)) / ma25.shift(5)) * 100
    std20 = close.rolling(20).std()

    bb_upper = ma20 + std20 * 2
    bb_lower = ma20 - std20 * 2
    bb_width = (bb_upper - bb_lower) / ma20.replace(0, float("nan"))
    bb_width_q20 = bb_width.rolling(60).quantile(0.20)

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()

    vol_20d = vol.rolling(20).mean()
    vol_spike_3d = vol.rolling(3).max() / vol_20d.replace(0, float("nan"))
    turnover_20d = (close * vol).rolling(20).mean()
    high_30d = high.rolling(30).max()
    high_60d = high.rolling(60).max()

    range_pct = (high - low) / close.replace(0, float("nan"))
    recent_range_5d = range_pct.rolling(5).mean()
    past_range_5d = range_pct.shift(15).rolling(5).mean()
    vol_max_60d = vol.rolling(60).max()
    vol_mean_5d = vol.rolling(5).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - (100 / (1 + (gain / loss.replace(0, float("nan")))))

    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    atr14_pct = (atr14 / close.replace(0, float("nan"))) * 100.0
    recent_low_3d = low.rolling(3).min()
    recent_high_10d = high.rolling(10).max()
    recent_low_10d = low.rolling(10).min()

    raw_signals = []
    dates = df.index
    short_code = code.replace(".T", "")
    base_budget = BT_CONFIG["MAX_BUDGET"]

    for i in range(80, len(df) - 1):
        d_key = dates[i]
        if d_key.date() < cutoff_date:
            continue

        c_now, c_prev = float(close.iloc[i]), float(close.iloc[i - 1])
        o_now, h_now, l_now = float(open_p.iloc[i]), float(high.iloc[i]), float(low.iloc[i])
        v_now, v_20, t_20 = float(vol.iloc[i]), float(vol_20d.iloc[i]), float(turnover_20d.iloc[i])
        if c_now <= 0 or t_20 < BT_CONFIG["UNIVERSE_MIN_TURNOVER_20D"]:
            continue

        m5, m5_prev = float(ma5.iloc[i]), float(ma5.iloc[i - 1])
        m25, m25_prev = float(ma25.iloc[i]), float(ma25.iloc[i - 1])
        m75, m75_prev = float(ma75.iloc[i]), float(ma75.iloc[i - 1])

        universe_count_by_date[d_key] = universe_count_by_date.get(d_key, 0) + 1
        if pd.notna(atr14_pct.iloc[i]):
            sector_atr_list_by_date.setdefault((d_key, sector), []).append(float(atr14_pct.iloc[i]))
        vol_ratio = v_now / v_20 if v_20 > 0 else 0.0
        vol_ratios_by_date.setdefault(d_key.date(), []).append(vol_ratio)

        is_rpo = (c_now < m5 < m25 < m75) and (m5 < m5_prev) and (m25 < m25_prev) and (m75 < m75_prev)
        kairi_25 = ((c_now - m25) / m25) * 100
        ma25_slope = ((m25 - m25_prev) / m25_prev) * 100
        is_rebound = (c_now > o_now) or ((c_now - l_now) > (h_now - c_now))
        bar_range = h_now - l_now
        close_pos = ((c_now - l_now) / bar_range) if bar_range > 0 else 0.5
        is_strong_bull_ma25 = (c_now > o_now) and (close_pos >= 0.60)

        unit_cost = c_now * 100
        est_shares = max(100, math.floor(base_budget / unit_cost) * 100) if unit_cost <= base_budget else 100
        dsc_vol_ok = v_20 >= (est_shares * BT_CONFIG["DSC_MIN_VOL_MULT"])

        if is_rpo and kairi_25 <= -7.0 and dsc_vol_ok:
            pre_panic_by_date[d_key] = pre_panic_by_date.get(d_key, 0) + 1

        is_dsc_hit = (
            dsc_vol_ok and is_rpo and l_now <= float(bb_lower.iloc[i])
            and float(vol_spike_3d.iloc[i]) >= 1.8 and is_rebound
            and ma25_slope <= -0.5 and kairi_25 <= -15.0
        )
        if is_dsc_hit:
            dsc_count_by_date[d_key] = dsc_count_by_date.get(d_key, 0) + 1

        if unit_cost > base_budget or t_20 < base_budget * BT_CONFIG["MIN_TURNOVER_MULT"]:
            continue

        atr = float(atr14.iloc[i])
        limit_buy = round_to_tick(min(max(c_now - (atr * 0.35), c_now * 0.985), c_now * 0.994), mode="floor")
        tp_limit, tp_direct, tp_dsc = round_to_tick(limit_buy * 1.03, mode="ceil"), round_to_tick(c_now * 1.03, mode="ceil"), round_to_tick(c_now * 1.07, mode="ceil")

        sl_support = float(recent_low_3d.iloc[i]) * 0.997
        sl_direct = round_to_tick(max(min(max(sl_support, c_now - atr * 1.5), c_now * 0.982), c_now * 0.94), mode="floor")
        sl_limit = round_to_tick(max(min(max(sl_support, limit_buy - atr * 1.2), limit_buy * 0.982), limit_buy * 0.945), mode="floor")
        sl_dsc = round_to_tick(min(max(sl_support, c_now * 0.92), c_now * 0.95), mode="floor")

        rr_limit = (tp_limit - limit_buy) / max(limit_buy - sl_limit, 0.01)
        rr_direct = (tp_direct - c_now) / max(c_now - sl_direct, 0.01)
        rr_dsc = (tp_dsc - c_now) / max(c_now - sl_dsc, 0.01)

        candidates: list[tuple[str, str, float, float, float]] = []
        if is_dsc_hit:
            candidates.append(("dsc", "direct", c_now, sl_dsc, rr_dsc))

        daily_gain = ((c_now - c_prev) / c_prev) * 100 if c_prev > 0 else 0.0
        kairi_5 = ((c_now - m5) / m5) * 100 if m5 > 0 else 99.0
        kairi_5_prev = ((c_prev - m5_prev) / m5_prev) * 100 if m5_prev > 0 else 99.0
        no_overheat = (daily_gain < BT_CONFIG["MAX_DAILY_GAIN"]) and (kairi_5 < BT_CONFIG["MAX_KAIRI_5MA"])
        r_now, r_prev = float(rsi.iloc[i]) if pd.notna(rsi.iloc[i]) else 50.0, float(rsi.iloc[i - 1]) if pd.notna(rsi.iloc[i - 1]) else 50.0
        macd_now, macd_prev = float(macd.iloc[i]), float(macd.iloc[i - 1])
        had_recent_gc = (m5 > m25) and any(float(ma5.iloc[i - d]) <= float(ma25.iloc[i - d]) for d in range(1, 13))

        if no_overheat and had_recent_gc and macd_now > 0 and macd_now >= macd_prev and l_now < m25 and c_now >= m25 and is_strong_bull_ma25 and is_rebound and float(ma25_slope_5d.iloc[i]) >= -0.1 and m25 > m75 and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]:
            candidates.append(("ma25", "limit", limit_buy, sl_limit, rr_limit))

        if c_now > m25 > m75 and m25 > m25_prev and m75 > m75_prev and r_now > 42.0 and c_now > o_now and c_now > c_prev and is_rebound and min(kairi_5, kairi_5_prev) <= -3.0 and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]:
            candidates.append(("ma5", "limit", limit_buy, sl_limit, rr_limit))

        h30 = float(high_30d.iloc[i])
        drop_from_30d = ((c_now - h30) / h30) * 100 if h30 > 0 else -99.0
        if no_overheat and m75 > m75_prev and m25 > m75 and r_prev <= 42.0 and r_now > r_prev and drop_from_30d >= BT_CONFIG["MAX_DROP_30D_HIGH"] and c_now > o_now and is_rebound and rr_direct >= BT_CONFIG["MIN_RR_DIRECT"]:
            candidates.append(("rsi", "direct", c_now, sl_direct, rr_direct))

        h60 = float(high_60d.iloc[i])
        drop_60d = ((c_now - h60) / h60) * 100 if h60 > 0 else 0.0
        r_5d, p_5d = float(recent_range_5d.iloc[i]), float(past_range_5d.iloc[i])
        contraction = (r_5d / p_5d) if (pd.notna(p_5d) and p_5d > 0) else 1.0
        bw_now, bw_q20 = float(bb_width.iloc[i]), float(bb_width_q20.iloc[i])
        vmax_60, vmean_5 = float(vol_max_60d.iloc[i]), float(vol_mean_5d.iloc[i])
        vol_dry = (vmean_5 / vmax_60) if vmax_60 > 0 else 1.0
        stop_buy_sq = round_to_tick(float(recent_high_10d.iloc[i]) + 0.1, mode="ceil")
        raw_sl_sq = max(float(recent_low_10d.iloc[i]) * 0.998, stop_buy_sq - (atr * 1.5))
        sl_sq = round_to_tick(min(max(raw_sl_sq, stop_buy_sq * 0.94), stop_buy_sq * 0.975), mode="floor")
        risk_sq = max(stop_buy_sq - sl_sq, atr * 0.5)
        tp_sq = round_to_tick(stop_buy_sq + (risk_sq * 1.6), mode="ceil")
        rr_sq = (tp_sq - stop_buy_sq) / max(stop_buy_sq - sl_sq, 0.01)
        dist_break = ((stop_buy_sq - c_now) / c_now) * 100

        if pd.notna(bw_q20) and (-50.0 <= drop_60d <= -15.0) and (bw_now <= bw_q20) and (contraction <= 0.55) and (-3.0 <= kairi_25 <= 3.0) and (float(ma25_slope_5d.iloc[i]) >= -1.5) and (vol_dry <= 0.40) and (macd_now > float(macd_sig.iloc[i])) and (0.2 <= dist_break <= 3.5) and (rr_sq >= BT_CONFIG["MIN_RR_SQUEEZE"]):
            candidates.append(("squeeze", "stop", stop_buy_sq, sl_sq, rr_sq))

        for st_key, mode, lb, sl_p, rr_val in candidates:
            raw_signals.append({
                "ticker": code, "code": short_code, "name": name, "sector": sector,
                "strategy": st_key, "signal_date": d_key, "sig_idx": i,
                "mode": mode, "c_now": c_now, "limit_buy": lb,
                "sl": sl_p, "rr": rr_val, "vol_ratio": vol_ratio,
            })

    return raw_signals

# ==============================================================================
# backtest_fill_rate_5st.py [Part 5 / 6]
# 網張り発注数（ウェイト消費方式）ポートフォリオシミュレーション
# ==============================================================================
def select_daily_orders(
    day_cands: list[dict[str, Any]],
    rem_slots: int,
    cast_mode: str,
    fill_rate_map: dict[str, float],
) -> list[dict[str, Any]]:
    """空き枠数(rem_slots)と網張りモードに応じて、朝発注リストに載せる銘柄群を選ぶ"""
    if rem_slots <= 0 or not day_cands:
        return []
    if cast_mode == "strict_1x":
        return day_cands[:rem_slots]
    if cast_mode == "cast_2x":
        return day_cands[: rem_slots * 2]
    if cast_mode == "unlimited":
        return day_cands

    selected: list[dict[str, Any]] = []
    expected_fills = 0.0
    max_orders = rem_slots * 3
    for cand in day_cands:
        if len(selected) >= max_orders:
            break
        st = cand["strategy"]
        p = max(0.25, min(1.0, fill_rate_map.get(st, 0.50)))
        if expected_fills < rem_slots - 1e-6:
            selected.append(cand)
            expected_fills += p
        else:
            break
    return selected

def run_portfolio_simulation(
    all_eval_signals: list[dict[str, Any]],
    universe_count_by_date: dict[Any, int],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    median_vr_map: dict[datetime.date, float],
    cast_mode: str,
    fill_rate_map: dict[str, float],
) -> dict[str, Any]:
    best_per_ticker_day: dict[tuple[str, Any], dict[str, Any]] = {}
    for s in all_eval_signals:
        if "entry_date" not in s:
            continue
        sig_dt = s["signal_date"]
        univ_cnt = universe_count_by_date.get(sig_dt, 0)
        if univ_cnt <= 0:
            continue
        if s["strategy"] == "dsc":
            if (dsc_count_by_date.get(sig_dt, 0) / univ_cnt) * 100.0 < BT_CONFIG["PANIC_ALERT_PCT"]:
                continue
        else:
            if (pre_panic_by_date.get(sig_dt, 0) / univ_cnt) * 100.0 >= BT_CONFIG["PRE_PANIC_CRASH_PCT"]:
                continue
            if s["sector"] == "食料品":
                continue

        k = (s["ticker"], sig_dt)
        if k not in best_per_ticker_day or PRIO_5[s["strategy"]] < PRIO_5[best_per_ticker_day[k]["strategy"]]:
            best_per_ticker_day[k] = s

    filtered = list(best_per_ticker_day.values())
    if not filtered:
        return {}

    sorted_sigs = sorted(filtered, key=lambda x: (x["entry_date"], PRIO_5[x["strategy"]], -x["vol_ratio"]))
    exit_dates = {s["exit_date"] for s in sorted_sigs if s.get("filled")}
    all_dates = sorted(list({s["entry_date"] for s in sorted_sigs} | exit_dates))
    sigs_by_entry: dict[Any, list[dict[str, Any]]] = {}
    for s in sorted_sigs:
        sigs_by_entry.setdefault(s["entry_date"], []).append(s)

    cash = float(BT_CONFIG["INITIAL_CAPITAL"])
    base_max_pos = BT_CONFIG["MAX_POSITIONS"]
    active_positions: list[dict[str, Any]] = []
    executed_trades: list[dict[str, Any]] = []
    daily_history: list[dict[str, Any]] = []
    peak_equity = cash
    max_dd_pct = 0.0
    total_orders_placed = 0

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

        rem_slots = max(0, max_pos - len(active_positions))
        total_equity = cash + sum(p["invested"] for p in active_positions)

        if rem_slots > 0 and current_date in sigs_by_entry:
            held_codes = {p["code"] for p in active_positions}
            day_cands = [s for s in sigs_by_entry[current_date] if s["code"] not in held_codes]
            orders_today = select_daily_orders(day_cands, rem_slots, cast_mode, fill_rate_map)
            total_orders_placed += len(orders_today)

            for sig in orders_today:
                if len(active_positions) >= max_pos:
                    break
                if not sig.get("filled"):
                    continue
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
        dd = ((current_equity - peak_equity) / peak_equity) * 100.0
        max_dd_pct = min(max_dd_pct, dd)
        daily_history.append({"date": current_date, "equity_man": current_equity / 10000.0, "dd_pct": dd})

    for pos in active_positions:
        gross_pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
        cash += pos["invested"] + gross_pnl
        executed_trades.append({**pos, "gross_pnl": gross_pnl})

    total_pnl = cash - BT_CONFIG["INITIAL_CAPITAL"]
    final_net = cash - max(0.0, total_pnl) * BT_CONFIG["TAX_RATE"]
    wins = [t for t in executed_trades if t["gross_pnl"] > 0]
    losses = [t for t in executed_trades if t["gross_pnl"] <= 0]
    gp = sum(t["gross_pnl"] for t in wins)
    gl = abs(sum(t["gross_pnl"] for t in losses))

    return {
        "orders_placed": total_orders_placed,
        "executed_count": len(executed_trades),
        "win_rate": (len(wins) / len(executed_trades) * 100.0) if executed_trades else 0.0,
        "pf": (gp / gl) if gl > 0 else 99.9,
        "final_gross": cash,
        "final_net": final_net,
        "max_dd_pct": max_dd_pct,
        "history": daily_history,
    }

# ==============================================================================
# backtest_fill_rate_5st.py [Part 6 / 6]
# 手法別実測約定率レポート・4パターン比較チャート出力＆メイン実行
# ==============================================================================
def save_and_send_chart(res_map: dict[str, dict[str, Any]], fill_summary_lines: list[str]) -> None:
    if not all(res_map.get(k, {}).get("history") for k in CAST_KEYS):
        return
    filename = BT_CONFIG["OUT_PNG"]
    tf_label = BT_CONFIG["TF_LABEL"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    colors = {"STRICT_1X": "#6B7280", "ADAPTIVE_FILL": "#111827", "CAST_2X": "#2563EB", "UNLIMITED": "#16A34A"}
    styles = {"STRICT_1X": "--", "ADAPTIVE_FILL": "-", "CAST_2X": "-", "UNLIMITED": ":"}

    for k in CAST_KEYS:
        df_h = pd.DataFrame(res_map[k]["history"]).set_index("date")
        ax1.plot(df_h.index, df_h["equity_man"], label=CAST_CONFIGS[k]["short"], color=colors[k], linestyle=styles[k], linewidth=2.0 if k == "ADAPTIVE_FILL" else 1.6)

    ax1.axhline(BT_CONFIG["INITIAL_CAPITAL"] / 10000.0, color="black", linestyle=":", linewidth=1.0, alpha=0.5)
    ax1.set_title(f"Fill-Rate Adaptive Order Casting Comparison [{tf_label}]", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Equity (10k JPY)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", ncol=2, fontsize=9.0)

    df_base = pd.DataFrame(res_map["STRICT_1X"]["history"]).set_index("date")
    df_adap = pd.DataFrame(res_map["ADAPTIVE_FILL"]["history"]).set_index("date")
    ax2.fill_between(df_base.index, df_base["dd_pct"], 0, color="#888888", alpha=0.22, label="1x Only DD (%)")
    ax2.plot(df_adap.index, df_adap["dd_pct"], color="#DC2626", linewidth=1.4, label="Adaptive DD (%)")
    ax2.set_ylabel("DD (%)", fontsize=10)
    ax2.set_xlabel("Date", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", fontsize=8.5)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close(fig)
    print(f"\n比較グラフ画像を保存しました: {filename}")

    if WEBHOOK_URL:
        try:
            lines = [f"📊 **手法別「実測約定率」＆ 網張り推奨数比較 [{tf_label}]**", *fill_summary_lines, ""]
            for k in CAST_KEYS:
                r = res_map[k]
                lines.append(
                    f"・{CAST_CONFIGS[k]['label']}：発注{r['orders_placed']}回→約定**{r['executed_count']}回** / "
                    f"PF **{r['pf']:.2f}** / 勝率 {r['win_rate']:.1f}% / 最終 **{r['final_gross']/10000:,.1f}万**"
                )
            with open(filename, "rb") as f:
                res = requests.post(WEBHOOK_URL, data={"content": "\n".join(lines)}, files={"file": (filename, f, "image/png")}, timeout=25)
                res.raise_for_status()
            print("Discordに比較グラフ画像を送信しました")
        except Exception as e:
            print(f"[Warn] Discord画像送信失敗: {e}")

def main() -> None:
    print(f"[{BT_CONFIG['TF_LABEL']}] TOPIX連動マップ・東証プライム銘柄を取得中...")
    topix_m4_map = build_topix_m4_map()
    tickers = get_prime_tickers()
    if not tickers:
        return

    codes = list(tickers.keys())
    daily_map: dict[str, pd.DataFrame] = {}
    print(f"日足データ取得中（全{len(codes)}銘柄）...")
    for i in range(0, len(codes), BT_CONFIG["CHUNK_SIZE"]):
        chunk = codes[i : i + BT_CONFIG["CHUNK_SIZE"]]
        try:
            data = yf.download(chunk, period=BT_CONFIG["DAILY_PERIOD"], group_by="ticker", threads=True, progress=False)
            if data is None or data.empty:
                continue
            is_multi = isinstance(data.columns, pd.MultiIndex)
            for code in chunk:
                try:
                    df_d = normalize_ohlcv_df(data[code] if is_multi else data)
                    if df_d is not None and len(df_d) >= 100:
                        daily_map[code] = df_d
                except Exception:
                    continue
        except Exception:
            continue
        time.sleep(0.5)

    cutoff_date = (datetime.datetime.now() - datetime.timedelta(days=BT_CONFIG["LOOKBACK_DAYS"])).date()
    universe_count_by_date: dict[Any, int] = {}
    pre_panic_by_date: dict[Any, int] = {}
    dsc_count_by_date: dict[Any, int] = {}
    sector_atr_list_by_date: dict[tuple[Any, str], list[float]] = {}
    vol_ratios_by_date: dict[Any, list[float]] = {}
    raw_candidates: list[dict[str, Any]] = []

    for code, df_d in daily_map.items():
        name, sector = tickers[code]
        raw_candidates.extend(extract_raw_candidates(
            code, name, sector, df_d, universe_count_by_date, pre_panic_by_date,
            dsc_count_by_date, sector_atr_list_by_date, vol_ratios_by_date, cutoff_date,
        ))

    sector_atr_map = {k: float(np.mean(v)) for k, v in sector_atr_list_by_date.items() if v}
    hit_codes = sorted(list({s["ticker"] for s in raw_candidates}))
    print(f"シグナル候補抽出完了: {len(raw_candidates)}件（対象 {len(hit_codes)}銘柄）→ 1時間足データ取得中...")
    intraday_map = fetch_intraday_data(hit_codes)

    rng = np.random.default_rng(42)
    eval_signals: list[dict[str, Any]] = []
    fill_stats = {k: {"total": 0, "filled": 0, "not_reached": 0, "gap_up": 0, "gap_down": 0} for k in KEYS_5}

    for s in raw_candidates:
        sim = simulate_trade_outcome_intraday(
            daily_map[s["ticker"]], intraday_map.get(s["ticker"]),
            s["sig_idx"], s["strategy"], s["mode"], s["c_now"], s["limit_buy"], s["sl"],
            topix_m4_map.get(s["signal_date"].date(), False),
            sector_atr_map.get((s["signal_date"], s["sector"]), 2.5), rng,
        )
        if sim.get("unfilled_reason") == "no_data":
            continue
        st = s["strategy"]
        fill_stats[st]["total"] += 1
        if sim.get("filled"):
            fill_stats[st]["filled"] += 1
        else:
            r = sim.get("unfilled_reason")
            if r == "gap_up_skip":
                fill_stats[st]["gap_up"] += 1
            elif r == "gap_down_sl":
                fill_stats[st]["gap_down"] += 1
            else:
                fill_stats[st]["not_reached"] += 1
        eval_signals.append({**s, **sim})

    print("\n==================== 手法別 実測約定率＆推奨網張り数 ====================")
    fill_rate_map: dict[str, float] = {}
    fill_summary_lines: list[str] = []
    for k in KEYS_5:
        tot = fill_stats[k]["total"]
        fil = fill_stats[k]["filled"]
        rate = (fil / tot) if tot > 0 else 0.5
        fill_rate_map[k] = rate
        rec_num = (1.0 / rate) if rate > 0 else 1.0
        line = (
            f"  - {STRATEGY_LABELS_5[k]}: 発生 {tot}件 → 約定 {fil}件 | "
            f"実測約定率: {rate*100:.1f}% | 1枠あたりの推奨網張り数: 約 {rec_num:.1f}銘柄"
        )
        print(line)
        fill_summary_lines.append(line.strip())

    median_vr_map = {dt: float(np.median(vrs)) for dt, vrs in vol_ratios_by_date.items() if vrs}
    res_map = {}
    for c_key in CAST_KEYS:
        res_map[c_key] = run_portfolio_simulation(
            eval_signals, universe_count_by_date, pre_panic_by_date, dsc_count_by_date,
            median_vr_map, CAST_CONFIGS[c_key]["mode"], fill_rate_map,
        )

    for c_key in CAST_KEYS:
        r = res_map[c_key]
        print(f"\n==================== {CAST_CONFIGS[c_key]['label']} ====================")
        print(f"発注回数: {r['orders_placed']}回 → 約定数: {r['executed_count']}回 | 勝率: {r['win_rate']:.1f}% | PF: {r['pf']:.2f} | 最大DD: {r['max_dd_pct']:.1f}%")
        print(f"最終資産(税引前): {r['final_gross']/10000:,.1f}万円 | 最終資産(税引後): {r['final_net']/10000:,.1f}万円")

    save_and_send_chart(res_map, fill_summary_lines)

if __name__ == "__main__":
    main()

