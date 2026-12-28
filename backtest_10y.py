# ==============================================================================
# backtest_stock_bb3.py [Part 1 / 6]
# 日本株確定版 × FX黄金ロジック（BB -3σ逆張り＋MACD8日連続除外）融合検証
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
    "TIMEFRAME_MODE": "1h",                  # "1h"（730日・1時間足）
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
    "INTRADAY_PERIOD": "730d",
    "INTRADAY_INTERVAL": "1h",
    "LOOKBACK_DAYS": 730,
    "INTRADAY_CHUNK": 200,
    "TF_LABEL": "1H (730d)",
    "OUT_PNG": "backtest_stock_bb3_1h.png",
}

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"

KEYS_6 = ("bb3", "dsc", "ma25", "ma5", "rsi", "squeeze")
STRATEGY_LABELS = {
    "bb3": "新:BB-3σ逆張り(成行)",
    "dsc": "1位:ディープセリクラ(成行)",
    "ma25": "2位:新MA25押し目(指値)",
    "ma5": "3位:MA5乖離押し目(指値)",
    "rsi": "4位:RSI押し目(成行)",
    "squeeze": "5位:三角保ち合い(逆指値)",
}

FINAL_KEYS = ("BASE", "BB3_ONLY", "FUSION_TOP", "FUSION_SUB")
FINAL_CONFIGS: dict[str, dict[str, Any]] = {
    "BASE":       {"prio": {"dsc": 1, "ma25": 2, "ma5": 3, "rsi": 4, "squeeze": 5},           "label": "BASE（現行確定版：2・4位ボラTP＋食料品除外）", "short": "BASE: Current (PF3.32)"},
    "BB3_ONLY":   {"prio": {"bb3": 1},                                                        "label": "Plan1（FX式 BB-3σ逆張り 単体成績）",           "short": "P1: BB-3s Only"},
    "FUSION_TOP": {"prio": {"bb3": 1, "dsc": 2, "ma25": 3, "ma5": 4, "rsi": 5, "squeeze": 6}, "label": "Plan2（現行＋BB-3σを最優先1位に追加）",         "short": "P2: Fusion (BB3 #1)"},
    "FUSION_SUB": {"prio": {"dsc": 1, "bb3": 2, "ma25": 3, "ma5": 4, "rsi": 5, "squeeze": 6}, "label": "Plan3（現行＋BB-3σをDSC次点2位に追加）",        "short": "P3: Fusion (BB3 #2)"},
}

# ==============================================================================
# backtest_stock_bb3.py [Part 2 / 6]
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
# backtest_stock_bb3.py [Part 3 / 6]
# 約定・出口シミュレーション（確定版＋新BB-3σ戦略対応）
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
) -> dict[str, Any] | None:
    if df_intra is None or df_intra.empty or sig_idx + 1 >= len(df_daily):
        return None

    sig_date = df_daily.index[sig_idx].date()
    end_idx = min(sig_idx + BT_CONFIG["MAX_HOLD_DAYS"], len(df_daily) - 1)
    end_date = df_daily.index[end_idx].date()

    sub_m = df_intra.loc[(df_intra.index.date > sig_date) & (df_intra.index.date <= end_date)]
    if sub_m.empty:
        return None

    first_day = sub_m.index.date[0]
    day1_bars = sub_m[sub_m.index.date == first_day]
    if day1_bars.empty:
        return None

    actual_entry = None
    entry_time = None

    for ts, bar in day1_bars.iterrows():
        b_open, b_high, b_low = float(bar["Open"]), float(bar["High"]), float(bar["Low"])
        if mode == "limit":
            if ts == day1_bars.index[0] and b_open <= sl:
                return None
            if b_low < limit_buy or (abs(b_low - limit_buy) <= 1e-6 and rng.random() < BT_CONFIG["EXACT_TOUCH_FILL_PROB"]):
                actual_entry, entry_time = round_to_tick(min(b_open, limit_buy), mode="floor"), ts
                break
        elif mode == "stop":
            max_stop_open = round_to_tick(limit_buy * 1.01, mode="floor")
            if b_open <= sl or b_open > max_stop_open:
                return None
            if b_high >= limit_buy:
                actual_entry, entry_time = round_to_tick(max(b_open, limit_buy), mode="ceil"), ts
                break
        else:
            max_allowed_open = round_to_tick(c_now * (1.0 + BT_CONFIG["MAX_GAP_UP_PCT"] / 100.0), mode="floor")
            if b_open <= sl or b_open > max_allowed_open:
                return None
            actual_entry, entry_time = round_to_tick(b_open, mode="nearest"), ts
            break

    if actual_entry is None or entry_time is None:
        return None

    # 確定版ルール: 2位(ma25)・4位(rsi)のみ業種ボラ別TP、3位(ma5)・5位(squeeze)は現行維持
    use_adj_tp = strategy in ("ma25", "rsi")
    tp_m, trig_m = get_sector_vol_multipliers(sec_atr_pct, use_adj_tp)

    if strategy == "dsc":
        actual_tp = round_to_tick(actual_entry * 1.07, mode="ceil")
        actual_sl = round_to_tick(min(sl, actual_entry * 0.95), mode="floor")
        trail_trigger = actual_tp
    elif strategy == "bb3":
        actual_tp = round_to_tick(actual_entry * 1.038, mode="ceil")
        actual_sl = round_to_tick(min(sl, actual_entry * 0.965), mode="floor")
        trail_trigger = round_to_tick(actual_entry * 1.028, mode="ceil")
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

        if strategy in ("dsc", "bb3") and b_high >= be_trigger:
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
    return {"entry_date": pd.Timestamp(entry_time.date()), "exit_date": exit_date, "entry_price": actual_entry, "ret_pct": ret_pct}

# ==============================================================================
# backtest_stock_bb3.py [Part 4A / 6]
# シグナル抽出前半（インジケーター計算・ユニバース日次集計）
# ==============================================================================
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
    ma21 = close.rolling(21).mean()
    ma25 = close.rolling(25).mean()
    ma75 = close.rolling(75).mean()
    ma25_slope_5d = ((ma25 - ma25.shift(5)) / ma25.shift(5)) * 100
    std20 = close.rolling(20).std()
    std21 = close.rolling(21).std(ddof=0)

    bb_upper = ma20 + std20 * 2
    bb_lower = ma20 - std20 * 2
    bb3_lower = ma21 - std21 * 3.0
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
# ==============================================================================
# backtest_stock_bb3.py [Part 4B / 6]
# シグナル抽出後半（6戦略判定・候補リスト生成）
# ==============================================================================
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

        macd_minus_cnt = sum(1 for a in range(8) if float(macd.iloc[i - a]) < 0)
        if pd.notna(bb3_lower.iloc[i]) and (l_now < float(bb3_lower.iloc[i])) and (macd_minus_cnt < 8):
            sl_bb3 = round_to_tick(min(max(sl_support, c_now - atr * 1.5), c_now * 0.965), mode="floor")
            rr_bb3 = (round_to_tick(c_now * 1.038, mode="ceil") - c_now) / max(c_now - sl_bb3, 0.01)
            candidates.append(("bb3", "direct", c_now, sl_bb3, rr_bb3))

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
# backtest_stock_bb3.py [Part 5 / 6]
# ポートフォリオ比較シミュレーション（4パターン対応）
# ==============================================================================
def run_portfolio_simulation(
    all_signals: list[dict[str, Any]],
    universe_count_by_date: dict[Any, int],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    median_vr_map: dict[datetime.date, float],
    prio_map: dict[str, int],
) -> dict[str, Any]:
    if not all_signals:
        return {}

    best_per_ticker_day: dict[tuple[str, Any], dict[str, Any]] = {}

    for s in all_signals:
        st = s["strategy"]
        if st not in prio_map:
            continue

        sig_dt = s["signal_date"]
        univ_cnt = universe_count_by_date.get(sig_dt, 0)
        if univ_cnt <= 0:
            continue

        if st == "dsc":
            dsc_pct = (dsc_count_by_date.get(sig_dt, 0) / univ_cnt) * 100.0
            if dsc_pct < BT_CONFIG["PANIC_ALERT_PCT"]:
                continue
        elif st != "bb3":
            crash_pct = (pre_panic_by_date.get(sig_dt, 0) / univ_cnt) * 100.0
            if crash_pct >= BT_CONFIG["PRE_PANIC_CRASH_PCT"]:
                continue
            if s["sector"] == "食料品":
                continue

        k = (s["ticker"], sig_dt)
        if k not in best_per_ticker_day or prio_map[st] < prio_map[best_per_ticker_day[k]["strategy"]]:
            best_per_ticker_day[k] = s

    filtered_sigs = list(best_per_ticker_day.values())
    if not filtered_sigs:
        return {}

    sorted_sigs = sorted(
        filtered_sigs,
        key=lambda x: (x["entry_date"], prio_map[x["strategy"]], -x["vol_ratio"]),
    )
    all_dates = sorted(list({s["entry_date"] for s in sorted_sigs} | {s["exit_date"] for s in sorted_sigs}))
    sigs_by_entry: dict[Any, list[dict[str, Any]]] = {}
    for s in sorted_sigs:
        sigs_by_entry.setdefault(s["entry_date"], []).append(s)

    cash = float(BT_CONFIG["INITIAL_CAPITAL"])
    base_max_pos = BT_CONFIG["MAX_POSITIONS"]
    tax_rate = BT_CONFIG["TAX_RATE"]
    active_positions: list[dict[str, Any]] = []
    executed_trades: list[dict[str, Any]] = []
    daily_history: list[dict[str, Any]] = []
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
        daily_history.append({"date": current_date, "equity_man": current_equity / 10000.0, "dd_pct": dd})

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
    gp, gl = sum(t["gross_pnl"] for t in wins), abs(sum(t["gross_pnl"] for t in losses))
    pf = (gp / gl) if gl > 0 else 99.9

    by_strategy: dict[str, dict[str, Any]] = {}
    for k in KEYS_6:
        st_trades = [t for t in executed_trades if t["strategy"] == k]
        st_wins = [t for t in st_trades if t["gross_pnl"] > 0]
        by_strategy[k] = {
            "count": len(st_trades),
            "win_rate": (len(st_wins) / len(st_trades)) * 100 if st_trades else 0.0,
            "pnl": sum(t["gross_pnl"] for t in st_trades),
        }

    return {
        "executed_count": len(executed_trades), "win_rate": win_rate, "avg_win": avg_win,
        "avg_loss": avg_loss, "pf": pf, "final_gross": final_gross, "final_net": final_net,
        "max_dd_pct": max_dd_pct, "by_strategy": by_strategy, "history": daily_history,
    }
# ==============================================================================
# backtest_stock_bb3.py [Part 6 / 6]
# 4パターン比較グラフ画像生成・Discord送信・メイン実行
# ==============================================================================
def save_and_send_chart(res_map: dict[str, dict[str, Any]]) -> None:
    valid_keys = [k for k in FINAL_KEYS if res_map.get(k, {}).get("history")]
    if not valid_keys:
        return

    filename = BT_CONFIG["OUT_PNG"]
    tf_label = BT_CONFIG["TF_LABEL"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})

    colors = {"BASE": "#6B7280", "BB3_ONLY": "#2563EB", "FUSION_TOP": "#16A34A", "FUSION_SUB": "#111827"}
    styles = {"BASE": "--", "BB3_ONLY": "-", "FUSION_TOP": "-", "FUSION_SUB": "-"}
    for k in valid_keys:
        df_h = pd.DataFrame(res_map[k]["history"]).set_index("date")
        ax1.plot(df_h.index, df_h["equity_man"], label=FINAL_CONFIGS[k]["short"], color=colors[k], linestyle=styles[k], linewidth=1.9)

    ax1.axhline(BT_CONFIG["INITIAL_CAPITAL"] / 10000.0, color="black", linestyle=":", linewidth=1.0, alpha=0.5)
    ax1.set_title(f"Stock System x FX BB-3sigma Reversal Fusion [{tf_label}]", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Equity (10k JPY)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", ncol=2, fontsize=9.0)

    best_key = max(valid_keys, key=lambda k: res_map[k]["final_gross"])
    df_best = pd.DataFrame(res_map[best_key]["history"]).set_index("date")
    ax2.fill_between(df_best.index, df_best["dd_pct"], 0, color="#DC2626", alpha=0.22, label=f"Best ({best_key}) DD (%)")
    ax2.plot(df_best.index, df_best["dd_pct"], color="#DC2626", linewidth=1.4)
    ax2.set_ylabel("DD (%)", fontsize=10)
    ax2.set_xlabel("Date", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", fontsize=8.5)

    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close(fig)

    if WEBHOOK_URL:
        try:
            lines = [f"📊 **日本株確定版 × FX黄金ロジック(BB-3σ逆張り) 融合検証 [{tf_label}]**"]
            for k in valid_keys:
                r = res_map[k]
                lines.append(
                    f"・{FINAL_CONFIGS[k]['label']}：{r['executed_count']}回 / 勝率 **{r['win_rate']:.1f}%** / "
                    f"PF **{r['pf']:.2f}** / MDD {r['max_dd_pct']:.1f}% / 最終 **{r['final_gross']/10000:,.1f}万**"
                )
            with open(filename, "rb") as f:
                res = requests.post(WEBHOOK_URL, data={"content": "\n".join(lines)[:1950]}, files={"file": (filename, f, "image/png")}, timeout=25)
                res.raise_for_status()
            print("Discordに融合検証グラフ画像を送信しました")
        except Exception as e:
            print(f"[Warn] Discord画像送信失敗: {e}")

def print_summary(title: str, res: dict[str, Any]) -> None:
    if not res:
        return
    print(f"\n==================== {title} ====================")
    print(f"約定数: {res['executed_count']}回 | 勝率: {res['win_rate']:.1f}% | PF: {res['pf']:.2f} | 最大DD: {res['max_dd_pct']:.1f}%")
    print(f"平均利確: +{res['avg_win']:.2f}% | 平均損切: {res['avg_loss']:.2f}%")
    print(f"最終資産(税引前): {res['final_gross']/10000:,.1f}万円 | 最終資産(税引後): {res['final_net']/10000:,.1f}万円")
    for k, st_data in res["by_strategy"].items():
        if st_data["count"] > 0:
            print(f"  - {STRATEGY_LABELS[k]}: {st_data['count']}回 / 勝率 {st_data['win_rate']:.1f}% / 損益 {st_data['pnl']/10000:+.1f}万円")

def main() -> None:
    print(f"[{BT_CONFIG['TF_LABEL']}] TOPIX連動マップ・東証プライム銘柄(業種付き)を取得中...")
    topix_m4_map = build_topix_m4_map()
    tickers = get_prime_tickers()
    if not tickers:
        return

    codes = list(tickers.keys())
    daily_map: dict[str, pd.DataFrame] = {}
    chunk_size = BT_CONFIG["CHUNK_SIZE"]

    print(f"日足データ取得中（全{len(codes)}銘柄）...")
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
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
        raw_candidates.extend(
            extract_raw_candidates(
                code, name, sector, df_d,
                universe_count_by_date, pre_panic_by_date, dsc_count_by_date,
                sector_atr_list_by_date, vol_ratios_by_date, cutoff_date,
            )
        )

    sector_atr_map = {k: float(np.mean(v)) for k, v in sector_atr_list_by_date.items() if v}
    hit_codes = sorted(list({s["ticker"] for s in raw_candidates}))
    print(f"シグナル候補抽出完了: {len(raw_candidates)}件（対象 {len(hit_codes)}銘柄）→ 1時間足データ取得中...")
    intraday_map = fetch_intraday_data(hit_codes)

    median_vr_map = {dt: float(np.median(vrs)) for dt, vrs in vol_ratios_by_date.items() if vrs}
    rng = np.random.default_rng(42)
    sim_signals = [
        {**s, **sim}
        for s in raw_candidates
        if (sim := simulate_trade_outcome_intraday(
            daily_map[s["ticker"]], intraday_map.get(s["ticker"]),
            s["sig_idx"], s["strategy"], s["mode"], s["c_now"],
            s["limit_buy"], s["sl"],
            topix_m4_map.get(s["signal_date"].date(), False),
            sector_atr_map.get((s["signal_date"], s["sector"]), 2.5),
            rng,
        )) is not None
    ]

    res_map = {}
    for f_key in FINAL_KEYS:
        cfg = FINAL_CONFIGS[f_key]
        res_map[f_key] = run_portfolio_simulation(
            sim_signals, universe_count_by_date, pre_panic_by_date, dsc_count_by_date,
            median_vr_map, cfg["prio"],
        )
        print_summary(f"{cfg['label']} [{BT_CONFIG['TF_LABEL']}]", res_map[f_key])

    save_and_send_chart(res_map)

if __name__ == "__main__":
    main()
