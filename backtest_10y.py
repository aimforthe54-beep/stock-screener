# ==============================================================================
# backtest_prod_5m.py [Part 1 / 5]
# 本番用 screen.py 完全準拠・5分足（60d）厳密約定バックテスト＆グラフ出力（5戦略対応版）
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
    "INITIAL_CAPITAL": 3_000_000,
    "MAX_POSITIONS": 3,
    "DAILY_PERIOD": "1y",
    "INTRADAY_PERIOD": "60d",
    "INTRADAY_INTERVAL": "5m",
    "MAX_BUDGET": 1_000_000,
    "MIN_TURNOVER_20D": 500_000_000,
    "MIN_VOL_SELLCLIMAX": 500_000,
    "MAX_KAIRI_5MA": 5.0,
    "MAX_DAILY_GAIN": 3.5,
    "MAX_DROP_30D_HIGH": -10.0,
    "MIN_RR_LIMIT": 1.35,
    "MIN_RR_DIRECT": 1.30,
    "MIN_RR_SQUEEZE": 1.35,
    "ENABLE_SQUEEZE": True,
    "MAX_GAP_UP_PCT": 1.5,
    "PANIC_ALERT_COUNT": 8,
    "PRE_PANIC_CRASH_COUNT": 15,
    "MAX_HOLD_DAYS": 10,
    "TAX_RATE": 0.20315,
    "CHUNK_SIZE": 500,
    "EXACT_TOUCH_FILL_PROB": 0.20,
}

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"

STRATEGY_PRIORITY = {
    "dsc": 1,
    "ma25": 2,
    "ma5": 3,
    "rsi": 4,
    "squeeze": 5,
}

STRATEGY_LABELS = {
    "dsc": "1位:ディープセリクラ(成行)",
    "ma25": "2位:新MA25押し目(指値)",
    "ma5": "3位:MA5乖離押し目(指値)",
    "rsi": "4位:RSI押し目(成行)",
    "squeeze": "5位:三角保ち合い(逆指値)",
}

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

def get_backtest_regime(
    target_date: datetime.date,
    median_vol_ratio: float | None = None,
) -> dict[str, Any]:
    m, d = target_date.month, target_date.day
    max_slots = BT_CONFIG["MAX_POSITIONS"]
    is_restricted = False

    if (m == 12 and 23 <= d <= 25) or (m == 1 and 4 <= d <= 5):
        max_slots = min(max_slots, 2)
        is_restricted = True
    elif m == 12 and 26 <= d <= 30:
        max_slots = min(max_slots, 1)
        is_restricted = True
    elif (m == 4 and d >= 28) or (m == 5 and d <= 6) or (m == 8 and 11 <= d <= 16):
        max_slots = min(max_slots, 2)
        is_restricted = True

    if is_major_sq_week(target_date):
        max_slots = min(max_slots, 2)
        is_restricted = True

    if median_vol_ratio is not None and median_vol_ratio <= 0.75:
        max_slots = min(max_slots, 2)
        is_restricted = True

    return {
        "is_restricted": is_restricted,
        "max_slots": max_slots,
    }
# ==============================================================================
# backtest_prod_5m.py [Part 2 / 5]
# データ正規化・TOPIX M4判定マップ・銘柄取得・5分足取得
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

def build_topix_m4_map() -> dict[datetime.date, bool]:
    m4_map: dict[datetime.date, bool] = {}
    try:
        raw = yf.download("1306.T", period=BT_CONFIG["DAILY_PERIOD"], progress=False)
        df = normalize_ohlcv_df(raw)
        if df is None or len(df) < 30:
            return m4_map

        cl = df["Close"]
        m5 = cl.rolling(5).mean()
        m20 = cl.rolling(20).mean()
        std20 = cl.rolling(20).std()
        m25 = cl.rolling(25).mean()
        bb15 = m20 + std20 * 1.5

        for idx, dt in enumerate(df.index):
            if idx < 25:
                m4_map[dt.date()] = False
                continue
            c_v = float(cl.iloc[idx])
            m5_v = float(m5.iloc[idx])
            m25_v = float(m25.iloc[idx])
            bb_v = float(bb15.iloc[idx])
            is_m4 = (c_v > m5_v) and (m5_v > m25_v) and (c_v < bb_v)
            m4_map[dt.date()] = bool(is_m4)
    except Exception as e:
        print(f"[Warn] TOPIX(1306.T)のM4判定マップ作成失敗: {e}")
    return m4_map

def get_prime_tickers() -> dict[str, str]:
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
                        tickers[f"{v}.T"] = vals[i + 1] if i + 1 < len(vals) else ""
                        break
        return tickers
    except Exception as e:
        print(f"[Error] 銘柄取得失敗: {e}")
        return {}

def fetch_5m_data(codes: list[str]) -> dict[str, pd.DataFrame]:
    intraday_map: dict[str, pd.DataFrame] = {}
    chunk_size = 100
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        try:
            data = yf.download(
                chunk,
                period=BT_CONFIG["INTRADAY_PERIOD"],
                interval=BT_CONFIG["INTRADAY_INTERVAL"],
                group_by="ticker",
                threads=True,
                progress=False,
            )
            if data is None or data.empty:
                continue
            is_multi = isinstance(data.columns, pd.MultiIndex)
            for code in chunk:
                try:
                    sub = data[code] if is_multi else data
                    df_m = normalize_ohlcv_df(sub)
                    if df_m is not None and not df_m.empty:
                        if df_m.index.tz is None:
                            df_m.index = df_m.index.tz_localize("UTC").tz_convert("Asia/Tokyo")
                        else:
                            df_m.index = df_m.index.tz_convert("Asia/Tokyo")
                        intraday_map[code] = df_m
                except Exception:
                    continue
        except Exception:
            continue
        time.sleep(0.6)
    return intraday_map
# ==============================================================================
# backtest_prod_5m.py [Part 3 / 5]
# 5分足による厳密約定（指値・成行・逆指値ブレイク）・M4出口シミュレーション
# ==============================================================================
def simulate_trade_outcome_5m(
    df_daily: pd.DataFrame,
    df_5m: pd.DataFrame | None,
    sig_idx: int,
    strategy: str,
    mode: str,
    c_now: float,
    limit_buy: float,
    sl: float,
    use_m4: bool,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    if df_5m is None or df_5m.empty:
        return None

    n = len(df_daily)
    if sig_idx + 1 >= n:
        return None

    sig_date = df_daily.index[sig_idx].date()
    end_idx = min(sig_idx + BT_CONFIG["MAX_HOLD_DAYS"], n - 1)
    end_date = df_daily.index[end_idx].date()

    mask = (df_5m.index.date > sig_date) & (df_5m.index.date <= end_date)
    sub_m = df_5m.loc[mask]
    if sub_m.empty:
        return None

    first_day = sub_m.index.date[0]
    day1_bars = sub_m[sub_m.index.date == first_day]
    if day1_bars.empty:
        return None

    actual_entry = None
    entry_time = None

    for ts, bar in day1_bars.iterrows():
        b_open = float(bar["Open"])
        b_high = float(bar["High"])
        b_low = float(bar["Low"])

        if mode == "limit":
            if ts == day1_bars.index[0] and b_open <= sl:
                return None
            if b_low < limit_buy:
                actual_entry = round_to_tick(min(b_open, limit_buy), mode="floor")
                entry_time = ts
                break
            elif abs(b_low - limit_buy) <= 1e-6:
                if rng.random() < BT_CONFIG["EXACT_TOUCH_FILL_PROB"]:
                    actual_entry = round_to_tick(min(b_open, limit_buy), mode="floor")
                    entry_time = ts
                    break
        elif mode == "stop":
            max_stop_open = round_to_tick(limit_buy * 1.03, mode="floor")
            if b_open <= sl or b_open > max_stop_open:
                return None
            if b_high >= limit_buy:
                actual_entry = round_to_tick(max(b_open, limit_buy), mode="ceil")
                entry_time = ts
                break
        else:
            max_allowed_open = round_to_tick(c_now * (1.0 + BT_CONFIG["MAX_GAP_UP_PCT"] / 100.0), mode="floor")
            if b_open <= sl or b_open > max_allowed_open:
                return None
            actual_entry = round_to_tick(b_open, mode="nearest")
            entry_time = ts
            break

    if actual_entry is None or entry_time is None:
        return None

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
        actual_tp = round_to_tick(actual_entry * 1.03, mode="ceil")
        actual_sl = round_to_tick(min(sl, actual_entry * 0.982), mode="floor")
        trail_trigger = round_to_tick(actual_entry * 1.025, mode="ceil")

    cut5_price = round_to_tick(actual_entry * 1.005, mode="ceil")

    after_entry = sub_m.loc[sub_m.index >= entry_time]
    hold_dates = sorted(list({ts.date() for ts in after_entry.index}))
    day5_date = hold_dates[4] if len(hold_dates) >= 5 else None

    exit_price = None
    exit_date = None
    trailing_active = False
    peak_high = actual_entry

    for bar_idx, (ts, bar) in enumerate(after_entry.iterrows()):
        b_open = float(bar["Open"])
        b_high = float(bar["High"])
        b_low = float(bar["Low"])
        b_close = float(bar["Close"])
        cur_d = ts.date()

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

        if use_m4:
            if not trailing_active and b_high >= trail_trigger:
                trailing_active = True
                peak_high = max(peak_high, b_high)
                actual_sl = max(actual_sl, round_to_tick(peak_high * 0.990, mode="floor"))
            elif trailing_active:
                if b_high > peak_high:
                    peak_high = b_high
                    actual_sl = max(actual_sl, round_to_tick(peak_high * 0.990, mode="floor"))
                if b_low <= actual_sl:
                    exit_price, exit_date = actual_sl, pd.Timestamp(cur_d)
                    break

            is_last_bar_of_day = (
                bar_idx == len(after_entry) - 1
                or after_entry.index[bar_idx + 1].date() != cur_d
            )
            if day5_date is not None and cur_d == day5_date and is_last_bar_of_day:
                if b_close < cut5_price:
                    exit_price, exit_date = b_close, pd.Timestamp(cur_d)
                    break
        else:
            if b_high >= actual_tp:
                exit_price, exit_date = actual_tp, pd.Timestamp(cur_d)
                break

    if exit_price is None:
        last_bar = after_entry.iloc[-1]
        exit_price = float(last_bar["Close"])
        exit_date = pd.Timestamp(after_entry.index[-1].date())

    ret_pct = ((exit_price - actual_entry) / actual_entry) * 100
    return {
        "entry_date": pd.Timestamp(entry_time.date()),
        "exit_date": exit_date,
        "entry_price": actual_entry,
        "ret_pct": ret_pct,
    }
# ==============================================================================
# backtest_prod_5m.py [Part 4 / 5]
# 本番 screen.py 完全準拠・5戦略（4戦略＋汎用三角保ち合いブレイク）シグナル抽出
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

    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()
    recent_low_3d = low.rolling(3).min()
    recent_high_10d = high.rolling(10).max()
    recent_low_10d = low.rolling(10).min()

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
        raw_limit = c_now - (atr * 0.35)
        limit_buy = round_to_tick(min(max(raw_limit, c_now * 0.985), c_now * 0.994), mode="floor")
        tp_limit = round_to_tick(limit_buy * 1.03, mode="ceil")
        tp_direct = round_to_tick(c_now * 1.03, mode="ceil")
        tp_dsc = round_to_tick(c_now * 1.07, mode="ceil")

        sl_support = float(recent_low_3d.iloc[i]) * 0.997
        sl_direct = round_to_tick(max(min(max(sl_support, c_now - atr * 1.5), c_now * 0.982), c_now * 0.94), mode="floor")
        sl_limit = round_to_tick(max(min(max(sl_support, limit_buy - atr * 1.2), limit_buy * 0.982), limit_buy * 0.945), mode="floor")
        sl_dsc = round_to_tick(min(max(sl_support, c_now * 0.92), c_now * 0.95), mode="floor")

        rr_limit = (tp_limit - limit_buy) / max(limit_buy - sl_limit, 0.01)
        rr_direct = (tp_direct - c_now) / max(c_now - sl_direct, 0.01)
        rr_dsc = (tp_dsc - c_now) / max(c_now - sl_dsc, 0.01)

        candidates: list[tuple[str, str, float, float, float]] = []

        # 1位：ディープセリクラ（DSC）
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
        kairi_5_prev = ((c_prev - m5_prev) / m5_prev) * 100 if m5_prev > 0 else 99.0
        no_overheat = (daily_gain < BT_CONFIG["MAX_DAILY_GAIN"]) and (kairi_5 < BT_CONFIG["MAX_KAIRI_5MA"])

        r_now = float(rsi.iloc[i]) if pd.notna(rsi.iloc[i]) else 50.0
        r_prev = float(rsi.iloc[i - 1]) if pd.notna(rsi.iloc[i - 1]) else 50.0
        macd_now = float(macd.iloc[i])
        macd_prev = float(macd.iloc[i - 1])

        # 2位：新MA25押し目
        had_recent_gc = (m5 > m25) and any(
            float(ma5.iloc[i - d]) <= float(ma25.iloc[i - d]) for d in range(1, 13)
        )
        if (
            no_overheat
            and had_recent_gc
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

        # 3位：MA5乖離押し目
        min_k5 = min(kairi_5, kairi_5_prev)
        if (
            c_now > m25 > m75
            and m25 > m25_prev
            and m75 > m75_prev
            and r_now > 42.0
            and c_now > o_now
            and c_now > c_prev
            and is_rebound
            and min_k5 <= -3.0
            and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
        ):
            candidates.append(("ma5", "limit", limit_buy, sl_limit, rr_limit))

        # 4位：RSI押し目
        h30 = float(high_30d.iloc[i])
        drop_from_30d = ((c_now - h30) / h30) * 100 if h30 > 0 else -99.0
        if (
            no_overheat
            and m75 > m75_prev
            and m25 > m75
            and r_prev <= 42.0
            and r_now > r_prev
            and drop_from_30d >= BT_CONFIG["MAX_DROP_30D_HIGH"]
            and c_now > o_now
            and is_rebound
            and rr_direct >= BT_CONFIG["MIN_RR_DIRECT"]
        ):
            candidates.append(("rsi", "direct", c_now, sl_direct, rr_direct))

        # 5位：汎用・三角保ち合いブレイク（逆指値）
        if BT_CONFIG.get("ENABLE_SQUEEZE", True):
            h60 = float(high_60d.iloc[i])
            drop_60d = ((c_now - h60) / h60) * 100 if h60 > 0 else 0.0
            r_5d = float(recent_range_5d.iloc[i])
            p_5d = float(past_range_5d.iloc[i])
            contraction = (r_5d / p_5d) if (pd.notna(p_5d) and p_5d > 0) else 1.0
            bw_now = float(bb_width.iloc[i])
            bw_q20 = float(bb_width_q20.iloc[i])
            vmax_60 = float(vol_max_60d.iloc[i])
            vmean_5 = float(vol_mean_5d.iloc[i])
            vol_dry = (vmean_5 / vmax_60) if vmax_60 > 0 else 1.0

            stop_buy_sq = round_to_tick(float(recent_high_10d.iloc[i]) + 0.1, mode="ceil")
            raw_sl_sq = max(float(recent_low_10d.iloc[i]) * 0.998, stop_buy_sq - (atr * 1.5))
            sl_sq = round_to_tick(
                min(max(raw_sl_sq, stop_buy_sq * 0.94), stop_buy_sq * 0.975),
                mode="floor",
            )
            risk_sq = max(stop_buy_sq - sl_sq, atr * 0.5)
            tp_sq = round_to_tick(stop_buy_sq + (risk_sq * 1.6), mode="ceil")
            rr_sq = (tp_sq - stop_buy_sq) / max(stop_buy_sq - sl_sq, 0.01)
            dist_break = ((stop_buy_sq - c_now) / c_now) * 100

            if (
                pd.notna(bw_q20)
                and (-50.0 <= drop_60d <= -15.0)
                and (bw_now <= bw_q20)
                and (contraction <= 0.55)
                and (-3.0 <= kairi_25 <= 3.0)
                and (float(ma25_slope_5d.iloc[i]) >= -1.5)
                and (vol_dry <= 0.40)
                and (macd_now > float(macd_sig.iloc[i]))
                and (0.2 <= dist_break <= 3.5)
                and (rr_sq >= BT_CONFIG["MIN_RR_SQUEEZE"])
            ):
                candidates.append(("squeeze", "stop", stop_buy_sq, sl_sq, rr_sq))

        if candidates:
            candidates.sort(key=lambda x: STRATEGY_PRIORITY[x[0]])
            st_key, mode, lb, sl_p, rr_val = candidates[0]
            raw_signals.append({
                "ticker": code,
                "code": short_code,
                "name": name,
                "strategy": st_key,
                "signal_date": d_key,
                "sig_idx": i,
                "mode": mode,
                "c_now": c_now,
                "limit_buy": lb,
                "sl": sl_p,
                "rr": rr_val,
                "vol_ratio": vol_ratio,
            })

    return raw_signals
def save_and_send_chart(
    res_fixed: dict[str, Any],
    res_prod: dict[str, Any],
    filename: str = "backtest_prod_5m.png",
) -> None:
    if not res_fixed.get("history") or not res_prod.get("history"):
        return

    df_f = pd.DataFrame(res_fixed["history"]).set_index("date")
    df_p = pd.DataFrame(res_prod["history"]).set_index("date")

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(14, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1.3, 2.2]}
    )

    colors = {
        "dsc": "#d62728",
        "ma25": "#1f77b4",
        "ma5": "#9467bd",
        "rsi": "#2ca02c",
        "squeeze": "#ff7f0e",
    }
    labels = {
        "dsc": "1:DSC",
        "ma25": "2:MA25",
        "ma5": "3:MA5",
        "rsi": "4:RSI",
        "squeeze": "5:SQUEEZE",
    }

    ax1.plot(df_f.index, df_f["equity_man"], label="Fixed Exit (+3% / 10d)", color="#888888", linestyle="--", linewidth=1.4)
    ax1.plot(df_p.index, df_p["equity_man"], label="Prod (Dynamic TOPIX M4 Exit)", color="#111111", linewidth=2.0)
    ax1.axhline(BT_CONFIG["INITIAL_CAPITAL"] / 10000.0, color="black", linestyle=":", linewidth=1.0, alpha=0.5)

    for st_key in ("dsc", "ma25", "ma5", "rsi", "squeeze"):
        buy_dates = [dt for dt, row in df_p.iterrows() if st_key in row["buys"]]
        if buy_dates:
            buy_vals = [df_p.loc[dt, "equity_man"] for dt in buy_dates]
            ax1.scatter(
                buy_dates, buy_vals, color=colors[st_key], marker="^", s=45, zorder=5,
                label=f"Buy {labels[st_key]}"
            )

    ax1.set_title("Production screen.py Backtest (5M / 60d / 5-Strategy + Squeeze + TOPIX M4 Exit)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Equity (10k JPY)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", ncol=4, fontsize=8.5)

    ax2.fill_between(df_f.index, df_f["dd_pct"], 0, color="#888888", alpha=0.2, label="Fixed Exit DD (%)")
    ax2.plot(df_p.index, df_p["dd_pct"], color="#d62728", linewidth=1.3, label="Prod M4 Exit DD (%)")
    ax2.set_ylabel("DD (%)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", fontsize=8.5)

    pos_bottom = np.zeros(len(df_p))
    neg_bottom = np.zeros(len(df_p))
    for st_key in ("dsc", "ma25", "ma5", "rsi", "squeeze"):
        vals = df_p[f"pnl_{st_key}"].values
        pos_vals = np.where(vals > 0, vals, 0.0)
        neg_vals = np.where(vals < 0, vals, 0.0)
        ax3.bar(df_p.index, pos_vals, bottom=pos_bottom, color=colors[st_key], width=0.8, alpha=0.85, label=f"PnL {labels[st_key]}")
        ax3.bar(df_p.index, neg_vals, bottom=neg_bottom, color=colors[st_key], width=0.8, alpha=0.85)
        pos_bottom += pos_vals
        neg_bottom += neg_vals

    ax3.axhline(0, color="black", linewidth=0.9)
    ax3.set_ylabel("Daily Realized PnL (10k JPY)", fontsize=10)
    ax3.set_xlabel("Date", fontsize=10)
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.legend(loc="upper left", ncol=5, fontsize=8.5)

    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close(fig)
    print(f"グラフ画像を保存しました: {filename}")

    if WEBHOOK_URL:
        try:
            summary_msg = (
                f"📈 **本番 `screen.py`（5戦略・三角保ち合い追加）5分足(60d) バックテスト結果**\n"
                f"・比較（通常固定出口のみ）：PF {res_fixed['pf']:.2f} / 勝率 {res_fixed['win_rate']:.1f}% / MDD {res_fixed['max_dd_pct']:.1f}% / 最終 {res_fixed['final_gross']/10000:,.1f}万円\n"
                f"・本番（TOPIX連動M4出口）：**PF {res_prod['pf']:.2f} / 勝率 {res_prod['win_rate']:.1f}% / MDD {res_prod['max_dd_pct']:.1f}% / 最終 {res_prod['final_gross']/10000:,.1f}万円**"
            )
            with open(filename, "rb") as f:
                res = requests.post(
                    WEBHOOK_URL,
                    data={"content": summary_msg},
                    files={"file": (filename, f, "image/png")},
                    timeout=25,
                )
                res.raise_for_status()
            print("Discordにグラフ画像を送信しました")
        except Exception as e:
            print(f"[Warn] Discord画像送信失敗: {e}")

def print_summary(title: str, res: dict[str, Any]) -> None:
    print("=" * 74)
    print(f"■ {title}")
    print("=" * 74)
    if not res:
        print("・約定なし")
        return
    print(f"・実約定数：{res['executed_count']:,}回（急落予兆回避:{res['skipped_by_guard']}回）")
    print(f"・全体勝率：{res['win_rate']:.1f}%（平均勝ち:{res['avg_win']:+.2f}% / 平均負け:{res['avg_loss']:+.2f}% / PF:{res['pf']:.2f}）")
    print(f"・最大ドローダウン：{res['max_dd_pct']:.1f}%")
    print(f"・最終資産（税引前）：{res['final_gross']/10000:,.1f}万円（損益: {(res['final_gross']-3000000)/10000:+.1f}万円）")
    print(f"・最終資産（税引後）：{res['final_net']/10000:,.1f}万円")
    print("\n【戦略別パフォーマンス内訳（5戦略体制・5分足ベース）】")
    for k, st in res["by_strategy"].items():
        print(f"  - {STRATEGY_LABELS[k]:<26}：約定 {st['count']:>4}回 / 勝率 {st['win_rate']:>5.1f}% / 損益 {st['pnl']/10000:>+7.1f}万円")
    print("=" * 74)
    print("")
def main() -> None:
    print("1. 東証プライム銘柄一覧とTOPIX(1306.T)地合いマップを取得中...")
    tickers = get_prime_tickers()
    if not tickers:
        print("銘柄一覧を取得できませんでした。")
        return
    topix_m4_map = build_topix_m4_map()
    codes = list(tickers.keys())
    print(f"対象銘柄数: {len(codes)}銘柄 / TOPIX判定日数: {len(topix_m4_map)}日")

    print("2. 日足データ(1y)取得と5戦略シグナル抽出中...")
    daily_map: dict[str, pd.DataFrame] = {}
    pre_panic_by_date: dict[Any, int] = {}
    dsc_count_by_date: dict[Any, int] = {}
    vol_ratios_by_date: dict[Any, list[float]] = {}
    raw_signals: list[dict[str, Any]] = []

    cutoff_date = datetime.date.today() - datetime.timedelta(days=60)
    chunk_size = BT_CONFIG["CHUNK_SIZE"]

    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        try:
            data = yf.download(
                chunk,
                period=BT_CONFIG["DAILY_PERIOD"],
                group_by="ticker",
                threads=True,
                progress=False,
            )
            if data is None or data.empty:
                continue
            is_multi = isinstance(data.columns, pd.MultiIndex)
            for code in chunk:
                try:
                    sub = data[code] if is_multi else data
                    df_d = normalize_ohlcv_df(sub)
                    if df_d is not None and not df_d.empty:
                        daily_map[code] = df_d
                        sigs = extract_raw_candidates(
                            code=code,
                            name=tickers[code],
                            df=df_d,
                            pre_panic_by_date=pre_panic_by_date,
                            dsc_count_by_date=dsc_count_by_date,
                            vol_ratios_by_date=vol_ratios_by_date,
                            cutoff_date=cutoff_date,
                        )
                        raw_signals.extend(sigs)
                except Exception:
                    continue
        except Exception as e:
            print(f"[Warn] 日足一括取得エラー (chunk {i}): {e}")
        time.sleep(0.5)

    median_vr_map = {
        dt: float(np.median(v_list))
        for dt, v_list in vol_ratios_by_date.items()
        if v_list
    }
    print(f"抽出された素シグナル総数: {len(raw_signals):,}件")

    sig_codes = sorted(list({s["ticker"] for s in raw_signals}))
    print(f"3. シグナル発生 {len(sig_codes)}銘柄の5分足(60d)データを取得中...")
    intraday_map = fetch_5m_data(sig_codes)

    print("4. 5分足による厳密約定・M4出口シミュレーション実行中...")
    rng_prod = np.random.default_rng(42)
    rng_fixed = np.random.default_rng(42)

    sim_signals_prod: list[dict[str, Any]] = []
    sim_signals_fixed: list[dict[str, Any]] = []

    for s in raw_signals:
        code = s["ticker"]
        df_d = daily_map.get(code)
        df_5m = intraday_map.get(code)
        if df_d is None or df_5m is None:
            continue

        sig_d = s["signal_date"].date()
        is_m4 = topix_m4_map.get(sig_d, False)

        out_prod = simulate_trade_outcome_5m(
            df_daily=df_d,
            df_5m=df_5m,
            sig_idx=s["sig_idx"],
            strategy=s["strategy"],
            mode=s["mode"],
            c_now=s["c_now"],
            limit_buy=s["limit_buy"],
            sl=s["sl"],
            use_m4=is_m4,
            rng=rng_prod,
        )
        if out_prod is not None:
            sim_signals_prod.append({**s, **out_prod})

        out_fixed = simulate_trade_outcome_5m(
            df_daily=df_d,
            df_5m=df_5m,
            sig_idx=s["sig_idx"],
            strategy=s["strategy"],
            mode=s["mode"],
            c_now=s["c_now"],
            limit_buy=s["limit_buy"],
            sl=s["sl"],
            use_m4=False,
            rng=rng_fixed,
        )
        if out_fixed is not None:
            sim_signals_fixed.append({**s, **out_fixed})

    res_prod = run_portfolio_simulation(
        all_signals=sim_signals_prod,
        pre_panic_by_date=pre_panic_by_date,
        dsc_count_by_date=dsc_count_by_date,
        median_vr_map=median_vr_map,
    )
    res_fixed = run_portfolio_simulation(
        all_signals=sim_signals_fixed,
        pre_panic_by_date=pre_panic_by_date,
        dsc_count_by_date=dsc_count_by_date,
        median_vr_map=median_vr_map,
    )

    print_summary("比較ベース(5分足)：通常固定出口のみ（+3% / DSC+7% / 10日満期）", res_fixed)
    print_summary("本番環境準拠(5分足)：5戦略体制（三角保ち合い追加） ＋ TOPIX連動M4出口", res_prod)
    save_and_send_chart(res_fixed, res_prod, filename="backtest_prod_5m.png")

if __name__ == "__main__":
    main()

# ==============================================================================
# backtest_prod_5m.py [Part 5a / 5]
# ポートフォリオ運用シミュレーション（優先順位比較対応版）
# ==============================================================================
def run_portfolio_simulation(
    all_signals: list[dict[str, Any]],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    median_vr_map: dict[datetime.date, float],
    priority_map: dict[str, int] | None = None,
) -> dict[str, Any]:
    if not all_signals:
        return {}

    prio = priority_map or STRATEGY_PRIORITY
    filtered_sigs: list[dict[str, Any]] = []
    skipped_by_guard = 0

    for s in all_signals:
        if s["strategy"] == "dsc":
            if dsc_count_by_date.get(s["signal_date"], 0) < BT_CONFIG["PANIC_ALERT_COUNT"]:
                continue
        else:
            if pre_panic_by_date.get(s["signal_date"], 0) >= BT_CONFIG["PRE_PANIC_CRASH_COUNT"]:
                skipped_by_guard += 1
                continue
        filtered_sigs.append(s)

    sorted_sigs = sorted(
        filtered_sigs,
        key=lambda x: (x["entry_date"], prio[x["strategy"]], -x["vol_ratio"]),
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
    daily_history: list[dict[str, Any]] = []

    peak_equity = cash
    max_dd_pct = 0.0

    for current_date in all_dates:
        remaining: list[dict[str, Any]] = []
        day_pnl = {"dsc": 0.0, "ma25": 0.0, "ma5": 0.0, "rsi": 0.0, "squeeze": 0.0}
        day_buys: list[str] = []

        for pos in active_positions:
            if pos["exit_date"] <= current_date:
                gross_pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
                cash += pos["invested"] + gross_pnl
                st = pos["strategy"]
                day_pnl[st] += gross_pnl / 10000.0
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
                    day_buys.append(sig["strategy"])
                    active_positions.append({**sig, "lots": lots, "invested": invested})

        current_equity = cash + sum(p["invested"] for p in active_positions)
        if current_equity > peak_equity:
            peak_equity = current_equity
        dd = ((current_equity - peak_equity) / peak_equity) * 100
        if dd < max_dd_pct:
            max_dd_pct = dd

        daily_history.append({
            "date": current_date,
            "equity_man": current_equity / 10000.0,
            "dd_pct": dd,
            "pnl_dsc": day_pnl["dsc"],
            "pnl_ma25": day_pnl["ma25"],
            "pnl_ma5": day_pnl["ma5"],
            "pnl_rsi": day_pnl["rsi"],
            "pnl_squeeze": day_pnl["squeeze"],
            "buys": day_buys,
        })

    for pos in active_positions:
        gross_pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
        cash += pos["invested"] + gross_pnl
        executed_trades.append({**pos, "gross_pnl": gross_pnl})

    total_pnl = cash - BT_CONFIG["INITIAL_CAPITAL"]
    total_tax = max(0.0, total_pnl) * tax_rate
    final_gross = cash
    final_net = cash - total_tax

    wins = [t for t in executed_trades if t["gross_pnl"] > 0]
    losses = [t for t in executed_trades if t["gross_pnl"] <= 0]
    win_rate = (len(wins) / len(executed_trades)) * 100 if executed_trades else 0.0
    avg_win = sum(t["ret_pct"] for t in wins) / len(wins) if wins else 0.0
    avg_loss = sum(t["ret_pct"] for t in losses) / len(losses) if losses else 0.0

    gross_profit_sum = sum(t["gross_pnl"] for t in wins)
    gross_loss_sum = abs(sum(t["gross_pnl"] for t in losses))
    pf = (gross_profit_sum / gross_loss_sum) if gross_loss_sum > 0 else 99.9

    by_strategy: dict[str, dict[str, Any]] = {}
    for k in sorted(prio.keys(), key=lambda x: prio[x]):
        st_trades = [t for t in executed_trades if t["strategy"] == k]
        st_wins = [t for t in st_trades if t["gross_pnl"] > 0]
        by_strategy[k] = {
            "count": len(st_trades),
            "win_rate": (len(st_wins) / len(st_trades)) * 100 if st_trades else 0.0,
            "pnl": sum(t["gross_pnl"] for t in st_trades),
        }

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
        "history": daily_history,
    }
def save_and_send_chart(
    res_fixed: dict[str, Any],
    res_prod: dict[str, Any],
    filename: str = "backtest_prod_5m.png",
) -> None:
    if not res_fixed.get("history") or not res_prod.get("history"):
        return

    df_f = pd.DataFrame(res_fixed["history"]).set_index("date")
    df_p = pd.DataFrame(res_prod["history"]).set_index("date")

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(14, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1.3, 2.2]}
    )

    colors = {
        "dsc": "#d62728",
        "ma25": "#1f77b4",
        "ma5": "#9467bd",
        "rsi": "#2ca02c",
        "squeeze": "#ff7f0e",
    }
    labels = {
        "dsc": "1:DSC",
        "ma25": "2:MA25",
        "ma5": "3:MA5",
        "rsi": "4:RSI",
        "squeeze": "5:SQUEEZE",
    }

    ax1.plot(df_f.index, df_f["equity_man"], label="Fixed Exit (+3% / 10d)", color="#888888", linestyle="--", linewidth=1.4)
    ax1.plot(df_p.index, df_p["equity_man"], label="Prod (Dynamic TOPIX M4 Exit)", color="#111111", linewidth=2.0)
    ax1.axhline(BT_CONFIG["INITIAL_CAPITAL"] / 10000.0, color="black", linestyle=":", linewidth=1.0, alpha=0.5)

    for st_key in ("dsc", "ma25", "ma5", "rsi", "squeeze"):
        buy_dates = [dt for dt, row in df_p.iterrows() if st_key in row["buys"]]
        if buy_dates:
            buy_vals = [df_p.loc[dt, "equity_man"] for dt in buy_dates]
            ax1.scatter(
                buy_dates, buy_vals, color=colors[st_key], marker="^", s=45, zorder=5,
                label=f"Buy {labels[st_key]}"
            )

    ax1.set_title("Production screen.py Backtest (5M / 60d / 5-Strategy + Squeeze + TOPIX M4 Exit)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Equity (10k JPY)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", ncol=4, fontsize=8.5)

    ax2.fill_between(df_f.index, df_f["dd_pct"], 0, color="#888888", alpha=0.2, label="Fixed Exit DD (%)")
    ax2.plot(df_p.index, df_p["dd_pct"], color="#d62728", linewidth=1.3, label="Prod M4 Exit DD (%)")
    ax2.set_ylabel("DD (%)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", fontsize=8.5)

    pos_bottom = np.zeros(len(df_p))
    neg_bottom = np.zeros(len(df_p))
    for st_key in ("dsc", "ma25", "ma5", "rsi", "squeeze"):
        vals = df_p[f"pnl_{st_key}"].values
        pos_vals = np.where(vals > 0, vals, 0.0)
        neg_vals = np.where(vals < 0, vals, 0.0)
        ax3.bar(df_p.index, pos_vals, bottom=pos_bottom, color=colors[st_key], width=0.8, alpha=0.85, label=f"PnL {labels[st_key]}")
        ax3.bar(df_p.index, neg_vals, bottom=neg_bottom, color=colors[st_key], width=0.8, alpha=0.85)
        pos_bottom += pos_vals
        neg_bottom += neg_vals

    ax3.axhline(0, color="black", linewidth=0.9)
    ax3.set_ylabel("Daily Realized PnL (10k JPY)", fontsize=10)
    ax3.set_xlabel("Date", fontsize=10)
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.legend(loc="upper left", ncol=5, fontsize=8.5)

    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close(fig)
    print(f"グラフ画像を保存しました: {filename}")

    if WEBHOOK_URL:
        try:
            summary_msg = (
                f"📈 **本番 `screen.py`（5戦略・三角保ち合い追加）5分足(60d) バックテスト結果**\n"
                f"・比較（通常固定出口のみ）：PF {res_fixed['pf']:.2f} / 勝率 {res_fixed['win_rate']:.1f}% / MDD {res_fixed['max_dd_pct']:.1f}% / 最終 {res_fixed['final_gross']/10000:,.1f}万円\n"
                f"・本番（TOPIX連動M4出口）：**PF {res_prod['pf']:.2f} / 勝率 {res_prod['win_rate']:.1f}% / MDD {res_prod['max_dd_pct']:.1f}% / 最終 {res_prod['final_gross']/10000:,.1f}万円**"
            )
            with open(filename, "rb") as f:
                res = requests.post(
                    WEBHOOK_URL,
                    data={"content": summary_msg},
                    files={"file": (filename, f, "image/png")},
                    timeout=25,
                )
                res.raise_for_status()
            print("Discordにグラフ画像を送信しました")
        except Exception as e:
            print(f"[Warn] Discord画像送信失敗: {e}")

def print_summary(title: str, res: dict[str, Any]) -> None:
    print("=" * 74)
    print(f"■ {title}")
    print("=" * 74)
    if not res:
        print("・約定なし")
        return
    print(f"・実約定数：{res['executed_count']:,}回（急落予兆回避:{res['skipped_by_guard']}回）")
    print(f"・全体勝率：{res['win_rate']:.1f}%（平均勝ち:{res['avg_win']:+.2f}% / 平均負け:{res['avg_loss']:+.2f}% / PF:{res['pf']:.2f}）")
    print(f"・最大ドローダウン：{res['max_dd_pct']:.1f}%")
    print(f"・最終資産（税引前）：{res['final_gross']/10000:,.1f}万円（損益: {(res['final_gross']-3000000)/10000:+.1f}万円）")
    print(f"・最終資産（税引後）：{res['final_net']/10000:,.1f}万円")
    print("\n【戦略別パフォーマンス内訳（5戦略体制・5分足ベース）】")
    for k, st in res["by_strategy"].items():
        print(f"  - {STRATEGY_LABELS[k]:<26}：約定 {st['count']:>4}回 / 勝率 {st['win_rate']:>5.1f}% / 損益 {st['pnl']/10000:>+7.1f}万円")
    print("=" * 74)
    print("")
def main() -> None:
    print("1. 東証プライム銘柄一覧とTOPIX(1306.T)地合いマップを取得中...")
    tickers = get_prime_tickers()
    if not tickers:
        print("銘柄一覧を取得できませんでした。")
        return
    topix_m4_map = build_topix_m4_map()
    codes = list(tickers.keys())
    print(f"対象銘柄数: {len(codes)}銘柄 / TOPIX判定日数: {len(topix_m4_map)}日")

    print("2. 日足データ(1y)取得と5戦略シグナル抽出中...")
    daily_map: dict[str, pd.DataFrame] = {}
    pre_panic_by_date: dict[Any, int] = {}
    dsc_count_by_date: dict[Any, int] = {}
    vol_ratios_by_date: dict[Any, list[float]] = {}
    raw_signals: list[dict[str, Any]] = []

    cutoff_date = datetime.date.today() - datetime.timedelta(days=60)
    chunk_size = BT_CONFIG["CHUNK_SIZE"]

    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        try:
            data = yf.download(
                chunk,
                period=BT_CONFIG["DAILY_PERIOD"],
                group_by="ticker",
                threads=True,
                progress=False,
            )
            if data is None or data.empty:
                continue
            is_multi = isinstance(data.columns, pd.MultiIndex)
            for code in chunk:
                try:
                    sub = data[code] if is_multi else data
                    df_d = normalize_ohlcv_df(sub)
                    if df_d is not None and not df_d.empty:
                        daily_map[code] = df_d
                        sigs = extract_raw_candidates(
                            code=code,
                            name=tickers[code],
                            df=df_d,
                            pre_panic_by_date=pre_panic_by_date,
                            dsc_count_by_date=dsc_count_by_date,
                            vol_ratios_by_date=vol_ratios_by_date,
                            cutoff_date=cutoff_date,
                        )
                        raw_signals.extend(sigs)
                except Exception:
                    continue
        except Exception as e:
            print(f"[Warn] 日足一括取得エラー (chunk {i}): {e}")
        time.sleep(0.5)

    median_vr_map = {
        dt: float(np.median(v_list))
        for dt, v_list in vol_ratios_by_date.items()
        if v_list
    }
    print(f"抽出された素シグナル総数: {len(raw_signals):,}件")

    sig_codes = sorted(list({s["ticker"] for s in raw_signals}))
    print(f"3. シグナル発生 {len(sig_codes)}銘柄の5分足(60d)データを取得中...")
    intraday_map = fetch_5m_data(sig_codes)

    print("4. 5分足による厳密約定・M4出口シミュレーション実行中...")
    rng_prod = np.random.default_rng(42)
    rng_fixed = np.random.default_rng(42)

    sim_signals_prod: list[dict[str, Any]] = []
    sim_signals_fixed: list[dict[str, Any]] = []

    for s in raw_signals:
        code = s["ticker"]
        df_d = daily_map.get(code)
        df_5m = intraday_map.get(code)
        if df_d is None or df_5m is None:
            continue

        sig_d = s["signal_date"].date()
        is_m4 = topix_m4_map.get(sig_d, False)

        out_prod = simulate_trade_outcome_5m(
            df_daily=df_d,
            df_5m=df_5m,
            sig_idx=s["sig_idx"],
            strategy=s["strategy"],
            mode=s["mode"],
            c_now=s["c_now"],
            limit_buy=s["limit_buy"],
            sl=s["sl"],
            use_m4=is_m4,
            rng=rng_prod,
        )
        if out_prod is not None:
            sim_signals_prod.append({**s, **out_prod})

        out_fixed = simulate_trade_outcome_5m(
            df_daily=df_d,
            df_5m=df_5m,
            sig_idx=s["sig_idx"],
            strategy=s["strategy"],
            mode=s["mode"],
            c_now=s["c_now"],
            limit_buy=s["limit_buy"],
            sl=s["sl"],
            use_m4=False,
            rng=rng_fixed,
        )
        if out_fixed is not None:
            sim_signals_fixed.append({**s, **out_fixed})

    res_prod = run_portfolio_simulation(
        all_signals=sim_signals_prod,
        pre_panic_by_date=pre_panic_by_date,
        dsc_count_by_date=dsc_count_by_date,
        median_vr_map=median_vr_map,
    )
    res_fixed = run_portfolio_simulation(
        all_signals=sim_signals_fixed,
        pre_panic_by_date=pre_panic_by_date,
        dsc_count_by_date=dsc_count_by_date,
        median_vr_map=median_vr_map,
    )

    print_summary("比較ベース(5分足)：通常固定出口のみ（+3% / DSC+7% / 10日満期）", res_fixed)
    print_summary("本番環境準拠(5分足)：5戦略体制（三角保ち合い追加） ＋ TOPIX連動M4出口", res_prod)

    priority_patterns = {
        "パターンA：現行（5位：最後）": {"dsc": 1, "ma25": 2, "ma5": 3, "rsi": 4, "squeeze": 5},
        "パターンB：2位（暴落DSCの次・押し目より上）": {"dsc": 1, "squeeze": 2, "ma25": 3, "ma5": 4, "rsi": 5},
        "パターンC：1位（全戦略の中で最優先）": {"squeeze": 1, "dsc": 2, "ma25": 3, "ma5": 4, "rsi": 5},
    }

    print("=" * 84)
    print("■ 【優先順位検証(5分足)】三角保ち合い(squeeze)の優先度別パフォーマンス比較（M4出口）")
    print("=" * 84)
    for label, p_map in priority_patterns.items():
        r_cmp = run_portfolio_simulation(
            all_signals=sim_signals_prod,
            pre_panic_by_date=pre_panic_by_date,
            dsc_count_by_date=dsc_count_by_date,
            median_vr_map=median_vr_map,
            priority_map=p_map,
        )
        if r_cmp:
            sq = r_cmp["by_strategy"]["squeeze"]
            print(
                f"{label:<36} | 約定:{r_cmp['executed_count']:>3}回 | 勝率:{r_cmp['win_rate']:>5.1f}% | "
                f"PF:{r_cmp['pf']:>4.2f} | MDD:{r_cmp['max_dd_pct']:>5.1f}% | "
                f"税引前:{r_cmp['final_gross']/10000:>6.1f}万 (内SQUEEZE:{sq['count']:>2}回/{sq['win_rate']:>4.1f}%/{sq['pnl']/10000:>+5.1f}万)"
            )
    print("=" * 84 + "\n")

    save_and_send_chart(res_fixed, res_prod, filename="backtest_prod_5m.png")

if __name__ == "__main__":
    main()

