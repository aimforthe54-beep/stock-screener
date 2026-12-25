# ==============================================================================
# verify_jan_apr_and_5th.py [Part 1 / 4]
# 2025年1〜4月ボツ理由診断 ＆ レンジ相場向け5本目戦略比較（1時間足730d）
# ==============================================================================
import datetime
import io
import logging
import math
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
    "INTRADAY_PERIOD": "730d",
    "INTRADAY_INTERVAL": "1h",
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
    "CHUNK_SIZE": 500,
    "EXACT_TOUCH_FILL_PROB": 0.20,
}

HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"

STRATEGY_PRIORITY = {
    "dsc": 1,
    "ma25": 2,
    "ma5": 3,
    "rsi": 4,
    "r1_bb_rev": 5,
    "r2_brk": 5,
    "r3_bottom": 5,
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
            m4_map[dt.date()] = bool(
                (float(cl.iloc[idx]) > float(m5.iloc[idx]))
                and (float(m5.iloc[idx]) > float(m25.iloc[idx]))
                and (float(cl.iloc[idx]) < float(bb15.iloc[idx]))
            )
    except Exception:
        pass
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
    except Exception:
        return {}
# ==============================================================================
# verify_jan_apr_and_5th.py [Part 2 / 4]
# 1時間足取得・約定シミュレーション（既存4戦略＋5本目候補3種対応）
# ==============================================================================
def fetch_1h_data(codes: list[str]) -> dict[str, pd.DataFrame]:
    intraday_map: dict[str, pd.DataFrame] = {}
    chunk_size = 200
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
        time.sleep(0.5)
    return intraday_map

def simulate_trade_outcome_1h(
    df_daily: pd.DataFrame,
    df_1h: pd.DataFrame | None,
    sig_idx: int,
    strategy: str,
    mode: str,
    c_now: float,
    limit_buy: float,
    sl: float,
    use_m4: bool,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    if df_1h is None or df_1h.empty:
        return None

    n = len(df_daily)
    if sig_idx + 1 >= n:
        return None

    sig_date = df_daily.index[sig_idx].date()
    end_idx = min(sig_idx + BT_CONFIG["MAX_HOLD_DAYS"], n - 1)
    end_date = df_daily.index[end_idx].date()

    mask = (df_1h.index.date > sig_date) & (df_1h.index.date <= end_date)
    sub_m = df_1h.loc[mask]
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
    elif strategy == "r2_brk":
        actual_tp = round_to_tick(actual_entry * 1.04, mode="ceil")
        actual_sl = round_to_tick(min(sl, actual_entry * 0.975), mode="floor")
        trail_trigger = round_to_tick(actual_entry * 1.03, mode="ceil")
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
# verify_jan_apr_and_5th.py [Part 3a]
# 2025年1〜4月ボツ理由診断 ＆ 既存4戦略シグナル抽出
# ==============================================================================
def extract_signals_and_audit(
    code: str,
    name: str,
    df: pd.DataFrame,
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    vol_ratios_by_date: dict[Any, list[float]],
    jan_apr_audit: dict[str, int],
    cutoff_date: datetime.date,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    if len(df) < 100:
        return [], {"r1_bb_rev": [], "r2_brk": [], "r3_bottom": []}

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
    bb_width_q35 = bb_width.rolling(60).quantile(0.35)

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()

    vol_20d = vol.rolling(20).mean()
    vol_spike_3d = vol.rolling(3).max() / vol_20d.replace(0, float("nan"))
    turnover_20d = (close * vol).rolling(20).mean()
    high_20d_prev = high.shift(1).rolling(20).max()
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

    base_signals: list[dict[str, Any]] = []
    extra_signals: dict[str, list[dict[str, Any]]] = {
        "r1_bb_rev": [],
        "r2_brk": [],
        "r3_bottom": [],
    }

    dates = df.index
    n = len(df)
    short_code = code.replace(".T", "")

    for i in range(80, n - 1):
        d_key = dates[i]
        cur_date = d_key.date()
        if cur_date < cutoff_date:
            continue

        is_jan_apr_2025 = datetime.date(2025, 1, 1) <= cur_date <= datetime.date(2025, 4, 30)

        c_now = float(close.iloc[i])
        c_prev = float(close.iloc[i - 1])
        o_now = float(open_p.iloc[i])
        h_now = float(high.iloc[i])
        l_now = float(low.iloc[i])
        l_prev = float(low.iloc[i - 1])
        v_now = float(vol.iloc[i])
        v_20 = float(vol_20d.iloc[i])

        if c_now * 100 > BT_CONFIG["MAX_BUDGET"] or float(turnover_20d.iloc[i]) < BT_CONFIG["MIN_TURNOVER_20D"]:
            continue

        if is_jan_apr_2025:
            jan_apr_audit["total_universe_bars"] += 1

        vol_ratio = v_now / v_20 if v_20 > 0 else 0.0
        vol_ratios_by_date.setdefault(cur_date, []).append(vol_ratio)

        m5 = float(ma5.iloc[i])
        m5_prev = float(ma5.iloc[i - 1])
        m20 = float(ma20.iloc[i])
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
        raw_limit = c_now - (atr * 0.35)
        limit_buy = round_to_tick(min(max(raw_limit, c_now * 0.985), c_now * 0.994), mode="floor")
        tp_limit = round_to_tick(limit_buy * 1.03, mode="ceil")
        tp_direct = round_to_tick(c_now * 1.03, mode="ceil")
        tp_dsc = round_to_tick(c_now * 1.07, mode="ceil")
        tp_brk = round_to_tick(c_now * 1.04, mode="ceil")

        sl_support = float(recent_low_3d.iloc[i]) * 0.997
        sl_direct = round_to_tick(max(min(max(sl_support, c_now - atr * 1.5), c_now * 0.982), c_now * 0.94), mode="floor")
        sl_limit = round_to_tick(max(min(max(sl_support, limit_buy - atr * 1.2), limit_buy * 0.982), limit_buy * 0.945), mode="floor")
        sl_dsc = round_to_tick(min(max(sl_support, c_now * 0.92), c_now * 0.95), mode="floor")
        sl_brk = round_to_tick(max(min(max(sl_support, c_now - atr * 1.5), c_now * 0.975), c_now * 0.945), mode="floor")

        rr_limit = (tp_limit - limit_buy) / max(limit_buy - sl_limit, 0.01)
        rr_direct = (tp_direct - c_now) / max(c_now - sl_direct, 0.01)
        rr_dsc = (tp_dsc - c_now) / max(c_now - sl_dsc, 0.01)
        rr_brk = (tp_brk - c_now) / max(c_now - sl_brk, 0.01)

        candidates: list[tuple[str, str, float, float, float]] = []

        # 1位：DSC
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
        macd_sig_now = float(macd_sig.iloc[i])

        # 中期上昇トレンド判定（2位・3位・4位共通の前提）
        is_mid_uptrend = (m25 > m75) and (m75 > m75_prev)
        if is_jan_apr_2025:
            if not is_mid_uptrend:
                jan_apr_audit["fail_mid_uptrend"] += 1
            else:
                jan_apr_audit["pass_mid_uptrend"] += 1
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
            and is_strong_bull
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

        if candidates:
            candidates.sort(key=lambda x: STRATEGY_PRIORITY[x[0]])
            st_key, mode, lb, sl_p, rr_val = candidates[0]
            if is_jan_apr_2025:
                jan_apr_audit["raw_signal_generated"] += 1
            base_signals.append({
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
        elif is_jan_apr_2025 and is_mid_uptrend:
            jan_apr_audit["fail_trigger_or_rr"] += 1

        # ----------------------------------------------------------------------
        # 5本目戦略候補（既存4戦略が未ヒットのときに評価）
        # ----------------------------------------------------------------------
        if not candidates:
            bb_low_now = float(bb_lower.iloc[i])
            bb_low_prev = float(bb_lower.iloc[i - 1])

            # 候補R1：レンジ下限・BB-2σ反転（指値）
            if (
                no_overheat
                and not is_rpo
                and ma25_slope >= -0.35
                and (l_now <= bb_low_now or l_prev <= bb_low_prev)
                and c_now > bb_low_now
                and r_now <= 40.0
                and c_now > o_now
                and is_rebound
                and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
            ):
                extra_signals["r1_bb_rev"].append({
                    "ticker": code, "code": short_code, "name": name,
                    "strategy": "r1_bb_rev", "signal_date": d_key, "sig_idx": i,
                    "mode": "limit", "c_now": c_now, "limit_buy": limit_buy,
                    "sl": sl_limit, "rr": rr_limit, "vol_ratio": vol_ratio,
                })

            # 候補R2：レンジ上抜け・20日高値ブレイクアウト（成行）
            h20_p = float(high_20d_prev.iloc[i]) if pd.notna(high_20d_prev.iloc[i]) else 9999999.0
            if (
                pd.notna(bb_width_q35.iloc[i])
                and float(bb_width.iloc[i]) <= float(bb_width_q35.iloc[i]) * 1.25
                and c_now > h20_p
                and c_now > m25
                and macd_now > macd_sig_now
                and 50.0 <= r_now <= 68.0
                and vol_ratio >= 1.5
                and is_strong_bull
                and daily_gain < 4.5
                and rr_brk >= 1.30
            ):
                extra_signals["r2_brk"].append({
                    "ticker": code, "code": short_code, "name": name,
                    "strategy": "r2_brk", "signal_date": d_key, "sig_idx": i,
                    "mode": "direct", "c_now": c_now, "limit_buy": limit_buy,
                    "sl": sl_brk, "rr": rr_brk, "vol_ratio": vol_ratio,
                })

            # 候補R3：中期調整からの底打ちMACD陽転＋25MA上抜け押し目（指値）
            if (
                no_overheat
                and m75 <= m75_prev
                and c_now > m25
                and m5 > m25
                and macd_prev <= 0
                and macd_now > 0
                and macd_now > macd_sig_now
                and 45.0 <= r_now <= 60.0
                and c_now > o_now
                and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
            ):
                extra_signals["r3_bottom"].append({
                    "ticker": code, "code": short_code, "name": name,
                    "strategy": "r3_bottom", "signal_date": d_key, "sig_idx": i,
                    "mode": "limit", "c_now": c_now, "limit_buy": limit_buy,
                    "sl": sl_limit, "rr": rr_limit, "vol_ratio": vol_ratio,
                })

    return base_signals, extra_signals
# ==============================================================================
# verify_jan_apr_and_5th.py [Part 4a]
# ポートフォリオ運用シミュレーション（2025年1〜4月単体成績・全体成績同時集計）
# ==============================================================================
def run_portfolio_eval(
    all_signals: list[dict[str, Any]],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    median_vr_map: dict[datetime.date, float],
    target_extra_key: str | None = None,
) -> dict[str, Any]:
    if not all_signals:
        return {}

    filtered_sigs = []
    jan_apr_skipped_by_guard = 0

    for s in all_signals:
        is_jan_apr = datetime.date(2025, 1, 1) <= s["signal_date"].date() <= datetime.date(2025, 4, 30)

        if s["strategy"] == "dsc":
            if dsc_count_by_date.get(s["signal_date"], 0) < BT_CONFIG["PANIC_ALERT_COUNT"]:
                continue
        else:
            if pre_panic_by_date.get(s["signal_date"], 0) >= BT_CONFIG["PRE_PANIC_CRASH_COUNT"]:
                if is_jan_apr and s["strategy"] in ("ma25", "ma5", "rsi"):
                    jan_apr_skipped_by_guard += 1
                continue
        filtered_sigs.append(s)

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

    wins = [t for t in executed_trades if t["gross_pnl"] > 0]
    losses = [t for t in executed_trades if t["gross_pnl"] <= 0]
    win_rate = (len(wins) / len(executed_trades)) * 100 if executed_trades else 0.0
    gp = sum(t["gross_pnl"] for t in wins)
    gl = abs(sum(t["gross_pnl"] for t in losses))
    pf = (gp / gl) if gl > 0 else 99.9

    ja_trades = [
        t for t in executed_trades
        if datetime.date(2025, 1, 1) <= t["entry_date"].date() <= datetime.date(2025, 4, 30)
    ]
    ja_wins = [t for t in ja_trades if t["gross_pnl"] > 0]
    ja_losses = [t for t in ja_trades if t["gross_pnl"] <= 0]
    ja_wr = (len(ja_wins) / len(ja_trades)) * 100 if ja_trades else 0.0
    ja_gp = sum(t["gross_pnl"] for t in ja_wins)
    ja_gl = abs(sum(t["gross_pnl"] for t in ja_losses))
    ja_pf = (ja_gp / ja_gl) if ja_gl > 0 else 99.9
    ja_pnl = sum(t["gross_pnl"] for t in ja_trades)

    ex_count, ex_wr, ex_pf, ex_pnl = 0, 0.0, 0.0, 0.0
    if target_extra_key:
        ex_trades = [t for t in executed_trades if t["strategy"] == target_extra_key]
        ex_wins = [t for t in ex_trades if t["gross_pnl"] > 0]
        ex_losses = [t for t in ex_trades if t["gross_pnl"] <= 0]
        ex_count = len(ex_trades)
        ex_wr = (len(ex_wins) / ex_count) * 100 if ex_count else 0.0
        egp = sum(t["gross_pnl"] for t in ex_wins)
        egl = abs(sum(t["gross_pnl"] for t in ex_losses))
        ex_pf = (egp / egl) if egl > 0 else 99.9
        ex_pnl = sum(t["gross_pnl"] for t in ex_trades)

    return {
        "total_count": len(executed_trades),
        "win_rate": win_rate,
        "pf": pf,
        "max_dd": max_dd_pct,
        "final_gross": cash,
        "ja_count": len(ja_trades),
        "ja_wr": ja_wr,
        "ja_pf": ja_pf,
        "ja_pnl": ja_pnl,
        "jan_apr_skipped_by_guard": jan_apr_skipped_by_guard,
        "ex_count": ex_count,
        "ex_wr": ex_wr,
        "ex_pf": ex_pf,
        "ex_pnl": ex_pnl,
    }

# ==============================================================================
# verify_jan_apr_and_5th.py [Part 4b]
# メイン実行・2025年1〜4月診断レポート＆5本目戦略比較テーブル出力
# ==============================================================================
def main() -> None:
    print("1. 東証プライム銘柄一覧とTOPIX(1306.T)地合いマップを取得中...")
    tickers = get_prime_tickers()
    if not tickers:
        print("銘柄一覧を取得できませんでした。")
        return
    topix_m4_map = build_topix_m4_map()
    codes = list(tickers.keys())
    print(f"対象銘柄数: {len(codes)}銘柄")

    print("2. 日足データ(3y)取得と2025年1〜4月ボツ理由監査・シグナル抽出中...")
    daily_map: dict[str, pd.DataFrame] = {}
    pre_panic_by_date: dict[Any, int] = {}
    dsc_count_by_date: dict[Any, int] = {}
    vol_ratios_by_date: dict[Any, list[float]] = {}

    jan_apr_audit = {
        "total_universe_bars": 0,
        "fail_mid_uptrend": 0,
        "pass_mid_uptrend": 0,
        "fail_trigger_or_rr": 0,
        "raw_signal_generated": 0,
    }

    base_raw: list[dict[str, Any]] = []
    extra_raw: dict[str, list[dict[str, Any]]] = {
        "r1_bb_rev": [],
        "r2_brk": [],
        "r3_bottom": [],
    }

    cutoff_date = datetime.date.today() - datetime.timedelta(days=730)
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
                        b_sigs, e_sigs = extract_signals_and_audit(
                            code=code,
                            name=tickers[code],
                            df=df_d,
                            pre_panic_by_date=pre_panic_by_date,
                            dsc_count_by_date=dsc_count_by_date,
                            vol_ratios_by_date=vol_ratios_by_date,
                            jan_apr_audit=jan_apr_audit,
                            cutoff_date=cutoff_date,
                        )
                        base_raw.extend(b_sigs)
                        for k in extra_raw:
                            extra_raw[k].extend(e_sigs[k])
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

    all_sig_codes = sorted(list(
        {s["ticker"] for s in base_raw}
        | {s["ticker"] for k in extra_raw for s in extra_raw[k]}
    ))
    print(f"3. シグナル発生 {len(all_sig_codes)}銘柄の1時間足(730d)データを取得中...")
    intraday_map = fetch_1h_data(all_sig_codes)

    print("4. 1時間足による約定・出口シミュレーション実行中...")
    rng = np.random.default_rng(42)

    def sim_list(sig_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out_list = []
        for s in sig_list:
            df_d = daily_map.get(s["ticker"])
            df_1h = intraday_map.get(s["ticker"])
            if df_d is None or df_1h is None:
                continue
            is_m4 = topix_m4_map.get(s["signal_date"].date(), False)
            res = simulate_trade_outcome_1h(
                df_daily=df_d,
                df_1h=df_1h,
                sig_idx=s["sig_idx"],
                strategy=s["strategy"],
                mode=s["mode"],
                c_now=s["c_now"],
                limit_buy=s["limit_buy"],
                sl=s["sl"],
                use_m4=is_m4,
                rng=rng,
            )
            if res is not None:
                out_list.append({**s, **res})
        return out_list

    base_sim = sim_list(base_raw)
    extra_sim = {k: sim_list(extra_raw[k]) for k in extra_raw}

    res_base = run_portfolio_eval(base_sim, pre_panic_by_date, dsc_count_by_date, median_vr_map, None)
    res_r1 = run_portfolio_eval(base_sim + extra_sim["r1_bb_rev"], pre_panic_by_date, dsc_count_by_date, median_vr_map, "r1_bb_rev")
    res_r2 = run_portfolio_eval(base_sim + extra_sim["r2_brk"], pre_panic_by_date, dsc_count_by_date, median_vr_map, "r2_brk")
    res_r3 = run_portfolio_eval(base_sim + extra_sim["r3_bottom"], pre_panic_by_date, dsc_count_by_date, median_vr_map, "r3_bottom")

    tot = max(jan_apr_audit["total_universe_bars"], 1)
    f_mid = jan_apr_audit["fail_mid_uptrend"]
    p_mid = jan_apr_audit["pass_mid_uptrend"]
    f_trg = jan_apr_audit["fail_trigger_or_rr"]
    r_gen = jan_apr_audit["raw_signal_generated"]
    s_grd = res_base.get("jan_apr_skipped_by_guard", 0)
    ja_exec = res_base.get("ja_count", 0)

    print("\n" + "=" * 95)
    print("■ 【分析1】2025年1月1日〜4月30日 約定減少のボツ理由ファネル内訳")
    print("=" * 95)
    print(f"  ・流動性・単元予算クリア延べ銘柄日数         : {tot:>7,}件 (100.0%)")
    print(f"  ├─ ① 中期上昇トレンド外(MA25≦MA75等)で除外   : {f_mid:>7,}件 ({f_mid/tot*100:>5.1f}%)")
    print(f"  └─ 中期上昇トレンド通過                      : {p_mid:>7,}件 ({p_mid/tot*100:>5.1f}%)")
    print(f"       ├─ ② 押し目・反転条件 / RR不足で除外    : {f_trg:>7,}件 ({f_trg/tot*100:>5.1f}%)")
    print(f"       └─ ③ 既存4戦略の素シグナル発生          : {r_gen:>7,}件 ({r_gen/tot*100:>5.2f}%)")
    print(f"            ├─ 急落予兆アラート(15件以上)で回避: {s_grd:>7,}件")
    print(f"            └─ 実約定に至ったトレード数        : {ja_exec:>7,}件")
    print("=" * 95)

    print("\n" + "=" * 115)
    print("■ 【分析2】レンジ・調整相場向け「5本目の戦略」追加比較（730日 1時間足）")
    print("=" * 115)
    header = (
        f"  {'戦略構成パターン':<32} | {'25/1-4約定':>8} | {'1-4月勝率':>7} | {'1-4月PF':>7} | {'1-4月損益':>8} || "
        f"{'全体約定':>7} | {'全体勝率':>7} | {'全体PF':>6} | {'最大DD':>6} | {'最終資産':>8}"
    )
    print(header)
    print("  " + "-" * 111)

    rows = [
        ("0. 現行4戦略のみ（ベース）", res_base),
        ("1. +R1: レンジ下限BB-2σ反転(指値)", res_r1),
        ("2. +R2: レンジ上抜け20日高値ブレイク(成行)", res_r2),
        ("3. +R3: 中期調整底打ちMACD陽転(指値)", res_r3),
    ]
    for label, r in rows:
        if not r:
            continue
        print(
            f"  {label:<32} | {r['ja_count']:>6}回 | {r['ja_wr']:>6.1f}% | {r['ja_pf']:>7.2f} | {r['ja_pnl']/10000:>+7.1f}万 || "
            f"{r['total_count']:>5}回 | {r['win_rate']:>6.1f}% | {r['pf']:>6.2f} | {r['max_dd']:>5.1f}% | {r['final_gross']/10000:>7.1f}万"
        )

    print("\n  【参考：追加した5本目戦略「単体」の730日パフォーマンス】")
    for label, r in [
        ("R1: レンジ下限BB-2σ反転(指値)", res_r1),
        ("R2: レンジ上抜け20日高値ブレイク(成行)", res_r2),
        ("R3: 中期調整底打ちMACD陽転(指値)", res_r3),
    ]:
        if not r:
            continue
        print(
            f"  - {label:<34}：単体約定 {r['ex_count']:>4}回 / 勝率 {r['ex_wr']:>5.1f}% / PF {r['ex_pf']:>5.2f} / 損益 {r['ex_pnl']/10000:>+7.1f}万"
        )
    print("=" * 115)

if __name__ == "__main__":
    main()
