# ==============================================================================
# backtest_exit_breakdown.py [Part 1 / 7]
# 確定版（Plan3）の全戦略別・月別推移・勝率・損益・PF詳細分析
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
    "INTRADAY_PERIOD": "730d",
    "INTRADAY_INTERVAL": "1h",
    "LOOKBACK_DAYS": 730,
    "INTRADAY_CHUNK": 200,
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
    "CHUNK_SIZE": 500,
    "EXACT_TOUCH_FILL_PROB": 0.20,
}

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
# ==============================================================================
# backtest_exit_breakdown.py [Part 2 / 7]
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
                m4_map[dt.date()] = bool(
                    (float(cl.iloc[idx]) > float(m5.iloc[idx]))
                    and (float(m5.iloc[idx]) > float(m25.iloc[idx]))
                    and (float(cl.iloc[idx]) < float(bb15.iloc[idx]))
                )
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
            (
                a["href"] if a["href"].startswith("http") else JPX_BASE + a["href"]
                for a in soup.find_all("a", href=True)
                if "data_j" in a["href"] and a["href"].endswith((".xls", ".xlsx"))
            ),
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
                    df_m = normalize_ohlcv_df(data[code] if is_multi else data)
                    if df_m is not None and not df_m.empty:
                        df_m.index = (
                            df_m.index.tz_localize("UTC").tz_convert("Asia/Tokyo")
                            if df_m.index.tz is None
                            else df_m.index.tz_convert("Asia/Tokyo")
                        )
                        intraday_map[code] = df_m
                except Exception:
                    continue
        except Exception:
            continue
        time.sleep(0.5)
    return intraday_map
# ==============================================================================
# backtest_exit_breakdown.py [Part 3 / 7]
# 約定・出口シミュレーション（詳細な決済理由ラベル付き）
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
    exit_reason = "10日期限"
    trailing_active, guard_triggered = False, False
    peak_high = actual_entry

    for bar_idx, (ts, bar) in enumerate(after_entry.iterrows()):
        b_open, b_high, b_low, b_close = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"])
        cur_d = ts.date()
        peak_high = max(peak_high, b_high)

        if ts > entry_time:
            if b_open <= actual_sl:
                exit_price, exit_date = b_open, pd.Timestamp(cur_d)
                exit_reason = "追従利確" if trailing_active else ("建値ガード" if guard_triggered else "損切り(逆指値)")
                break
            if not use_m4 and b_open >= actual_tp:
                exit_price, exit_date, exit_reason = b_open, pd.Timestamp(cur_d), "固定指値利確"
                break

        if b_low <= actual_sl:
            exit_price, exit_date = actual_sl, pd.Timestamp(cur_d)
            exit_reason = "追従利確" if trailing_active else ("建値ガード" if guard_triggered else "損切り(逆指値)")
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
                    exit_price, exit_date, exit_reason = actual_sl, pd.Timestamp(cur_d), "追従利確"
                    break

            is_last = (bar_idx == len(after_entry) - 1) or (after_entry.index[bar_idx + 1].date() != cur_d)
            if day5_date is not None and cur_d == day5_date and is_last and b_close < cut5_price:
                exit_price, exit_date, exit_reason = b_close, pd.Timestamp(cur_d), "5日撤退"
                break
        elif b_high >= actual_tp:
            exit_price, exit_date, exit_reason = actual_tp, pd.Timestamp(cur_d), "固定指値利確"
            break

    if exit_price is None:
        exit_price = float(after_entry.iloc[-1]["Close"])
        exit_date = pd.Timestamp(after_entry.index[-1].date())
        exit_reason = "10日期限"

    ret_pct = ((exit_price - actual_entry) / actual_entry) * 100.0
    return {
        "entry_date": pd.Timestamp(entry_time.date()),
        "exit_date": exit_date,
        "entry_price": actual_entry,
        "ret_pct": ret_pct,
        "exit_reason": exit_reason,
    }
# ==============================================================================
# backtest_exit_breakdown.py [Part 4 / 7]
# 5戦略シグナル抽出（前半：指標計算〜市場集計）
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
# ==============================================================================
# backtest_exit_breakdown.py [Part 5 / 7]
# 5戦略シグナル抽出（後半：各戦略エントリー判定）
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
            dsc_vol_ok
            and is_rpo
            and l_now <= float(bb_lower.iloc[i])
            and float(vol_spike_3d.iloc[i]) >= 1.8
            and is_rebound
            and ma25_slope <= -0.5
            and kairi_25 <= -15.0
        )
        if is_dsc_hit:
            dsc_count_by_date[d_key] = dsc_count_by_date.get(d_key, 0) + 1

        if unit_cost > base_budget or t_20 < base_budget * BT_CONFIG["MIN_TURNOVER_MULT"]:
            continue

        atr = float(atr14.iloc[i])
        limit_buy = round_to_tick(min(max(c_now - (atr * 0.35), c_now * 0.985), c_now * 0.994), mode="floor")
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
        if is_dsc_hit:
            candidates.append(("dsc", "direct", c_now, sl_dsc, rr_dsc))

        daily_gain = ((c_now - c_prev) / c_prev) * 100 if c_prev > 0 else 0.0
        kairi_5 = ((c_now - m5) / m5) * 100 if m5 > 0 else 99.0
        kairi_5_prev = ((c_prev - m5_prev) / m5_prev) * 100 if m5_prev > 0 else 99.0
        no_overheat = (daily_gain < BT_CONFIG["MAX_DAILY_GAIN"]) and (kairi_5 < BT_CONFIG["MAX_KAIRI_5MA"])
        r_now = float(rsi.iloc[i]) if pd.notna(rsi.iloc[i]) else 50.0
        r_prev = float(rsi.iloc[i - 1]) if pd.notna(rsi.iloc[i - 1]) else 50.0
        macd_now, macd_prev = float(macd.iloc[i]), float(macd.iloc[i - 1])
        had_recent_gc = (m5 > m25) and any(float(ma5.iloc[i - d]) <= float(ma25.iloc[i - d]) for d in range(1, 13))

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

        if (
            c_now > m25 > m75
            and m25 > m25_prev
            and m75 > m75_prev
            and r_now > 42.0
            and c_now > o_now
            and c_now > c_prev
            and is_rebound
            and min(kairi_5, kairi_5_prev) <= -3.0
            and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
        ):
            candidates.append(("ma5", "limit", limit_buy, sl_limit, rr_limit))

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

        for st_key, mode, lb, sl_p, rr_val in candidates:
            raw_signals.append(
                {
                    "ticker": code,
                    "code": short_code,
                    "name": name,
                    "sector": sector,
                    "strategy": st_key,
                    "signal_date": d_key,
                    "sig_idx": i,
                    "mode": mode,
                    "c_now": c_now,
                    "limit_buy": lb,
                    "sl": sl_p,
                    "rr": rr_val,
                    "vol_ratio": vol_ratio,
                }
            )

    return raw_signals
# ==============================================================================
# backtest_exit_breakdown.py [Part 6 / 7]
# ポートフォリオシミュレーション＆合算月別・戦略別サマリー出力
# ==============================================================================
def run_portfolio_and_get_trades(
    all_signals: list[dict[str, Any]],
    universe_count_by_date: dict[Any, int],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    median_vr_map: dict[datetime.date, float],
) -> list[dict[str, Any]]:
    best_per_ticker_day: dict[tuple[str, Any], dict[str, Any]] = {}
    for s in all_signals:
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
        return []

    sorted_sigs = sorted(filtered, key=lambda x: (x["entry_date"], PRIO_5[x["strategy"]], -x["vol_ratio"]))
    exit_dates = {s["exit_date"] for s in sorted_sigs}
    all_dates = sorted(list({s["entry_date"] for s in sorted_sigs} | exit_dates))
    sigs_by_entry: dict[Any, list[dict[str, Any]]] = {}
    for s in sorted_sigs:
        sigs_by_entry.setdefault(s["entry_date"], []).append(s)

    cash = float(BT_CONFIG["INITIAL_CAPITAL"])
    base_max_pos = BT_CONFIG["MAX_POSITIONS"]
    active_positions: list[dict[str, Any]] = []
    executed_trades: list[dict[str, Any]] = []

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
        if current_date in sigs_by_entry:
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

    for pos in active_positions:
        gross_pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
        cash += pos["invested"] + gross_pnl
        executed_trades.append({**pos, "gross_pnl": gross_pnl})

    return executed_trades


def calc_pf_and_metrics(trades: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {
            "count": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "gross_profit": 0.0,
            "gross_loss": 0.0,
            "net_pnl": 0.0,
            "pf": 0.0,
            "avg_ret": 0.0,
        }
    wins = [t for t in trades if t["gross_pnl"] > 0]
    losses = [t for t in trades if t["gross_pnl"] <= 0]
    gp = sum(t["gross_pnl"] for t in wins)
    gl = abs(sum(t["gross_pnl"] for t in losses))
    net_pnl = gp - gl
    pf = (gp / gl) if gl > 0 else (99.99 if gp > 0 else 0.0)
    return {
        "count": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": (len(wins) / n) * 100.0,
        "gross_profit": gp,
        "gross_loss": gl,
        "net_pnl": net_pnl,
        "pf": pf,
        "avg_ret": sum(t["ret_pct"] for t in trades) / n,
    }


def print_monthly_and_strategy_report(trades: list[dict[str, Any]]) -> None:
    if not trades:
        print("約定トレードが0件でした。")
        return

    all_months = sorted({t["exit_date"].strftime("%Y-%m") for t in trades})

    print("\n" + "=" * 100)
    print("■ 【全戦略合算】月別推移（取引数・勝率・総利益・総損失・純損益・月間PF・累計資産）")
    print("=" * 100)
    header = (
        f"  {'年月':<8} | {'回数':>4} | {'勝率':>6} | {'総利益':>9} | {'総損失':>9} | "
        f"{'月間損益':>9} | {'月間PF':>6} | {'累計資産(税前)':>12}"
    )
    print(header)
    print("  " + "-" * (len(header) + 6))

    cum_equity = float(BT_CONFIG["INITIAL_CAPITAL"])
    for ym in all_months:
        m_trades = [t for t in trades if t["exit_date"].strftime("%Y-%m") == ym]
        m = calc_pf_and_metrics(m_trades)
        cum_equity += m["net_pnl"]
        pf_str = "  INF " if m["gross_loss"] == 0 and m["gross_profit"] > 0 else f"{m['pf']:>6.2f}"
        print(
            f"  {ym:<8} | {m['count']:>3}回 | {m['win_rate']:>5.1f}% | "
            f"{m['gross_profit']/10000:>+8.1f}万 | {-m['gross_loss']/10000:>+8.1f}万 | "
            f"{m['net_pnl']/10000:>+8.1f}万 | {pf_str} | {cum_equity/10000:>10.1f}万円"
        )

    tot = calc_pf_and_metrics(trades)
    print("  " + "-" * (len(header) + 6))
    print(
        f"  {'全期間合計':<7} | {tot['count']:>3}回 | {tot['win_rate']:>5.1f}% | "
        f"{tot['gross_profit']/10000:>+8.1f}万 | {-tot['gross_loss']/10000:>+8.1f}万 | "
        f"{tot['net_pnl']/10000:>+8.1f}万 | {tot['pf']:>6.2f} | {cum_equity/10000:>10.1f}万円"
    )

    print("\n" + "=" * 100)
    print("■ 【戦略別（1〜5位）全期間サマリー】")
    print("=" * 100)
    s_header = (
        f"  {'戦略名':<24} | {'回数':>4} | {'勝敗':>7} | {'勝率':>6} | "
        f"{'総利益':>9} | {'総損失':>9} | {'純損益':>9} | {'PF':>6} | {'平均損益率':>8}"
    )
    print(s_header)
    print("  " + "-" * (len(s_header) + 6))

    for k in KEYS_5:
        st_trades = [t for t in trades if t["strategy"] == k]
        m = calc_pf_and_metrics(st_trades)
        wl_str = f"{m['wins']}勝{m['losses']}敗"
        pf_str = "  INF " if m["gross_loss"] == 0 and m["gross_profit"] > 0 else f"{m['pf']:>6.2f}"
        print(
            f"  {STRATEGY_LABELS_5[k]:<24} | {m['count']:>3}回 | {wl_str:>7} | {m['win_rate']:>5.1f}% | "
            f"{m['gross_profit']/10000:>+8.1f}万 | {-m['gross_loss']/10000:>+8.1f}万 | "
            f"{m['net_pnl']/10000:>+8.1f}万 | {pf_str} | {m['avg_ret']:>+7.2f}%"
        )
# ==============================================================================
# backtest_exit_breakdown.py [Part 7 / 7]
# 戦略別の月別詳細テーブル＆メイン実行処理
# ==============================================================================
def print_per_strategy_monthly(trades: list[dict[str, Any]]) -> None:
    all_months = sorted({t["exit_date"].strftime("%Y-%m") for t in trades})

    for k in KEYS_5:
        st_trades = [t for t in trades if t["strategy"] == k]
        print("\n" + "=" * 92)
        print(f"■ 【{STRATEGY_LABELS_5[k]}】月別推移（全{len(st_trades)}回）")
        print("=" * 92)
        if not st_trades:
            print("  ・約定なし")
            continue

        header = (
            f"  {'年月':<8} | {'回数':>4} | {'勝率':>6} | {'総利益':>8} | "
            f"{'総損失':>8} | {'月間損益':>8} | {'月間PF':>6} | {'累計損益':>9}"
        )
        print(header)
        print("  " + "-" * (len(header) + 6))

        cum_pnl = 0.0
        for ym in all_months:
            m_trades = [t for t in st_trades if t["exit_date"].strftime("%Y-%m") == ym]
            if not m_trades:
                continue
            m = calc_pf_and_metrics(m_trades)
            cum_pnl += m["net_pnl"]
            pf_str = "  INF " if m["gross_loss"] == 0 and m["gross_profit"] > 0 else f"{m['pf']:>6.2f}"
            print(
                f"  {ym:<8} | {m['count']:>3}回 | {m['win_rate']:>5.1f}% | "
                f"{m['gross_profit']/10000:>+7.1f}万 | {-m['gross_loss']/10000:>+7.1f}万 | "
                f"{m['net_pnl']/10000:>+7.1f}万 | {pf_str} | {cum_pnl/10000:>+8.1f}万"
            )


def main() -> None:
    t0 = time.time()
    print(f"[{BT_CONFIG['INTRADAY_INTERVAL']} ({BT_CONFIG['INTRADAY_PERIOD']})] TOPIX連動マップ・東証プライム銘柄を取得中...")
    m4_map = build_topix_m4_map()
    tickers = get_prime_tickers()
    if not tickers:
        print("銘柄取得に失敗しました。")
        return

    codes = list(tickers.keys())
    print(f"日足データ取得中（全{len(codes)}銘柄）...")
    daily_map: dict[str, pd.DataFrame] = {}
    chunk_size = BT_CONFIG["CHUNK_SIZE"]
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        try:
            data = yf.download(chunk, period=BT_CONFIG["DAILY_PERIOD"], group_by="ticker", threads=True, progress=False)
            if data is None or data.empty:
                continue
            is_multi = isinstance(data.columns, pd.MultiIndex)
            for code in chunk:
                df_d = normalize_ohlcv_df(data[code] if is_multi else data)
                if df_d is not None and len(df_d) >= 100:
                    daily_map[code] = df_d
        except Exception:
            continue

    cutoff_date = (datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))) - datetime.timedelta(days=BT_CONFIG["LOOKBACK_DAYS"])).date()
    universe_count_by_date: dict[Any, int] = {}
    pre_panic_by_date: dict[Any, int] = {}
    dsc_count_by_date: dict[Any, int] = {}
    sector_atr_list_by_date: dict[tuple[Any, str], list[float]] = {}
    vol_ratios_by_date: dict[Any, list[float]] = {}
    raw_cands: list[dict[str, Any]] = []

    for code, df_d in daily_map.items():
        name, sector = tickers[code]
        raw_cands.extend(
            extract_raw_candidates(
                code, name, sector, df_d,
                universe_count_by_date, pre_panic_by_date, dsc_count_by_date,
                sector_atr_list_by_date, vol_ratios_by_date, cutoff_date,
            )
        )

    target_codes = sorted({c["ticker"] for c in raw_cands})
    print(f"シグナル候補抽出完了: {len(raw_cands)}件（対象 {len(target_codes)}銘柄）→ 1時間足データ取得中...")
    intraday_map = fetch_intraday_data(target_codes)

    sector_atr_avg_map = {k: float(np.mean(v)) for k, v in sector_atr_list_by_date.items() if v}
    median_vr_map = {d: float(np.median(v)) for d, v in vol_ratios_by_date.items() if v}

    rng = np.random.default_rng(42)
    resolved_signals: list[dict[str, Any]] = []
    for c in raw_cands:
        sig_dt = c["signal_date"]
        use_m4 = m4_map.get(sig_dt.date(), False)
        sec_atr = sector_atr_avg_map.get((sig_dt, c["sector"]), 2.5)
        outcome = simulate_trade_outcome_intraday(
            daily_map[c["ticker"]], intraday_map.get(c["ticker"]),
            c["sig_idx"], c["strategy"], c["mode"], c["c_now"],
            c["limit_buy"], c["sl"], use_m4, sec_atr, rng,
        )
        if outcome is not None:
            resolved_signals.append({**c, **outcome})

    trades = run_portfolio_and_get_trades(
        resolved_signals, universe_count_by_date,
        pre_panic_by_date, dsc_count_by_date, median_vr_map,
    )
    print_monthly_and_strategy_report(trades)
    print_per_strategy_monthly(trades)
    print(f"\n完了（実行時間: {time.time() - t0:.1f}秒）")


if __name__ == "__main__":
    main()
