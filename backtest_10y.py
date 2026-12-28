# ==============================================================================
# backtest_corr_dsc.py [Part 1 / 12]
# 値動き相関(60日相関>=0.60)による自動関連銘柄DSC 4パターン比較検証（1時間足730日）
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
    "TIMEFRAME_MODE": "1h",                  # 730日・1時間足で検証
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
    "CORR_WINDOW": 60,                       # 相関計算期間（直近60営業日）
    "CORR_MIN": 0.60,                        # 関連銘柄とみなす相関係数（0.60以上）
    "DSC_BE_TRIG_MULT": 1.030,               # 確定版建値ガード：+3.0%到達
    "DSC_BE_LOCK_MULT": 1.002,               # 確定版建値ガード：+0.2%ロック
    "MAX_HOLD_DAYS": 10,
    "TAX_RATE": 0.20315,
    "CHUNK_SIZE": 500,
    "EXACT_TOUCH_FILL_PROB": 0.20,
    "INTRADAY_PERIOD": "730d",
    "INTRADAY_INTERVAL": "1h",
    "LOOKBACK_DAYS": 730,
    "INTRADAY_CHUNK": 200,
    "TF_LABEL": "1H (730d)",
    "OUT_PNG": "backtest_corr_dsc_1h.png",
}

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"

KEYS_5 = ("dsc", "ma25", "ma5", "rsi", "squeeze")
STRATEGY_PRIORITY = {"dsc": 1, "ma25": 2, "ma5": 3, "rsi": 4, "squeeze": 5}
STRATEGY_LABELS = {
    "dsc": "1位:ディープセリクラ(成行)",
    "ma25": "2位:新MA25押し目(指値)",
    "ma5": "3位:MA5乖離押し目(指値)",
    "rsi": "4位:RSI押し目(成行)",
    "squeeze": "5位:三角保ち合い(逆指値)",
}

CORR_KEYS = ("BASE", "CORR15_2", "CORR12_2", "CORR12_3")
CORR_DSC_CONFIGS: dict[str, dict[str, Any]] = {
    "BASE":     {"kairi": -15.0, "min_peers": 999, "label": "BASE（現行: 全市場1.0%・乖離-15%のみ）",       "short": "BASE: Market>=1.0% (-15%)"},
    "CORR15_2": {"kairi": -15.0, "min_peers": 2,   "label": "関連2社案（相関0.60以上 2社同時・乖離-15%）",  "short": "Plan1: Corr>=0.6 2+ (-15%)"},
    "CORR12_2": {"kairi": -12.0, "min_peers": 2,   "label": "関連2社緩和案（相関0.60以上 2社同時・乖離-12%）","short": "Plan2: Corr>=0.6 2+ (-12%)"},
    "CORR12_3": {"kairi": -12.0, "min_peers": 3,   "label": "関連3社緩和案（相関0.60以上 3社同時・乖離-12%）","short": "Plan3: Corr>=0.6 3+ (-12%)"},
}
# ==============================================================================
# backtest_corr_dsc.py [Part 2 / 12]
# Tick丸め・地合い判定・データ正規化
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

    return {"is_restricted": is_restricted, "max_slots": max_slots}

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
# ==============================================================================
# backtest_corr_dsc.py [Part 3 / 12]
# TOPIX判定マップ・東証プライム銘柄(業種付き)・日中足データ取得
# ==============================================================================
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
            m4_map[dt.date()] = bool((c_v > m5_v) and (m5_v > m25_v) and (c_v < bb_v))
    except Exception as e:
        print(f"[Warn] TOPIX(1306.T)の判定マップ作成失敗: {e}")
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
        return tickers
    except Exception as e:
        print(f"[Error] 銘柄取得失敗: {e}")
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
# ==============================================================================
# backtest_corr_dsc.py [Part 4 / 12]
# 約定・出口シミュレーション前半（確定版DSC建値ガード +3.0%->+0.2% 適用）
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
    use_m4: bool,
    rng: np.random.Generator,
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
            max_stop_open = round_to_tick(limit_buy * 1.01, mode="floor")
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

    be_trigger = round_to_tick(actual_entry * BT_CONFIG["DSC_BE_TRIG_MULT"], mode="ceil")
    be_stop = round_to_tick(actual_entry * BT_CONFIG["DSC_BE_LOCK_MULT"], mode="ceil")
    cut5_price = round_to_tick(actual_entry * 1.005, mode="ceil")

    after_entry = sub_m.loc[sub_m.index >= entry_time]
    hold_dates = sorted(list({ts.date() for ts in after_entry.index}))
    day5_date = hold_dates[4] if len(hold_dates) >= 5 else None

    exit_price = None
    exit_date = None
    exit_reason = "期限"
    trailing_active = False
    guard_triggered = False
    peak_high = actual_entry
    min_low = actual_entry

# ==============================================================================
# backtest_corr_dsc.py [Part 5 / 12]
# 約定・出口シミュレーション後半＆シグナル抽出（乖離-12%緩和判定付き）
# ==============================================================================
    for bar_idx, (ts, bar) in enumerate(after_entry.iterrows()):
        b_open = float(bar["Open"])
        b_high = float(bar["High"])
        b_low = float(bar["Low"])
        b_close = float(bar["Close"])
        cur_d = ts.date()

        peak_high = max(peak_high, b_high)
        min_low = min(min_low, b_low)

        if ts > entry_time:
            if b_open <= actual_sl:
                exit_price, exit_date = b_open, pd.Timestamp(cur_d)
                exit_reason = "利益ロック/追従(寄)" if (trailing_active or guard_triggered) else "損切(寄)"
                break
            if not use_m4 and b_open >= actual_tp:
                exit_price, exit_date, exit_reason = b_open, pd.Timestamp(cur_d), "利確(寄)"
                break

        if b_low <= actual_sl:
            exit_price, exit_date = actual_sl, pd.Timestamp(cur_d)
            if trailing_active:
                exit_reason = "追従利確"
            elif guard_triggered:
                exit_reason = "建値ガード"
            else:
                exit_reason = "損切り"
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

            is_last_bar_of_day = (
                bar_idx == len(after_entry) - 1
                or after_entry.index[bar_idx + 1].date() != cur_d
            )
            if day5_date is not None and cur_d == day5_date and is_last_bar_of_day:
                if b_close < cut5_price:
                    exit_price, exit_date, exit_reason = b_close, pd.Timestamp(cur_d), "5日撤退"
                    break
        else:
            if b_high >= actual_tp:
                exit_price, exit_date, exit_reason = actual_tp, pd.Timestamp(cur_d), "指値利確"
                break

    if exit_price is None:
        last_bar = after_entry.iloc[-1]
        exit_price = float(last_bar["Close"])
        exit_date = pd.Timestamp(after_entry.index[-1].date())
        exit_reason = "10日期限"

    ret_pct = ((exit_price - actual_entry) / actual_entry) * 100
    mfe_pct = ((peak_high - actual_entry) / actual_entry) * 100
    mae_pct = ((min_low - actual_entry) / actual_entry) * 100
    return {
        "entry_date": pd.Timestamp(entry_time.date()),
        "exit_date": exit_date,
        "entry_price": actual_entry,
        "ret_pct": ret_pct,
        "mfe_pct": mfe_pct,
        "mae_pct": mae_pct,
        "exit_reason": exit_reason,
        "guard_triggered": guard_triggered,
    }

def extract_raw_candidates(
    code: str,
    name: str,
    sector: str,
    df: pd.DataFrame,
    universe_count_by_date: dict[Any, int],
    pre_panic_by_date: dict[Any, int],
    dsc15_tickers_by_date: dict[Any, set[str]],
    dsc12_tickers_by_date: dict[Any, set[str]],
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

# ==============================================================================
# backtest_corr_dsc.py [Part 6 / 12]
# シグナル抽出中盤（乖離-15%と-12%のDSC候補銘柄集合を日次記録）
# ==============================================================================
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
    base_budget = BT_CONFIG["MAX_BUDGET"]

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
        t_20 = float(turnover_20d.iloc[i])

        if c_now <= 0 or t_20 < BT_CONFIG["UNIVERSE_MIN_TURNOVER_20D"]:
            continue

        universe_count_by_date[d_key] = universe_count_by_date.get(d_key, 0) + 1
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

        unit_cost = c_now * 100
        est_shares = max(100, math.floor(base_budget / unit_cost) * 100) if unit_cost <= base_budget else 100
        dsc_vol_ok = v_20 >= (est_shares * BT_CONFIG["DSC_MIN_VOL_MULT"])

        if is_rpo and kairi_25 <= -7.0 and dsc_vol_ok:
            pre_panic_by_date[d_key] = pre_panic_by_date.get(d_key, 0) + 1

        is_dsc_base = (
            dsc_vol_ok and is_rpo and l_now <= float(bb_lower.iloc[i])
            and float(vol_spike_3d.iloc[i]) >= 1.8 and is_rebound
            and ma25_slope <= -0.5
        )
        is_dsc_15 = is_dsc_base and (kairi_25 <= -15.0)
        is_dsc_12 = is_dsc_base and (kairi_25 <= -12.0)

        if is_dsc_15:
            dsc15_tickers_by_date.setdefault(d_key, set()).add(code)
        if is_dsc_12:
            dsc12_tickers_by_date.setdefault(d_key, set()).add(code)

        if unit_cost > base_budget or t_20 < base_budget * BT_CONFIG["MIN_TURNOVER_MULT"]:
            continue

# ==============================================================================
# backtest_corr_dsc.py [Part 7 / 12]
# シグナル抽出後半（乖離-12%緩和シグナルの保持・1位〜5位条件）
# ==============================================================================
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
        if is_dsc_12:
            candidates.append(("dsc", "direct", c_now, sl_dsc, rr_dsc))

        daily_gain = ((c_now - c_prev) / c_prev) * 100 if c_prev > 0 else 0.0
        kairi_5 = ((c_now - m5) / m5) * 100 if m5 > 0 else 99.0
        kairi_5_prev = ((c_prev - m5_prev) / m5_prev) * 100 if m5_prev > 0 else 99.0
        no_overheat = (daily_gain < BT_CONFIG["MAX_DAILY_GAIN"]) and (kairi_5 < BT_CONFIG["MAX_KAIRI_5MA"])

        r_now = float(rsi.iloc[i]) if pd.notna(rsi.iloc[i]) else 50.0
        r_prev = float(rsi.iloc[i - 1]) if pd.notna(rsi.iloc[i - 1]) else 50.0
        macd_now = float(macd.iloc[i])
        macd_prev = float(macd.iloc[i - 1])

        had_recent_gc = (m5 > m25) and any(
            float(ma5.iloc[i - d]) <= float(ma25.iloc[i - d]) for d in range(1, 13)
        )
        if (
            no_overheat and had_recent_gc and macd_now > 0 and macd_now >= macd_prev
            and l_now < m25 and c_now >= m25 and is_strong_bull_ma25 and is_rebound
            and float(ma25_slope_5d.iloc[i]) >= -0.1 and m25 > m75 and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
        ):
            candidates.append(("ma25", "limit", limit_buy, sl_limit, rr_limit))

        min_k5 = min(kairi_5, kairi_5_prev)
        if (
            c_now > m25 > m75 and m25 > m25_prev and m75 > m75_prev
            and r_now > 42.0 and c_now > o_now and c_now > c_prev and is_rebound
            and min_k5 <= -3.0 and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
        ):
            candidates.append(("ma5", "limit", limit_buy, sl_limit, rr_limit))

        h30 = float(high_30d.iloc[i])
        drop_from_30d = ((c_now - h30) / h30) * 100 if h30 > 0 else -99.0
        if (
            no_overheat and m75 > m75_prev and m25 > m75 and r_prev <= 42.0 and r_now > r_prev
            and drop_from_30d >= BT_CONFIG["MAX_DROP_30D_HIGH"] and c_now > o_now
            and is_rebound and rr_direct >= BT_CONFIG["MIN_RR_DIRECT"]
        ):
            candidates.append(("rsi", "direct", c_now, sl_direct, rr_direct))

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
        sl_sq = round_to_tick(min(max(raw_sl_sq, stop_buy_sq * 0.94), stop_buy_sq * 0.975), mode="floor")
        risk_sq = max(stop_buy_sq - sl_sq, atr * 0.5)
        tp_sq = round_to_tick(stop_buy_sq + (risk_sq * 1.6), mode="ceil")
        rr_sq = (tp_sq - stop_buy_sq) / max(stop_buy_sq - sl_sq, 0.01)
        dist_break = ((stop_buy_sq - c_now) / c_now) * 100

        if (
            pd.notna(bw_q20) and (-50.0 <= drop_60d <= -15.0) and (bw_now <= bw_q20)
            and (contraction <= 0.55) and (-3.0 <= kairi_25 <= 3.0)
            and (float(ma25_slope_5d.iloc[i]) >= -1.5) and (vol_dry <= 0.40)
            and (macd_now > float(macd_sig.iloc[i])) and (0.2 <= dist_break <= 3.5)
            and (rr_sq >= BT_CONFIG["MIN_RR_SQUEEZE"])
        ):
            candidates.append(("squeeze", "stop", stop_buy_sq, sl_sq, rr_sq))

        if candidates:
            candidates.sort(key=lambda x: STRATEGY_PRIORITY[x[0]])
            for st_key, mode, lb, sl_p, rr_val in candidates:
                raw_signals.append({
                    "ticker": code, "code": short_code, "name": name, "sector": sector,
                    "strategy": st_key, "signal_date": d_key, "sig_idx": i,
                    "mode": mode, "c_now": c_now, "limit_buy": lb,
                    "sl": sl_p, "rr": rr_val, "vol_ratio": vol_ratio,
                    "kairi_25": kairi_25, "rsi": r_now,
                })

    return raw_signals
# ==============================================================================
# backtest_corr_dsc.py [Part 8 / 12]
# 過去60日相関係数による関連銘柄判定＆ポートフォリオシミュレーション前半
# ==============================================================================
def count_correlated_peers(
    target_tk: str,
    peer_set: set[str],
    sig_dt: Any,
    returns_df: pd.DataFrame,
    corr_cache: dict[tuple[Any, str], dict[str, float]],
) -> tuple[int, list[str]]:
    """直近60営業日の日次リターン相関係数が CORR_MIN 以上の急落仲間数をカウント"""
    if len(peer_set) < 2 or target_tk not in returns_df.columns:
        return 1, []
    cache_key = (sig_dt, target_tk)
    if cache_key not in corr_cache:
        loc = returns_df.index.get_indexer([sig_dt], method="pad")[0]
        if loc < BT_CONFIG["CORR_WINDOW"]:
            corr_cache[cache_key] = {}
        else:
            sub = returns_df.iloc[loc - BT_CONFIG["CORR_WINDOW"] + 1 : loc + 1]
            tgt_s = sub[target_tk]
            corrs = sub.corrwith(tgt_s).dropna()
            corr_cache[cache_key] = corrs.to_dict()

    c_map = corr_cache[cache_key]
    min_c = BT_CONFIG["CORR_MIN"]
    matched = [tk for tk in peer_set if tk != target_tk and c_map.get(tk, 0.0) >= min_c]
    return 1 + len(matched), [tk.replace(".T", "") for tk in matched[:4]]

def run_portfolio_simulation(
    all_signals: list[dict[str, Any]],
    universe_count_by_date: dict[Any, int],
    pre_panic_by_date: dict[Any, int],
    dsc15_tickers_by_date: dict[Any, set[str]],
    dsc12_tickers_by_date: dict[Any, set[str]],
    returns_df: pd.DataFrame,
    median_vr_map: dict[datetime.date, float],
    kairi_th: float,
    min_peers: int,
) -> dict[str, Any]:
    if not all_signals:
        return {}

    best_per_ticker_day: dict[tuple[str, Any], dict[str, Any]] = {}
    corr_cache: dict[tuple[Any, str], dict[str, float]] = {}

    for s in all_signals:
        sig_dt = s["signal_date"]
        univ_cnt = universe_count_by_date.get(sig_dt, 0)
        if univ_cnt <= 0:
            continue

        if s["strategy"] == "dsc":
            mkt_dsc_cnt = len(dsc15_tickers_by_date.get(sig_dt, set()))
            mkt_pct = (mkt_dsc_cnt / univ_cnt) * 100.0
            cond_mkt = (s["kairi_25"] <= -15.0) and (mkt_pct >= BT_CONFIG["PANIC_ALERT_PCT"])

            cond_corr = False
            peer_codes: list[str] = []
            if min_peers < 900 and s["kairi_25"] <= kairi_th:
                p_set = dsc15_tickers_by_date.get(sig_dt, set()) if kairi_th <= -15.0 else dsc12_tickers_by_date.get(sig_dt, set())
                cnt, peer_codes = count_correlated_peers(s["ticker"], p_set, sig_dt, returns_df, corr_cache)
                if cnt >= min_peers:
                    cond_corr = True

            if not (cond_mkt or cond_corr):
                continue
            trig_src = "全市場" if cond_mkt else f"相関連動({','.join(peer_codes)})"
        else:
            crash_pct = (pre_panic_by_date.get(sig_dt, 0) / univ_cnt) * 100.0
            if crash_pct >= BT_CONFIG["PRE_PANIC_CRASH_PCT"]:
                continue
            trig_src = ""

        k = (s["ticker"], sig_dt)
        if k not in best_per_ticker_day or STRATEGY_PRIORITY[s["strategy"]] < STRATEGY_PRIORITY[best_per_ticker_day[k]["strategy"]]:
            best_per_ticker_day[k] = {**s, "trig_src": trig_src}

    filtered_sigs = list(best_per_ticker_day.values())
    if not filtered_sigs:
        return {}

    sorted_sigs = sorted(
        filtered_sigs,
        key=lambda x: (x["entry_date"], STRATEGY_PRIORITY[x["strategy"]], -x["vol_ratio"]),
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
        day_pnl = {k: 0.0 for k in KEYS_5}
        day_buys: list[str] = []

        for pos in active_positions:
            if pos["exit_date"] <= current_date:
                gross_pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
                cash += pos["invested"] + gross_pnl
                day_pnl[pos["strategy"]] += gross_pnl / 10000.0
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
# ==============================================================================
# backtest_corr_dsc.py [Part 9 / 12]
# ポートフォリオ比較シミュレーション後半（成績集計＆DSC明細保存）
# ==============================================================================
        current_equity = cash + sum(p["invested"] for p in active_positions)
        if current_equity > peak_equity:
            peak_equity = current_equity
        dd = ((current_equity - peak_equity) / peak_equity) * 100
        if dd < max_dd_pct:
            max_dd_pct = dd

        row_dict: dict[str, Any] = {
            "date": current_date,
            "equity_man": current_equity / 10000.0,
            "dd_pct": dd,
            "buys": day_buys,
        }
        for k in KEYS_5:
            row_dict[f"pnl_{k}"] = day_pnl[k]
        daily_history.append(row_dict)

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
    for k in KEYS_5:
        st_trades = [t for t in executed_trades if t["strategy"] == k]
        st_wins = [t for t in st_trades if t["gross_pnl"] > 0]
        by_strategy[k] = {
            "count": len(st_trades),
            "win_rate": (len(st_wins) / len(st_trades)) * 100 if st_trades else 0.0,
            "pnl": sum(t["gross_pnl"] for t in st_trades),
            "trades": st_trades,
        }

    return {
        "executed_count": len(executed_trades),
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
# ==============================================================================
# backtest_corr_dsc.py [Part 10 / 12]
# 4パターン比較グラフ画像生成・Discord送信
# ==============================================================================
def save_and_send_chart(
    res_map: dict[str, dict[str, Any]],
) -> None:
    if not all(res_map.get(k, {}).get("history") for k in CORR_KEYS):
        return

    filename = BT_CONFIG["OUT_PNG"]
    tf_label = BT_CONFIG["TF_LABEL"]

    df_base = pd.DataFrame(res_map["BASE"]["history"]).set_index("date")
    df_c1 = pd.DataFrame(res_map["CORR15_2"]["history"]).set_index("date")
    df_c2 = pd.DataFrame(res_map["CORR12_2"]["history"]).set_index("date")
    df_c3 = pd.DataFrame(res_map["CORR12_3"]["history"]).set_index("date")

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 8.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]}
    )

    ax1.plot(df_base.index, df_base["equity_man"], label=CORR_DSC_CONFIGS["BASE"]["short"], color="#6B7280", linestyle="--", linewidth=1.6)
    ax1.plot(df_c1.index, df_c1["equity_man"], label=CORR_DSC_CONFIGS["CORR15_2"]["short"], color="#2563EB", linewidth=1.8)
    ax1.plot(df_c2.index, df_c2["equity_man"], label=CORR_DSC_CONFIGS["CORR12_2"]["short"], color="#16A34A", linewidth=1.9)
    ax1.plot(df_c3.index, df_c3["equity_man"], label=CORR_DSC_CONFIGS["CORR12_3"]["short"], color="#111827", linewidth=2.0)
    ax1.axhline(BT_CONFIG["INITIAL_CAPITAL"] / 10000.0, color="black", linestyle=":", linewidth=1.0, alpha=0.5)
    ax1.set_title(f"Correlated-Stock DSC (60d Corr>=0.60) Comparison [{tf_label}]", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Equity (10k JPY)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", ncol=2, fontsize=9.0)

    best_key = max(CORR_KEYS, key=lambda k: res_map[k]["final_gross"])
    df_best = pd.DataFrame(res_map[best_key]["history"]).set_index("date")
    ax2.fill_between(df_base.index, df_base["dd_pct"], 0, color="#888888", alpha=0.22, label="BASE DD (%)")
    ax2.plot(df_best.index, df_best["dd_pct"], color="#DC2626", linewidth=1.4, label=f"Best ({best_key}) DD (%)")
    ax2.set_ylabel("DD (%)", fontsize=10)
    ax2.set_xlabel("Date", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", fontsize=8.5)

    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close(fig)
    print(f"4パターン比較グラフ画像を保存しました: {filename}")

    if WEBHOOK_URL:
        try:
            lines = [f"📊 **1位 DSC 関連銘柄連動(60日相関>=0.60) 4パターン比較 [{tf_label}]**"]
            for k in CORR_KEYS:
                r = res_map[k]
                dsc_d = r["by_strategy"]["dsc"]
                lines.append(
                    f"・{CORR_DSC_CONFIGS[k]['label']}：PF {r['pf']:.2f} / 全体勝率 {r['win_rate']:.1f}% / MDD {r['max_dd_pct']:.1f}% / 最終 {r['final_gross']/10000:,.1f}万"
                    f"（DSC単体: {dsc_d['count']}回 / 勝率**{dsc_d['win_rate']:.1f}%** / {dsc_d['pnl']/10000:+.1f}万）"
                )
            with open(filename, "rb") as f:
                res = requests.post(WEBHOOK_URL, data={"content": "\n".join(lines)}, files={"file": (filename, f, "image/png")}, timeout=25)
                res.raise_for_status()
            print("Discordに比較グラフ画像を送信しました")
        except Exception as e:
            print(f"[Warn] Discord画像送信失敗: {e}")

# ==============================================================================
# backtest_corr_dsc.py [Part 11 / 12]
# サマリー出力・DSC全件明細出力・データ読み込み前半
# ==============================================================================
def print_summary(title: str, res: dict[str, Any], show_dsc_details: bool = False) -> None:
    if not res:
        print(f"\n=== {title}: 約定データなし ===")
        return
    print(f"\n==================== {title} ====================")
    print(f"約定数: {res['executed_count']}回 | 勝率: {res['win_rate']:.1f}% | PF: {res['pf']:.2f} | 最大DD: {res['max_dd_pct']:.1f}%")
    print(f"平均利確: +{res['avg_win']:.2f}% | 平均損切: {res['avg_loss']:.2f}%")
    print(f"最終資産(税引前): {res['final_gross']/10000:,.1f}万円 | 最終資産(税引後): {res['final_net']/10000:,.1f}万円")
    for k, st_data in res["by_strategy"].items():
        print(f"  - {STRATEGY_LABELS[k]}: {st_data['count']}回 / 勝率 {st_data['win_rate']:.1f}% / 損益 {st_data['pnl']/10000:+.1f}万円")

    if show_dsc_details:
        dsc_trades = res["by_strategy"]["dsc"].get("trades", [])
        print("\n  --- 【DSC 全約定トレード明細（発動トリガー・MFE/MAE）】 ---")
        for idx, t in enumerate(dsc_trades, 1):
            mark = "✅勝" if t["gross_pnl"] > 0 else "❌負"
            src = t.get("trig_src", "")
            ed_s = t["entry_date"].strftime("%Y-%m-%d")
            ex_s = t["exit_date"].strftime("%Y-%m-%d")
            print(
                f"  {idx}. {mark} [{t['code']}] {t['name']} ({t['sector']}) [{src}] | {ed_s}→{ex_s} | "
                f"結果:{t['ret_pct']:+.2f}% ({t['gross_pnl']/10000:+.1f}万, {t['exit_reason']}) | "
                f"MFE:{t['mfe_pct']:+.2f}% / MAE:{t['mae_pct']:+.2f}%"
            )

def main() -> None:
    print(f"[{BT_CONFIG['TF_LABEL']}] TOPIX連動マップ・東証プライム銘柄(業種付き)を取得中...")
    topix_m4_map = build_topix_m4_map()
    tickers = get_prime_tickers()
    if not tickers:
        print("銘柄取得失敗のため終了します。")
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
                    sub = data[code] if is_multi else data
                    df_d = normalize_ohlcv_df(sub)
                    if df_d is not None and len(df_d) >= 100:
                        daily_map[code] = df_d
                except Exception:
                    continue
        except Exception:
            continue
        time.sleep(0.5)

# ==============================================================================
# backtest_corr_dsc.py [Part 12 / 12]
# メイン実行後半（日次リターン行列構築＆相関DSC 4パターン同時検証）
# ==============================================================================
    cutoff_date = (datetime.datetime.now() - datetime.timedelta(days=BT_CONFIG["LOOKBACK_DAYS"])).date()
    universe_count_by_date: dict[Any, int] = {}
    pre_panic_by_date: dict[Any, int] = {}
    dsc15_tickers_by_date: dict[Any, set[str]] = {}
    dsc12_tickers_by_date: dict[Any, set[str]] = {}
    vol_ratios_by_date: dict[Any, list[float]] = {}
    raw_candidates: list[dict[str, Any]] = []

    for code, df_d in daily_map.items():
        name, sector = tickers[code]
        sigs = extract_raw_candidates(
            code, name, sector, df_d,
            universe_count_by_date, pre_panic_by_date,
            dsc15_tickers_by_date, dsc12_tickers_by_date,
            vol_ratios_by_date, cutoff_date,
        )
        raw_candidates.extend(sigs)

    # 相関判定対象の銘柄のみ日次リターン行列を構築（高速化）
    dsc_any_codes = sorted(list({tk for s in dsc12_tickers_by_date.values() for tk in s}))
    returns_df = pd.DataFrame({
        tk: daily_map[tk]["Close"].pct_change()
        for tk in dsc_any_codes if tk in daily_map
    })

    hit_codes = sorted(list({s["ticker"] for s in raw_candidates}))
    print(f"シグナル候補抽出完了: {len(raw_candidates)}件（対象 {len(hit_codes)}銘柄 / 相関候補 {len(dsc_any_codes)}銘柄）→ 1時間足データ取得中...")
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
            rng,
        )) is not None
    ]

    res_map = {}
    for c_key in CORR_KEYS:
        cfg = CORR_DSC_CONFIGS[c_key]
        res_map[c_key] = run_portfolio_simulation(
            sim_signals, universe_count_by_date, pre_panic_by_date,
            dsc15_tickers_by_date, dsc12_tickers_by_date,
            returns_df, median_vr_map, cfg["kairi"], cfg["min_peers"],
        )

    for c_key in CORR_KEYS:
        title = f"{CORR_DSC_CONFIGS[c_key]['label']} [{BT_CONFIG['TF_LABEL']}]"
        print_summary(title, res_map[c_key], show_dsc_details=(c_key in ("CORR15_2", "CORR12_2")))

    save_and_send_chart(res_map)

if __name__ == "__main__":
    main()

