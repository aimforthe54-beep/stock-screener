# ==============================================================================
# backtest_7strat_ihs.py [Part 1 / 12]
# 比較検証用：最新本番仕様・新6戦略(M4) vs 新7戦略(+TOPIX連動・逆三尊 / M4)
# ※ TIMEFRAME_MODE を "1h" または "5m" に変えるだけで自動切替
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
    # ★ここを "1h"（730日・1時間足） または "5m"（60日・5分足） に変えるだけで自動切替
    "TIMEFRAME_MODE": "1h",

    "INITIAL_CAPITAL": 3_000_000,
    "MAX_POSITIONS": 3,
    "DAILY_PERIOD": "3y",
    "MAX_BUDGET": 1_000_000,                 # 基準1枠注文上限（複利時は資産÷3に連動）
    "UNIVERSE_MIN_TURNOVER_20D": 500_000_000,# 全市場急落率の分母用（プライム流動性基準：5億円固定）
    "MIN_TURNOVER_MULT": 500,                # 全体最低売買代金 ＝ 1枠注文金額 × 500倍
    "LIMIT_TURNOVER_MULT": 1000,             # 指値戦略最低売買代金 ＝ 1枠注文金額 × 1,000倍
    "DSC_MIN_VOL_MULT": 300,                 # セリクラ最低20日出来高 ＝ 買付予定株数 × 300倍
    "LIMIT_MIN_VOL_RATIO": 0.60,             # 指値戦略(MA25/MA5)の最低出来高倍率（本番同期）
    "MIN_RR_LIMIT": 1.50,                    # 指値戦略(MA25/MA5)の最低RR（本番同期）
    "MIN_RR_DIRECT": 1.30,                   # 4位：RSI押し目の最低RR
    "MIN_RR_SQUEEZE": 1.35,                  # 5位：三角保ち合いの最低RR
    "MIN_RR_W_BOTTOM": 1.80,                 # 6位：TOPIX連動・ダブルボトムの最低RR
    "MIN_RR_IHS": 1.80,                      # 7位：TOPIX連動・逆三尊の最低RR
    "MAX_KAIRI_5MA": 5.0,
    "MAX_DAILY_GAIN": 3.5,
    "MAX_DROP_30D_HIGH": -10.0,
    "ENABLE_SQUEEZE": True,
    "ENABLE_DOUBLE_BOTTOM": True,
    "ENABLE_INV_HS": True,
    "TOPIX_MAX_RSI": 70.0,
    "MAX_GAP_UP_PCT": 1.5,
    "PANIC_ALERT_PCT": 1.0,                  # セリクラ警報：プライム全流動性銘柄の1.0%以上でDSC解禁
    "PRE_PANIC_CRASH_PCT": 2.0,              # 暴落警戒モード：プライム全流動性銘柄の2.0%以上で新規買い停止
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
    BT_CONFIG["OUT_PNG"] = "backtest_7strat_ihs_5m.png"
else:
    BT_CONFIG["INTRADAY_PERIOD"] = "730d"
    BT_CONFIG["INTRADAY_INTERVAL"] = "1h"
    BT_CONFIG["LOOKBACK_DAYS"] = 730
    BT_CONFIG["INTRADAY_CHUNK"] = 200
    BT_CONFIG["TF_LABEL"] = "1H (730d)"
    BT_CONFIG["OUT_PNG"] = "backtest_7strat_ihs_1h.png"

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"

BASE_6_KEYS = ("dsc", "ma25", "ma5", "rsi", "squeeze", "w_bottom")
ALL_7_KEYS = ("dsc", "ma25", "ma5", "rsi", "squeeze", "w_bottom", "inv_hs")

STRATEGY_PRIORITY = {
    "dsc": 1, "ma25": 2, "ma5": 3, "rsi": 4, "squeeze": 5, "w_bottom": 6, "inv_hs": 7,
}

STRATEGY_LABELS = {
    "dsc": "1位:ディープセリクラ(成行)",
    "ma25": "2位:新MA25押し目(指値)",
    "ma5": "3位:MA5乖離押し目(指値)",
    "rsi": "4位:RSI押し目(成行)",
    "squeeze": "5位:三角保ち合い(逆指値)",
    "w_bottom": "6位:[TOPIX連動]ダブルボトム",
    "inv_hs": "7位:[TOPIX連動]逆三尊",
}
# ==============================================================================
# backtest_7strat_ihs.py [Part 2 / 12]
# Tick丸め・地合い判定・データ正規化・TOPIX判定マップ(M4＆過熱自重)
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

    return {
        "is_restricted": is_restricted,
        "max_slots": max_slots,
    }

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
# backtest_7strat_ihs.py [Part 3 / 12]
# TOPIX判定マップ・東証プライム銘柄リスト・日中足データ取得
# ==============================================================================
def build_topix_maps() -> tuple[dict[datetime.date, bool], dict[datetime.date, bool]]:
    m4_map: dict[datetime.date, bool] = {}
    srank_ok_map: dict[datetime.date, bool] = {}
    try:
        raw = yf.download("1306.T", period=BT_CONFIG["DAILY_PERIOD"], progress=False)
        df = normalize_ohlcv_df(raw)
        if df is None or len(df) < 30:
            return m4_map, srank_ok_map

        cl = df["Close"]
        m5 = cl.rolling(5).mean()
        m20 = cl.rolling(20).mean()
        std20 = cl.rolling(20).std()
        m25 = cl.rolling(25).mean()
        bb15 = m20 + std20 * 1.5

        delta = cl.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rsi = 100 - (100 / (1 + (gain / loss.replace(0, float("nan")))))

        for idx, dt in enumerate(df.index):
            if idx < 25:
                m4_map[dt.date()] = False
                srank_ok_map[dt.date()] = False
                continue
            c_v = float(cl.iloc[idx])
            m5_v = float(m5.iloc[idx])
            m25_v = float(m25.iloc[idx])
            bb_v = float(bb15.iloc[idx])
            r_v = float(rsi.iloc[idx]) if pd.notna(rsi.iloc[idx]) else 50.0

            is_m4 = (c_v > m5_v) and (m5_v > m25_v) and (c_v < bb_v)
            m4_map[dt.date()] = bool(is_m4)

            is_srank_ok = is_m4 and (r_v <= BT_CONFIG["TOPIX_MAX_RSI"])
            srank_ok_map[dt.date()] = bool(is_srank_ok)
    except Exception as e:
        print(f"[Warn] TOPIX(1306.T)の判定マップ作成失敗: {e}")
    return m4_map, srank_ok_map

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
# backtest_7strat_ihs.py [Part 4 / 12]
# 約定・利確・損切り・トレーリング・5日目撤退シミュレーション（日中足）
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
    elif strategy in ("w_bottom", "inv_hs"):
        risk_sr = max(actual_entry - sl, actual_entry * 0.015)
        actual_tp = round_to_tick(actual_entry + (risk_sr * 2.0), mode="ceil")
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
# ==============================================================================
# backtest_7strat_ihs.py [Part 5 / 12]
# 約定・出口シミュレーション後半 ＆ 7戦略シグナル抽出（指標計算〜ループ準備）
# ==============================================================================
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

def extract_raw_candidates(
    code: str,
    name: str,
    df: pd.DataFrame,
    universe_count_by_date: dict[Any, int],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    vol_ratios_by_date: dict[Any, list[float]],
    topix_srank_map: dict[datetime.date, bool],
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
# backtest_7strat_ihs.py [Part 6 / 12]
# 7戦略シグナル抽出（全市場割合カウント・注文金額按分流動性・1位〜5位条件）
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

        # ★全市場急落率（%）の母集団（プライム全流動性銘柄：売買代金5億円以上）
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

        # 注文上限内 かつ 注文金額×500倍以上の流動性がある銘柄のみ候補抽出
        if unit_cost > base_budget or t_20 < base_budget * BT_CONFIG["MIN_TURNOVER_MULT"]:
            continue
# ==============================================================================
# backtest_7strat_ihs.py [Part 7 / 12]
# 7戦略シグナル抽出（1位〜6位条件）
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

        # 1位：ディープセリクラ（DSC）
        if is_dsc_hit:
            candidates.append(("dsc", "direct", c_now, sl_dsc, rr_dsc))

        daily_gain = ((c_now - c_prev) / c_prev) * 100 if c_prev > 0 else 0.0
        kairi_5 = ((c_now - m5) / m5) * 100 if m5 > 0 else 99.0
        kairi_5_prev = ((c_prev - m5_prev) / m5_prev) * 100 if m5_prev > 0 else 99.0
        no_overheat = (daily_gain < BT_CONFIG["MAX_DAILY_GAIN"]) and (kairi_5 < BT_CONFIG["MAX_KAIRI_5MA"])
        limit_filter_ok = (
            vol_ratio >= BT_CONFIG["LIMIT_MIN_VOL_RATIO"]
            and t_20 >= base_budget * BT_CONFIG["LIMIT_TURNOVER_MULT"]
        )

        r_now = float(rsi.iloc[i]) if pd.notna(rsi.iloc[i]) else 50.0
        r_prev = float(rsi.iloc[i - 1]) if pd.notna(rsi.iloc[i - 1]) else 50.0
        macd_now = float(macd.iloc[i])
        macd_prev = float(macd.iloc[i - 1])

        # 2位：新MA25押し目
        had_recent_gc = (m5 > m25) and any(
            float(ma5.iloc[i - d]) <= float(ma25.iloc[i - d]) for d in range(1, 13)
        )
        if (
            no_overheat and limit_filter_ok and had_recent_gc and macd_now > 0 and macd_now >= macd_prev
            and l_now < m25 and c_now >= m25 and is_strong_bull_ma25 and is_rebound
            and float(ma25_slope_5d.iloc[i]) >= -0.1 and m25 > m75 and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
        ):
            candidates.append(("ma25", "limit", limit_buy, sl_limit, rr_limit))

        # 3位：MA5乖離押し目
        min_k5 = min(kairi_5, kairi_5_prev)
        if (
            limit_filter_ok and c_now > m25 > m75 and m25 > m25_prev and m75 > m75_prev
            and r_now > 42.0 and c_now > o_now and c_now > c_prev and is_rebound
            and min_k5 <= -3.0 and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
        ):
            candidates.append(("ma5", "limit", limit_buy, sl_limit, rr_limit))

        # 4位：RSI押し目
        h30 = float(high_30d.iloc[i])
        drop_from_30d = ((c_now - h30) / h30) * 100 if h30 > 0 else -99.0
        if (
            no_overheat and m75 > m75_prev and m25 > m75 and r_prev <= 42.0 and r_now > r_prev
            and drop_from_30d >= BT_CONFIG["MAX_DROP_30D_HIGH"] and c_now > o_now
            and is_rebound and rr_direct >= BT_CONFIG["MIN_RR_DIRECT"]
        ):
            candidates.append(("rsi", "direct", c_now, sl_direct, rr_direct))

        # 5位：三角保ち合いブレイク（逆指値）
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
# ==============================================================================
# backtest_7strat_ihs.py [Part 8 / 12]
# 7戦略シグナル抽出（6位ダブルボトム・7位逆三尊・候補格納）
# ==============================================================================
        is_topix_srank_ok = topix_srank_map.get(d_key.date(), False)

        # 6位：[TOPIX連動] ダブルボトム
        if is_topix_srank_ok and BT_CONFIG.get("ENABLE_DOUBLE_BOTTOM", True):
            w1_low_s = low.iloc[i - 35 : i - 14]
            w2_low_s = low.iloc[i - 12 : i]
            if len(w1_low_s) >= 10 and len(w2_low_s) >= 5:
                b1_val = float(w1_low_s.min())
                b2_val = float(w2_low_s.min())
                b1_pos = int(np.argmin(w1_low_s.values)) + (i - 35)
                b2_pos = int(np.argmin(w2_low_s.values)) + (i - 12)
                if b2_pos - b1_pos >= 4:
                    neckline = float(high.iloc[b1_pos : b2_pos + 1].max())
                    bottoms_aligned = (abs(b1_val - b2_val) / b1_val <= 0.020) and (b2_val >= b1_val * 0.985) if b1_val > 0 else False
                    valid_neckline = (neckline >= max(b1_val, b2_val) * 1.04) if neckline > 0 else False
                    stop_buy_w = round_to_tick(neckline + 0.1, mode="ceil")
                    dist_w = ((stop_buy_w - c_now) / c_now) * 100

                    sl_w = round_to_tick(max(b2_val * 0.995, m5 * 0.995, stop_buy_w * 0.970), mode="floor")
                    risk_w = max(stop_buy_w - sl_w, atr * 0.5)
                    tp_w = round_to_tick(stop_buy_w + (risk_w * 2.0), mode="ceil")
                    rr_w = (tp_w - stop_buy_w) / max(stop_buy_w - sl_w, 0.01)

                    ma_rsi_ok_w = (
                        (c_now > m5) and (c_now > m25) and (m5 > m5_prev)
                        and (ma25_slope >= -0.15) and (kairi_5 <= 3.5)
                        and (45.0 <= r_now <= 65.0) and (r_now > r_prev)
                    )

                    if (
                        bottoms_aligned and valid_neckline and ma_rsi_ok_w
                        and (0.2 <= dist_w <= 2.0) and (c_now > o_now)
                        and (rr_w >= BT_CONFIG["MIN_RR_W_BOTTOM"])
                    ):
                        candidates.append(("w_bottom", "stop", stop_buy_w, sl_w, rr_w))

        # 7位：[TOPIX連動] 逆三尊
        if is_topix_srank_ok and BT_CONFIG.get("ENABLE_INV_HS", True):
            win_low = low.iloc[i - 45 : i]
            win_high = high.iloc[i - 45 : i]
            if len(win_low) >= 35:
                hd_rel = int(np.argmin(win_low.values))
                if 6 <= hd_rel <= len(win_low) - 7:
                    ls_sub = win_low.iloc[: hd_rel - 2]
                    rs_sub = win_low.iloc[hd_rel + 3 :]
                    if len(ls_sub) >= 4 and len(rs_sub) >= 4:
                        ls_val = float(ls_sub.min())
                        hd_val = float(win_low.iloc[hd_rel])
                        rs_val = float(rs_sub.min())
                        ls_rel = int(np.argmin(ls_sub.values))
                        rs_rel = hd_rel + 3 + int(np.argmin(rs_sub.values))

                        p1_high = float(win_high.iloc[ls_rel : hd_rel + 1].max())
                        p2_high = float(win_high.iloc[hd_rel : rs_rel + 1].max())
                        neckline_ihs = max(p1_high, p2_high)

                        deep_head = (hd_val <= min(ls_val, rs_val) * 0.980) if min(ls_val, rs_val) > 0 else False
                        shoulders_ok = (rs_val >= ls_val * 0.970) and (abs(ls_val - rs_val) / ls_val <= 0.045) if ls_val > 0 else False
                        peaks_ok = (neckline_ihs >= max(ls_val, rs_val) * 1.03) if neckline_ihs > 0 else False

                        stop_buy_ihs = round_to_tick(neckline_ihs + 0.1, mode="ceil")
                        dist_ihs = ((stop_buy_ihs - c_now) / c_now) * 100
                        sl_ihs = round_to_tick(max(rs_val * 0.995, m5 * 0.992, stop_buy_ihs * 0.968), mode="floor")
                        risk_ihs = max(stop_buy_ihs - sl_ihs, atr * 0.5)
                        tp_ihs = round_to_tick(stop_buy_ihs + (risk_ihs * 2.0), mode="ceil")
                        rr_ihs = (tp_ihs - stop_buy_ihs) / max(stop_buy_ihs - sl_ihs, 0.01)

                        ma_rsi_ok_ihs = (
                            (c_now > m5) and (m5 > m5_prev) and (kairi_5 <= 4.0)
                            and (45.0 <= r_now <= 68.0) and (r_now > r_prev)
                        )

                        if (
                            deep_head and shoulders_ok and peaks_ok and ma_rsi_ok_ihs
                            and (0.2 <= dist_ihs <= 2.5) and (c_now > o_now)
                            and (rr_ihs >= BT_CONFIG["MIN_RR_IHS"])
                        ):
                            candidates.append(("inv_hs", "stop", stop_buy_ihs, sl_ihs, rr_ihs))

        if candidates:
            candidates.sort(key=lambda x: STRATEGY_PRIORITY[x[0]])
            for st_key, mode, lb, sl_p, rr_val in candidates:
                raw_signals.append({
                    "ticker": code, "code": short_code, "name": name,
                    "strategy": st_key, "signal_date": d_key, "sig_idx": i,
                    "mode": mode, "c_now": c_now, "limit_buy": lb,
                    "sl": sl_p, "rr": rr_val, "vol_ratio": vol_ratio,
                })

    return raw_signals
# ==============================================================================
# backtest_7strat_ihs.py [Part 9 / 12]
# ポートフォリオ比較シミュレーション（全市場割合暴落判定・現行6戦略 vs 新7戦略）
# ==============================================================================
def run_portfolio_simulation(
    all_signals: list[dict[str, Any]],
    allowed_strategies: tuple[str, ...],
    universe_count_by_date: dict[Any, int],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    median_vr_map: dict[datetime.date, float],
) -> dict[str, Any]:
    if not all_signals:
        return {}

    best_per_ticker_day: dict[tuple[str, Any], dict[str, Any]] = {}
    for s in all_signals:
        if s["strategy"] not in allowed_strategies:
            continue
        sig_dt = s["signal_date"]
        univ_cnt = universe_count_by_date.get(sig_dt, 0)
        if univ_cnt <= 0:
            continue

        if s["strategy"] == "dsc":
            dsc_pct = (dsc_count_by_date.get(sig_dt, 0) / univ_cnt) * 100.0
            if dsc_pct < BT_CONFIG["PANIC_ALERT_PCT"]:
                continue
        else:
            crash_pct = (pre_panic_by_date.get(sig_dt, 0) / univ_cnt) * 100.0
            if crash_pct >= BT_CONFIG["PRE_PANIC_CRASH_PCT"]:
                continue

        k = (s["ticker"], sig_dt)
        if k not in best_per_ticker_day or STRATEGY_PRIORITY[s["strategy"]] < STRATEGY_PRIORITY[best_per_ticker_day[k]["strategy"]]:
            best_per_ticker_day[k] = s

    filtered_sigs = list(best_per_ticker_day.values())
    if not filtered_sigs:
        return {}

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
    daily_history: list[dict[str, Any]] = []

    peak_equity = cash
    max_dd_pct = 0.0

    for current_date in all_dates:
        remaining = []
        day_pnl = {k: 0.0 for k in ALL_7_KEYS}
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

# ==============================================================================
# backtest_7strat_ihs.py [Part 10 / 12]
# ポートフォリオ比較シミュレーション後半（成績集計）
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
        for k in ALL_7_KEYS:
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
    for k in allowed_strategies:
        st_trades = [t for t in executed_trades if t["strategy"] == k]
        st_wins = [t for t in st_trades if t["gross_pnl"] > 0]
        by_strategy[k] = {
            "count": len(st_trades),
            "win_rate": (len(st_wins) / len(st_trades)) * 100 if st_trades else 0.0,
            "pnl": sum(t["gross_pnl"] for t in st_trades),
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
# backtest_7strat_ihs.py [Part 11 / 12]
# 比較グラフ画像生成・Discord送信
# ==============================================================================
def save_and_send_chart(
    res_base6: dict[str, Any],
    res_new7: dict[str, Any],
) -> None:
    if not res_base6.get("history") or not res_new7.get("history"):
        return

    filename = BT_CONFIG["OUT_PNG"]
    tf_label = BT_CONFIG["TF_LABEL"]

    df_6 = pd.DataFrame(res_base6["history"]).set_index("date")
    df_7 = pd.DataFrame(res_new7["history"]).set_index("date")

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(14, 10.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3, 2.2]}
    )

    colors = {
        "dsc": "#d62728", "ma25": "#1f77b4", "ma5": "#9467bd",
        "rsi": "#2ca02c", "squeeze": "#ff7f0e", "w_bottom": "#17becf", "inv_hs": "#e377c2",
    }
    labels = {
        "dsc": "1:DSC", "ma25": "2:MA25", "ma5": "3:MA5",
        "rsi": "4:RSI", "squeeze": "5:SQUEEZE", "w_bottom": "6:W_BTM", "inv_hs": "7:INV_HS(TOPIX)",
    }

    ax1.plot(df_6.index, df_6["equity_man"], label="Base: 6-Strategy + M4", color="#777777", linestyle="--", linewidth=1.6)
    ax1.plot(df_7.index, df_7["equity_man"], label="New: 7-Strategy (+TOPIX Inv-H&S) + M4", color="#111111", linewidth=2.1)
    ax1.axhline(BT_CONFIG["INITIAL_CAPITAL"] / 10000.0, color="black", linestyle=":", linewidth=1.0, alpha=0.5)

    buy_dates = [dt for dt, row in df_7.iterrows() if "inv_hs" in row["buys"]]
    if buy_dates:
        buy_vals = [df_7.loc[dt, "equity_man"] for dt in buy_dates]
        ax1.scatter(buy_dates, buy_vals, color=colors["inv_hs"], marker="*", s=95, zorder=6, label="Buy 7:INV_HS(TOPIX)")
    ax1.set_title(f"Comparison: 6-Strategy M4 vs 7-Strategy (+TOPIX Inv-H&S) M4 [{tf_label}]", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Equity (10k JPY)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", ncol=4, fontsize=8.5)

    ax2.fill_between(df_6.index, df_6["dd_pct"], 0, color="#888888", alpha=0.22, label="Base 6-Strategy DD (%)")
    ax2.plot(df_7.index, df_7["dd_pct"], color="#d62728", linewidth=1.3, label="New 7-Strategy DD (%)")
    ax2.set_ylabel("DD (%)", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", fontsize=8.5)

    pos_bottom = np.zeros(len(df_7))
    neg_bottom = np.zeros(len(df_7))
    for st_key in ALL_7_KEYS:
        vals = df_7[f"pnl_{st_key}"].values
        pos_vals = np.where(vals > 0, vals, 0.0)
        neg_vals = np.where(vals < 0, vals, 0.0)
        ax3.bar(df_7.index, pos_vals, bottom=pos_bottom, color=colors[st_key], width=1.2, alpha=0.85, label=f"PnL {labels[st_key]}")
        ax3.bar(df_7.index, neg_vals, bottom=neg_bottom, color=colors[st_key], width=1.2, alpha=0.85)
        pos_bottom += pos_vals
        neg_bottom += neg_vals

    ax3.axhline(0, color="black", linewidth=0.9)
    ax3.set_ylabel("Daily Realized PnL (10k JPY)", fontsize=10)
    ax3.set_xlabel("Date", fontsize=10)
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.legend(loc="upper left", ncol=4, fontsize=8.0)

    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m" if BT_CONFIG["TIMEFRAME_MODE"] == "1h" else "%m-%d"))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close(fig)
    print(f"比較グラフ画像を保存しました: {filename}")

    if WEBHOOK_URL:
        try:
            st7 = res_new7["by_strategy"].get("inv_hs", {"count": 0, "win_rate": 0.0, "pnl": 0.0})
            summary_msg = (
                f"📊 **新7本体制（＋TOPIX連動・逆三尊）比較検証 [{tf_label}]**\n"
                f"・基準（現行6戦略＋M4）：PF {res_base6['pf']:.2f} / 勝率 {res_base6['win_rate']:.1f}% / MDD {res_base6['max_dd_pct']:.1f}% / 最終 {res_base6['final_gross']/10000:,.1f}万円\n"
                f"・検証（新7戦略＋M4）：**PF {res_new7['pf']:.2f} / 勝率 {res_new7['win_rate']:.1f}% / MDD {res_new7['max_dd_pct']:.1f}% / 最終 {res_new7['final_gross']/10000:,.1f}万円**\n"
                f"　┗ 7位 逆三尊：{st7['count']}回 / 勝率 {st7['win_rate']:.1f}% / {st7['pnl']/10000:+.1f}万円"
            )
            with open(filename, "rb") as f:
                res = requests.post(WEBHOOK_URL, data={"content": summary_msg}, files={"file": (filename, f, "image/png")}, timeout=25)
                res.raise_for_status()
            print("Discordに比較グラフ画像を送信しました")
        except Exception as e:
            print(f"[Warn] Discord画像送信失敗: {e}")

# ==============================================================================
# backtest_7strat_ihs.py [Part 12 / 12]
# サマリー出力・メイン実行
# ==============================================================================
def print_summary(title: str, res: dict[str, Any]) -> None:
    if not res:
        print(f"\n=== {title}: 約定データなし ===")
        return
    print(f"\n==================== {title} ====================")
    print(f"約定数: {res['executed_count']}回 | 勝率: {res['win_rate']:.1f}% | PF: {res['pf']:.2f} | 最大DD: {res['max_dd_pct']:.1f}%")
    print(f"平均利確: +{res['avg_win']:.2f}% | 平均損切: {res['avg_loss']:.2f}%")
    print(f"最終資産(税引前): {res['final_gross']/10000:,.1f}万円 | 最終資産(税引後): {res['final_net']/10000:,.1f}万円")
    for k, st_data in res["by_strategy"].items():
        print(f"  - {STRATEGY_LABELS[k]}: {st_data['count']}回 / 勝率 {st_data['win_rate']:.1f}% / 損益 {st_data['pnl']/10000:+.1f}万円")

def main() -> None:
    print(f"[{BT_CONFIG['TF_LABEL']}] TOPIX連動マップ・東証プライム銘柄リストを取得中...")
    topix_m4_map, topix_srank_map = build_topix_maps()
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

    cutoff_date = (datetime.datetime.now() - datetime.timedelta(days=BT_CONFIG["LOOKBACK_DAYS"])).date()
    universe_count_by_date: dict[Any, int] = {}
    pre_panic_by_date: dict[Any, int] = {}
    dsc_count_by_date: dict[Any, int] = {}
    vol_ratios_by_date: dict[Any, list[float]] = {}
    raw_candidates: list[dict[str, Any]] = []

    for code, df_d in daily_map.items():
        sigs = extract_raw_candidates(
            code, tickers[code], df_d,
            universe_count_by_date, pre_panic_by_date, dsc_count_by_date,
            vol_ratios_by_date, topix_srank_map, cutoff_date,
        )
        raw_candidates.extend(sigs)

    hit_codes = sorted(list({s["ticker"] for s in raw_candidates}))
    print(f"シグナル候補抽出完了: {len(raw_candidates)}件（対象 {len(hit_codes)}銘柄）→ 日中足データ取得中...")
    intraday_map = fetch_intraday_data(hit_codes)

    rng = np.random.default_rng(42)
    simulated_signals: list[dict[str, Any]] = []
    for s in raw_candidates:
        sig_d = s["signal_date"].date()
        use_m4 = topix_m4_map.get(sig_d, False)
        sim = simulate_trade_outcome_intraday(
            daily_map[s["ticker"]], intraday_map.get(s["ticker"]),
            s["sig_idx"], s["strategy"], s["mode"], s["c_now"],
            s["limit_buy"], s["sl"], use_m4, rng,
        )
        if sim is not None:
            simulated_signals.append({**s, **sim})

    median_vr_map = {dt: float(np.median(vrs)) for dt, vrs in vol_ratios_by_date.items() if vrs}
    res_base6 = run_portfolio_simulation(simulated_signals, BASE_6_KEYS, universe_count_by_date, pre_panic_by_date, dsc_count_by_date, median_vr_map)
    res_new7 = run_portfolio_simulation(simulated_signals, ALL_7_KEYS, universe_count_by_date, pre_panic_by_date, dsc_count_by_date, median_vr_map)

    print_summary(f"基準：現行6戦略＋M4 [{BT_CONFIG['TF_LABEL']}]", res_base6)
    print_summary(f"検証：新7戦略(＋逆三尊)＋M4 [{BT_CONFIG['TF_LABEL']}]", res_new7)
    save_and_send_chart(res_base6, res_new7)

if __name__ == "__main__":
    main()
