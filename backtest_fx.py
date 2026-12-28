# ==============================================================================
# backtest_fx.py [Part 1 / 6]
# FXスイングバックテスト（メジャー15通貨・買い＆売り両対応・730日1時間足）
# ==============================================================================
import datetime
import logging
import math
import os
import subprocess
import sys
from typing import Any

for pkg in ("matplotlib",):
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

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

FX_CONFIG = {
    "INITIAL_CAPITAL": 1_000_000,       # 初期資金 100万円
    "MAX_POSITIONS": 3,                 # 最大同時保有3枠
    "RISK_PER_TRADE_PCT": 1.0,          # 1トレードあたりの許容損失（口座残高の1.0%）
    "DAILY_PERIOD": "3y",
    "INTRADAY_PERIOD": "730d",
    "INTRADAY_INTERVAL": "1h",
    "LOOKBACK_DAYS": 725,
    "MIN_RR_LIMIT": 1.35,
    "MIN_RR_DIRECT": 1.30,
    "MIN_RR_SQUEEZE": 1.35,
    "MAX_KAIRI_5MA": 1.8,               # FX日足5MA乖離上限(%)
    "MAX_DAILY_GAIN": 1.5,              # FX日足前日比上限(%)
    "MAX_DROP_30D_HIGH": -4.5,          # FX日足30日高値/安値からの許容逆行幅(%)
    "MAX_HOLD_DAYS": 10,                # 最大保有10営業日
    "DSC_BE_TRIG_MULT": 1.015,          # 1位反転戦略の建値ガード発動(+1.5%)
    "DSC_BE_LOCK_MULT": 1.001,          # 建値ロック(+0.1%)
    "EXACT_TOUCH_FILL_PROB": 0.25,
    "OUT_PNG": "backtest_fx_1h.png",
}

WEBHOOK_URL = os.environ.get("DISCORD_FX_WEBHOOK_URL", "").strip()

# メジャー先進国15通貨ペア（Ticker: (表示名, 基軸通貨, 決済通貨, 往復スプレッドpips, 1pip価格単位)）
FX_PAIRS: dict[str, tuple[str, str, str, float, float]] = {
    "EURUSD=X": ("EUR/USD", "EUR", "USD", 0.5, 0.0001),
    "USDJPY=X": ("USD/JPY", "USD", "JPY", 0.5, 0.01),
    "GBPUSD=X": ("GBP/USD", "GBP", "USD", 0.8, 0.0001),
    "AUDUSD=X": ("AUD/USD", "AUD", "USD", 0.7, 0.0001),
    "USDCAD=X": ("USD/CAD", "USD", "CAD", 0.9, 0.0001),
    "USDCHF=X": ("USD/CHF", "USD", "CHF", 0.9, 0.0001),
    "EURJPY=X": ("EUR/JPY", "EUR", "JPY", 0.8, 0.01),
    "GBPJPY=X": ("GBP/JPY", "GBP", "JPY", 1.4, 0.01),
    "AUDJPY=X": ("AUD/JPY", "AUD", "JPY", 1.0, 0.01),
    "NZDJPY=X": ("NZD/JPY", "NZD", "JPY", 1.2, 0.01),
    "CADJPY=X": ("CAD/JPY", "CAD", "JPY", 1.2, 0.01),
    "EURGBP=X": ("EUR/GBP", "EUR", "GBP", 0.8, 0.0001),
    "EURAUD=X": ("EUR/AUD", "EUR", "AUD", 1.4, 0.0001),
    "GBPAUD=X": ("GBP/AUD", "GBP", "AUD", 1.8, 0.0001),
    "AUDNZD=X": ("AUD/NZD", "AUD", "NZD", 1.5, 0.0001),
}

KEYS_5 = ("dsc", "ma25", "ma5", "rsi", "squeeze")
STRATEGY_PRIORITY = {"dsc": 1, "ma25": 2, "ma5": 3, "rsi": 4, "squeeze": 5}
STRATEGY_LABELS = {
    "dsc": "1位:クライマックス反転(成行)",
    "ma25": "2位:新MA25押し目/戻り(指値)",
    "ma5": "3位:MA5乖離押し目/戻り(指値)",
    "rsi": "4位:RSI反転(成行)",
    "squeeze": "5位:三角保ち合いブレイク(逆指値)",
}

PLAN_KEYS = ("BASE", "VOL_ALL", "VOL_24", "CORR_GUARD")
PLAN_CONFIGS: dict[str, dict[str, Any]] = {
    "BASE":       {"adj_tp": False, "ma5_keep": True,  "corr_guard": False, "label": "BASE（全通貨一律 TP+1.5%）",                "short": "BASE: Uniform TP"},
    "VOL_ALL":    {"adj_tp": True,  "ma5_keep": False, "corr_guard": False, "label": "Plan1（2〜4位通貨ボラ別TP）",              "short": "Plan1: Vol TP (2-4)"},
    "VOL_24":     {"adj_tp": True,  "ma5_keep": True,  "corr_guard": False, "label": "Plan2（2・4位ボラTP＋3・5位維持）",          "short": "Plan2: Vol TP (2,4)"},
    "CORR_GUARD": {"adj_tp": True,  "ma5_keep": True,  "corr_guard": True,  "label": "Plan3（Plan2＋同一通貨制限＆週末防御）",    "short": "Plan3: Plan2+Guard"},
}
# ==============================================================================
# backtest_fx.py [Part 2 / 6]
# データ正規化・通貨ペア別ATR倍率・トレンド/レンジモード判定
# ==============================================================================
def normalize_ohlc_df(raw_df: pd.DataFrame) -> pd.DataFrame | None:
    if raw_df is None or raw_df.empty:
        return None
    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        field_names = {"Open", "High", "Low", "Close"}
        lvl0 = set(df.columns.get_level_values(0))
        lvl1 = set(df.columns.get_level_values(-1))
        if lvl0 & field_names:
            df.columns = df.columns.get_level_values(0)
        elif lvl1 & field_names:
            df.columns = df.columns.get_level_values(-1)

    df = df.loc[:, ~df.columns.duplicated()].copy()
    required = ["Open", "High", "Low", "Close"]
    if not all(col in df.columns for col in required):
        return None

    for col in required:
        s = df[col]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        df[col] = pd.to_numeric(s, errors="coerce")

    df = df.dropna(subset=required)
    return df if not df.empty else None

def get_pair_vol_multipliers(atr_pct: float, adj_tp: bool) -> tuple[float, float]:
    """FX通貨ペアの日次ATR(%)に応じた (固定TP%, 利益追従トリガー%) を返す"""
    if not adj_tp:
        return 1.50, 1.20
    if atr_pct < 0.65:          # 低ボラ（EUR/GBP, AUD/NZD, EUR/CHF等）
        return 1.05, 0.85
    if atr_pct > 0.95:          # 高ボラ（GBP/JPY, GBP/AUD, GBP/USD等）
        return 2.10, 1.65
    return 1.50, 1.20           # 中ボラ（USD/JPY, EUR/USD, EUR/JPY等）

def build_pair_trend_mode_map(df: pd.DataFrame) -> dict[datetime.date, bool]:
    """通貨ペアごとに日足がトレンド圏(利益追従)か過熱/レンジ圏(固定利確)かを判定"""
    mode_map: dict[datetime.date, bool] = {}
    cl = df["Close"]
    m5 = cl.rolling(5).mean()
    m20 = cl.rolling(20).mean()
    std20 = cl.rolling(20).std()
    m25 = cl.rolling(25).mean()
    bb_up = m20 + std20 * 1.6
    bb_lo = m20 - std20 * 1.6

    for idx, dt in enumerate(df.index):
        if idx < 25:
            mode_map[dt.date()] = False
            continue
        c_v = float(cl.iloc[idx])
        m5_v = float(m5.iloc[idx])
        m25_v = float(m25.iloc[idx])
        up_v = float(bb_up.iloc[idx])
        lo_v = float(bb_lo.iloc[idx])
        is_up_trend = (c_v > m5_v) and (m5_v > m25_v) and (c_v < up_v)
        is_dn_trend = (c_v < m5_v) and (m5_v < m25_v) and (c_v > lo_v)
        mode_map[dt.date()] = bool(is_up_trend or is_dn_trend)
    return mode_map

def fetch_all_fx_data() -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    daily_map: dict[str, pd.DataFrame] = {}
    intra_map: dict[str, pd.DataFrame] = {}

    for ticker in FX_PAIRS:
        try:
            raw_d = yf.download(ticker, period=FX_CONFIG["DAILY_PERIOD"], interval="1d", progress=False)
            df_d = normalize_ohlc_df(raw_d)
            if df_d is not None and len(df_d) >= 100:
                daily_map[ticker] = df_d

            raw_h = yf.download(ticker, period=FX_CONFIG["INTRADAY_PERIOD"], interval=FX_CONFIG["INTRADAY_INTERVAL"], progress=False)
            df_h = normalize_ohlc_df(raw_h)
            if df_h is not None and not df_h.empty:
                if df_h.index.tz is None:
                    df_h.index = df_h.index.tz_localize("UTC").tz_convert("Asia/Tokyo")
                else:
                    df_h.index = df_h.index.tz_convert("Asia/Tokyo")
                intra_map[ticker] = df_h
        except Exception as e:
            print(f"[Warn] {ticker} データ取得失敗: {e}")

    return daily_map, intra_map
# ==============================================================================
# backtest_fx.py [Part 3 / 6]
# シグナル抽出（買い[LONG] & 売り[SHORT] 両対応・1位〜5位戦略）
# ==============================================================================
def extract_fx_signals(
    ticker: str,
    df: pd.DataFrame,
    cutoff_date: datetime.date,
) -> list[dict[str, Any]]:
    pair_name, base_ccy, quote_ccy, spread_pips, pip_size = FX_PAIRS[ticker]
    spread_px = spread_pips * pip_size

    close = df["Close"]
    open_p = df["Open"]
    high = df["High"]
    low = df["Low"]

    ma5 = close.rolling(5).mean()
    ma20 = close.rolling(20).mean()
    ma25 = close.rolling(25).mean()
    ma75 = close.rolling(75).mean()
    ma25_slope_5d = ((ma25 - ma25.shift(5)) / ma25.shift(5)) * 100
    std20 = close.rolling(20).std()

    bb_upper = ma20 + std20 * 2.0
    bb_lower = ma20 - std20 * 2.0
    bb_width = (bb_upper - bb_lower) / ma20.replace(0, float("nan"))
    bb_width_q20 = bb_width.rolling(60).quantile(0.20)

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()

    high_30d = high.rolling(30).max()
    low_30d = low.rolling(30).min()
    high_60d = high.rolling(60).max()
    low_60d = low.rolling(60).min()

    range_pct = (high - low) / close.replace(0, float("nan"))
    contraction = range_pct.rolling(5).mean() / range_pct.shift(15).rolling(5).mean().replace(0, float("nan"))

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - (100 / (1 + (gain / loss.replace(0, float("nan")))))

    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    atr14_pct = (atr14 / close.replace(0, float("nan"))) * 100.0
    recent_low_3d = low.rolling(3).min()
    recent_high_3d = high.rolling(3).max()
    recent_high_10d = high.rolling(10).max()
    recent_low_10d = low.rolling(10).min()

    signals: list[dict[str, Any]] = []
    dates = df.index
    n = len(df)

    for i in range(80, n - 1):
        d_key = dates[i]
        if d_key.date() < cutoff_date:
            continue

        c_now, c_prev = float(close.iloc[i]), float(close.iloc[i - 1])
        o_now, h_now, l_now = float(open_p.iloc[i]), float(high.iloc[i]), float(low.iloc[i])
        m5, m5_prev = float(ma5.iloc[i]), float(ma5.iloc[i - 1])
        m25, m25_prev = float(ma25.iloc[i]), float(ma25.iloc[i - 1])
        m75, m75_prev = float(ma75.iloc[i]), float(ma75.iloc[i - 1])
        atr = float(atr14.iloc[i])
        atr_pct = float(atr14_pct.iloc[i])
        if c_now <= 0 or pd.isna(atr) or atr <= 0:
            continue

        kairi_5 = ((c_now - m5) / m5) * 100
        kairi_5_prev = ((c_prev - m5_prev) / m5_prev) * 100
        kairi_25 = ((c_now - m25) / m25) * 100
        daily_chg = ((c_now - c_prev) / c_prev) * 100
        r_now = float(rsi.iloc[i]) if pd.notna(rsi.iloc[i]) else 50.0
        r_prev = float(rsi.iloc[i - 1]) if pd.notna(rsi.iloc[i - 1]) else 50.0
        macd_now, macd_prev, macd_s = float(macd.iloc[i]), float(macd.iloc[i - 1]), float(macd_sig.iloc[i])
        bar_range = h_now - l_now
        close_pos = ((c_now - l_now) / bar_range) if bar_range > 0 else 0.5

        cands: list[tuple[str, str, str, float, float]] = []  # (strategy, side, mode, entry_ref, sl)

        # --- 【買い (LONG)】 ---
        is_bull_bar = (c_now > o_now) or ((c_now - l_now) > (h_now - c_now))
        is_strong_bull = (c_now > o_now) and (close_pos >= 0.60)
        had_gc = (m5 > m25) and any(float(ma5.iloc[i - d]) <= float(ma25.iloc[i - d]) for d in range(1, 13))
        lim_buy = min(max(c_now - atr * 0.35, c_now * 0.992), c_now * 0.997)
        sl_buy_lim = max(min(max(float(recent_low_3d.iloc[i]) - spread_px, lim_buy - atr * 1.2), lim_buy * 0.992), lim_buy * 0.975)
        sl_buy_dir = max(min(max(float(recent_low_3d.iloc[i]) - spread_px, c_now - atr * 1.4), c_now * 0.992), c_now * 0.975)

        if (c_now < m5 < m25 < m75) and (l_now <= float(bb_lower.iloc[i])) and is_bull_bar and (kairi_25 <= -3.5):
            cands.append(("dsc", "LONG", "direct", c_now, min(float(recent_low_3d.iloc[i]) - spread_px, c_now * 0.975)))
        if (daily_chg < FX_CONFIG["MAX_DAILY_GAIN"]) and (kairi_5 < FX_CONFIG["MAX_KAIRI_5MA"]) and had_gc and (macd_now > 0) and (macd_now >= macd_prev) and (l_now < m25) and (c_now >= m25) and is_strong_bull and (float(ma25_slope_5d.iloc[i]) >= -0.05) and (m25 > m75):
            cands.append(("ma25", "LONG", "limit", lim_buy, sl_buy_lim))
        if (c_now > m25 > m75) and (m25 > m25_prev) and (m75 > m75_prev) and (r_now > 42.0) and (c_now > o_now) and (c_now > c_prev) and is_bull_bar and (min(kairi_5, kairi_5_prev) <= -1.0):
            cands.append(("ma5", "LONG", "limit", lim_buy, sl_buy_lim))
        if (daily_chg < FX_CONFIG["MAX_DAILY_GAIN"]) and (m75 > m75_prev) and (m25 > m75) and (r_prev <= 38.0) and (r_now > r_prev) and (((c_now - float(high_30d.iloc[i])) / float(high_30d.iloc[i]) * 100) >= FX_CONFIG["MAX_DROP_30D_HIGH"]) and (c_now > o_now):
            cands.append(("rsi", "LONG", "direct", c_now, sl_buy_dir))

        # --- 【売り (SHORT)】 ---
        is_bear_bar = (c_now < o_now) or ((h_now - c_now) > (c_now - l_now))
        is_strong_bear = (c_now < o_now) and (close_pos <= 0.40)
        had_dc = (m5 < m25) and any(float(ma5.iloc[i - d]) >= float(ma25.iloc[i - d]) for d in range(1, 13))
        lim_sell = max(min(c_now + atr * 0.35, c_now * 1.008), c_now * 1.003)
        sl_sell_lim = min(max(min(float(recent_high_3d.iloc[i]) + spread_px, lim_sell + atr * 1.2), lim_sell * 1.008), lim_sell * 1.025)
        sl_sell_dir = min(max(min(float(recent_high_3d.iloc[i]) + spread_px, c_now + atr * 1.4), c_now * 1.008), c_now * 1.025)

        if (c_now > m5 > m25 > m75) and (h_now >= float(bb_upper.iloc[i])) and is_bear_bar and (kairi_25 >= 3.5):
            cands.append(("dsc", "SHORT", "direct", c_now, max(float(recent_high_3d.iloc[i]) + spread_px, c_now * 1.025)))
        if (daily_chg > -FX_CONFIG["MAX_DAILY_GAIN"]) and (kairi_5 > -FX_CONFIG["MAX_KAIRI_5MA"]) and had_dc and (macd_now < 0) and (macd_now <= macd_prev) and (h_now > m25) and (c_now <= m25) and is_strong_bear and (float(ma25_slope_5d.iloc[i]) <= 0.05) and (m25 < m75):
            cands.append(("ma25", "SHORT", "limit", lim_sell, sl_sell_lim))
        if (c_now < m25 < m75) and (m25 < m25_prev) and (m75 < m75_prev) and (r_now < 58.0) and (c_now < o_now) and (c_now < c_prev) and is_bear_bar and (max(kairi_5, kairi_5_prev) >= 1.0):
            cands.append(("ma5", "SHORT", "limit", lim_sell, sl_sell_lim))
        if (daily_chg > -FX_CONFIG["MAX_DAILY_GAIN"]) and (m75 < m75_prev) and (m25 < m75) and (r_prev >= 62.0) and (r_now < r_prev) and (((float(low_30d.iloc[i]) - c_now) / float(low_30d.iloc[i]) * 100) >= FX_CONFIG["MAX_DROP_30D_HIGH"]) and (c_now < o_now):
            cands.append(("rsi", "SHORT", "direct", c_now, sl_sell_dir))

        # --- 【5位：三角保ち合いブレイク（買い・売り両対応）】 ---
        bw_now, bw_q20 = float(bb_width.iloc[i]), float(bb_width_q20.iloc[i])
        cont_v = float(contraction.iloc[i]) if pd.notna(contraction.iloc[i]) else 1.0
        if pd.notna(bw_q20) and (bw_now <= bw_q20) and (cont_v <= 0.60) and (-1.2 <= kairi_25 <= 1.2):
            stop_b = float(recent_high_10d.iloc[i]) + spread_px
            if (macd_now > macd_s) and (0.08 <= ((stop_b - c_now) / c_now * 100) <= 1.5):
                sl_sq_b = min(max(float(recent_low_10d.iloc[i]) - spread_px, stop_b - atr * 1.5), stop_b * 0.990)
                cands.append(("squeeze", "LONG", "stop", stop_b, sl_sq_b))
            stop_s = float(recent_low_10d.iloc[i]) - spread_px
            if (macd_now < macd_s) and (0.08 <= ((c_now - stop_s) / c_now * 100) <= 1.5):
                sl_sq_s = max(min(float(recent_high_10d.iloc[i]) + spread_px, stop_s + atr * 1.5), stop_s * 1.010)
                cands.append(("squeeze", "SHORT", "stop", stop_s, sl_sq_s))

        for st_key, side, mode, ep_ref, sl_p in cands:
            signals.append({
                "ticker": ticker, "pair": pair_name, "base_ccy": base_ccy, "quote_ccy": quote_ccy,
                "spread_px": spread_px, "strategy": st_key, "side": side, "mode": mode,
                "signal_date": d_key, "sig_idx": i, "c_now": c_now, "entry_ref": ep_ref,
                "sl": sl_p, "atr_pct": atr_pct,
            })

    return signals
# ==============================================================================
# backtest_fx.py [Part 4 / 6]
# 1時間足約定・出口シミュレーション（買い＆売り両対応）
# ==============================================================================
def simulate_fx_trade(
    df_daily: pd.DataFrame,
    df_intra: pd.DataFrame | None,
    sig: dict[str, Any],
    use_m4: bool,
    adj_tp: bool,
    ma5_keep: bool,
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    if df_intra is None or df_intra.empty:
        return None

    sig_idx = sig["sig_idx"]
    n = len(df_daily)
    if sig_idx + 1 >= n:
        return None

    sig_date = df_daily.index[sig_idx].date()
    end_idx = min(sig_idx + FX_CONFIG["MAX_HOLD_DAYS"], n - 1)
    end_date = df_daily.index[end_idx].date()

    mask = (df_intra.index.date > sig_date) & (df_intra.index.date <= end_date)
    sub_m = df_intra.loc[mask]
    if sub_m.empty:
        return None

    first_day = sub_m.index.date[0]
    day1_bars = sub_m[sub_m.index.date == first_day]
    if day1_bars.empty:
        return None

    side = sig["side"]
    mode = sig["mode"]
    ep_ref = sig["entry_ref"]
    sl = sig["sl"]
    spread_px = sig["spread_px"]

    actual_entry = None
    entry_time = None

    for ts, bar in day1_bars.iterrows():
        b_open, b_high, b_low = float(bar["Open"]), float(bar["High"]), float(bar["Low"])
        if side == "LONG":
            if mode == "limit":
                if ts == day1_bars.index[0] and b_open <= sl:
                    return None
                if b_low < ep_ref or (abs(b_low - ep_ref) <= 1e-8 and rng.random() < FX_CONFIG["EXACT_TOUCH_FILL_PROB"]):
                    actual_entry = min(b_open, ep_ref) + spread_px
                    entry_time = ts
                    break
            elif mode == "stop":
                if b_open <= sl or b_open > ep_ref * 1.005:
                    return None
                if b_high >= ep_ref:
                    actual_entry = max(b_open, ep_ref) + spread_px
                    entry_time = ts
                    break
            else:
                if b_open <= sl:
                    return None
                actual_entry = b_open + spread_px
                entry_time = ts
                break
        else:
            if mode == "limit":
                if ts == day1_bars.index[0] and b_open >= sl:
                    return None
                if b_high > ep_ref or (abs(b_high - ep_ref) <= 1e-8 and rng.random() < FX_CONFIG["EXACT_TOUCH_FILL_PROB"]):
                    actual_entry = max(b_open, ep_ref) - spread_px
                    entry_time = ts
                    break
            elif mode == "stop":
                if b_open >= sl or b_open < ep_ref * 0.995:
                    return None
                if b_low <= ep_ref:
                    actual_entry = min(b_open, ep_ref) - spread_px
                    entry_time = ts
                    break
            else:
                if b_open >= sl:
                    return None
                actual_entry = b_open - spread_px
                entry_time = ts
                break

    if actual_entry is None or entry_time is None:
        return None

    st = sig["strategy"]
    use_adj = adj_tp and not (st == "ma5" and ma5_keep)
    tp_pct, trig_pct = get_pair_vol_multipliers(sig["atr_pct"], use_adj)

    if side == "LONG":
        risk_dist = max(actual_entry - sl, actual_entry * 0.004)
        if st == "dsc":
            actual_tp = actual_entry * 1.028
            trail_trig = actual_tp
        elif st == "squeeze":
            actual_tp = actual_entry + risk_dist * 1.6
            trail_trig = actual_entry * 1.012
        else:
            actual_tp = actual_entry * (1.0 + tp_pct / 100.0)
            trail_trig = actual_entry * (1.0 + trig_pct / 100.0)
        actual_sl = sl
        be_trig = actual_entry * FX_CONFIG["DSC_BE_TRIG_MULT"]
        be_stop = actual_entry * FX_CONFIG["DSC_BE_LOCK_MULT"]
        cut5_px = actual_entry * 1.002
    else:
        risk_dist = max(sl - actual_entry, actual_entry * 0.004)
        if st == "dsc":
            actual_tp = actual_entry * 0.972
            trail_trig = actual_tp
        elif st == "squeeze":
            actual_tp = actual_entry - risk_dist * 1.6
            trail_trig = actual_entry * 0.988
        else:
            actual_tp = actual_entry * (1.0 - tp_pct / 100.0)
            trail_trig = actual_entry * (1.0 - trig_pct / 100.0)
        actual_sl = sl
        be_trig = actual_entry * (2.0 - FX_CONFIG["DSC_BE_TRIG_MULT"])
        be_stop = actual_entry * (2.0 - FX_CONFIG["DSC_BE_LOCK_MULT"])
        cut5_px = actual_entry * 0.998

    rr = abs(actual_tp - actual_entry) / max(risk_dist, 1e-8)
    if (mode == "limit" and rr < FX_CONFIG["MIN_RR_LIMIT"]) or (st == "rsi" and rr < FX_CONFIG["MIN_RR_DIRECT"]) or (st == "squeeze" and rr < FX_CONFIG["MIN_RR_SQUEEZE"]):
        return None

    after_entry = sub_m.loc[sub_m.index >= entry_time]
    hold_dates = sorted(list({ts.date() for ts in after_entry.index}))
    day5_date = hold_dates[4] if len(hold_dates) >= 5 else None

    exit_price = None
    exit_date = None
    trailing = False
    peak_px = actual_entry

    for b_idx, (ts, bar) in enumerate(after_entry.iterrows()):
        b_open, b_high, b_low, b_close = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"])
        cur_d = ts.date()
        is_last_bar = (b_idx == len(after_entry) - 1) or (after_entry.index[b_idx + 1].date() != cur_d)

        if side == "LONG":
            peak_px = max(peak_px, b_high)
            if b_low <= actual_sl:
                exit_price, exit_date = actual_sl, pd.Timestamp(cur_d)
                break
            if st == "dsc" and b_high >= be_trig:
                actual_sl = max(actual_sl, be_stop)
            if use_m4:
                if not trailing and b_high >= trail_trig:
                    trailing = True
                if trailing:
                    actual_sl = max(actual_sl, peak_px * 0.994)
                    if b_low <= actual_sl:
                        exit_price, exit_date = actual_sl, pd.Timestamp(cur_d)
                        break
                if day5_date is not None and cur_d == day5_date and is_last_bar and b_close < cut5_px:
                    exit_price, exit_date = b_close, pd.Timestamp(cur_d)
                    break
            elif b_high >= actual_tp:
                exit_price, exit_date = actual_tp, pd.Timestamp(cur_d)
                break
        else:
            peak_px = min(peak_px, b_low)
            if b_high >= actual_sl:
                exit_price, exit_date = actual_sl, pd.Timestamp(cur_d)
                break
            if st == "dsc" and b_low <= be_trig:
                actual_sl = min(actual_sl, be_stop)
            if use_m4:
                if not trailing and b_low <= trail_trig:
                    trailing = True
                if trailing:
                    actual_sl = min(actual_sl, peak_px * 1.006)
                    if b_high >= actual_sl:
                        exit_price, exit_date = actual_sl, pd.Timestamp(cur_d)
                        break
                if day5_date is not None and cur_d == day5_date and is_last_bar and b_close > cut5_px:
                    exit_price, exit_date = b_close, pd.Timestamp(cur_d)
                    break
            elif b_low <= actual_tp:
                exit_price, exit_date = actual_tp, pd.Timestamp(cur_d)
                break

    if exit_price is None:
        exit_price = float(after_entry.iloc[-1]["Close"])
        exit_date = pd.Timestamp(after_entry.index[-1].date())

    r_multiple = ((exit_price - actual_entry) / risk_dist) if side == "LONG" else ((actual_entry - exit_price) / risk_dist)
    return {
        "entry_date": pd.Timestamp(entry_time.date()),
        "exit_date": exit_date,
        "r_multiple": r_multiple,
    }
# ==============================================================================
# backtest_fx.py [Part 5 / 6]
# ポートフォリオ検証（1Rリスク固定資金管理・同一通貨相関制限・週末防御）
# ==============================================================================
def run_fx_portfolio(
    sim_signals: list[dict[str, Any]],
    corr_guard: bool,
) -> dict[str, Any]:
    if not sim_signals:
        return {}

    best_per_pair_day: dict[tuple[str, Any], dict[str, Any]] = {}
    for s in sim_signals:
        if corr_guard and s["signal_date"].weekday() == 4:
            continue
        k = (s["ticker"], s["signal_date"])
        if k not in best_per_pair_day or STRATEGY_PRIORITY[s["strategy"]] < STRATEGY_PRIORITY[best_per_pair_day[k]["strategy"]]:
            best_per_pair_day[k] = s

    sorted_sigs = sorted(best_per_pair_day.values(), key=lambda x: (x["entry_date"], STRATEGY_PRIORITY[x["strategy"]]))
    if not sorted_sigs:
        return {}

    all_dates = sorted(list({s["entry_date"] for s in sorted_sigs} | {s["exit_date"] for s in sorted_sigs}))
    sigs_by_entry: dict[Any, list[dict[str, Any]]] = {}
    for s in sorted_sigs:
        sigs_by_entry.setdefault(s["entry_date"], []).append(s)

    equity = float(FX_CONFIG["INITIAL_CAPITAL"])
    max_pos = FX_CONFIG["MAX_POSITIONS"]
    risk_pct = FX_CONFIG["RISK_PER_TRADE_PCT"] / 100.0
    active: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    peak_eq = equity
    max_dd = 0.0

    for cur_dt in all_dates:
        rem = []
        for pos in active:
            if pos["exit_date"] <= cur_dt:
                pnl = pos["risk_yen"] * pos["r_multiple"]
                equity += pnl
                trades.append({**pos, "pnl": pnl})
            else:
                rem.append(pos)
        active = rem

        if len(active) < max_pos and cur_dt in sigs_by_entry:
            for sig in sigs_by_entry[cur_dt]:
                if len(active) >= max_pos:
                    break
                if any(p["ticker"] == sig["ticker"] for p in active):
                    continue
                if corr_guard:
                    ccy_counts: dict[str, int] = {}
                    for p in active:
                        ccy_counts[p["base_ccy"]] = ccy_counts.get(p["base_ccy"], 0) + 1
                        ccy_counts[p["quote_ccy"]] = ccy_counts.get(p["quote_ccy"], 0) + 1
                    if ccy_counts.get(sig["base_ccy"], 0) >= 2 or ccy_counts.get(sig["quote_ccy"], 0) >= 2:
                        continue
                risk_yen = equity * risk_pct
                active.append({**sig, "risk_yen": risk_yen})

        peak_eq = max(peak_eq, equity)
        dd = ((equity - peak_eq) / peak_eq) * 100.0
        max_dd = min(max_dd, dd)
        history.append({"date": cur_dt, "equity_man": equity / 10000.0, "dd_pct": dd})

    for pos in active:
        pnl = pos["risk_yen"] * pos["r_multiple"]
        equity += pnl
        trades.append({**pos, "pnl": pnl})

    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    gp = sum(t["pnl"] for t in wins)
    gl = abs(sum(t["pnl"] for t in losses))
    pf = (gp / gl) if gl > 0 else 99.9
    win_rate = (len(wins) / len(trades) * 100.0) if trades else 0.0

    by_st: dict[str, dict[str, Any]] = {}
    for k in KEYS_5:
        st_t = [t for t in trades if t["strategy"] == k]
        st_w = [t for t in st_t if t["pnl"] > 0]
        by_st[k] = {
            "count": len(st_t),
            "win_rate": (len(st_w) / len(st_t) * 100.0) if st_t else 0.0,
            "pnl": sum(t["pnl"] for t in st_t),
        }

    long_t = [t for t in trades if t["side"] == "LONG"]
    short_t = [t for t in trades if t["side"] == "SHORT"]

    return {
        "count": len(trades), "win_rate": win_rate, "pf": pf,
        "final_equity": equity, "max_dd": max_dd, "by_strategy": by_st,
        "long_cnt": len(long_t), "long_pnl": sum(t["pnl"] for t in long_t),
        "short_cnt": len(short_t), "short_pnl": sum(t["pnl"] for t in short_t),
        "history": history,
    }
# ==============================================================================
# backtest_fx.py [Part 6 / 6]
# 4パターン比較グラフ画像生成・Discord送信・メイン実行
# ==============================================================================
def save_and_send_fx_chart(res_map: dict[str, dict[str, Any]]) -> None:
    if not all(res_map.get(k, {}).get("history") for k in PLAN_KEYS):
        return

    out_png = FX_CONFIG["OUT_PNG"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})

    colors = {"BASE": "#6B7280", "VOL_ALL": "#2563EB", "VOL_24": "#16A34A", "CORR_GUARD": "#111827"}
    styles = {"BASE": "--", "VOL_ALL": "-", "VOL_24": "-", "CORR_GUARD": "-"}
    for k in PLAN_KEYS:
        df_h = pd.DataFrame(res_map[k]["history"]).set_index("date")
        ax1.plot(df_h.index, df_h["equity_man"], label=PLAN_CONFIGS[k]["short"], color=colors[k], linestyle=styles[k], linewidth=1.8)

    ax1.axhline(FX_CONFIG["INITIAL_CAPITAL"] / 10000.0, color="black", linestyle=":", alpha=0.5)
    ax1.set_title("FX Swing Backtest (15 Major Pairs / Long & Short / 1H 730d)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Equity (10k JPY)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", ncol=2, fontsize=9)

    best_k = max(PLAN_KEYS, key=lambda k: res_map[k]["final_equity"])
    df_base = pd.DataFrame(res_map["BASE"]["history"]).set_index("date")
    df_best = pd.DataFrame(res_map[best_k]["history"]).set_index("date")
    ax2.fill_between(df_base.index, df_base["dd_pct"], 0, color="#888888", alpha=0.22, label="BASE DD (%)")
    ax2.plot(df_best.index, df_best["dd_pct"], color="#DC2626", linewidth=1.4, label=f"Best ({best_k}) DD (%)")
    ax2.set_ylabel("DD (%)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", fontsize=8.5)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)

    if WEBHOOK_URL:
        best_r = res_map[best_k]
        lines = ["📊 **FXスイング バックテスト比較（メジャー15通貨・買い＆売り両対応・730日1H）**"]
        for k in PLAN_KEYS:
            r = res_map[k]
            lines.append(
                f"・{PLAN_CONFIGS[k]['label']}：{r['count']}回 / 勝率 **{r['win_rate']:.1f}%** / "
                f"PF **{r['pf']:.2f}** / MDD {r['max_dd']:.1f}% / 最終 **{r['final_equity']/10000:,.1f}万**"
            )
        lines.append(f"\n📌 **最優秀（{PLAN_CONFIGS[best_k]['short']}）内訳**")
        lines.append(f"・方向別：買い {best_r['long_cnt']}回 ({best_r['long_pnl']/10000:+.1f}万) / 売り {best_r['short_cnt']}回 ({best_r['short_pnl']/10000:+.1f}万)")
        for sk in KEYS_5:
            sd = best_r["by_strategy"][sk]
            lines.append(f"・{STRATEGY_LABELS[sk]}：{sd['count']}回 / 勝率 {sd['win_rate']:.1f}% / {sd['pnl']/10000:+.1f}万")

        with open(out_png, "rb") as f:
            res = requests.post(WEBHOOK_URL, data={"content": "\n".join(lines)[:1950]}, files={"file": (out_png, f, "image/png")}, timeout=25)
            res.raise_for_status()
        print("Discord FXチャンネルに結果を送信しました。")

def main() -> None:
    print("FXメジャー15通貨ペアの日足・1時間足データを取得中...")
    daily_map, intra_map = fetch_all_fx_data()
    if not daily_map:
        print("データ取得失敗のため終了します。")
        return

    cutoff_date = (datetime.datetime.now() - datetime.timedelta(days=FX_CONFIG["LOOKBACK_DAYS"])).date()
    mode_maps = {tk: build_pair_trend_mode_map(df) for tk, df in daily_map.items()}
    raw_signals: list[dict[str, Any]] = []
    for tk, df_d in daily_map.items():
        raw_signals.extend(extract_fx_signals(tk, df_d, cutoff_date))

    print(f"シグナル候補抽出完了: {len(raw_signals)}件 → 4パターン検証中...")
    res_map: dict[str, dict[str, Any]] = {}
    for pk in PLAN_KEYS:
        cfg = PLAN_CONFIGS[pk]
        rng = np.random.default_rng(42)
        sim_sigs = [
            {**s, **sim}
            for s in raw_signals
            if (sim := simulate_fx_trade(
                daily_map[s["ticker"]], intra_map.get(s["ticker"]),
                s, mode_maps[s["ticker"]].get(s["signal_date"].date(), False),
                cfg["adj_tp"], cfg["ma5_keep"], rng,
            )) is not None
        ]
        res_map[pk] = run_fx_portfolio(sim_sigs, cfg["corr_guard"])
        r = res_map[pk]
        if r:
            print(f"[{PLAN_CONFIGS[pk]['label']}] {r['count']}回 | 勝率:{r['win_rate']:.1f}% | PF:{r['pf']:.2f} | MDD:{r['max_dd']:.1f}% | 最終:{r['final_equity']/10000:,.1f}万円")

    save_and_send_fx_chart(res_map)

if __name__ == "__main__":
    main()
