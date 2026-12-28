# ==============================================================================
# backtest_fx_v4.py [Part 1 / 4]
# FX専用スイング V4：段数別ダイナミックTP ＋ EMA50トレンド崩壊撤退検証
# ==============================================================================
import datetime
import logging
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

FX_V4_CONFIG = {
    "INITIAL_CAPITAL": 1_000_000,       # 初期資金 100万円
    "MAX_POSITIONS": 3,                 # 最大同時保有3通貨ペア
    "DAILY_PERIOD": "3y",
    "INTRADAY_PERIOD": "730d",
    "INTRADAY_INTERVAL": "1h",
    "LOOKBACK_DAYS": 725,
    "MAX_HOLD_BARS_1H": 360,            # 最大保有約15営業日
    "OUT_PNG": "backtest_fx_v4.png",
}

WEBHOOK_URL = os.environ.get("DISCORD_FX_WEBHOOK_URL", "").strip()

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

CCY_RATE_RANK: dict[str, float] = {
    "USD": 4.25, "GBP": 4.25, "AUD": 4.10, "NZD": 3.75,
    "CAD": 3.00, "EUR": 2.50, "JPY": 0.50, "CHF": 0.25,
}

# tp_by_leg: (1段目のみ時のTP倍率, 2段目約定時のTP倍率, 3段目約定時のTP倍率)
V4_KEYS = ("V3_BASE", "DYN_TP_123", "EMA50_GUARD", "EMA50_RISK2")
V4_PLANS: dict[str, dict[str, Any]] = {
    "V3_BASE":     {"weights": (1.0, 2.0, 3.0), "step_atr": 0.65, "sl_atr": 2.3, "tp_by_leg": (0.65, 0.57, 0.49), "ema50_cut": False, "risk_pct": 1.5, "label": "V3基準（1:2:3 / 一律TP / 1.5%リスク）",        "short": "V3: Base 1:2:3"},
    "DYN_TP_123":  {"weights": (1.0, 2.0, 3.0), "step_atr": 0.65, "sl_atr": 2.3, "tp_by_leg": (1.35, 0.60, 0.42), "ema50_cut": False, "risk_pct": 1.5, "label": "Plan1（1段目1.35ATR伸ばし＋ナンピン逃げ切り）", "short": "P1: Dynamic TP"},
    "EMA50_GUARD": {"weights": (1.0, 2.0, 3.0), "step_atr": 0.65, "sl_atr": 2.3, "tp_by_leg": (1.35, 0.60, 0.42), "ema50_cut": True,  "risk_pct": 1.5, "label": "Plan2（Plan1＋日足EMA50崩壊の早期撤退）",       "short": "P2: +EMA50 Cut"},
    "EMA50_RISK2": {"weights": (1.0, 2.0, 3.0), "step_atr": 0.65, "sl_atr": 2.3, "tp_by_leg": (1.35, 0.60, 0.42), "ema50_cut": True,  "risk_pct": 2.2, "label": "Plan3（Plan2＋最大リスク2.2%へ資金最適化）",     "short": "P3: +EMA50 (2.2%)"},
}
# ==============================================================================
# backtest_fx_v4.py [Part 2 / 4]
# OHLC正規化・ADX14計算・データ取得・シグナル抽出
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

def calc_adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up_move = high.diff()
    dn_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0), index=high.index)
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    plus_di = 100.0 * (plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0, np.nan))
    minus_di = 100.0 * (minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr.replace(0, np.nan))
    dx = 100.0 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    return dx.ewm(alpha=1.0 / period, adjust=False).mean()

def fetch_all_fx_data() -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    daily_map: dict[str, pd.DataFrame] = {}
    intra_map: dict[str, pd.DataFrame] = {}
    for ticker in FX_PAIRS:
        try:
            raw_d = yf.download(ticker, period=FX_V4_CONFIG["DAILY_PERIOD"], interval="1d", progress=False)
            df_d = normalize_ohlc_df(raw_d)
            if df_d is not None and len(df_d) >= 100:
                df_d["EMA50"] = df_d["Close"].ewm(span=50, adjust=False).mean()
                daily_map[ticker] = df_d
            raw_h = yf.download(ticker, period=FX_V4_CONFIG["INTRADAY_PERIOD"], interval=FX_V4_CONFIG["INTRADAY_INTERVAL"], progress=False)
            df_h = normalize_ohlc_df(raw_h)
            if df_h is not None and not df_h.empty:
                df_h.index = df_h.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df_h.index.tz is None else df_h.index.tz_convert("Asia/Tokyo")
                intra_map[ticker] = df_h
        except Exception as e:
            print(f"[Warn] {ticker} 取得失敗: {e}")
    return daily_map, intra_map

def extract_fx_v4_signals(ticker: str, df: pd.DataFrame, cutoff_date: datetime.date) -> list[dict[str, Any]]:
    pair_name, base_ccy, quote_ccy, spread_pips, pip_size = FX_PAIRS[ticker]
    spread_px = spread_pips * pip_size
    rate_diff = CCY_RATE_RANK.get(base_ccy, 0.0) - CCY_RATE_RANK.get(quote_ccy, 0.0)

    close, open_p, high, low = df["Close"], df["Open"], df["High"], df["Low"]
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = df["EMA50"]
    ema100 = close.ewm(span=100, adjust=False).mean()
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    adx14 = calc_adx(high, low, close, 14)
    dc_high = high.rolling(20).max()
    dc_low = low.rolling(20).min()

    signals: list[dict[str, Any]] = []
    dates = df.index
    for i in range(100, len(df) - 1):
        d_key = dates[i]
        if d_key.date() < cutoff_date or d_key.weekday() == 4:
            continue
        c_now, c_prev = float(close.iloc[i]), float(close.iloc[i - 1])
        o_now, h_now, l_now = float(open_p.iloc[i]), float(high.iloc[i]), float(low.iloc[i])
        e20, e50, e100 = float(ema20.iloc[i]), float(ema50.iloc[i]), float(ema100.iloc[i])
        atr = float(atr14.iloc[i])
        adx = float(adx14.iloc[i]) if pd.notna(adx14.iloc[i]) else 0.0
        if c_now <= 0 or pd.isna(atr) or atr <= 0 or adx < 20.0:
            continue

        if rate_diff >= 0.5 and (c_now > e50 > e100):
            if (c_now > e20) and (l_now <= e20 * 1.001) and (c_now > o_now) and (c_now > c_prev):
                signals.append({"ticker": ticker, "pair": pair_name, "base_ccy": base_ccy, "quote_ccy": quote_ccy, "spread_px": spread_px, "strategy": "pullback", "side": "LONG", "mode": "direct", "signal_date": d_key, "sig_idx": i, "entry_ref": c_now, "atr": atr, "adx": adx})
            elif 0.0 < (float(dc_high.iloc[i]) - c_now) <= atr * 1.2:
                signals.append({"ticker": ticker, "pair": pair_name, "base_ccy": base_ccy, "quote_ccy": quote_ccy, "spread_px": spread_px, "strategy": "breakout", "side": "LONG", "mode": "stop", "signal_date": d_key, "sig_idx": i, "entry_ref": float(dc_high.iloc[i]) + spread_px, "atr": atr, "adx": adx})

        if rate_diff <= -0.5 and (c_now < e50 < e100):
            if (c_now < e20) and (h_now >= e20 * 0.999) and (c_now < o_now) and (c_now < c_prev):
                signals.append({"ticker": ticker, "pair": pair_name, "base_ccy": base_ccy, "quote_ccy": quote_ccy, "spread_px": spread_px, "strategy": "pullback", "side": "SHORT", "mode": "direct", "signal_date": d_key, "sig_idx": i, "entry_ref": c_now, "atr": atr, "adx": adx})
            elif 0.0 < (c_now - float(dc_low.iloc[i])) <= atr * 1.2:
                signals.append({"ticker": ticker, "pair": pair_name, "base_ccy": base_ccy, "quote_ccy": quote_ccy, "spread_px": spread_px, "strategy": "breakout", "side": "SHORT", "mode": "stop", "signal_date": d_key, "sig_idx": i, "entry_ref": float(dc_low.iloc[i]) - spread_px, "atr": atr, "adx": adx})

    return signals
# ==============================================================================
# backtest_fx_v4.py [Part 3 / 4]
# 段数別ダイナミックTP ＋ EMA50トレンド崩壊早期撤退シミュレーション
# ==============================================================================
def simulate_fx_v4_campaign(
    df_daily: pd.DataFrame,
    df_intra: pd.DataFrame | None,
    sig: dict[str, Any],
    weights: tuple[float, ...],
    step_atr: float,
    sl_atr: float,
    tp_by_leg: tuple[float, ...],
    ema50_cut: bool,
) -> dict[str, Any] | None:
    if df_intra is None or df_intra.empty:
        return None

    sig_idx = sig["sig_idx"]
    if sig_idx + 1 >= len(df_daily):
        return None

    sig_date = df_daily.index[sig_idx].date()
    sub_all = df_intra.loc[df_intra.index.date > sig_date]
    if sub_all.empty:
        return None

    first_day = sub_all.index.date[0]
    day1_bars = sub_all[sub_all.index.date == first_day]
    if day1_bars.empty:
        return None

    side = sig["side"]
    mode = sig["mode"]
    ep_ref = sig["entry_ref"]
    atr = sig["atr"]
    spread_px = sig["spread_px"]

    leg1_entry = None
    entry_time = None

    for ts, bar in day1_bars.iterrows():
        b_open, b_high, b_low = float(bar["Open"]), float(bar["High"]), float(bar["Low"])
        if side == "LONG":
            if mode == "stop":
                if b_open > ep_ref + atr * 0.5:
                    return None
                if b_high >= ep_ref:
                    leg1_entry = max(b_open, ep_ref) + spread_px
                    entry_time = ts
                    break
            else:
                leg1_entry = b_open + spread_px
                entry_time = ts
                break
        else:
            if mode == "stop":
                if b_open < ep_ref - atr * 0.5:
                    return None
                if b_low <= ep_ref:
                    leg1_entry = min(b_open, ep_ref) - spread_px
                    entry_time = ts
                    break
            else:
                leg1_entry = b_open - spread_px
                entry_time = ts
                break

    if leg1_entry is None or entry_time is None:
        return None

    max_legs = len(weights)
    if side == "LONG":
        hard_sl = leg1_entry - atr * sl_atr
        leg_triggers = [leg1_entry - atr * step_atr * k for k in range(max_legs)]
        worst_loss_units = sum(w * max(0.0, trig - hard_sl) for w, trig in zip(weights, leg_triggers))
    else:
        hard_sl = leg1_entry + atr * sl_atr
        leg_triggers = [leg1_entry + atr * step_atr * k for k in range(max_legs)]
        worst_loss_units = sum(w * max(0.0, hard_sl - trig) for w, trig in zip(weights, leg_triggers))

    if worst_loss_units <= 0:
        return None

    ema50_by_date: dict[datetime.date, float] = {
        idx.date(): float(val) for idx, val in df_daily["EMA50"].items() if pd.notna(val)
    }

    filled_legs: list[tuple[float, float]] = [(leg1_entry, weights[0])]
    next_leg_idx = 1

    after_entry = sub_all.loc[sub_all.index >= entry_time].iloc[: FX_V4_CONFIG["MAX_HOLD_BARS_1H"]]
    if after_entry.empty:
        return None

    exit_price = None
    exit_date = None

    for b_idx, (ts, bar) in enumerate(after_entry.iterrows()):
        b_open, b_high, b_low, b_close = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"])
        cur_d = ts.date()
        is_last_bar = (b_idx == len(after_entry) - 1) or (after_entry.index[b_idx + 1].date() != cur_d)

        # 1. ハード損切り（最大許容逆行ライン）
        if side == "LONG" and b_low <= hard_sl:
            exit_price = min(b_open, hard_sl) if ts > entry_time else hard_sl
            exit_date = pd.Timestamp(cur_d)
            break
        if side == "SHORT" and b_high >= hard_sl:
            exit_price = max(b_open, hard_sl) if ts > entry_time else hard_sl
            exit_date = pd.Timestamp(cur_d)
            break

        # 2. 追加ナンピン約定チェック
        while next_leg_idx < max_legs:
            trig_px = leg_triggers[next_leg_idx]
            if side == "LONG" and b_low <= trig_px:
                filled_legs.append((min(b_open, trig_px) + spread_px, weights[next_leg_idx]))
                next_leg_idx += 1
            elif side == "SHORT" and b_high >= trig_px:
                filled_legs.append((max(b_open, trig_px) - spread_px, weights[next_leg_idx]))
                next_leg_idx += 1
            else:
                break

        # 3. 段数別の動的TP（1段目のみなら大きく伸ばし、ナンピン後は逃げ切り）
        tot_w = sum(w for _, w in filled_legs)
        avg_entry = sum(px * w for px, w in filled_legs) / tot_w
        leg_tp_mult = tp_by_leg[min(len(filled_legs) - 1, len(tp_by_leg) - 1)]

        if side == "LONG":
            tp_px = avg_entry + atr * leg_tp_mult
            if b_high >= tp_px:
                exit_price, exit_date = tp_px, pd.Timestamp(cur_d)
                break
        else:
            tp_px = avg_entry - atr * leg_tp_mult
            if b_low <= tp_px:
                exit_price, exit_date = tp_px, pd.Timestamp(cur_d)
                break

        # 4. 日足確定時にEMA50トレンド崩壊していたら早期撤退（大損回避）
        if ema50_cut and is_last_bar and cur_d in ema50_by_date:
            e50_d = ema50_by_date[cur_d]
            if (side == "LONG" and b_close < e50_d - atr * 0.25) or (side == "SHORT" and b_close > e50_d + atr * 0.25):
                exit_price, exit_date = b_close, pd.Timestamp(cur_d)
                break

    if exit_price is None:
        exit_price = float(after_entry.iloc[-1]["Close"])
        exit_date = pd.Timestamp(after_entry.index[-1].date())

    raw_pnl_units = sum(w * ((exit_price - px) if side == "LONG" else (px - exit_price)) for px, w in filled_legs)
    r_multiple = raw_pnl_units / worst_loss_units

    return {
        "entry_date": pd.Timestamp(entry_time.date()),
        "exit_date": exit_date,
        "r_multiple": r_multiple,
        "legs_used": len(filled_legs),
    }
# ==============================================================================
# backtest_fx_v4.py [Part 4 / 4]
# ポートフォリオ比較・Discordグラフ送信・メイン実行
# ==============================================================================
def run_fx_v4_portfolio(sim_signals: list[dict[str, Any]], risk_pct_val: float) -> dict[str, Any]:
    best_per_pair_day: dict[tuple[str, Any], dict[str, Any]] = {}
    for s in sim_signals:
        k = (s["ticker"], s["signal_date"])
        if k not in best_per_pair_day or (s["strategy"] == "pullback" and best_per_pair_day[k]["strategy"] != "pullback"):
            best_per_pair_day[k] = s

    sorted_sigs = sorted(best_per_pair_day.values(), key=lambda x: (x["entry_date"], -x["adx"]))
    if not sorted_sigs:
        return {}

    all_dates = sorted(list({s["entry_date"] for s in sorted_sigs} | {s["exit_date"] for s in sorted_sigs}))
    sigs_by_entry: dict[Any, list[dict[str, Any]]] = {}
    for s in sorted_sigs:
        sigs_by_entry.setdefault(s["entry_date"], []).append(s)

    equity = float(FX_V4_CONFIG["INITIAL_CAPITAL"])
    max_pos = FX_V4_CONFIG["MAX_POSITIONS"]
    risk_pct = risk_pct_val / 100.0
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
                ccy_counts: dict[str, int] = {}
                for p in active:
                    ccy_counts[p["base_ccy"]] = ccy_counts.get(p["base_ccy"], 0) + 1
                    ccy_counts[p["quote_ccy"]] = ccy_counts.get(p["quote_ccy"], 0) + 1
                if ccy_counts.get(sig["base_ccy"], 0) >= 2 or ccy_counts.get(sig["quote_ccy"], 0) >= 2:
                    continue
                active.append({**sig, "risk_yen": equity * risk_pct})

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
    avg_legs = float(np.mean([t["legs_used"] for t in trades])) if trades else 1.0

    return {
        "count": len(trades), "win_rate": win_rate, "pf": pf, "avg_legs": avg_legs,
        "final_equity": equity, "max_dd": max_dd, "history": history,
    }

def save_and_send_v4_chart(res_map: dict[str, dict[str, Any]]) -> None:
    valid_keys = [k for k in V4_KEYS if res_map.get(k, {}).get("history")]
    if not valid_keys:
        return
    out_png = FX_V4_CONFIG["OUT_PNG"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    colors = {"V3_BASE": "#6B7280", "DYN_TP_123": "#2563EB", "EMA50_GUARD": "#16A34A", "EMA50_RISK2": "#111827"}
    styles = {"V3_BASE": "--", "DYN_TP_123": "-", "EMA50_GUARD": "-", "EMA50_RISK2": "-"}
    for k in valid_keys:
        df_h = pd.DataFrame(res_map[k]["history"]).set_index("date")
        ax1.plot(df_h.index, df_h["equity_man"], label=V4_PLANS[k]["short"], color=colors[k], linestyle=styles[k], linewidth=1.8)
    ax1.axhline(FX_V4_CONFIG["INITIAL_CAPITAL"] / 10000.0, color="black", linestyle=":", alpha=0.5)
    ax1.set_title("FX Swing V4: Dynamic Leg TP + EMA50 Trend-Break Cut [1H 730d]", fontsize=12.5, fontweight="bold")
    ax1.set_ylabel("Equity (10k JPY)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", ncol=2, fontsize=9)

    best_k = max(valid_keys, key=lambda k: res_map[k]["final_equity"])
    df_best = pd.DataFrame(res_map[best_k]["history"]).set_index("date")
    ax2.fill_between(df_best.index, df_best["dd_pct"], 0, color="#DC2626", alpha=0.25, label=f"Best ({best_k}) DD (%)")
    ax2.plot(df_best.index, df_best["dd_pct"], color="#DC2626", linewidth=1.3)
    ax2.set_ylabel("DD (%)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", fontsize=8.5)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)

    if WEBHOOK_URL:
        lines = ["📊 **FX専用ロジック V4 検証結果（段数別ダイナミックTP ＋ EMA50早期撤退）**"]
        for k in valid_keys:
            r = res_map[k]
            lines.append(
                f"・{V4_PLANS[k]['label']}：{r['count']}回 / 勝率 **{r['win_rate']:.1f}%** / "
                f"PF **{r['pf']:.2f}** / 平均 {r['avg_legs']:.2f}段 / MDD {r['max_dd']:.1f}% / 最終 **{r['final_equity']/10000:,.1f}万**"
            )
        with open(out_png, "rb") as f:
            res = requests.post(WEBHOOK_URL, data={"content": "\n".join(lines)[:1950]}, files={"file": (out_png, f, "image/png")}, timeout=25)
            res.raise_for_status()
        print("Discord FXチャンネルにV4結果を送信しました。")

def main() -> None:
    print("FX専用ロジック V4（段数別TP＋EMA50早期撤退）：データ取得中...")
    daily_map, intra_map = fetch_all_fx_data()
    if not daily_map:
        return
    cutoff_date = (datetime.datetime.now() - datetime.timedelta(days=FX_V4_CONFIG["LOOKBACK_DAYS"])).date()
    raw_signals: list[dict[str, Any]] = []
    for tk, df_d in daily_map.items():
        raw_signals.extend(extract_fx_v4_signals(tk, df_d, cutoff_date))

    res_map: dict[str, dict[str, Any]] = {}
    for pk in V4_KEYS:
        cfg = V4_PLANS[pk]
        sim_sigs = [
            {**s, **sim}
            for s in raw_signals
            if (sim := simulate_fx_v4_campaign(
                daily_map[s["ticker"]], intra_map.get(s["ticker"]), s,
                cfg["weights"], cfg["step_atr"], cfg["sl_atr"], cfg["tp_by_leg"], cfg["ema50_cut"],
            )) is not None
        ]
        res_map[pk] = run_fx_v4_portfolio(sim_sigs, cfg["risk_pct"])
        r = res_map[pk]
        if r:
            print(f"[{cfg['label']}] {r['count']}回 | 勝率:{r['win_rate']:.1f}% | PF:{r['pf']:.2f} | 平均:{r['avg_legs']:.2f}段 | MDD:{r['max_dd']:.1f}% | 最終:{r['final_equity']/10000:,.1f}万円")

    save_and_send_v4_chart(res_map)

if __name__ == "__main__":
    main()
