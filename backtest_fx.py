# ==============================================================================
# backtest_fx_v2.py [Part 1 / 5]
# FX専用スイングバックテスト（順張りブレイク＋ATR追従＋ADX＋金利差フィルター）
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

FX_V2_CONFIG = {
    "INITIAL_CAPITAL": 1_000_000,       # 初期資金 100万円
    "MAX_POSITIONS": 3,                 # 最大同時保有3枠
    "RISK_PER_TRADE_PCT": 1.0,          # 1トレード損失許容（口座の1.0%）
    "DAILY_PERIOD": "3y",
    "INTRADAY_PERIOD": "730d",
    "INTRADAY_INTERVAL": "1h",
    "LOOKBACK_DAYS": 725,
    "SL_ATR_MULT": 1.5,                 # 初期損切り幅 = 1.5 × 日足ATR14
    "TRAIL_ATR_MULT": 2.0,              # トレーリング幅 = 2.0 × 日足ATR14
    "BE_TRIGGER_R": 1.2,                # +1.2R到達で建値ロック(+0.1R)
    "MAX_HOLD_BARS_1H": 360,            # 最大保有約15営業日（360時間足）
    "OUT_PNG": "backtest_fx_v2.png",
}

WEBHOOK_URL = os.environ.get("DISCORD_FX_WEBHOOK_URL", "").strip()

# メジャー15通貨ペア: (表示名, 基軸通貨, 決済通貨, 往復スプレッドpips, 1pip価格単位)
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

# 主要通貨の相対金利ランク（キャリートレード方向判定用：高金利買い・低金利売り）
CCY_RATE_RANK: dict[str, float] = {
    "USD": 4.25, "GBP": 4.25, "AUD": 4.10, "NZD": 3.75,
    "CAD": 3.00, "EUR": 2.50, "JPY": 0.50, "CHF": 0.25,
}

V2_KEYS = ("BASE_BRK", "ADX_BRK", "CARRY_BRK", "HYBRID_ALL")
V2_PLANS: dict[str, dict[str, Any]] = {
    "BASE_BRK":   {"use_adx": False, "use_carry": False, "use_pullback": False, "label": "Plan1: 20日ブレイク＋ATR追従",           "short": "P1: Donchian+ATR"},
    "ADX_BRK":    {"use_adx": True,  "use_carry": False, "use_pullback": False, "label": "Plan2: ＋ADX22トレンド強度制限",         "short": "P2: +ADX22"},
    "CARRY_BRK":  {"use_adx": True,  "use_carry": True,  "use_pullback": False, "label": "Plan3: ＋金利差（プラススワップ）方向限定", "short": "P3: +CarryBias"},
    "HYBRID_ALL": {"use_adx": True,  "use_carry": True,  "use_pullback": True,  "label": "Plan4: ブレイク＋EMA押し目ハイブリッド",   "short": "P4: Hybrid+Carry"},
}
# ==============================================================================
# backtest_fx_v2.py [Part 2 / 5]
# OHLC正規化・ADX14/ATR14計算・データ取得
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
            raw_d = yf.download(ticker, period=FX_V2_CONFIG["DAILY_PERIOD"], interval="1d", progress=False)
            df_d = normalize_ohlc_df(raw_d)
            if df_d is not None and len(df_d) >= 100:
                daily_map[ticker] = df_d

            raw_h = yf.download(ticker, period=FX_V2_CONFIG["INTRADAY_PERIOD"], interval=FX_V2_CONFIG["INTRADAY_INTERVAL"], progress=False)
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
# backtest_fx_v2.py [Part 3 / 5]
# FX専用シグナル抽出（20日高値/安値ブレイク ＋ EMA押し目・戻り）
# ==============================================================================
def extract_fx_v2_signals(
    ticker: str,
    df: pd.DataFrame,
    cutoff_date: datetime.date,
) -> list[dict[str, Any]]:
    pair_name, base_ccy, quote_ccy, spread_pips, pip_size = FX_PAIRS[ticker]
    spread_px = spread_pips * pip_size
    rate_diff = CCY_RATE_RANK.get(base_ccy, 0.0) - CCY_RATE_RANK.get(quote_ccy, 0.0)

    close, open_p, high, low = df["Close"], df["Open"], df["High"], df["Low"]
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema100 = close.ewm(span=100, adjust=False).mean()

    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    adx14 = calc_adx(high, low, close, 14)

    donchian_high_20 = high.rolling(20).max()
    donchian_low_20 = low.rolling(20).min()

    signals: list[dict[str, Any]] = []
    dates = df.index
    n = len(df)

    for i in range(100, n - 1):
        d_key = dates[i]
        if d_key.date() < cutoff_date or d_key.weekday() == 4:
            continue

        c_now, c_prev = float(close.iloc[i]), float(close.iloc[i - 1])
        o_now, h_now, l_now = float(open_p.iloc[i]), float(high.iloc[i]), float(low.iloc[i])
        e20, e50, e100 = float(ema20.iloc[i]), float(ema50.iloc[i]), float(ema100.iloc[i])
        atr = float(atr14.iloc[i])
        adx = float(adx14.iloc[i]) if pd.notna(adx14.iloc[i]) else 0.0
        if c_now <= 0 or pd.isna(atr) or atr <= 0:
            continue

        dc_hi = float(donchian_high_20.iloc[i])
        dc_lo = float(donchian_low_20.iloc[i])

        # 1. ドンチャン20日ブレイク（逆指値：トレンド初動〜加速）
        if (c_now > e50 > e100) and (0.0 < (dc_hi - c_now) <= atr * 1.2):
            stop_b = dc_hi + spread_px
            signals.append({
                "ticker": ticker, "pair": pair_name, "base_ccy": base_ccy, "quote_ccy": quote_ccy,
                "spread_px": spread_px, "rate_diff": rate_diff, "strategy": "breakout",
                "side": "LONG", "mode": "stop", "signal_date": d_key, "sig_idx": i,
                "entry_ref": stop_b, "atr": atr, "adx": adx,
            })

        if (c_now < e50 < e100) and (0.0 < (c_now - dc_lo) <= atr * 1.2):
            stop_s = dc_lo - spread_px
            signals.append({
                "ticker": ticker, "pair": pair_name, "base_ccy": base_ccy, "quote_ccy": quote_ccy,
                "spread_px": spread_px, "rate_diff": rate_diff, "strategy": "breakout",
                "side": "SHORT", "mode": "stop", "signal_date": d_key, "sig_idx": i,
                "entry_ref": stop_s, "atr": atr, "adx": adx,
            })

        # 2. パーフェクトオーダー中のEMA20押し目・戻り（成行）
        if (c_now > e20 > e50 > e100) and (l_now <= e20) and (c_now > o_now) and (c_now > c_prev):
            signals.append({
                "ticker": ticker, "pair": pair_name, "base_ccy": base_ccy, "quote_ccy": quote_ccy,
                "spread_px": spread_px, "rate_diff": rate_diff, "strategy": "pullback",
                "side": "LONG", "mode": "direct", "signal_date": d_key, "sig_idx": i,
                "entry_ref": c_now, "atr": atr, "adx": adx,
            })

        if (c_now < e20 < e50 < e100) and (h_now >= e20) and (c_now < o_now) and (c_now < c_prev):
            signals.append({
                "ticker": ticker, "pair": pair_name, "base_ccy": base_ccy, "quote_ccy": quote_ccy,
                "spread_px": spread_px, "rate_diff": rate_diff, "strategy": "pullback",
                "side": "SHORT", "mode": "direct", "signal_date": d_key, "sig_idx": i,
                "entry_ref": c_now, "atr": atr, "adx": adx,
            })

    return signals
# ==============================================================================
# backtest_fx_v2.py [Part 4 / 5]
# 1時間足約定・ATRシャンデリア追従・建値ガードシミュレーション
# ==============================================================================
def simulate_fx_v2_trade(
    df_daily: pd.DataFrame,
    df_intra: pd.DataFrame | None,
    sig: dict[str, Any],
) -> dict[str, Any] | None:
    if df_intra is None or df_intra.empty:
        return None

    sig_idx = sig["sig_idx"]
    n = len(df_daily)
    if sig_idx + 1 >= n:
        return None

    sig_date = df_daily.index[sig_idx].date()
    mask_after = df_intra.index.date > sig_date
    sub_all = df_intra.loc[mask_after]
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
    sl_dist = atr * FX_V2_CONFIG["SL_ATR_MULT"]
    trail_dist = atr * FX_V2_CONFIG["TRAIL_ATR_MULT"]

    actual_entry = None
    entry_time = None

    for ts, bar in day1_bars.iterrows():
        b_open, b_high, b_low = float(bar["Open"]), float(bar["High"]), float(bar["Low"])
        if side == "LONG":
            if mode == "stop":
                if b_open > ep_ref + atr * 0.5:
                    return None
                if b_high >= ep_ref:
                    actual_entry = max(b_open, ep_ref) + spread_px
                    entry_time = ts
                    break
            else:
                actual_entry = b_open + spread_px
                entry_time = ts
                break
        else:
            if mode == "stop":
                if b_open < ep_ref - atr * 0.5:
                    return None
                if b_low <= ep_ref:
                    actual_entry = min(b_open, ep_ref) - spread_px
                    entry_time = ts
                    break
            else:
                actual_entry = b_open - spread_px
                entry_time = ts
                break

    if actual_entry is None or entry_time is None:
        return None

    if side == "LONG":
        actual_sl = actual_entry - sl_dist
        be_trig = actual_entry + sl_dist * FX_V2_CONFIG["BE_TRIGGER_R"]
        be_stop = actual_entry + sl_dist * 0.1
    else:
        actual_sl = actual_entry + sl_dist
        be_trig = actual_entry - sl_dist * FX_V2_CONFIG["BE_TRIGGER_R"]
        be_stop = actual_entry - sl_dist * 0.1

    after_entry = sub_all.loc[sub_all.index >= entry_time].iloc[: FX_V2_CONFIG["MAX_HOLD_BARS_1H"]]
    if after_entry.empty:
        return None

    exit_price = None
    exit_date = None
    peak_px = actual_entry

    for ts, bar in after_entry.iterrows():
        b_open, b_high, b_low = float(bar["Open"]), float(bar["High"]), float(bar["Low"])
        cur_d = ts.date()

        if side == "LONG":
            if ts > entry_time and b_open <= actual_sl:
                exit_price, exit_date = b_open, pd.Timestamp(cur_d)
                break
            if b_low <= actual_sl:
                exit_price, exit_date = actual_sl, pd.Timestamp(cur_d)
                break
            peak_px = max(peak_px, b_high)
            if peak_px >= be_trig:
                actual_sl = max(actual_sl, be_stop, peak_px - trail_dist)
        else:
            if ts > entry_time and b_open >= actual_sl:
                exit_price, exit_date = b_open, pd.Timestamp(cur_d)
                break
            if b_high >= actual_sl:
                exit_price, exit_date = actual_sl, pd.Timestamp(cur_d)
                break
            peak_px = min(peak_px, b_low)
            if peak_px <= be_trig:
                actual_sl = min(actual_sl, be_stop, peak_px + trail_dist)

    if exit_price is None:
        exit_price = float(after_entry.iloc[-1]["Close"])
        exit_date = pd.Timestamp(after_entry.index[-1].date())

    r_multiple = ((exit_price - actual_entry) / sl_dist) if side == "LONG" else ((actual_entry - exit_price) / sl_dist)
    return {
        "entry_date": pd.Timestamp(entry_time.date()),
        "exit_date": exit_date,
        "r_multiple": r_multiple,
    }

# ==============================================================================
# backtest_fx_v2.py [Part 5 / 5]
# 4パターン比較シミュレーション・Discordグラフ通知・メイン起動
# ==============================================================================
def run_fx_v2_portfolio(
    sim_signals: list[dict[str, Any]],
    use_adx: bool,
    use_carry: bool,
    use_pullback: bool,
) -> dict[str, Any]:
    filtered: dict[tuple[str, Any], dict[str, Any]] = {}
    for s in sim_signals:
        if not use_pullback and s["strategy"] == "pullback":
            continue
        if use_adx and s["adx"] < 22.0:
            continue
        if use_carry:
            if s["side"] == "LONG" and s["rate_diff"] < 0.5:
                continue
            if s["side"] == "SHORT" and s["rate_diff"] > -0.5:
                continue

        k = (s["ticker"], s["signal_date"])
        if k not in filtered or (s["strategy"] == "breakout" and filtered[k]["strategy"] != "breakout"):
            filtered[k] = s

    sorted_sigs = sorted(filtered.values(), key=lambda x: (x["entry_date"], -x["adx"]))
    if not sorted_sigs:
        return {}

    all_dates = sorted(list({s["entry_date"] for s in sorted_sigs} | {s["exit_date"] for s in sorted_sigs}))
    sigs_by_entry: dict[Any, list[dict[str, Any]]] = {}
    for s in sorted_sigs:
        sigs_by_entry.setdefault(s["entry_date"], []).append(s)

    equity = float(FX_V2_CONFIG["INITIAL_CAPITAL"])
    max_pos = FX_V2_CONFIG["MAX_POSITIONS"]
    risk_pct = FX_V2_CONFIG["RISK_PER_TRADE_PCT"] / 100.0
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
    avg_r = float(np.mean([t["r_multiple"] for t in trades])) if trades else 0.0

    long_t = [t for t in trades if t["side"] == "LONG"]
    short_t = [t for t in trades if t["side"] == "SHORT"]

    return {
        "count": len(trades), "win_rate": win_rate, "pf": pf, "avg_r": avg_r,
        "final_equity": equity, "max_dd": max_dd,
        "long_cnt": len(long_t), "long_pnl": sum(t["pnl"] for t in long_t),
        "short_cnt": len(short_t), "short_pnl": sum(t["pnl"] for t in short_t),
        "history": history,
    }

def save_and_send_v2_chart(res_map: dict[str, dict[str, Any]]) -> None:
    valid_keys = [k for k in V2_KEYS if res_map.get(k, {}).get("history")]
    if not valid_keys:
        return

    out_png = FX_V2_CONFIG["OUT_PNG"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})

    colors = {"BASE_BRK": "#6B7280", "ADX_BRK": "#2563EB", "CARRY_BRK": "#16A34A", "HYBRID_ALL": "#111827"}
    styles = {"BASE_BRK": "--", "ADX_BRK": "-", "CARRY_BRK": "-", "HYBRID_ALL": "-"}
    for k in valid_keys:
        df_h = pd.DataFrame(res_map[k]["history"]).set_index("date")
        ax1.plot(df_h.index, df_h["equity_man"], label=V2_PLANS[k]["short"], color=colors[k], linestyle=styles[k], linewidth=1.8)

    ax1.axhline(FX_V2_CONFIG["INITIAL_CAPITAL"] / 10000.0, color="black", linestyle=":", alpha=0.5)
    ax1.set_title("FX Dedicated Logic V2 (Donchian + ATR Trail + ADX + Carry) [1H 730d]", fontsize=12.5, fontweight="bold")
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
        best_r = res_map[best_k]
        lines = ["📊 **FX専用ロジック V2 検証結果（20日ブレイク＋ATR追従＋ADX＋金利差）**"]
        for k in valid_keys:
            r = res_map[k]
            lines.append(
                f"・{V2_PLANS[k]['label']}：{r['count']}回 / 勝率 **{r['win_rate']:.1f}%** / "
                f"PF **{r['pf']:.2f}** / 平均 {r['avg_r']:+.2f}R / MDD {r['max_dd']:.1f}% / 最終 **{r['final_equity']/10000:,.1f}万**"
            )
        lines.append(f"\n📌 **最優秀（{V2_PLANS[best_k]['short']}）方向別内訳**")
        lines.append(f"・買い(LONG)：{best_r['long_cnt']}回 ({best_r['long_pnl']/10000:+.1f}万) / 売り(SHORT)：{best_r['short_cnt']}回 ({best_r['short_pnl']/10000:+.1f}万)")

        with open(out_png, "rb") as f:
            res = requests.post(WEBHOOK_URL, data={"content": "\n".join(lines)[:1950]}, files={"file": (out_png, f, "image/png")}, timeout=25)
            res.raise_for_status()
        print("Discord FXチャンネルにV2結果を送信しました。")

def main() -> None:
    print("FX専用ロジック V2：メジャー15通貨ペア データ取得中...")
    daily_map, intra_map = fetch_all_fx_data()
    if not daily_map:
        return

    cutoff_date = (datetime.datetime.now() - datetime.timedelta(days=FX_V2_CONFIG["LOOKBACK_DAYS"])).date()
    raw_signals: list[dict[str, Any]] = []
    for tk, df_d in daily_map.items():
        raw_signals.extend(extract_fx_v2_signals(tk, df_d, cutoff_date))

    sim_signals = [
        {**s, **sim}
        for s in raw_signals
        if (sim := simulate_fx_v2_trade(daily_map[s["ticker"]], intra_map.get(s["ticker"]), s)) is not None
    ]
    print(f"約定候補シミュレーション完了: {len(sim_signals)}件 → 4パターン比較中...")

    res_map: dict[str, dict[str, Any]] = {}
    for pk in V2_KEYS:
        cfg = V2_PLANS[pk]
        res_map[pk] = run_fx_v2_portfolio(sim_signals, cfg["use_adx"], cfg["use_carry"], cfg["use_pullback"])
        r = res_map[pk]
        if r:
            print(f"[{cfg['label']}] {r['count']}回 | 勝率:{r['win_rate']:.1f}% | PF:{r['pf']:.2f} | 平均:{r['avg_r']:+.2f}R | MDD:{r['max_dd']:.1f}% | 最終:{r['final_equity']/10000:,.1f}万円")

    save_and_send_v2_chart(res_map)

if __name__ == "__main__":
    main()

