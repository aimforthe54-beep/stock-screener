# ==============================================================================
# backtest_fx_v5.py [Part 1 / 4]
# FX専用スイング V5：日足環境認識 × 4時間足(H4)エントリー × 加重ナンピン(1:2:3)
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

FX_V5_CONFIG = {
    "INITIAL_CAPITAL": 1_000_000,       # 初期資金 100万円
    "MAX_POSITIONS": 3,                 # 最大同時保有3通貨ペア
    "DAILY_PERIOD": "3y",
    "INTRADAY_PERIOD": "730d",
    "INTRADAY_INTERVAL": "1h",
    "LOOKBACK_DAYS": 725,
    "MAX_HOLD_BARS_1H": 240,            # 最大保有約10営業日（240時間足）
    "OUT_PNG": "backtest_fx_v5.png",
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

V5_KEYS = ("H4_CARRY_R25", "H4_ALL_R25", "H4_ALL_R40", "H4_ALL_R55")
V5_PLANS: dict[str, dict[str, Any]] = {
    "H4_CARRY_R25": {"carry_only": True,  "risk_pct": 2.5, "label": "Plan1: 4H足×金利差限定（最大リスク2.5%）",   "short": "P1: H4+Carry (2.5%)"},
    "H4_ALL_R25":   {"carry_only": False, "risk_pct": 2.5, "label": "Plan2: 4H足×全方向順張り（最大リスク2.5%）", "short": "P2: H4 All (2.5%)"},
    "H4_ALL_R40":   {"carry_only": False, "risk_pct": 4.0, "label": "Plan3: 4H足×全方向（適正レバ: 4.0%）",       "short": "P3: H4 All (4.0%)"},
    "H4_ALL_R55":   {"carry_only": False, "risk_pct": 5.5, "label": "Plan4: 4H足×全方向（積極レバ: 5.5%）",       "short": "P4: H4 All (5.5%)"},
}

# ==============================================================================
# backtest_fx_v5.py [Part 2 / 4]
# データ取得・4時間足(H4)リサンプリング・マルチタイムフレームシグナル抽出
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
            raw_d = yf.download(ticker, period=FX_V5_CONFIG["DAILY_PERIOD"], interval="1d", progress=False)
            df_d = normalize_ohlc_df(raw_d)
            if df_d is not None and len(df_d) >= 100:
                df_d["EMA20"] = df_d["Close"].ewm(span=20, adjust=False).mean()
                df_d["EMA50"] = df_d["Close"].ewm(span=50, adjust=False).mean()
                df_d["ADX14"] = calc_adx(df_d["High"], df_d["Low"], df_d["Close"], 14)
                daily_map[ticker] = df_d
            raw_h = yf.download(ticker, period=FX_V5_CONFIG["INTRADAY_PERIOD"], interval=FX_V5_CONFIG["INTRADAY_INTERVAL"], progress=False)
            df_h = normalize_ohlc_df(raw_h)
            if df_h is not None and not df_h.empty:
                df_h.index = df_h.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df_h.index.tz is None else df_h.index.tz_convert("Asia/Tokyo")
                intra_map[ticker] = df_h
        except Exception as e:
            print(f"[Warn] {ticker} 取得失敗: {e}")
    return daily_map, intra_map

def extract_fx_v5_h4_signals(
    ticker: str,
    df_d: pd.DataFrame,
    df_1h: pd.DataFrame,
    cutoff_date: datetime.date,
) -> list[dict[str, Any]]:
    pair_name, base_ccy, quote_ccy, spread_pips, pip_size = FX_PAIRS[ticker]
    spread_px = spread_pips * pip_size
    rate_diff = CCY_RATE_RANK.get(base_ccy, 0.0) - CCY_RATE_RANK.get(quote_ccy, 0.0)

    # 1時間足から4時間足(H4)を生成
    df_h4 = df_1h.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    if len(df_h4) < 60:
        return []

    c4, o4, h4, l4 = df_h4["Close"], df_h4["Open"], df_h4["High"], df_h4["Low"]
    ema20_4 = c4.ewm(span=20, adjust=False).mean()
    ema50_4 = c4.ewm(span=50, adjust=False).mean()
    tr4 = pd.concat([h4 - l4, (h4 - c4.shift(1)).abs(), (l4 - c4.shift(1)).abs()], axis=1).max(axis=1)
    atr14_4 = tr4.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    adx14_4 = calc_adx(h4, l4, c4, 14)

    # 前日確定の日足トレンドマップ（ルックアヘッド防止のため1営業日シフト）
    daily_trend: dict[datetime.date, tuple[int, float, float]] = {}
    d_dates = list(df_d.index)
    for idx in range(1, len(d_dates)):
        cur_day = d_dates[idx].date()
        prev_row = df_d.iloc[idx - 1]
        c_p, e20_p, e50_p = float(prev_row["Close"]), float(prev_row["EMA20"]), float(prev_row["EMA50"])
        adx_p = float(prev_row["ADX14"]) if pd.notna(prev_row["ADX14"]) else 0.0
        if c_p > e20_p > e50_p and adx_p >= 18.0:
            daily_trend[cur_day] = (1, e50_p, adx_p)
        elif c_p < e20_p < e50_p and adx_p >= 18.0:
            daily_trend[cur_day] = (-1, e50_p, adx_p)

    signals: list[dict[str, Any]] = []
    h4_times = df_h4.index
    for i in range(55, len(df_h4) - 1):
        ts = h4_times[i]
        d_cur = ts.date()
        if d_cur < cutoff_date:
            continue
        # 金曜16時(JST)以降は週末リスクのため新規見送り
        if ts.weekday() == 4 and ts.hour >= 16:
            continue

        tr_info = daily_trend.get(d_cur)
        if tr_info is None:
            continue
        d_dir, d_ema50, d_adx = tr_info

        c_now, c_prev = float(c4.iloc[i]), float(c4.iloc[i - 1])
        o_now, h_now, l_now = float(o4.iloc[i]), float(h4.iloc[i]), float(l4.iloc[i])
        e20, e50 = float(ema20_4.iloc[i]), float(ema50_4.iloc[i])
        atr = float(atr14_4.iloc[i])
        adx4 = float(adx14_4.iloc[i]) if pd.notna(adx14_4.iloc[i]) else 0.0
        if atr <= 0 or adx4 < 18.0:
            continue

        # 4時間足での押し目買い（上位足上昇＋H4上昇パーフェクトオーダー＋EMA20押し目反発）
        if d_dir == 1 and (c_now > e20 > e50) and (l_now <= e20 * 1.0008) and (c_now > o_now) and (c_now > c_prev):
            signals.append({
                "ticker": ticker, "pair": pair_name, "base_ccy": base_ccy, "quote_ccy": quote_ccy,
                "spread_px": spread_px, "rate_diff": rate_diff, "side": "LONG",
                "sig_time": ts, "entry_ref": c_now, "atr": atr, "score": d_adx + adx4, "d_ema50": d_ema50,
            })

        # 4時間足での戻り売り
        if d_dir == -1 and (c_now < e20 < e50) and (h_now >= e20 * 0.9992) and (c_now < o_now) and (c_now < c_prev):
            signals.append({
                "ticker": ticker, "pair": pair_name, "base_ccy": base_ccy, "quote_ccy": quote_ccy,
                "spread_px": spread_px, "rate_diff": rate_diff, "side": "SHORT",
                "sig_time": ts, "entry_ref": c_now, "atr": atr, "score": d_adx + adx4, "d_ema50": d_ema50,
            })

    return signals

# ==============================================================================
# backtest_fx_v5.py [Part 3 / 4]
# 4時間足確定直後の1時間足約定・加重ナンピン(1:2:3)・EMA50早期撤退
# ==============================================================================
def simulate_fx_v5_campaign(
    df_daily: pd.DataFrame,
    df_1h: pd.DataFrame,
    sig: dict[str, Any],
) -> dict[str, Any] | None:
    sig_time = sig["sig_time"]
    entry_start = sig_time + pd.Timedelta(hours=4)
    sub_1h = df_1h.loc[df_1h.index >= entry_start].iloc[: FX_V5_CONFIG["MAX_HOLD_BARS_1H"]]
    if len(sub_1h) < 3:
        return None

    side = sig["side"]
    atr = sig["atr"]
    spread_px = sig["spread_px"]
    weights = (1.0, 2.0, 3.0)
    step_atr = 0.85
    sl_atr = 2.8
    tp_by_leg = (1.45, 0.65, 0.45)

    first_bar = sub_1h.iloc[0]
    entry_time = sub_1h.index[0]
    b_open0 = float(first_bar["Open"])
    leg1_entry = (b_open0 + spread_px) if side == "LONG" else (b_open0 - spread_px)

    if side == "LONG":
        hard_sl = leg1_entry - atr * sl_atr
        leg_triggers = [leg1_entry - atr * step_atr * k for k in range(3)]
        worst_loss_units = sum(w * max(0.0, trig - hard_sl) for w, trig in zip(weights, leg_triggers))
    else:
        hard_sl = leg1_entry + atr * sl_atr
        leg_triggers = [leg1_entry + atr * step_atr * k for k in range(3)]
        worst_loss_units = sum(w * max(0.0, hard_sl - trig) for w, trig in zip(weights, leg_triggers))

    if worst_loss_units <= 0:
        return None

    ema50_by_date: dict[datetime.date, float] = {
        idx.date(): float(val) for idx, val in df_daily["EMA50"].items() if pd.notna(val)
    }

    filled_legs: list[tuple[float, float]] = [(leg1_entry, weights[0])]
    next_leg_idx = 1
    exit_price = None
    exit_time = None

    for b_idx, (ts, bar) in enumerate(sub_1h.iterrows()):
        b_open, b_high, b_low, b_close = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"])
        cur_d = ts.date()
        is_last_bar_of_day = (b_idx == len(sub_1h) - 1) or (sub_1h.index[b_idx + 1].date() != cur_d)

        # 1. ハード損切り
        if side == "LONG" and b_low <= hard_sl:
            exit_price = min(b_open, hard_sl) if b_idx > 0 else hard_sl
            exit_time = ts
            break
        if side == "SHORT" and b_high >= hard_sl:
            exit_price = max(b_open, hard_sl) if b_idx > 0 else hard_sl
            exit_time = ts
            break

        # 2. 追加ナンピン約定（最大3段）
        while next_leg_idx < 3:
            trig_px = leg_triggers[next_leg_idx]
            if side == "LONG" and b_low <= trig_px:
                filled_legs.append((min(b_open, trig_px) + spread_px, weights[next_leg_idx]))
                next_leg_idx += 1
            elif side == "SHORT" and b_high >= trig_px:
                filled_legs.append((max(b_open, trig_px) - spread_px, weights[next_leg_idx]))
                next_leg_idx += 1
            else:
                break

        # 3. 段数別ダイナミックTP
        tot_w = sum(w for _, w in filled_legs)
        avg_entry = sum(px * w for px, w in filled_legs) / tot_w
        leg_tp_mult = tp_by_leg[len(filled_legs) - 1]

        if side == "LONG":
            tp_px = avg_entry + atr * leg_tp_mult
            if b_high >= tp_px:
                exit_price, exit_time = tp_px, ts
                break
        else:
            tp_px = avg_entry - atr * leg_tp_mult
            if b_low <= tp_px:
                exit_price, exit_time = tp_px, ts
                break

        # 4. 日足確定時にEMA50トレンド崩壊で早期撤退
        if is_last_bar_of_day and cur_d in ema50_by_date:
            e50_d = ema50_by_date[cur_d]
            if (side == "LONG" and b_close < e50_d) or (side == "SHORT" and b_close > e50_d):
                exit_price, exit_time = b_close, ts
                break

    if exit_price is None:
        exit_price = float(sub_1h.iloc[-1]["Close"])
        exit_time = sub_1h.index[-1]

    raw_pnl_units = sum(w * ((exit_price - px) if side == "LONG" else (px - exit_price)) for px, w in filled_legs)
    r_multiple = raw_pnl_units / worst_loss_units

    return {
        "entry_time": entry_time,
        "exit_time": exit_time,
        "r_multiple": r_multiple,
        "legs_used": len(filled_legs),
    }

# ==============================================================================
# backtest_fx_v5.py [Part 4 / 4]
# 時間足ベースポートフォリオ集計・レバレッジ4パターン比較・Discord通知
# ==============================================================================
def run_fx_v5_portfolio(
    sim_signals: list[dict[str, Any]],
    carry_only: bool,
    risk_pct_val: float,
) -> dict[str, Any]:
    filtered: list[dict[str, Any]] = []
    for s in sim_signals:
        if carry_only:
            if s["side"] == "LONG" and s["rate_diff"] < 0.5:
                continue
            if s["side"] == "SHORT" and s["rate_diff"] > -0.5:
                continue
        filtered.append(s)

    sorted_sigs = sorted(filtered, key=lambda x: (x["entry_time"], -x["score"]))
    if not sorted_sigs:
        return {}

    all_times = sorted(list({s["entry_time"] for s in sorted_sigs} | {s["exit_time"] for s in sorted_sigs}))
    sigs_by_time: dict[Any, list[dict[str, Any]]] = {}
    for s in sorted_sigs:
        sigs_by_time.setdefault(s["entry_time"], []).append(s)

    equity = float(FX_V5_CONFIG["INITIAL_CAPITAL"])
    max_pos = FX_V5_CONFIG["MAX_POSITIONS"]
    risk_pct = risk_pct_val / 100.0
    active: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    peak_eq = equity
    max_dd = 0.0

    for cur_ts in all_times:
        rem = []
        for pos in active:
            if pos["exit_time"] <= cur_ts:
                pnl = pos["risk_yen"] * pos["r_multiple"]
                equity += pnl
                trades.append({**pos, "pnl": pnl})
            else:
                rem.append(pos)
        active = rem

        if len(active) < max_pos and cur_ts in sigs_by_time:
            for sig in sigs_by_time[cur_ts]:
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
        history.append({"date": cur_ts, "equity_man": equity / 10000.0, "dd_pct": dd})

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

def save_and_send_v5_chart(res_map: dict[str, dict[str, Any]]) -> None:
    valid_keys = [k for k in V5_KEYS if res_map.get(k, {}).get("history")]
    if not valid_keys:
        return
    out_png = FX_V5_CONFIG["OUT_PNG"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    colors = {"H4_CARRY_R25": "#6B7280", "H4_ALL_R25": "#2563EB", "H4_ALL_R40": "#16A34A", "H4_ALL_R55": "#111827"}
    styles = {"H4_CARRY_R25": "--", "H4_ALL_R25": "-", "H4_ALL_R40": "-", "H4_ALL_R55": "-"}
    for k in valid_keys:
        df_h = pd.DataFrame(res_map[k]["history"]).set_index("date")
        ax1.plot(df_h.index, df_h["equity_man"], label=V5_PLANS[k]["short"], color=colors[k], linestyle=styles[k], linewidth=1.8)
    ax1.axhline(FX_V5_CONFIG["INITIAL_CAPITAL"] / 10000.0, color="black", linestyle=":", alpha=0.5)
    ax1.set_title("FX Swing V5: Daily Trend x H4 Entry + 1:2:3 Scale-In [1H 730d]", fontsize=12.5, fontweight="bold")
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
        lines = ["📊 **FX専用ロジック V5 検証結果（日足トレンド×4時間足執行＋1:2:3ナンピン）**"]
        for k in valid_keys:
            r = res_map[k]
            lines.append(
                f"・{V5_PLANS[k]['label']}：{r['count']}回 / 勝率 **{r['win_rate']:.1f}%** / "
                f"PF **{r['pf']:.2f}** / 平均 {r['avg_legs']:.2f}段 / MDD {r['max_dd']:.1f}% / 最終 **{r['final_equity']/10000:,.1f}万**"
            )
        with open(out_png, "rb") as f:
            res = requests.post(WEBHOOK_URL, data={"content": "\n".join(lines)[:1950]}, files={"file": (out_png, f, "image/png")}, timeout=25)
            res.raise_for_status()
        print("Discord FXチャンネルにV5結果を送信しました。")

def main() -> None:
    print("FX専用ロジック V5（4時間足エントリー×1:2:3加重ナンピン）：データ取得中...")
    daily_map, intra_map = fetch_all_fx_data()
    if not daily_map:
        return
    cutoff_date = (datetime.datetime.now() - datetime.timedelta(days=FX_V5_CONFIG["LOOKBACK_DAYS"])).date()
    raw_signals: list[dict[str, Any]] = []
    for tk, df_d in daily_map.items():
        if tk in intra_map:
            raw_signals.extend(extract_fx_v5_h4_signals(tk, df_d, intra_map[tk], cutoff_date))

    sim_sigs = [
        {**s, **sim}
        for s in raw_signals
        if (sim := simulate_fx_v5_campaign(daily_map[s["ticker"]], intra_map[s["ticker"]], s)) is not None
    ]
    print(f"H4シグナルシミュレーション完了: {len(sim_sigs)}件 → 4パターン比較中...")

    res_map: dict[str, dict[str, Any]] = {}
    for pk in V5_KEYS:
        cfg = V5_PLANS[pk]
        res_map[pk] = run_fx_v5_portfolio(sim_sigs, cfg["carry_only"], cfg["risk_pct"])
        r = res_map[pk]
        if r:
            print(f"[{cfg['label']}] {r['count']}回 | 勝率:{r['win_rate']:.1f}% | PF:{r['pf']:.2f} | 平均:{r['avg_legs']:.2f}段 | MDD:{r['max_dd']:.1f}% | 最終:{r['final_equity']/10000:,.1f}万円")

    save_and_send_v5_chart(res_map)

if __name__ == "__main__":
    main()

