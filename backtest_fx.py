# ==============================================================================
# backtest_fx_v14.py [Part 1 / 3]
# FX V14：エントリー指標比較検証（現行V13 vs MACD本数 vs RSI vs 長期EMA）
# ==============================================================================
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

CFG = {
    "INITIAL_CAPITAL": 1_000_000,
    "STEP_YEN": 500_000,        # V13最適: 50万円ごとに+0.01lot
    "PERIOD_1H": "730d",
    "INTERVAL_1H": "1h",
    "BB_PERIOD": 21,
    "BB_STD": 3.0,
    "REENTRY_BARS": 4,
    "SPACE_PIPS": 85.0,
    "SL_PIPS": 250.0,
    "TP1_PIPS": 60.0,
    "OUT_PNG": "backtest_fx_v14.png",
}

WEBHOOK_URL = os.environ.get("DISCORD_FX_WEBHOOK_URL", "").strip()

FX_PAIRS: dict[str, tuple[str, float, float, float]] = {
    "USDJPY=X": ("USD/JPY", 0.5, 0.01,   10.0),
    "EURUSD=X": ("EUR/USD", 0.5, 0.0001, 15.0),
    "GBPUSD=X": ("GBP/USD", 0.8, 0.0001, 15.0),
    "EURJPY=X": ("EUR/JPY", 0.8, 0.01,   10.0),
    "AUDJPY=X": ("AUD/JPY", 1.0, 0.01,   10.0),
}

MODES = ("V13_BASE", "MACD_6", "MACD_10", "RSI_ONLY", "V13_EMA200")
MODE_INFO = {
    "V13_BASE":   {"label": "現行V13 (BB3σ + MACD8本)",     "color": "#16A34A", "ls": "-"},
    "MACD_6":     {"label": "案1: MACD6本除外 (緩和)",      "color": "#2563EB", "ls": "--"},
    "MACD_10":    {"label": "案2: MACD10本除外 (厳格)",     "color": "#7C3AED", "ls": "--"},
    "RSI_ONLY":   {"label": "案3: BB3σ + RSI(14) 30/70",   "color": "#EA580C", "ls": "-."},
    "V13_EMA200": {"label": "案4: 現行V13 + 200EMA順張り",  "color": "#111827", "ls": ":"},
}

def fetch_data() -> dict[str, pd.DataFrame]:
    h1_map: dict[str, pd.DataFrame] = {}
    for tk in FX_PAIRS:
        raw = yf.download(tk, period=CFG["PERIOD_1H"], interval=CFG["INTERVAL_1H"], progress=False)
        if raw is None or raw.empty:
            continue
        df = raw.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0 if "Close" in df.columns.get_level_values(0) else -1)
        df = df.loc[:, ~df.columns.duplicated()].dropna(subset=["Open", "High", "Low", "Close"])
        if len(df) < 220:
            continue
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df.index.tz is None else df.index.tz_convert("Asia/Tokyo")
        c = df["Close"]
        ma21 = c.rolling(CFG["BB_PERIOD"]).mean()
        std21 = c.rolling(CFG["BB_PERIOD"]).std(ddof=0)
        df["BB3_UP"] = ma21 + std21 * CFG["BB_STD"]
        df["BB3_LO"] = ma21 - std21 * CFG["BB_STD"]
        df["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        df["EMA200"] = c.ewm(span=200, adjust=False).mean()
        delta = c.diff()
        gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
        df["RSI"] = 100.0 - (100.0 / (1.0 + gain / loss.replace(0, np.nan)))
        h1_map[tk] = df
    return h1_map
# ==============================================================================
# backtest_fx_v14.py [Part 2 / 3]
# モード別エントリー判定・1時間足シミュレーション
# ==============================================================================
def check_entry(mode: str, side: str, i: int, macds: np.ndarray, rsis: np.ndarray, ema200: np.ndarray, closes: np.ndarray) -> bool:
    if mode == "V13_BASE":
        if side == "BUY":
            return sum(1 for a in range(1, 9) if macds[i - a] < 0) < 8
        return sum(1 for a in range(1, 9) if macds[i - a] > 0) < 8

    if mode == "MACD_6":
        if side == "BUY":
            return sum(1 for a in range(1, 7) if macds[i - a] < 0) < 6
        return sum(1 for a in range(1, 7) if macds[i - a] > 0) < 6

    if mode == "MACD_10":
        if side == "BUY":
            return sum(1 for a in range(1, 11) if macds[i - a] < 0) < 10
        return sum(1 for a in range(1, 11) if macds[i - a] > 0) < 10

    if mode == "RSI_ONLY":
        if np.isnan(rsis[i - 1]):
            return False
        return (rsis[i - 1] <= 30.0) if side == "BUY" else (rsis[i - 1] >= 70.0)

    if mode == "V13_EMA200":
        if side == "BUY":
            return (closes[i - 1] > ema200[i - 1]) and (sum(1 for a in range(1, 9) if macds[i - a] < 0) < 8)
        return (closes[i - 1] < ema200[i - 1]) and (sum(1 for a in range(1, 9) if macds[i - a] > 0) < 8)

    return False

def simulate_pair(ticker: str, df: pd.DataFrame, mode: str) -> list[dict[str, Any]]:
    pair_name, spread_pips, pip_size, yen_per_pip_001 = FX_PAIRS[ticker]
    spread_px = spread_pips * pip_size
    space_px = CFG["SPACE_PIPS"] * pip_size
    sl_pips, tp1_pips = CFG["SL_PIPS"], CFG["TP1_PIPS"]
    scale_ratio = CFG["SPACE_PIPS"] / 50.0
    nanpin_profit_yen, mini_profit_yen = 1000.0 * scale_ratio, 100.0 * scale_ratio

    states = {"BUY": {"pos": [], "last_exit": -999}, "SELL": {"pos": [], "last_exit": -999}}
    trades: list[dict[str, Any]] = []

    closes, opens, highs, lows = df["Close"].values, df["Open"].values, df["High"].values, df["Low"].values
    bb_up, bb_lo = df["BB3_UP"].values, df["BB3_LO"].values
    macds, rsis, ema200 = df["MACD"].values, df["RSI"].values, df["EMA200"].values
    times = df.index

    for i in range(205, len(df)):
        if pd.isna(bb_up[i]):
            continue
        ts = times[i]
        for side in ("BUY", "SELL"):
            st = states[side]
            pos = st["pos"]
            if pos:
                tot_lots = sum(l for _, l in pos)
                cnt = len(pos)
                if side == "BUY":
                    pnl_w = sum(((lows[i] - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                    pnl_b = sum(((highs[i] - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                else:
                    pnl_w = sum((ep - (highs[i] + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                    pnl_b = sum((ep - (lows[i] + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in pos)

                max_loss = -(sl_pips * tot_lots * yen_per_pip_001)
                if pnl_w <= max_loss:
                    trades.append({"exit_time": ts, "pnl_yen": max_loss, "legs": cnt, "reason": "SL"})
                    st["pos"], st["last_exit"] = [], i
                    continue

                target = (tp1_pips * tot_lots * yen_per_pip_001) if cnt == 1 else ((nanpin_profit_yen if cnt < 6 else mini_profit_yen) * cnt)
                if pnl_b >= target:
                    trades.append({"exit_time": ts, "pnl_yen": target, "legs": cnt, "reason": "TP"})
                    st["pos"], st["last_exit"] = [], i
                    continue

                if cnt < 8:
                    if side == "BUY" and lows[i] <= min(ep for ep, _ in pos) - space_px:
                        pos.append((min(opens[i], min(ep for ep, _ in pos) - space_px) + spread_px, round(pos[-1][1] * 2.0, 2)))
                    elif side == "SELL" and highs[i] >= max(ep for ep, _ in pos) + space_px:
                        pos.append((max(opens[i], max(ep for ep, _ in pos) + space_px) - spread_px, round(pos[-1][1] * 2.0, 2)))

            if not pos and (i - st["last_exit"] > CFG["REENTRY_BARS"]):
                if side == "BUY" and lows[i] < bb_lo[i] and check_entry(mode, "BUY", i, macds, rsis, ema200, closes):
                    pos.append((min(opens[i], bb_lo[i]) + spread_px, 1.0))
                elif side == "SELL" and highs[i] > bb_up[i] and check_entry(mode, "SELL", i, macds, rsis, ema200, closes):
                    pos.append((max(opens[i], bb_up[i]) - spread_px, 1.0))
    return trades
# ==============================================================================
# backtest_fx_v14.py [Part 3 / 3]
# 集計・比較グラフ・Discord送信・メイン実行
# ==============================================================================
def summarize(trades: list[dict[str, Any]]) -> dict[str, Any]:
    sorted_t = sorted(trades, key=lambda x: x["exit_time"])
    eq = float(CFG["INITIAL_CAPITAL"])
    peak, max_dd = eq, 0.0
    hist, pnls = [], []
    for t in sorted_t:
        mult = max(1.0, float(math.floor(eq / CFG["STEP_YEN"])))
        pnl = t["pnl_yen"] * mult
        eq += pnl
        pnls.append(pnl)
        peak = max(peak, eq)
        dd = ((eq - peak) / peak) * 100.0
        max_dd = min(max_dd, dd)
        hist.append({"date": t["exit_time"], "eq_man": eq / 10000.0})
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    pf = (sum(wins) / abs(sum(losses))) if losses else 99.9
    sl_cnt = sum(1 for t in sorted_t if t["reason"] == "SL")
    leg1_pct = (sum(1 for t in sorted_t if t["legs"] == 1) / len(sorted_t) * 100.0) if sorted_t else 0.0
    return {
        "cnt": len(sorted_t), "wr": (len(wins) / len(pnls) * 100.0) if pnls else 0.0,
        "pf": pf, "sl": sl_cnt, "mdd": max_dd, "final": eq, "leg1": leg1_pct, "hist": hist,
    }

def main() -> None:
    print("FX V14（エントリー指標比較検証）：データ取得中...")
    h1_map = fetch_data()
    if not h1_map:
        return

    res_map: dict[str, dict[str, Any]] = {}
    lines = ["📊 **FX V14 エントリー指標比較検証（730日・50万円ステップ可変）**"]
    for m in MODES:
        all_t: list[dict[str, Any]] = []
        for tk, df in h1_map.items():
            all_t.extend(simulate_pair(tk, df, m))
        s = summarize(all_t)
        res_map[m] = s
        lbl = MODE_INFO[m]["label"]
        row = (
            f"・**{lbl}**：{s['cnt']}回 (1段率{s['leg1']:.1f}%) | 勝率 **{s['wr']:.1f}%** (SL {s['sl']}回) | "
            f"PF **{s['pf']:.2f}** | MDD {s['mdd']:.1f}% | 最終 **{s['final']/10000:,.1f}万**"
        )
        print(row)
        lines.append(row)

    fig, ax = plt.subplots(figsize=(12, 6))
    for m in MODES:
        df_h = pd.DataFrame(res_map[m]["hist"]).set_index("date")
        ax.plot(df_h.index, df_h["eq_man"], label=MODE_INFO[m]["label"], color=MODE_INFO[m]["color"], linestyle=MODE_INFO[m]["ls"], linewidth=1.8)
    ax.set_title("FX V14: Entry Filter Comparison [1H 730d / 500k Step]", fontsize=12, fontweight="bold")
    ax.set_ylabel("Equity (10k JPY)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(CFG["OUT_PNG"], dpi=150)
    plt.close(fig)

    if WEBHOOK_URL:
        with open(CFG["OUT_PNG"], "rb") as f:
            requests.post(WEBHOOK_URL, data={"content": "\n".join(lines)[:1950]}, files={"file": (CFG["OUT_PNG"], f, "image/png")}, timeout=25)
        print("Discord FXチャンネルにV14比較結果を送信しました。")

if __name__ == "__main__":
    main()
