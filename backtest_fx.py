# ==============================================================================
# backtest_fx_v15_corr.py [Part 1 / 3]
# FX V15：相関ペア制限（ドルスト/クロス円枠制限）730日比較バックテスト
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
import pandas as pd
import requests
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

CFG = {
    "INITIAL_CAPITAL": 1_000_000,
    "STEP_YEN": 500_000,
    "MAX_FIRST_LOT": 0.50,
    "PERIOD_1H": "730d",
    "INTERVAL_1H": "1h",
    "BB_PERIOD": 21,
    "BB_STD": 3.0,
    "REENTRY_BARS": 4,
    "SPACE_PIPS": 85.0,
    "SL_PIPS": 250.0,
    "TP1_PIPS": 60.0,
    "OUT_PNG": "backtest_fx_v15_corr.png",
}

WEBHOOK_URL = os.environ.get("DISCORD_FX_WEBHOOK_URL", "").strip()

# (表示名, スプレッドpips, 1pip価格, 0.01lotあたり1pip円換算, 相関グループ)
FX_PAIRS: dict[str, tuple[str, float, float, float, str]] = {
    "USDJPY=X": ("USD/JPY", 0.5, 0.01,   10.0, "JPY_CROSS"),
    "EURUSD=X": ("EUR/USD", 0.5, 0.0001, 15.0, "USD_STRAIGHT"),
    "GBPUSD=X": ("GBP/USD", 0.8, 0.0001, 15.0, "USD_STRAIGHT"),
    "EURJPY=X": ("EUR/JPY", 0.8, 0.01,   10.0, "JPY_CROSS"),
    "AUDJPY=X": ("AUD/JPY", 1.0, 0.01,   10.0, "JPY_CROSS"),
}

def fetch_aligned_data() -> tuple[pd.DatetimeIndex, dict[str, pd.DataFrame]]:
    raw_map: dict[str, pd.DataFrame] = {}
    all_times: set[pd.Timestamp] = set()
    for tk in FX_PAIRS:
        raw = yf.download(tk, period=CFG["PERIOD_1H"], interval=CFG["INTERVAL_1H"], progress=False)
        if raw is None or raw.empty:
            continue
        df = raw.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0 if "Close" in df.columns.get_level_values(0) else -1)
        df = df.loc[:, ~df.columns.duplicated()].dropna(subset=["Open", "High", "Low", "Close"])
        if len(df) < 100:
            continue
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df.index.tz is None else df.index.tz_convert("Asia/Tokyo")
        c = df["Close"]
        ma21 = c.rolling(CFG["BB_PERIOD"]).mean()
        std21 = c.rolling(CFG["BB_PERIOD"]).std(ddof=0)
        df["BB3_UP"] = ma21 + std21 * CFG["BB_STD"]
        df["BB3_LO"] = ma21 - std21 * CFG["BB_STD"]
        df["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        raw_map[tk] = df
        all_times.update(df.index)
    timeline = pd.DatetimeIndex(sorted(all_times))
    return timeline, {tk: df.reindex(timeline) for tk, df in raw_map.items()}
# ==============================================================================
# backtest_fx_v15_corr.py [Part 2 / 3]
# 時系列同期シミュレーション（相関グループ別同時保有上限付き）
# ==============================================================================
def run_corr_sim(timeline: pd.DatetimeIndex, aligned: dict[str, pd.DataFrame], max_usd: int, max_jpy: int) -> dict[str, Any]:
    equity = float(CFG["INITIAL_CAPITAL"])
    peak_eq = equity
    max_dd_closed = 0.0
    max_dd_float = 0.0
    scale_ratio = CFG["SPACE_PIPS"] / 50.0
    nanpin_profit_yen = 1000.0 * scale_ratio
    mini_profit_yen = 100.0 * scale_ratio

    states: dict[str, dict[str, dict[str, Any]]] = {
        tk: {"BUY": {"pos": [], "last_exit": -999, "mult": 1.0}, "SELL": {"pos": [], "last_exit": -999, "mult": 1.0}}
        for tk in aligned
    }
    trades: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []

    for i, ts in enumerate(timeline):
        if i < 30:
            continue

        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]) or pd.isna(row["BB3_UP"]):
                continue
            _, spread_pips, pip_size, yen_per_pip_001, _ = FX_PAIRS[tk]
            spread_px = spread_pips * pip_size
            space_px = CFG["SPACE_PIPS"] * pip_size
            o_px, h_px, l_px = row["Open"], row["High"], row["Low"]

            for side in ("BUY", "SELL"):
                st = states[tk][side]
                pos: list[tuple[float, float]] = st["pos"]
                if not pos:
                    continue
                mult = st["mult"]
                tot_lots = sum(l for _, l in pos)
                cnt = len(pos)

                if side == "BUY":
                    pnl_w = sum(((l_px - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                    pnl_b = sum(((h_px - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                else:
                    pnl_w = sum((ep - (h_px + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                    pnl_b = sum((ep - (l_px + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in pos)

                max_loss_base = -(CFG["SL_PIPS"] * tot_lots * yen_per_pip_001)
                if pnl_w <= max_loss_base:
                    real_pnl = max_loss_base * mult
                    equity += real_pnl
                    peak_eq = max(peak_eq, equity)
                    max_dd_closed = min(max_dd_closed, ((equity - peak_eq) / peak_eq) * 100.0)
                    trades.append({"pnl": real_pnl, "reason": "SL"})
                    st["pos"], st["last_exit"] = [], i
                    continue

                target_base = (CFG["TP1_PIPS"] * tot_lots * yen_per_pip_001) if cnt == 1 else ((nanpin_profit_yen if cnt < 6 else mini_profit_yen) * cnt)
                if pnl_b >= target_base:
                    real_pnl = target_base * mult
                    equity += real_pnl
                    peak_eq = max(peak_eq, equity)
                    max_dd_closed = min(max_dd_closed, ((equity - peak_eq) / peak_eq) * 100.0)
                    trades.append({"pnl": real_pnl, "reason": "TP"})
                    st["pos"], st["last_exit"] = [], i
                    continue

                if cnt < 8:
                    if side == "BUY" and l_px <= min(ep for ep, _ in pos) - space_px:
                        pos.append((min(o_px, min(ep for ep, _ in pos) - space_px) + spread_px, round(pos[-1][1] * 2.0, 2)))
                    elif side == "SELL" and h_px >= max(ep for ep, _ in pos) + space_px:
                        pos.append((max(o_px, max(ep for ep, _ in pos) + space_px) - spread_px, round(pos[-1][1] * 2.0, 2)))

        floating_worst = 0.0
        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]):
                continue
            _, spread_pips, pip_size, yen_per_pip_001, _ = FX_PAIRS[tk]
            spread_px = spread_pips * pip_size
            for side in ("BUY", "SELL"):
                st = states[tk][side]
                if not st["pos"]:
                    continue
                mult = st["mult"]
                if side == "BUY":
                    floating_worst += sum(((row["Low"] - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in st["pos"]) * mult
                else:
                    floating_worst += sum((ep - (row["High"] + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in st["pos"]) * mult

        float_dd = (((equity + floating_worst) - peak_eq) / peak_eq) * 100.0
        max_dd_float = min(max_dd_float, float_dd)

        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]) or pd.isna(row["BB3_UP"]):
                continue
            _, spread_pips, pip_size, _, grp = FX_PAIRS[tk]
            is_tk_active = bool(states[tk]["BUY"]["pos"] or states[tk]["SELL"]["pos"])
            if not is_tk_active:
                grp_cnt = sum(1 for k in states if FX_PAIRS[k][4] == grp and (states[k]["BUY"]["pos"] or states[k]["SELL"]["pos"]))
                if (grp == "USD_STRAIGHT" and grp_cnt >= max_usd) or (grp == "JPY_CROSS" and grp_cnt >= max_jpy):
                    continue

            spread_px = spread_pips * pip_size
            cur_mult = min(CFG["MAX_FIRST_LOT"] / 0.01, max(1.0, float(math.floor(equity / CFG["STEP_YEN"]))))
            macds = df["MACD"].values

            for side in ("BUY", "SELL"):
                st = states[tk][side]
                if st["pos"] or (i - st["last_exit"] <= CFG["REENTRY_BARS"]):
                    continue
                if side == "BUY" and row["Low"] < row["BB3_LO"]:
                    if sum(1 for a in range(1, 9) if i - a >= 0 and macds[i - a] < 0) < 8:
                        st["mult"] = cur_mult
                        st["pos"].append((min(row["Open"], row["BB3_LO"]) + spread_px, 1.0))
                elif side == "SELL" and row["High"] > row["BB3_UP"]:
                    if sum(1 for a in range(1, 9) if i - a >= 0 and macds[i - a] > 0) < 8:
                        st["mult"] = cur_mult
                        st["pos"].append((max(row["Open"], row["BB3_UP"]) - spread_px, 1.0))

        if i % 24 == 0:
            history.append({"date": ts, "eq_man": equity / 10000.0, "dd_pct": float_dd})

    wins = [t["pnl"] for t in trades if t["pnl"] > 0]
    losses = [t["pnl"] for t in trades if t["pnl"] <= 0]
    pf = (sum(wins) / abs(sum(losses))) if losses else 99.9
    sl_cnt = sum(1 for t in trades if t["reason"] == "SL")
    return {
        "cnt": len(trades), "wr": (len(wins) / len(trades) * 100.0) if trades else 0.0,
        "pf": pf, "sl": sl_cnt, "mdd": max_dd_float, "mdd_closed": max_dd_closed, "final": equity, "hist": history,
    }
# ==============================================================================
# backtest_fx_v15_corr.py [Part 3 / 3]
# 3パターン比較出力・グラフ生成・Discord通知
# ==============================================================================
def main() -> None:
    print("FX V15（相関グループ制限比較）：データ取得中...")
    timeline, aligned = fetch_aligned_data()
    if len(timeline) == 0:
        return

    res_all = run_corr_sim(timeline, aligned, max_usd=2, max_jpy=3)
    res_1_2 = run_corr_sim(timeline, aligned, max_usd=1, max_jpy=2)
    res_1_1 = run_corr_sim(timeline, aligned, max_usd=1, max_jpy=1)

    configs = [
        ("① 無制限 (5通貨)", res_all, "#6B7280", "--"),
        ("② 相関制限 (ドル1+円2)", res_1_2, "#2563EB", "-"),
        ("③ 厳格制限 (ドル1+円1)", res_1_1, "#16A34A", "-"),
    ]

    lines = ["📊 **FX V15 相関ペア同時保有制限 比較結果（730日｜2025年3月暴落対策）**"]
    for label, r, _, _ in configs:
        lines.append(
            f"・**{label}**：{r['cnt']}回 | 勝率 **{r['wr']:.1f}%** (SL {r['sl']}回) | "
            f"PF **{r['pf']:.2f}** | 確定DD {r['mdd_closed']:.1f}% (瞬間最大 **`{r['mdd']:.1f}%`**) | 最終 **{r['final']/10000:,.1f}万**"
        )
    print("\n".join(lines))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.8, 1.3]})
    for label, r, col, ls in configs:
        df_h = pd.DataFrame(r["hist"]).set_index("date")
        ax1.plot(df_h.index, df_h["eq_man"], label=label, color=col, linestyle=ls, linewidth=1.8)
        ax2.plot(df_h.index, df_h["dd_pct"], label=f"{label} DD", color=col, linestyle=ls, linewidth=1.3)

    ax1.set_title("FX V15: Correlation Group Cap Comparison [1H 730d]", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Equity (10k JPY)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=9.5)

    ax2.set_ylabel("Floating DD (%)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", fontsize=9)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(CFG["OUT_PNG"], dpi=150)
    plt.close(fig)

    if WEBHOOK_URL:
        with open(CFG["OUT_PNG"], "rb") as f:
            requests.post(WEBHOOK_URL, data={"content": "\n".join(lines)[:1950]}, files={"file": (CFG["OUT_PNG"], f, "image/png")}, timeout=25)
        print("Discord FXチャンネルに相関制限比較結果を送信しました。")

if __name__ == "__main__":
    main()
