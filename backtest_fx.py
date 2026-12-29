# ==============================================================================
# backtest_fx_v15.py [Part 1 / 3]
# FX V15：v2.3準拠「同時保有 最大3通貨制限」vs「無制限(5通貨)」730日比較検証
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
    "MAX_FIRST_LOT": 0.50,      # 初回ロット上限キャップ
    "MAX_DD_GUARD": 0.35,       # 口座全体の35%DD緊急全決済ガード
    "PERIOD_1H": "730d",
    "INTERVAL_1H": "1h",
    "BB_PERIOD": 21,
    "BB_STD": 3.0,
    "REENTRY_BARS": 4,
    "SPACE_PIPS": 85.0,
    "SL_PIPS": 250.0,
    "TP1_PIPS": 60.0,
    "OUT_PNG": "backtest_fx_v15_max3.png",
}

WEBHOOK_URL = os.environ.get("DISCORD_FX_WEBHOOK_URL", "").strip()

FX_PAIRS: dict[str, tuple[str, float, float, float]] = {
    "USDJPY=X": ("USD/JPY", 0.5, 0.01,   10.0),
    "EURUSD=X": ("EUR/USD", 0.5, 0.0001, 15.0),
    "GBPUSD=X": ("GBP/USD", 0.8, 0.0001, 15.0),
    "EURJPY=X": ("EUR/JPY", 0.8, 0.01,   10.0),
    "AUDJPY=X": ("AUD/JPY", 1.0, 0.01,   10.0),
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
    aligned: dict[str, pd.DataFrame] = {}
    for tk, df in raw_map.items():
        aligned[tk] = df.reindex(timeline)
    return timeline, aligned
# ==============================================================================
# backtest_fx_v15.py [Part 2 / 3]
# 時系列同期シミュレーション（最大3通貨制限 ＆ 35%DDガード完全再現）
# ==============================================================================
def run_portfolio_sim(timeline: pd.DatetimeIndex, aligned: dict[str, pd.DataFrame], max_active_pairs: int) -> dict[str, Any]:
    equity = float(CFG["INITIAL_CAPITAL"])
    peak_eq = equity
    max_dd = 0.0
    scale_ratio = CFG["SPACE_PIPS"] / 50.0
    nanpin_profit_base = 1000.0 * scale_ratio
    mini_profit_base = 100.0 * scale_ratio

    states: dict[str, dict[str, dict[str, Any]]] = {
        tk: {"BUY": {"pos": [], "last_exit": -999}, "SELL": {"pos": [], "last_exit": -999}}
        for tk in aligned
    }
    trades: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []

    for i, ts in enumerate(timeline):
        if i < 30:
            continue

        # 1. 保有中ポジションの損切り・利確・追加ナンピン処理
        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]) or pd.isna(row["BB3_UP"]):
                continue
            _, spread_pips, pip_size, yen_per_pip_001 = FX_PAIRS[tk]
            spread_px = spread_pips * pip_size
            space_px = CFG["SPACE_PIPS"] * pip_size
            o_px, h_px, l_px = row["Open"], row["High"], row["Low"]

            for side in ("BUY", "SELL"):
                st = states[tk][side]
                pos: list[tuple[float, float]] = st["pos"]
                if not pos:
                    continue

                tot_lots = sum(l for _, l in pos)
                first_lot = pos[0][1]
                cnt = len(pos)

                if side == "BUY":
                    pnl_w = sum(((l_px - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                    pnl_b = sum(((h_px - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                else:
                    pnl_w = sum((ep - (h_px + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                    pnl_b = sum((ep - (l_px + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in pos)

                # 個別SL判定（250pips）
                max_loss = -(CFG["SL_PIPS"] * tot_lots * yen_per_pip_001)
                if pnl_w <= max_loss:
                    equity += max_loss
                    trades.append({"exit_time": ts, "pair": FX_PAIRS[tk][0], "pnl": max_loss, "legs": cnt, "reason": "SL"})
                    st["pos"], st["last_exit"] = [], i
                    continue

                # 利確判定
                target = (CFG["TP1_PIPS"] * tot_lots * yen_per_pip_001) if cnt == 1 else ((nanpin_profit_base if cnt < 6 else mini_profit_base) * cnt * first_lot)
                if pnl_b >= target:
                    equity += target
                    trades.append({"exit_time": ts, "pair": FX_PAIRS[tk][0], "pnl": target, "legs": cnt, "reason": "TP"})
                    st["pos"], st["last_exit"] = [], i
                    continue

                # 追加ナンピン（既存通貨は最大通貨数制限に関わらず継続）
                if cnt < 8:
                    if side == "BUY" and l_px <= min(ep for ep, _ in pos) - space_px:
                        pos.append((min(o_px, min(ep for ep, _ in pos) - space_px) + spread_px, round(pos[-1][1] * 2.0, 2)))
                    elif side == "SELL" and h_px >= max(ep for ep, _ in pos) + space_px:
                        pos.append((max(o_px, max(ep for ep, _ in pos) + space_px) - spread_px, round(pos[-1][1] * 2.0, 2)))

        # 2. 口座全体の含み損益・DD計測 ＆ 35%DD緊急全決済ガード
        floating_worst = 0.0
        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]):
                continue
            _, spread_pips, pip_size, yen_per_pip_001 = FX_PAIRS[tk]
            spread_px = spread_pips * pip_size
            for side in ("BUY", "SELL"):
                pos = states[tk][side]["pos"]
                if not pos:
                    continue
                if side == "BUY":
                    floating_worst += sum(((row["Low"] - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                else:
                    floating_worst += sum((ep - (row["High"] + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in pos)

        worst_eq = equity + floating_worst
        peak_eq = max(peak_eq, equity)
        dd_pct = ((worst_eq - peak_eq) / peak_eq) * 100.0
        max_dd = min(max_dd, dd_pct)

        if worst_eq < equity * (1.0 - CFG["MAX_DD_GUARD"]):
            equity += floating_worst
            trades.append({"exit_time": ts, "pair": "ALL(DD35%)", "pnl": floating_worst, "legs": 8, "reason": "DD35"})
            for tk in states:
                for side in ("BUY", "SELL"):
                    if states[tk][side]["pos"]:
                        states[tk][side]["pos"], states[tk][side]["last_exit"] = [], i

        # 3. 新規エントリー判定（最大通貨ペア数制限を厳密適用）
        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]) or pd.isna(row["BB3_UP"]):
                continue
            active_cnt = sum(1 for t_k in states if states[t_k]["BUY"]["pos"] or states[t_k]["SELL"]["pos"])
            if not states[tk]["BUY"]["pos"] and not states[tk]["SELL"]["pos"] and active_cnt >= max_active_pairs:
                continue

            _, spread_pips, pip_size, _ = FX_PAIRS[tk]
            spread_px = spread_pips * pip_size
            mult = min(CFG["MAX_FIRST_LOT"] / 0.01, max(1.0, float(math.floor(equity / CFG["STEP_YEN"]))))
            macds = df["MACD"].values

            for side in ("BUY", "SELL"):
                st = states[tk][side]
                if st["pos"] or (i - st["last_exit"] <= CFG["REENTRY_BARS"]):
                    continue
                if side == "BUY" and row["Low"] < row["BB3_LO"]:
                    if sum(1 for a in range(1, 9) if i - a >= 0 and macds[i - a] < 0) < 8:
                        st["pos"].append((min(row["Open"], row["BB3_LO"]) + spread_px, mult))
                elif side == "SELL" and row["High"] > row["BB3_UP"]:
                    if sum(1 for a in range(1, 9) if i - a >= 0 and macds[i - a] > 0) < 8:
                        st["pos"].append((max(row["Open"], row["BB3_UP"]) - spread_px, mult))

        if i % 24 == 0:
            history.append({"date": ts, "eq_man": equity / 10000.0, "dd_pct": dd_pct})

    wins = [t["pnl"] for t in trades if t["pnl"] > 0]
    losses = [t["pnl"] for t in trades if t["pnl"] <= 0]
    pf = (sum(wins) / abs(sum(losses))) if losses else 99.9
    sl_cnt = sum(1 for t in trades if t["reason"] in ("SL", "DD35"))
    return {
        "cnt": len(trades), "wr": (len(wins) / len(trades) * 100.0) if trades else 0.0,
        "pf": pf, "sl": sl_cnt, "mdd": max_dd, "final": equity, "hist": history,
    }
# ==============================================================================
# backtest_fx_v15.py [Part 3 / 3]
# 比較グラフ出力・Discord通知・メイン実行
# ==============================================================================
def main() -> None:
    print("FX V15（v2.3準拠：最大3通貨制限 vs 無制限5通貨）：データ取得中...")
    timeline, aligned = fetch_aligned_data()
    if len(timeline) == 0:
        return

    res_5 = run_portfolio_sim(timeline, aligned, max_active_pairs=5)
    res_3 = run_portfolio_sim(timeline, aligned, max_active_pairs=3)

    lines = [
        "📊 **FX V15 検証結果（v2.3準拠：同時保有 最大3通貨制限 vs 5通貨無制限｜730日）**",
        f"・**無制限 (最大5通貨同時)**：{res_5['cnt']}回 | 勝率 **{res_5['wr']:.1f}%** (SL {res_5['sl']}回) | "
        f"PF **{res_5['pf']:.2f}** | 瞬間最大DD **{res_5['mdd']:.1f}%** | 最終 **{res_5['final']/10000:,.1f}万**",
        f"・**v2.3本番 (最大3通貨制限)**：{res_3['cnt']}回 | 勝率 **{res_3['wr']:.1f}%** (SL {res_3['sl']}回) | "
        f"PF **{res_3['pf']:.2f}** | 瞬間最大DD **{res_3['mdd']:.1f}%** | 最終 **{res_3['final']/10000:,.1f}万**",
    ]
    for l in lines:
        print(l)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.8, 1.3]})
    df5 = pd.DataFrame(res_5["hist"]).set_index("date")
    df3 = pd.DataFrame(res_3["hist"]).set_index("date")

    ax1.plot(df5.index, df5["eq_man"], label="Max 5 Pairs (Unrestricted)", color="#6B7280", linestyle="--", linewidth=1.6)
    ax1.plot(df3.index, df3["eq_man"], label="Max 3 Pairs (v2.3 Production)", color="#16A34A", linewidth=2.0)
    ax1.set_title("FX V15: Max 3 Active Pairs vs Max 5 Pairs [1H 730d / 500k Step]", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Equity (10k JPY)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=9.5)

    ax2.plot(df5.index, df5["dd_pct"], label="Max 5 Pairs Floating DD (%)", color="#9CA3AF", linestyle="--", linewidth=1.2)
    ax2.fill_between(df3.index, df3["dd_pct"], 0, color="#DC2626", alpha=0.25, label="Max 3 Pairs Floating DD (%)")
    ax2.plot(df3.index, df3["dd_pct"], color="#DC2626", linewidth=1.3)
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
        print("Discord FXチャンネルにV15（最大3通貨比較）結果を送信しました。")

if __name__ == "__main__":
    main()
