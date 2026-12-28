# ==============================================================================
# backtest_fx_v12_m15.py [Part 1 / 3]
# FX V12（15分足版）：ポンド円除外（安定5通貨）＋ 資産連動ステップ可変ロット比較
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

FX_V12_CONFIG = {
    "INITIAL_CAPITAL": 1_000_000,       # 初期資金 100万円
    "PERIOD_15M": "60d",                # yfinance 15分足最大期間（60日間）
    "INTERVAL_15M": "15m",
    "BB_PERIOD": 21,                    # 元MQ4: BBKikan = 21
    "BB_STD": 3.0,                      # 元MQ4: ±3σ
    "REENTRY_BARS": 4,                  # 元MQ4: 15分足4本（60分）待機
    "SPACE_PIPS": 50.0,                 # 元MQ4パラメータ: 50pips
    "SL_PIPS": 150.0,                   # 元MQ4パラメータ: 150pips
    "TP1_PIPS": 35.0,                   # 元MQ4パラメータ: 35pips
    "OUT_PNG": "backtest_fx_v12_m15.png",
}

WEBHOOK_URL = os.environ.get("DISCORD_FX_WEBHOOK_URL", "").strip()

# ポンド円(GBP/JPY)を完全除外した安定5通貨ペア
FX_PAIRS_M15: dict[str, tuple[str, float, float, float]] = {
    "USDJPY=X": ("USD/JPY", 0.5, 0.01,   10.0),
    "EURUSD=X": ("EUR/USD", 0.5, 0.0001, 15.0),
    "GBPUSD=X": ("GBP/USD", 0.8, 0.0001, 15.0),
    "EURJPY=X": ("EUR/JPY", 0.8, 0.01,   10.0),
    "AUDJPY=X": ("AUD/JPY", 1.0, 0.01,   10.0),
}

V12_KEYS = ("FIXED_001", "STEP_80M", "STEP_60M", "STEP_45M")
V12_PLANS: dict[str, dict[str, Any]] = {
    "FIXED_001": {"step_yen": 0,         "label": "Plan1: 固定ロット（常に0.01ロット）",             "short": "P1: Fixed 0.01"},
    "STEP_80M":  {"step_yen": 800_000,   "label": "Plan2: 安全可変（残高80万円ごとに+0.01ロット）",    "short": "P2: Step 800k"},
    "STEP_60M":  {"step_yen": 600_000,   "label": "Plan3: 標準可変（残高60万円ごとに+0.01ロット）",    "short": "P3: Step 600k"},
    "STEP_45M":  {"step_yen": 450_000,   "label": "Plan4: 積極可変（残高45万円ごとに+0.01ロット）",    "short": "P4: Step 450k"},
}
# ==============================================================================
# backtest_fx_v12_m15.py [Part 2 / 3]
# データ取得・15分足シミュレーション（安定5通貨対応）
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

def fetch_m15_data() -> dict[str, pd.DataFrame]:
    m15_map: dict[str, pd.DataFrame] = {}
    bb_k, bb_s = FX_V12_CONFIG["BB_PERIOD"], FX_V12_CONFIG["BB_STD"]

    for tk in FX_PAIRS_M15:
        try:
            raw = yf.download(tk, period=FX_V12_CONFIG["PERIOD_15M"], interval=FX_V12_CONFIG["INTERVAL_15M"], progress=False)
            df = normalize_ohlc_df(raw)
            if df is not None and len(df) >= 100:
                df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df.index.tz is None else df.index.tz_convert("Asia/Tokyo")
                c = df["Close"]
                ma21 = c.rolling(bb_k).mean()
                std21 = c.rolling(bb_k).std(ddof=0)
                df["BB3_UP"] = ma21 + std21 * bb_s
                df["BB3_LO"] = ma21 - std21 * bb_s
                df["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
                m15_map[tk] = df
        except Exception as e:
            print(f"[Warn] {tk} 15m取得失敗: {e}")

    return m15_map

def simulate_pair_m15(
    ticker: str,
    df: pd.DataFrame,
) -> list[dict[str, Any]]:
    pair_name, spread_pips, pip_size, yen_per_pip_001 = FX_PAIRS_M15[ticker]
    spread_px = spread_pips * pip_size
    space_pips = FX_V12_CONFIG["SPACE_PIPS"]
    sl_pips = FX_V12_CONFIG["SL_PIPS"]
    tp1_pips = FX_V12_CONFIG["TP1_PIPS"]
    space_px = space_pips * pip_size
    lot_mult = 2.0
    max_pos = 8
    mini_profit_pos = 6

    nanpin_profit_yen = 1000.0
    mini_profit_yen = 100.0

    sides_state: dict[str, dict[str, Any]] = {
        "BUY":  {"positions": [], "last_exit_idx": -999},
        "SELL": {"positions": [], "last_exit_idx": -999},
    }
    closed_trades: list[dict[str, Any]] = []

    closes, opens, highs, lows = df["Close"].values, df["Open"].values, df["High"].values, df["Low"].values
    bb_up, bb_lo, macds = df["BB3_UP"].values, df["BB3_LO"].values, df["MACD"].values
    times = df.index

    for i in range(30, len(df)):
        if pd.isna(bb_up[i]):
            continue
        ts = times[i]

        for side in ("BUY", "SELL"):
            st = sides_state[side]
            pos_list: list[tuple[float, float]] = st["positions"]

            if pos_list:
                tot_lots = sum(l for _, l in pos_list)
                cnt = len(pos_list)

                if side == "BUY":
                    worst_px, best_px = lows[i] - spread_px, highs[i] - spread_px
                    pnl_worst = sum((worst_px - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos_list)
                    pnl_best = sum((best_px - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos_list)
                else:
                    worst_px, best_px = highs[i] + spread_px, lows[i] + spread_px
                    pnl_worst = sum((ep - worst_px) / pip_size * yen_per_pip_001 * l for ep, l in pos_list)
                    pnl_best = sum((ep - best_px) / pip_size * yen_per_pip_001 * l for ep, l in pos_list)

                max_loss_yen = -(sl_pips * tot_lots * yen_per_pip_001)
                if pnl_worst <= max_loss_yen:
                    closed_trades.append({"ticker": ticker, "pair": pair_name, "side": side, "exit_time": ts, "pnl_yen": max_loss_yen, "legs": cnt, "reason": "SL"})
                    st["positions"], st["last_exit_idx"] = [], i
                    continue

                target_yen = (tp1_pips * tot_lots * yen_per_pip_001) if cnt == 1 else ((nanpin_profit_yen if cnt < mini_profit_pos else mini_profit_yen) * cnt)
                if pnl_best >= target_yen:
                    closed_trades.append({"ticker": ticker, "pair": pair_name, "side": side, "exit_time": ts, "pnl_yen": target_yen, "legs": cnt, "reason": "TP"})
                    st["positions"], st["last_exit_idx"] = [], i
                    continue

                if cnt < max_pos:
                    if side == "BUY":
                        lowest_ep, last_lot = min(ep for ep, _ in pos_list), pos_list[-1][1]
                        if lows[i] <= lowest_ep - space_px:
                            pos_list.append((min(opens[i], lowest_ep - space_px) + spread_px, round(last_lot * lot_mult, 2)))
                    else:
                        highest_ep, last_lot = max(ep for ep, _ in pos_list), pos_list[-1][1]
                        if highs[i] >= highest_ep + space_px:
                            pos_list.append((max(opens[i], highest_ep + space_px) - spread_px, round(last_lot * lot_mult, 2)))

            if not pos_list and (i - st["last_exit_idx"] > FX_V12_CONFIG["REENTRY_BARS"]):
                if side == "BUY":
                    if sum(1 for a in range(1, 9) if macds[i - a] < 0) < 8 and lows[i] < bb_lo[i]:
                        pos_list.append((min(opens[i], bb_lo[i]) + spread_px, 1.0))
                else:
                    if sum(1 for a in range(1, 9) if macds[i - a] > 0) < 8 and highs[i] > bb_up[i]:
                        pos_list.append((max(opens[i], bb_up[i]) - spread_px, 1.0))

        if i == len(df) - 1:
            for side in ("BUY", "SELL"):
                pos_list = sides_state[side]["positions"]
                if pos_list:
                    c_end = closes[i]
                    pnl_end = sum((((c_end - spread_px) - ep) if side == "BUY" else (ep - (c_end + spread_px))) / pip_size * yen_per_pip_001 * l for ep, l in pos_list)
                    closed_trades.append({"ticker": ticker, "pair": pair_name, "side": side, "exit_time": ts, "pnl_yen": pnl_end, "legs": len(pos_list), "reason": "END"})
                    sides_state[side]["positions"] = []

    return closed_trades
# ==============================================================================
# backtest_fx_v12_m15.py [Part 3 / 3]
# 15分足60日間・ステップ可変ロット集計・グラフ出力・メイン実行
# ==============================================================================
def aggregate_v12(trades: list[dict[str, Any]], step_yen: float) -> dict[str, Any]:
    if not trades:
        return {}
    sorted_t = sorted(trades, key=lambda x: x["exit_time"])
    equity = float(FX_V12_CONFIG["INITIAL_CAPITAL"])
    peak_eq = equity
    max_dd = 0.0
    history: list[dict[str, Any]] = []
    pnls: list[float] = []
    max_lot_used = 0.01

    for t in sorted_t:
        if step_yen > 0:
            mult = max(1.0, float(math.floor(equity / step_yen)))
        else:
            mult = 1.0

        max_lot_used = max(max_lot_used, mult * 0.01)
        pnl = t["pnl_yen"] * mult
        equity += pnl
        pnls.append(pnl)
        peak_eq = max(peak_eq, equity)
        dd = ((equity - peak_eq) / peak_eq) * 100.0
        max_dd = min(max_dd, dd)
        history.append({"date": t["exit_time"], "equity_man": equity / 10000.0, "dd_pct": dd})

    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    gp, gl = sum(wins), abs(sum(losses))
    pf = (gp / gl) if gl > 0 else 99.9
    win_rate = (len(wins) / len(pnls) * 100.0) if pnls else 0.0
    sl_cnt = sum(1 for t in sorted_t if t["reason"] == "SL")

    return {
        "count": len(sorted_t), "win_rate": win_rate, "pf": pf, "sl_cnt": sl_cnt,
        "max_lot": max_lot_used, "final_equity": equity, "max_dd": max_dd, "history": history,
    }

def save_and_send_v12_chart(
    res_map: dict[str, dict[str, Any]],
    pair_breakdown: list[str],
) -> None:
    valid_keys = [k for k in V12_KEYS if res_map.get(k, {}).get("history")]
    if not valid_keys:
        return
    out_png = FX_V12_CONFIG["OUT_PNG"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    colors = {"FIXED_001": "#6B7280", "STEP_80M": "#2563EB", "STEP_60M": "#16A34A", "STEP_45M": "#111827"}
    styles = {"FIXED_001": "--", "STEP_80M": "-", "STEP_60M": "-", "STEP_45M": "-"}
    for k in valid_keys:
        df_h = pd.DataFrame(res_map[k]["history"]).set_index("date")
        ax1.plot(df_h.index, df_h["equity_man"], label=V12_PLANS[k]["short"], color=colors[k], linestyle=styles[k], linewidth=1.8)
    ax1.axhline(FX_V12_CONFIG["INITIAL_CAPITAL"] / 10000.0, color="black", linestyle=":", alpha=0.5)
    ax1.set_title("FX V12 (M15 60d): No-GBPJPY (5 Stable Pairs) + Step Lots", fontsize=12.5, fontweight="bold")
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
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)

    if WEBHOOK_URL:
        lines = ["📊 **FX V12 検証結果（15分足60日間・ポンド円除外5通貨 ＋ ステップ可変ロット）**"]
        for k in valid_keys:
            r = res_map[k]
            lines.append(
                f"・{V12_PLANS[k]['label']}：勝率 **{r['win_rate']:.1f}%** (SL {r['sl_cnt']}回) / "
                f"PF **{r['pf']:.2f}** / 最大ロット {r['max_lot']:.2f} / MDD {r['max_dd']:.1f}% / 最終 **{r['final_equity']/10000:,.1f}万**"
            )
        lines.append("\n📌 **通貨ペア別 60日損益内訳（0.01固定ロット基準）**")
        lines.extend(pair_breakdown)
        with open(out_png, "rb") as f:
            res = requests.post(WEBHOOK_URL, data={"content": "\n".join(lines)[:1950]}, files={"file": (out_png, f, "image/png")}, timeout=25)
            res.raise_for_status()
        print("Discord FXチャンネルにV12（15分足版）結果を送信しました。")

def main() -> None:
    print("FX V12（15分足60日間・安定5通貨＋ステップ可変ロット）：データ取得中...")
    m15_map = fetch_m15_data()
    if not m15_map:
        return

    all_trades: list[dict[str, Any]] = []
    pair_breakdown: list[str] = []

    for tk, df in m15_map.items():
        t_list = simulate_pair_m15(tk, df)
        all_trades.extend(t_list)
        p_sum = sum(t["pnl_yen"] for t in t_list)
        sl_c = sum(1 for t in t_list if t["reason"] == "SL")
        w_c = sum(1 for t in t_list if t["pnl_yen"] > 0)
        wr = (w_c / len(t_list) * 100.0) if t_list else 0.0
        line_str = f"・**{FX_PAIRS_M15[tk][0]}**：{len(t_list)}回 / 勝率 {wr:.1f}% / SL {sl_c}回 / 損益 **{p_sum/10000:+.1f}万円**"
        pair_breakdown.append(line_str)
        print(line_str)

    res_map: dict[str, dict[str, Any]] = {}
    for pk in V12_KEYS:
        cfg = V12_PLANS[pk]
        res_map[pk] = aggregate_v12(all_trades, cfg["step_yen"])
        r = res_map[pk]
        if r:
            print(f"[{cfg['label']}] {r['count']}回 | 勝率:{r['win_rate']:.1f}% (SL:{r['sl_cnt']}回) | PF:{r['pf']:.2f} | 最大ロット:{r['max_lot']:.2f} | MDD:{r['max_dd']:.1f}% | 最終:{r['final_equity']/10000:,.1f}万円")

    save_and_send_v12_chart(res_map, pair_breakdown)

if __name__ == "__main__":
    main()
