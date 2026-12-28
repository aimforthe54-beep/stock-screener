# ==============================================================================
# backtest_fx_v10.py [Part 1 / 3]
# FX V10 最終仕上げ：通貨ペア別成績分解 ＋ 暴れ通貨除外 ＋ 安全固定ロット最適化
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

FX_V10_CONFIG = {
    "INITIAL_CAPITAL": 1_000_000,       # 初期資金 100万円
    "PERIOD_1H": "730d",                # 過去730日（約2年間）
    "INTERVAL_1H": "1h",
    "BB_PERIOD": 21,
    "BB_STD": 3.0,
    "REENTRY_BARS": 4,
    "SPACE_PIPS": 85.0,                 # V9優勝パラメータ: 85pips
    "SL_PIPS": 250.0,                   # V9優勝パラメータ: 250pips
    "TP1_PIPS": 60.0,                   # V9優勝パラメータ: 60pips
    "OUT_PNG": "backtest_fx_v10.png",
}

WEBHOOK_URL = os.environ.get("DISCORD_FX_WEBHOOK_URL", "").strip()

FX_PAIRS_V10: dict[str, tuple[str, float, float, float]] = {
    "USDJPY=X": ("USD/JPY", 0.5, 0.01,   10.0),
    "EURUSD=X": ("EUR/USD", 0.5, 0.0001, 15.0),
    "GBPUSD=X": ("GBP/USD", 0.8, 0.0001, 15.0),
    "EURJPY=X": ("EUR/JPY", 0.8, 0.01,   10.0),
    "GBPJPY=X": ("GBP/JPY", 1.4, 0.01,   10.0),
    "AUDJPY=X": ("AUD/JPY", 1.0, 0.01,   10.0),
}

STABLE_4_PAIRS = {"USDJPY=X", "EURUSD=X", "GBPUSD=X", "EURJPY=X"}

V10_KEYS = ("ALL6_BASE", "STABLE4", "STABLE4_GUARD", "STABLE4_SAFE_LOT")
V10_PLANS: dict[str, dict[str, Any]] = {
    "ALL6_BASE":        {"pairs": set(FX_PAIRS_V10.keys()), "guard": False, "lot_mult": 1.0, "label": "Plan1: V9優勝モデル（全6通貨・0.01固定）",         "short": "P1: All 6 (0.01)"},
    "STABLE4":          {"pairs": STABLE_4_PAIRS,           "guard": False, "lot_mult": 1.0, "label": "Plan2: 暴れ通貨除外（主要4通貨・0.01固定）",        "short": "P2: Stable 4 (0.01)"},
    "STABLE4_GUARD":    {"pairs": STABLE_4_PAIRS,           "guard": True,  "lot_mult": 1.0, "label": "Plan3: 主要4通貨＋NY指標＆週末ガード（0.01固定）",  "short": "P3: Stable 4 + Guard"},
    "STABLE4_SAFE_LOT": {"pairs": STABLE_4_PAIRS,           "guard": True,  "lot_mult": 1.5, "label": "Plan4: Plan3＋安全固定ロット1.5倍（MDD15%以内設計）", "short": "P4: Safe Lot (1.5x)"},
}

# ==============================================================================
# backtest_fx_v10.py [Part 2 / 3]
# データ取得・1時間足シミュレーション（通貨別集計対応）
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

def fetch_h1_data() -> dict[str, pd.DataFrame]:
    h1_map: dict[str, pd.DataFrame] = {}
    bb_k, bb_s = FX_V10_CONFIG["BB_PERIOD"], FX_V10_CONFIG["BB_STD"]

    for tk in FX_PAIRS_V10:
        try:
            raw = yf.download(tk, period=FX_V10_CONFIG["PERIOD_1H"], interval=FX_V10_CONFIG["INTERVAL_1H"], progress=False)
            df = normalize_ohlc_df(raw)
            if df is not None and len(df) >= 200:
                df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df.index.tz is None else df.index.tz_convert("Asia/Tokyo")
                c = df["Close"]
                ma21 = c.rolling(bb_k).mean()
                std21 = c.rolling(bb_k).std(ddof=0)
                df["BB3_UP"] = ma21 + std21 * bb_s
                df["BB3_LO"] = ma21 - std21 * bb_s
                df["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
                h1_map[tk] = df
        except Exception as e:
            print(f"[Warn] {tk} 取得失敗: {e}")

    return h1_map

def simulate_pair_v10(
    ticker: str,
    df: pd.DataFrame,
    time_guard: bool,
) -> list[dict[str, Any]]:
    pair_name, spread_pips, pip_size, yen_per_pip_001 = FX_PAIRS_V10[ticker]
    spread_px = spread_pips * pip_size
    space_pips = FX_V10_CONFIG["SPACE_PIPS"]
    sl_pips = FX_V10_CONFIG["SL_PIPS"]
    tp1_pips = FX_V10_CONFIG["TP1_PIPS"]
    space_px = space_pips * pip_size
    lot_mult = 2.0
    max_pos = 8
    mini_profit_pos = 6

    scale_ratio = space_pips / 50.0
    nanpin_profit_yen = 1000.0 * scale_ratio
    mini_profit_yen = 100.0 * scale_ratio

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
        is_danger = time_guard and (
            (ts.weekday() == 4 and ts.hour >= 21)
            or (ts.weekday() == 0 and ts.hour < 8)
            or (21 <= ts.hour <= 23)
            or (ts.hour == 6)
        )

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

                if cnt < max_pos and not is_danger:
                    if side == "BUY":
                        lowest_ep, last_lot = min(ep for ep, _ in pos_list), pos_list[-1][1]
                        if lows[i] <= lowest_ep - space_px:
                            pos_list.append((min(opens[i], lowest_ep - space_px) + spread_px, round(last_lot * lot_mult, 2)))
                    else:
                        highest_ep, last_lot = max(ep for ep, _ in pos_list), pos_list[-1][1]
                        if highs[i] >= highest_ep + space_px:
                            pos_list.append((max(opens[i], highest_ep + space_px) - spread_px, round(last_lot * lot_mult, 2)))

            if not pos_list and not is_danger and (i - st["last_exit_idx"] > FX_V10_CONFIG["REENTRY_BARS"]):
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
# backtest_fx_v10.py [Part 3 / 3]
# 通貨別内訳・4パターン比較集計・Discord通知・メイン実行
# ==============================================================================
def aggregate_v10(trades: list[dict[str, Any]], lot_mult: float) -> dict[str, Any]:
    if not trades:
        return {}
    sorted_t = sorted(trades, key=lambda x: x["exit_time"])
    equity = float(FX_V10_CONFIG["INITIAL_CAPITAL"])
    peak_eq = equity
    max_dd = 0.0
    history: list[dict[str, Any]] = []
    pnls: list[float] = []

    for t in sorted_t:
        pnl = t["pnl_yen"] * lot_mult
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
        "final_equity": equity, "max_dd": max_dd, "history": history,
    }

def save_and_send_v10_chart(
    res_map: dict[str, dict[str, Any]],
    pair_breakdown: list[str],
) -> None:
    valid_keys = [k for k in V10_KEYS if res_map.get(k, {}).get("history")]
    if not valid_keys:
        return
    out_png = FX_V10_CONFIG["OUT_PNG"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    colors = {"ALL6_BASE": "#6B7280", "STABLE4": "#2563EB", "STABLE4_GUARD": "#16A34A", "STABLE4_SAFE_LOT": "#111827"}
    styles = {"ALL6_BASE": "--", "STABLE4": "-", "STABLE4_GUARD": "-", "STABLE4_SAFE_LOT": "-"}
    for k in valid_keys:
        df_h = pd.DataFrame(res_map[k]["history"]).set_index("date")
        ax1.plot(df_h.index, df_h["equity_man"], label=V10_PLANS[k]["short"], color=colors[k], linestyle=styles[k], linewidth=1.8)
    ax1.axhline(FX_V10_CONFIG["INITIAL_CAPITAL"] / 10000.0, color="black", linestyle=":", alpha=0.5)
    ax1.set_title("FX V10 Final: Pair Selection + Safe Fixed Lot [1H 730d]", fontsize=12.5, fontweight="bold")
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
        lines = ["📊 **FX V10 最終検証結果（通貨ペア別内訳＆安全固定ロット最適化｜730日1H）**"]
        for k in valid_keys:
            r = res_map[k]
            lines.append(
                f"・{V10_PLANS[k]['label']}：{r['count']}回 / 勝率 **{r['win_rate']:.1f}%** (SL {r['sl_cnt']}回) / "
                f"PF **{r['pf']:.2f}** / MDD {r['max_dd']:.1f}% / 最終 **{r['final_equity']/10000:,.1f}万**"
            )
        lines.append("\n📌 **通貨ペア別 730日損益内訳（ガードなし基準）**")
        lines.extend(pair_breakdown)
        with open(out_png, "rb") as f:
            res = requests.post(WEBHOOK_URL, data={"content": "\n".join(lines)[:1950]}, files={"file": (out_png, f, "image/png")}, timeout=25)
            res.raise_for_status()
        print("Discord FXチャンネルにV10最終結果を送信しました。")

def main() -> None:
    print("FX V10 最終仕上げ検証：1時間足730日データ取得中...")
    h1_map = fetch_h1_data()
    if not h1_map:
        return

    trades_no_guard: dict[str, list[dict[str, Any]]] = {}
    trades_with_guard: dict[str, list[dict[str, Any]]] = {}
    pair_breakdown: list[str] = []

    for tk, df in h1_map.items():
        t_ng = simulate_pair_v10(tk, df, time_guard=False)
        t_wg = simulate_pair_v10(tk, df, time_guard=True)
        trades_no_guard[tk] = t_ng
        trades_with_guard[tk] = t_wg

        p_sum = sum(t["pnl_yen"] for t in t_ng)
        sl_c = sum(1 for t in t_ng if t["reason"] == "SL")
        w_c = sum(1 for t in t_ng if t["pnl_yen"] > 0)
        wr = (w_c / len(t_ng) * 100.0) if t_ng else 0.0
        line_str = f"・**{FX_PAIRS_V10[tk][0]}**：{len(t_ng)}回 / 勝率 {wr:.1f}% / SL {sl_c}回 / 損益 **{p_sum/10000:+.1f}万円**"
        pair_breakdown.append(line_str)
        print(line_str)

    res_map: dict[str, dict[str, Any]] = {}
    for pk in V10_KEYS:
        cfg = V10_PLANS[pk]
        src = trades_with_guard if cfg["guard"] else trades_no_guard
        combined = [t for tk in cfg["pairs"] if tk in src for t in src[tk]]
        res_map[pk] = aggregate_v10(combined, cfg["lot_mult"])
        r = res_map[pk]
        if r:
            print(f"[{cfg['label']}] {r['count']}回 | 勝率:{r['win_rate']:.1f}% (SL:{r['sl_cnt']}回) | PF:{r['pf']:.2f} | MDD:{r['max_dd']:.1f}% | 最終:{r['final_equity']/10000:,.1f}万円")

    save_and_send_v10_chart(res_map, pair_breakdown)

if __name__ == "__main__":
    main()

