# ==============================================================================
# backtest_fx_v9.py [Part 1 / 4]
# FX V9：元MQ4ロジックの時間足拡張（1時間足 H1 / 4時間足 H4・過去730日検証）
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

FX_V9_CONFIG = {
    "INITIAL_CAPITAL": 1_000_000,       # 初期資金 100万円
    "PERIOD_1H": "730d",                # 過去730日（約2年間）
    "INTERVAL_1H": "1h",
    "BB_PERIOD": 21,                    # 元MQ4: BBKikan = 21
    "BB_STD": 3.0,                      # 元MQ4: ±3σ
    "REENTRY_BARS": 4,                  # 決済後4本待機
    "OUT_PNG": "backtest_fx_v9.png",
}

WEBHOOK_URL = os.environ.get("DISCORD_FX_WEBHOOK_URL", "").strip()

FX_PAIRS_V9: dict[str, tuple[str, float, float, float]] = {
    "USDJPY=X": ("USD/JPY", 0.5, 0.01,   10.0),
    "EURUSD=X": ("EUR/USD", 0.5, 0.0001, 15.0),
    "GBPUSD=X": ("GBP/USD", 0.8, 0.0001, 15.0),
    "EURJPY=X": ("EUR/JPY", 0.8, 0.01,   10.0),
    "GBPJPY=X": ("GBP/JPY", 1.4, 0.01,   10.0),
    "AUDJPY=X": ("AUD/JPY", 1.0, 0.01,   10.0),
}

V9_KEYS = ("H1_ORIG50", "H1_SWING85", "H4_SWING130", "H1_DD25_COMPOUND")
V9_PLANS: dict[str, dict[str, Any]] = {
    "H1_ORIG50":        {"tf": "1h", "space": 50.0,  "sl": 150.0, "tp1": 35.0, "dd_risk": 0.0,  "label": "Plan1: 1時間足×元幅50pips/SL150（固定0.01）",      "short": "P1: H1 (50/150)"},
    "H1_SWING85":       {"tf": "1h", "space": 85.0,  "sl": 250.0, "tp1": 60.0, "dd_risk": 0.0,  "label": "Plan2: 1時間足×スイング幅85pips/SL250（固定0.01）", "short": "P2: H1 (85/250)"},
    "H4_SWING130":      {"tf": "4h", "space": 130.0, "sl": 380.0, "tp1": 90.0, "dd_risk": 0.0,  "label": "Plan3: 4時間足×大波幅130pips/SL380（固定0.01）",    "short": "P3: H4 (130/380)"},
    "H1_DD25_COMPOUND": {"tf": "1h", "space": 85.0,  "sl": 250.0, "tp1": 60.0, "dd_risk": 0.25, "label": "Plan4: 1時間足×許容DD25%逆算・複利ロット運用",      "short": "P4: H1 DD25% Compound"},
}

# ==============================================================================
# backtest_fx_v9.py [Part 2 / 4]
# 1時間足(H1)・4時間足(H4)データ生成＆インジケーター計算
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

def add_mq4_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    c = out["Close"]
    bb_k = FX_V9_CONFIG["BB_PERIOD"]
    bb_s = FX_V9_CONFIG["BB_STD"]

    ma21 = c.rolling(bb_k).mean()
    std21 = c.rolling(bb_k).std(ddof=0)
    out["BB3_UP"] = ma21 + std21 * bb_s
    out["BB3_LO"] = ma21 - std21 * bb_s
    out["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    return out

def fetch_h1_and_h4_data() -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    h1_map: dict[str, pd.DataFrame] = {}
    h4_map: dict[str, pd.DataFrame] = {}

    for tk in FX_PAIRS_V9:
        try:
            raw = yf.download(tk, period=FX_V9_CONFIG["PERIOD_1H"], interval=FX_V9_CONFIG["INTERVAL_1H"], progress=False)
            df_1h = normalize_ohlc_df(raw)
            if df_1h is not None and len(df_1h) >= 200:
                df_1h.index = df_1h.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df_1h.index.tz is None else df_1h.index.tz_convert("Asia/Tokyo")
                h1_map[tk] = add_mq4_indicators(df_1h)

                df_4h = df_1h.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
                if len(df_4h) >= 100:
                    h4_map[tk] = add_mq4_indicators(df_4h)
        except Exception as e:
            print(f"[Warn] {tk} 取得失敗: {e}")

    return h1_map, h4_map

# ==============================================================================
# backtest_fx_v9.py [Part 3 / 4]
# 時間足拡張版 MQ4エンジン（1H / 4H 対応）
# ==============================================================================
def simulate_mq4_timeframe(
    ticker: str,
    df: pd.DataFrame,
    space_pips: float,
    sl_pips: float,
    tp1_pips: float,
) -> list[dict[str, Any]]:
    pair_name, spread_pips, pip_size, yen_per_pip_001 = FX_PAIRS_V9[ticker]
    spread_px = spread_pips * pip_size
    space_px = space_pips * pip_size
    lot_mult = 2.0
    max_pos = 8
    mini_profit_pos = 6

    # ナンピン幅比率に応じて目標利益も比例スケーリング（基準50pips比）
    scale_ratio = space_pips / 50.0
    nanpin_profit_yen = 1000.0 * scale_ratio
    mini_profit_yen = 100.0 * scale_ratio

    sides_state: dict[str, dict[str, Any]] = {
        "BUY":  {"positions": [], "last_exit_idx": -999},
        "SELL": {"positions": [], "last_exit_idx": -999},
    }
    closed_trades: list[dict[str, Any]] = []

    closes = df["Close"].values
    opens = df["Open"].values
    highs = df["High"].values
    lows = df["Low"].values
    bb_up = df["BB3_UP"].values
    bb_lo = df["BB3_LO"].values
    macds = df["MACD"].values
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
                    worst_px = lows[i] - spread_px
                    best_px = highs[i] - spread_px
                    pnl_worst = sum((worst_px - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos_list)
                    pnl_best = sum((best_px - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos_list)
                else:
                    worst_px = highs[i] + spread_px
                    best_px = lows[i] + spread_px
                    pnl_worst = sum((ep - worst_px) / pip_size * yen_per_pip_001 * l for ep, l in pos_list)
                    pnl_best = sum((ep - best_px) / pip_size * yen_per_pip_001 * l for ep, l in pos_list)

                # 1. 最大損切り判定
                max_loss_yen = -(sl_pips * tot_lots * yen_per_pip_001)
                if pnl_worst <= max_loss_yen:
                    closed_trades.append({
                        "ticker": ticker, "pair": pair_name, "side": side,
                        "exit_time": ts, "pnl_yen_001": max_loss_yen,
                        "worst_loss_001": abs(max_loss_yen), "legs": cnt, "reason": "SL",
                    })
                    st["positions"] = []
                    st["last_exit_idx"] = i
                    continue

                # 2. 利確判定
                if cnt == 1:
                    target_yen = tp1_pips * tot_lots * yen_per_pip_001
                else:
                    unit_t = nanpin_profit_yen if cnt < mini_profit_pos else mini_profit_yen
                    target_yen = unit_t * cnt

                if pnl_best >= target_yen:
                    worst_8_loss = sl_pips * 255.0 * yen_per_pip_001
                    closed_trades.append({
                        "ticker": ticker, "pair": pair_name, "side": side,
                        "exit_time": ts, "pnl_yen_001": target_yen,
                        "worst_loss_001": worst_8_loss, "legs": cnt, "reason": "TP",
                    })
                    st["positions"] = []
                    st["last_exit_idx"] = i
                    continue

                # 3. 追加ナンピン判定
                if cnt < max_pos:
                    if side == "BUY":
                        lowest_ep = min(ep for ep, _ in pos_list)
                        last_lot = pos_list[-1][1]
                        if lows[i] <= lowest_ep - space_px:
                            fill_ep = min(opens[i], lowest_ep - space_px) + spread_px
                            pos_list.append((fill_ep, round(last_lot * lot_mult, 2)))
                    else:
                        highest_ep = max(ep for ep, _ in pos_list)
                        last_lot = pos_list[-1][1]
                        if highs[i] >= highest_ep + space_px:
                            fill_ep = max(opens[i], highest_ep + space_px) - spread_px
                            pos_list.append((fill_ep, round(last_lot * lot_mult, 2)))

            # 4. 新規エントリー判定（元MQ4: ±3σ突破 ＋ MACD8本連続フィルター）
            if not pos_list and (i - st["last_exit_idx"] > FX_V9_CONFIG["REENTRY_BARS"]):
                if side == "BUY":
                    macd_minus_cnt = sum(1 for a in range(1, 9) if macds[i - a] < 0)
                    if macd_minus_cnt < 8 and lows[i] < bb_lo[i]:
                        fill_ep = min(opens[i], bb_lo[i]) + spread_px
                        pos_list.append((fill_ep, 1.0))
                else:
                    macd_plus_cnt = sum(1 for a in range(1, 9) if macds[i - a] > 0)
                    if macd_plus_cnt < 8 and highs[i] > bb_up[i]:
                        fill_ep = max(opens[i], bb_up[i]) - spread_px
                        pos_list.append((fill_ep, 1.0))

        if i == len(df) - 1:
            for side in ("BUY", "SELL"):
                pos_list = sides_state[side]["positions"]
                if pos_list:
                    c_end = closes[i]
                    pnl_end = sum(
                        (((c_end - spread_px) - ep) if side == "BUY" else (ep - (c_end + spread_px))) / pip_size * yen_per_pip_001 * l
                        for ep, l in pos_list
                    )
                    worst_8_loss = sl_pips * 255.0 * yen_per_pip_001
                    closed_trades.append({
                        "ticker": ticker, "pair": pair_name, "side": side,
                        "exit_time": ts, "pnl_yen_001": pnl_end,
                        "worst_loss_001": worst_8_loss, "legs": len(pos_list), "reason": "END",
                    })
                    sides_state[side]["positions"] = []

    return closed_trades

# ==============================================================================
# backtest_fx_v9.py [Part 4 / 4]
# 730日長期ポートフォリオ集計（固定ロット vs 許容DD25%複利ロット）・Discord送信
# ==============================================================================
def aggregate_v9_portfolio(all_trades: list[dict[str, Any]], dd_risk: float) -> dict[str, Any]:
    if not all_trades:
        return {}
    sorted_t = sorted(all_trades, key=lambda x: x["exit_time"])
    equity = float(FX_V9_CONFIG["INITIAL_CAPITAL"])
    peak_eq = equity
    max_dd = 0.0
    history: list[dict[str, Any]] = []
    pnls: list[float] = []

    for t in sorted_t:
        if dd_risk > 0 and t["worst_loss_001"] > 0:
            # 最大許容DD率（例: 25%）から初回ロット倍率（0.01lot単位）を自動逆算
            allowed_loss_yen = equity * dd_risk
            lot_mult_units = max(1.0, math.floor(allowed_loss_yen / t["worst_loss_001"])) if "math" in globals() else max(1.0, int(allowed_loss_yen // t["worst_loss_001"]))
            pnl = t["pnl_yen_001"] * lot_mult_units
        else:
            pnl = t["pnl_yen_001"]

        equity += pnl
        pnls.append(pnl)
        peak_eq = max(peak_eq, equity)
        dd = ((equity - peak_eq) / peak_eq) * 100.0
        max_dd = min(max_dd, dd)
        history.append({"date": t["exit_time"], "equity_man": equity / 10000.0, "dd_pct": dd})

    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    gp = sum(wins)
    gl = abs(sum(losses))
    pf = (gp / gl) if gl > 0 else 99.9
    win_rate = (len(wins) / len(pnls) * 100.0) if pnls else 0.0
    sl_cnt = sum(1 for t in sorted_t if t["reason"] == "SL")

    return {
        "count": len(sorted_t), "win_rate": win_rate, "pf": pf, "sl_cnt": sl_cnt,
        "final_equity": equity, "max_dd": max_dd, "history": history,
    }

def save_and_send_v9_chart(res_map: dict[str, dict[str, Any]]) -> None:
    valid_keys = [k for k in V9_KEYS if res_map.get(k, {}).get("history")]
    if not valid_keys:
        return
    out_png = FX_V9_CONFIG["OUT_PNG"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    colors = {"H1_ORIG50": "#6B7280", "H1_SWING85": "#2563EB", "H4_SWING130": "#16A34A", "H1_DD25_COMPOUND": "#111827"}
    styles = {"H1_ORIG50": "--", "H1_SWING85": "-", "H4_SWING130": "-", "H1_DD25_COMPOUND": "-"}
    for k in valid_keys:
        df_h = pd.DataFrame(res_map[k]["history"]).set_index("date")
        ax1.plot(df_h.index, df_h["equity_man"], label=V9_PLANS[k]["short"], color=colors[k], linestyle=styles[k], linewidth=1.8)
    ax1.axhline(FX_V9_CONFIG["INITIAL_CAPITAL"] / 10000.0, color="black", linestyle=":", alpha=0.5)
    ax1.set_title("FX V9: MQ4 BB±3s Extended to H1 & H4 [2-Year / 730d Backtest]", fontsize=12, fontweight="bold")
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
        lines = ["📊 **FX V9 検証結果（元MQ4ロジックの時間足拡張：1H・4H 過去730日長期テスト）**"]
        for k in valid_keys:
            r = res_map[k]
            lines.append(
                f"・{V9_PLANS[k]['label']}：{r['count']}回 / 勝率 **{r['win_rate']:.1f}%** (SL {r['sl_cnt']}回) / "
                f"PF **{r['pf']:.2f}** / MDD {r['max_dd']:.1f}% / 最終 **{r['final_equity']/10000:,.1f}万**"
            )
        with open(out_png, "rb") as f:
            res = requests.post(WEBHOOK_URL, data={"content": "\n".join(lines)[:1950]}, files={"file": (out_png, f, "image/png")}, timeout=25)
            res.raise_for_status()
        print("Discord FXチャンネルにV9結果を送信しました。")

def main() -> None:
    print("FX V9（元MQ4ロジック 1H/4H 拡張・過去730日長期検証）：データ取得中...")
    h1_map, h4_map = fetch_h1_and_h4_data()
    if not h1_map:
        return

    res_map: dict[str, dict[str, Any]] = {}
    for pk in V9_KEYS:
        cfg = V9_PLANS[pk]
        target_map = h1_map if cfg["tf"] == "1h" else h4_map
        all_t: list[dict[str, Any]] = []
        for tk, df in target_map.items():
            all_t.extend(simulate_mq4_timeframe(tk, df, cfg["space"], cfg["sl"], cfg["tp1"]))
        res_map[pk] = aggregate_v9_portfolio(all_t, cfg["dd_risk"])
        r = res_map[pk]
        if r:
            print(f"[{cfg['label']}] {r['count']}回 | 勝率:{r['win_rate']:.1f}% (SL:{r['sl_cnt']}回) | PF:{r['pf']:.2f} | MDD:{r['max_dd']:.1f}% | 最終:{r['final_equity']/10000:,.1f}万円")

    save_and_send_v9_chart(res_map)

if __name__ == "__main__":
    main()

