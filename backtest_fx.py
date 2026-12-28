# ==============================================================================
# backtest_fx_v7.py [Part 1 / 4]
# 元MQ4ロジック再現＆進化版 V7：15分足 BB±3σ逆張り＋マーチン＋6段目逃げ切り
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

FX_V7_CONFIG = {
    "INITIAL_CAPITAL": 1_000_000,       # 初期資金 100万円
    "PERIOD_15M": "60d",                # yfinance 15分足最大期間（60日）
    "INTERVAL_15M": "15m",
    "BB_PERIOD": 21,                    # 元MQ4: BBKikan = 21
    "BB_STD": 3.0,                      # 元MQ4: ±3σ
    "REENTRY_BARS": 4,                  # 元MQ4: ReEntryMinutes = 60 (15m×4本)
    "OUT_PNG": "backtest_fx_v7.png",
}

WEBHOOK_URL = os.environ.get("DISCORD_FX_WEBHOOK_URL", "").strip()

# 主要6通貨ペア（Ticker: (表示名, スプレッドpips, 1pip価格単位, 1pip円換算[0.01lotあたり])）
FX_PAIRS_V7: dict[str, tuple[str, float, float, float]] = {
    "USDJPY=X": ("USD/JPY", 0.5, 0.01,   10.0),
    "EURUSD=X": ("EUR/USD", 0.5, 0.0001, 15.0),
    "GBPUSD=X": ("GBP/USD", 0.8, 0.0001, 15.0),
    "EURJPY=X": ("EUR/JPY", 0.8, 0.01,   10.0),
    "GBPJPY=X": ("GBP/JPY", 1.4, 0.01,   10.0),
    "AUDJPY=X": ("AUD/JPY", 1.0, 0.01,   10.0),
}

V7_KEYS = ("MQ4_ORIG", "ATR_SPACE", "SAFE_MULT16", "SAFE_TIME_GUARD")
V7_PLANS: dict[str, dict[str, Any]] = {
    "MQ4_ORIG":        {"atr_space": False, "mult": 2.0, "max_pos": 8, "sl_pips": 150.0, "time_guard": False, "label": "Plan1: 元MQ4忠実再現（50pips・2倍・最大8段）",       "short": "P1: MQ4 Original"},
    "ATR_SPACE":       {"atr_space": True,  "mult": 2.0, "max_pos": 8, "sl_pips": 150.0, "time_guard": False, "label": "Plan2: 通貨別ATR連動ナンピン幅（ボラ適応）",         "short": "P2: +ATR Space"},
    "SAFE_MULT16":     {"atr_space": True,  "mult": 1.6, "max_pos": 7, "sl_pips": 120.0, "time_guard": False, "label": "Plan3: 1.6倍マーチン＋最大7段＋SL120pips圧縮",       "short": "P3: 1.6x Safe"},
    "SAFE_TIME_GUARD": {"atr_space": True,  "mult": 1.6, "max_pos": 7, "sl_pips": 120.0, "time_guard": True,  "label": "Plan4: Plan3＋NY指標時間＆週末停止ガード",         "short": "P4: +TimeGuard"},
}
# ==============================================================================
# backtest_fx_v7.py [Part 2 / 4]
# 15分足データ取得・インジケーター（BB±3σ, MACD, ATR）計算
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

def prepare_15m_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    c, h, l = out["Close"], out["High"], out["Low"]
    bb_k = FX_V7_CONFIG["BB_PERIOD"]
    bb_s = FX_V7_CONFIG["BB_STD"]

    ma21 = c.rolling(bb_k).mean()
    std21 = c.rolling(bb_k).std(ddof=0)
    out["BB3_UP"] = ma21 + std21 * bb_s
    out["BB3_LO"] = ma21 - std21 * bb_s

    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    out["MACD"] = macd

    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    out["ATR14"] = tr.rolling(14).mean()
    return out

def fetch_all_15m_data() -> dict[str, pd.DataFrame]:
    data_map: dict[str, pd.DataFrame] = {}
    for tk in FX_PAIRS_V7:
        try:
            raw = yf.download(tk, period=FX_V7_CONFIG["PERIOD_15M"], interval=FX_V7_CONFIG["INTERVAL_15M"], progress=False)
            df = normalize_ohlc_df(raw)
            if df is not None and len(df) >= 100:
                df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df.index.tz is None else df.index.tz_convert("Asia/Tokyo")
                data_map[tk] = prepare_15m_indicators(df)
        except Exception as e:
            print(f"[Warn] {tk} 15m取得失敗: {e}")
    return data_map
# ==============================================================================
# backtest_fx_v7.py [Part 3 / 4]
# 元MQ4エンジン（BB±3σ逆張り＋マーチン＋6段目逃げ切り＋総ロット損切り）
# ==============================================================================
def simulate_mq4_pair(
    ticker: str,
    df: pd.DataFrame,
    atr_space: bool,
    lot_mult: float,
    max_pos: int,
    sl_pips: float,
    time_guard: bool,
) -> list[dict[str, Any]]:
    pair_name, spread_pips, pip_size, yen_per_pip_001 = FX_PAIRS_V7[ticker]
    spread_px = spread_pips * pip_size
    base_lot_units = 1.0  # 0.01 lot = 1単位
    mini_profit_pos = 6   # 元MQ4: MiniProfitPositions = 6
    nanpin_profit_yen = 1000.0  # 0.01lot基準での1段あたり目標利益(100pips相当)
    mini_profit_yen = 100.0     # 6段目以降の逃げ切り目標利益(10pips相当)

    # 買い・売り独立管理（元MQ4と同じ両方向独立エンジン）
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
    atrs = df["ATR14"].values
    times = df.index

    for i in range(30, len(df)):
        if pd.isna(bb_up[i]) or pd.isna(atrs[i]) or atrs[i] <= 0:
            continue

        ts = times[i]
        # 指標発表集中時間帯（JST 21:00〜23:30）＆金曜深夜・早朝ロールオーバー回避
        is_danger_time = time_guard and (
            (ts.weekday() == 4 and ts.hour >= 21)
            or (ts.weekday() == 0 and ts.hour < 8)
            or (21 <= ts.hour <= 23)
            or (ts.hour == 6)
        )

        # 通貨別ATR連動のナンピン幅（基準: ATR14 × 3.5、固定時は50pips）
        space_px = max(atrs[i] * 3.5, 25.0 * pip_size) if atr_space else (50.0 * pip_size)

        for side in ("BUY", "SELL"):
            st = sides_state[side]
            pos_list: list[tuple[float, float]] = st["positions"]  # (entry_price, lot_units)

            # 1. ポジション保有中の損切り・利確チェック（バー内の高値・安値で評価）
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

                # 元MQ4 損切り判定: profit < -(StopLoss * total_lots * 1000)
                max_loss_yen = -(sl_pips * tot_lots * yen_per_pip_001)
                if pnl_worst <= max_loss_yen:
                    closed_trades.append({
                        "ticker": ticker, "pair": pair_name, "side": side,
                        "exit_time": ts, "pnl_yen": max_loss_yen, "legs": cnt, "reason": "SL",
                    })
                    st["positions"] = []
                    st["last_exit_idx"] = i
                    continue

                # 元MQ4 利確判定: 1段のみは+35pips、2段以上は6段未満ならNanpinProfit、6段以上はMiniProfit
                if cnt == 1:
                    target_yen = 35.0 * tot_lots * yen_per_pip_001
                else:
                    unit_t = nanpin_profit_yen if cnt < mini_profit_pos else mini_profit_yen
                    target_yen = unit_t * cnt

                if pnl_best >= target_yen:
                    closed_trades.append({
                        "ticker": ticker, "pair": pair_name, "side": side,
                        "exit_time": ts, "pnl_yen": target_yen, "legs": cnt, "reason": "TP",
                    })
                    st["positions"] = []
                    st["last_exit_idx"] = i
                    continue

                # 2. 追加ナンピン判定（元MQ4: SpacePips 逆行ごとに LotMultiple 倍）
                if cnt < max_pos and not is_danger_time:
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

            # 3. 新規エントリー判定（元MQ4: ±3σ突破 ＋ MACD8本連続フィルター）
            if not pos_list and not is_danger_time and (i - st["last_exit_idx"] > FX_V7_CONFIG["REENTRY_BARS"]):
                if side == "BUY":
                    macd_minus_cnt = sum(1 for a in range(1, 9) if macds[i - a] < 0)
                    if macd_minus_cnt < 8 and lows[i] < bb_lo[i]:
                        fill_ep = min(opens[i], bb_lo[i]) + spread_px
                        pos_list.append((fill_ep, base_lot_units))
                else:
                    macd_plus_cnt = sum(1 for a in range(1, 9) if macds[i - a] > 0)
                    if macd_plus_cnt < 8 and highs[i] > bb_up[i]:
                        fill_ep = max(opens[i], bb_up[i]) - spread_px
                        pos_list.append((fill_ep, base_lot_units))

        # 最終バー強制決済
        if i == len(df) - 1:
            for side in ("BUY", "SELL"):
                pos_list = sides_state[side]["positions"]
                if pos_list:
                    c_end = closes[i]
                    pnl_end = sum(
                        (((c_end - spread_px) - ep) if side == "BUY" else (ep - (c_end + spread_px))) / pip_size * yen_per_pip_001 * l
                        for ep, l in pos_list
                    )
                    closed_trades.append({
                        "ticker": ticker, "pair": pair_name, "side": side,
                        "exit_time": ts, "pnl_yen": pnl_end, "legs": len(pos_list), "reason": "END",
                    })
                    sides_state[side]["positions"] = []

    return closed_trades
# ==============================================================================
# backtest_fx_v7.py [Part 4 / 4]
# 6通貨ペア合算ポートフォリオ集計・比較グラフ画像・Discord送信
# ==============================================================================
def aggregate_v7_portfolio(all_trades: list[dict[str, Any]], lot_scale: float = 1.0) -> dict[str, Any]:
    if not all_trades:
        return {}
    sorted_t = sorted(all_trades, key=lambda x: x["exit_time"])
    equity = float(FX_V7_CONFIG["INITIAL_CAPITAL"])
    peak_eq = equity
    max_dd = 0.0
    history: list[dict[str, Any]] = []
    scaled_pnls: list[float] = []

    for t in sorted_t:
        pnl = t["pnl_yen"] * lot_scale
        equity += pnl
        scaled_pnls.append(pnl)
        peak_eq = max(peak_eq, equity)
        dd = ((equity - peak_eq) / peak_eq) * 100.0
        max_dd = min(max_dd, dd)
        history.append({"date": t["exit_time"], "equity_man": equity / 10000.0, "dd_pct": dd})

    wins = [p for p in scaled_pnls if p > 0]
    losses = [p for p in scaled_pnls if p <= 0]
    gp = sum(wins)
    gl = abs(sum(losses))
    pf = (gp / gl) if gl > 0 else 99.9
    win_rate = (len(wins) / len(scaled_pnls) * 100.0) if scaled_pnls else 0.0
    sl_cnt = sum(1 for t in sorted_t if t["reason"] == "SL")

    return {
        "count": len(sorted_t), "win_rate": win_rate, "pf": pf, "sl_cnt": sl_cnt,
        "final_equity": equity, "max_dd": max_dd, "history": history,
    }

def save_and_send_v7_chart(res_map: dict[str, dict[str, Any]]) -> None:
    valid_keys = [k for k in V7_KEYS if res_map.get(k, {}).get("history")]
    if not valid_keys:
        return
    out_png = FX_V7_CONFIG["OUT_PNG"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]})
    colors = {"MQ4_ORIG": "#6B7280", "ATR_SPACE": "#2563EB", "SAFE_MULT16": "#16A34A", "SAFE_TIME_GUARD": "#111827"}
    styles = {"MQ4_ORIG": "--", "ATR_SPACE": "-", "SAFE_MULT16": "-", "SAFE_TIME_GUARD": "-"}
    for k in valid_keys:
        df_h = pd.DataFrame(res_map[k]["history"]).set_index("date")
        ax1.plot(df_h.index, df_h["equity_man"], label=V7_PLANS[k]["short"], color=colors[k], linestyle=styles[k], linewidth=1.8)
    ax1.axhline(FX_V7_CONFIG["INITIAL_CAPITAL"] / 10000.0, color="black", linestyle=":", alpha=0.5)
    ax1.set_title("FX V7: MQ4 BB±3s Reversal + Martingale + 6th-Leg Escape [15M 60d / 6 Pairs]", fontsize=12, fontweight="bold")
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
        lines = ["📊 **FX V7 検証結果（元MQ4 BB±3σ逆張り＋マーチン＋6段目逃げ切り｜60日15分足・6通貨）**"]
        for k in valid_keys:
            r = res_map[k]
            lines.append(
                f"・{V7_PLANS[k]['label']}：{r['count']}回 / 勝率 **{r['win_rate']:.1f}%** (損切{r['sl_cnt']}回) / "
                f"PF **{r['pf']:.2f}** / MDD {r['max_dd']:.1f}% / 最終 **{r['final_equity']/10000:,.1f}万**"
            )
        with open(out_png, "rb") as f:
            res = requests.post(WEBHOOK_URL, data={"content": "\n".join(lines)[:1950]}, files={"file": (out_png, f, "image/png")}, timeout=25)
            res.raise_for_status()
        print("Discord FXチャンネルにV7結果を送信しました。")

def main() -> None:
    print("FX V7（元MQ4 BB±3σ逆張り＋マーチン再現＆改良）：15分足60日データ取得中...")
    data_map = fetch_all_15m_data()
    if not data_map:
        print("15分足データ取得失敗")
        return

    res_map: dict[str, dict[str, Any]] = {}
    for pk in V7_KEYS:
        cfg = V7_PLANS[pk]
        all_t: list[dict[str, Any]] = []
        for tk, df in data_map.items():
            all_t.extend(simulate_mq4_pair(tk, df, cfg["atr_space"], cfg["mult"], cfg["max_pos"], cfg["sl_pips"], cfg["time_guard"]))
        res_map[pk] = aggregate_v7_portfolio(all_t, lot_scale=1.0)
        r = res_map[pk]
        if r:
            print(f"[{cfg['label']}] {r['count']}回 | 勝率:{r['win_rate']:.1f}% (SL:{r['sl_cnt']}回) | PF:{r['pf']:.2f} | MDD:{r['max_dd']:.1f}% | 最終:{r['final_equity']/10000:,.1f}万円")

    save_and_send_v7_chart(res_map)

if __name__ == "__main__":
    main()

