# ==============================================================================
# backtest_fx_v20_rebound.py [Part 1 / 3]
# FX V20：±3.0σブレイク後の「反転確認待ち（順張り初動化）」比較バックテスト
# ==============================================================================
import logging
import math
import os
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

CFG = {
    "INITIAL_CAPITAL": 500_000,
    "MAX_FIRST_LOT": 0.50,
    "PERIOD_1H": "730d",
    "INTERVAL_1H": "1h",
    "BB_PERIOD": 21,
    "REENTRY_BARS": 4,
    "SPACE_PIPS": 85.0,
    "SL_PIPS": 250.0,
    "TP1_PIPS": 60.0,
    "MAX_USD": 1,
    "MAX_JPY": 2,
    "MAX_ADX": 28.0,
}

WEBHOOK_URL = os.environ.get("DISCORD_FX_WEBHOOK_URL", "").strip()

FX_PAIRS: dict[str, tuple[str, float, float, float, str]] = {
    "USDJPY=X": ("USD/JPY", 0.5, 0.01,   10.0, "JPY_CROSS"),
    "EURUSD=X": ("EUR/USD", 0.5, 0.0001, 15.0, "USD_STRAIGHT"),
    "GBPUSD=X": ("GBP/USD", 0.8, 0.0001, 15.0, "USD_STRAIGHT"),
    "EURJPY=X": ("EUR/JPY", 0.8, 0.01,   10.0, "JPY_CROSS"),
    "AUDJPY=X": ("AUD/JPY", 1.0, 0.01,   10.0, "JPY_CROSS"),
}

def calc_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    up_move, dn_move = h.diff(), -l.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    atr_s = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr_s
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr_s
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False).mean()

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
        if len(df) < 150:
            continue
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df.index.tz is None else df.index.tz_convert("Asia/Tokyo")
        c = df["Close"]
        ma21 = c.rolling(CFG["BB_PERIOD"]).mean()
        std21 = c.rolling(CFG["BB_PERIOD"]).std(ddof=0)
        df["BB3_UP"] = ma21 + std21 * 3.0
        df["BB3_LO"] = ma21 - std21 * 3.0
        df["BB25_UP"] = ma21 + std21 * 2.5
        df["BB25_LO"] = ma21 - std21 * 2.5
        df["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        df["ADX_4H"] = calc_adx(df, period=56)
        raw_map[tk] = df
        all_times.update(df.index)
    timeline = pd.DatetimeIndex(sorted(all_times))
    return timeline, {tk: df.reindex(timeline) for tk, df in raw_map.items()}
# ==============================================================================
# backtest_fx_v20_rebound.py [Part 2 / 3]
# 反転確認待ちモード（NOW / REBOUND_30 / REBOUND_25 / CANDLE_REV）検証
# ==============================================================================
def get_taper_mult(equity: float) -> float:
    max_m = CFG["MAX_FIRST_LOT"] / 0.01
    if equity < 900_000:
        m = math.floor(equity / 300_000.0)
    elif equity < 2_400_000:
        m = 3 + math.floor((equity - 900_000.0) / 500_000.0)
    elif equity < 5_400_000:
        m = 6 + math.floor((equity - 2_400_000.0) / 1_000_000.0)
    else:
        m = 9 + math.floor((equity - 5_400_000.0) / 2_000_000.0)
    return min(max_m, max(1.0, float(m)))

def run_rebound_sim(timeline: pd.DatetimeIndex, aligned: dict[str, pd.DataFrame], entry_mode: str) -> dict[str, Any]:
    equity = float(CFG["INITIAL_CAPITAL"])
    peak_eq = equity
    max_dd_closed, max_dd_float = 0.0, 0.0
    scale_ratio = CFG["SPACE_PIPS"] / 50.0
    nanpin_profit_yen, mini_profit_yen = 1000.0 * scale_ratio, 100.0 * scale_ratio

    states: dict[str, dict[str, dict[str, Any]]] = {
        tk: {"BUY": {"pos": [], "last_exit": -999, "mult": 1.0}, "SELL": {"pos": [], "last_exit": -999, "mult": 1.0}}
        for tk in aligned
    }
    trades: list[dict[str, Any]] = []

    for i, ts in enumerate(timeline):
        if i < 120:
            continue

        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]) or pd.isna(row["BB3_UP"]):
                continue
            _, spread_pips, pip_size, yen_per_pip_001, _ = FX_PAIRS[tk]
            spread_px, space_px = spread_pips * pip_size, CFG["SPACE_PIPS"] * pip_size
            o_px, h_px, l_px = row["Open"], row["High"], row["Low"]

            for side in ("BUY", "SELL"):
                st = states[tk][side]
                pos: list[tuple[float, float]] = st["pos"]
                if not pos:
                    continue
                mult, tot_lots, cnt = st["mult"], sum(l for _, l in pos), len(pos)
                if side == "BUY":
                    pnl_w = sum(((l_px - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                    pnl_b = sum(((h_px - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                else:
                    pnl_w = sum((ep - (h_px + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                    pnl_b = sum((ep - (l_px + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in pos)

                max_loss_base = -(CFG["SL_PIPS"] * tot_lots * yen_per_pip_001)
                if pnl_w <= max_loss_base:
                    equity += max_loss_base * mult
                    peak_eq = max(peak_eq, equity)
                    max_dd_closed = min(max_dd_closed, ((equity - peak_eq) / peak_eq) * 100.0)
                    trades.append({"pnl": max_loss_base * mult, "legs": cnt, "reason": "SL"})
                    st["pos"], st["last_exit"] = [], i
                    continue

                target_base = (CFG["TP1_PIPS"] * tot_lots * yen_per_pip_001) if cnt == 1 else ((nanpin_profit_yen if cnt < 6 else mini_profit_yen) * cnt)
                if pnl_b >= target_base:
                    equity += target_base * mult
                    peak_eq = max(peak_eq, equity)
                    max_dd_closed = min(max_dd_closed, ((equity - peak_eq) / peak_eq) * 100.0)
                    trades.append({"pnl": target_base * mult, "legs": cnt, "reason": "TP"})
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
        max_dd_float = min(max_dd_float, (((equity + floating_worst) - peak_eq) / peak_eq) * 100.0)

        for tk, df in aligned.items():
            row, prev = df.iloc[i], df.iloc[i - 1]
            if pd.isna(row["Close"]) or pd.isna(row["BB3_UP"]) or pd.isna(prev["BB3_UP"]):
                continue
            if not pd.isna(row["ADX_4H"]) and row["ADX_4H"] >= CFG["MAX_ADX"]:
                continue
            _, spread_pips, pip_size, _, grp = FX_PAIRS[tk]
            if not (states[tk]["BUY"]["pos"] or states[tk]["SELL"]["pos"]):
                grp_cnt = sum(1 for k in states if FX_PAIRS[k][4] == grp and (states[k]["BUY"]["pos"] or states[k]["SELL"]["pos"]))
                if (grp == "USD_STRAIGHT" and grp_cnt >= CFG["MAX_USD"]) or (grp == "JPY_CROSS" and grp_cnt >= CFG["MAX_JPY"]):
                    continue
            spread_px, cur_mult, macds = spread_pips * pip_size, get_taper_mult(equity), df["MACD"].values

            for side in ("BUY", "SELL"):
                st = states[tk][side]
                if st["pos"] or (i - st["last_exit"] <= CFG["REENTRY_BARS"]):
                    continue
                if side == "BUY" and sum(1 for a in range(1, 9) if i - a >= 0 and macds[i - a] < 0) < 8:
                    if entry_mode == "NOW" and row["Low"] < row["BB3_LO"]:
                        st["mult"], st["pos"] = cur_mult, [(min(row["Open"], row["BB3_LO"]) + spread_px, 1.0)]
                    elif entry_mode == "REBOUND_30" and (prev["Low"] < prev["BB3_LO"]) and (prev["Close"] > prev["BB3_LO"]):
                        st["mult"], st["pos"] = cur_mult, [(row["Open"] + spread_px, 1.0)]
                    elif entry_mode == "REBOUND_25" and any(df["Low"].iloc[i - k] < df["BB3_LO"].iloc[i - k] for k in (1, 2)) and (prev["Close"] > prev["BB25_LO"]):
                        st["mult"], st["pos"] = cur_mult, [(row["Open"] + spread_px, 1.0)]
                    elif entry_mode == "CANDLE_REV" and any(df["Low"].iloc[i - k] < df["BB3_LO"].iloc[i - k] for k in (1, 2)) and (prev["Close"] > prev["Open"]) and (macds[i - 1] > macds[i - 2]):
                        st["mult"], st["pos"] = cur_mult, [(row["Open"] + spread_px, 1.0)]
                elif side == "SELL" and sum(1 for a in range(1, 9) if i - a >= 0 and macds[i - a] > 0) < 8:
                    if entry_mode == "NOW" and row["High"] > row["BB3_UP"]:
                        st["mult"], st["pos"] = cur_mult, [(max(row["Open"], row["BB3_UP"]) - spread_px, 1.0)]
                    elif entry_mode == "REBOUND_30" and (prev["High"] > prev["BB3_UP"]) and (prev["Close"] < prev["BB3_UP"]):
                        st["mult"], st["pos"] = cur_mult, [(row["Open"] - spread_px, 1.0)]
                    elif entry_mode == "REBOUND_25" and any(df["High"].iloc[i - k] > df["BB3_UP"].iloc[i - k] for k in (1, 2)) and (prev["Close"] < prev["BB25_UP"]):
                        st["mult"], st["pos"] = cur_mult, [(row["Open"] - spread_px, 1.0)]
                    elif entry_mode == "CANDLE_REV" and any(df["High"].iloc[i - k] > df["BB3_UP"].iloc[i - k] for k in (1, 2)) and (prev["Close"] < prev["Open"]) and (macds[i - 1] < macds[i - 2]):
                        st["mult"], st["pos"] = cur_mult, [(row["Open"] - spread_px, 1.0)]

    wins = [t["pnl"] for t in trades if t["pnl"] > 0]
    losses = [t["pnl"] for t in trades if t["pnl"] <= 0]
    pf = (sum(wins) / abs(sum(losses))) if losses else 99.9
    one_shot_rate = (sum(1 for t in trades if t["legs"] == 1) / len(trades) * 100.0) if trades else 0.0
    return {
        "cnt": len(trades), "wr": (len(wins) / len(trades) * 100.0) if trades else 0.0,
        "pf": pf, "sl": sum(1 for t in trades if t["reason"] == "SL"), "one_shot": one_shot_rate,
        "mdd": max_dd_float, "mdd_closed": max_dd_closed, "final": equity,
    }
# ==============================================================================
# backtest_fx_v20_rebound.py [Part 3 / 3]
# 即時逆張り vs 反転確認待ち（順張り初動化）4モード比較出力
# ==============================================================================
def main() -> None:
    print("FX V20（±3.0σブレイク後の反転確認待ち・順張り化検証）：データ取得中...")
    timeline, aligned = fetch_aligned_data()
    if len(timeline) == 0:
        return

    modes = [
        ("① 現行V18 (即時逆張り)", "NOW"),
        ("② パターンA (±3.0σ内復帰待ち)", "REBOUND_30"),
        ("③ パターンB (±2.5σ内復帰待ち)", "REBOUND_25"),
        ("④ パターンC (陽線/陰線＋MACD反転待ち)", "CANDLE_REV"),
    ]

    lines = ["📊 **FX V20 反転確認待ち（待ってから順張り化）比較結果（原資50万・730日）**"]
    for label, m in modes:
        r = run_rebound_sim(timeline, aligned, entry_mode=m)
        lines.append(
            f"・**{label}**：{r['cnt']}回 (1段一発率 **{r['one_shot']:.1f}%**) | 勝率 {r['wr']:.1f}% (SL {r['sl']}回) | "
            f"PF **{r['pf']:.2f}** | 確定DD {r['mdd_closed']:.1f}% (瞬間 **`{r['mdd']:.1f}%`**) | 最終 **{r['final']/10000:,.1f}万**"
        )

    report = "\n".join(lines)
    print(report)

    if WEBHOOK_URL:
        requests.post(WEBHOOK_URL, json={"content": report[:1950]}, timeout=20)
        print("\nDiscord FXチャンネルにV20反転確認比較結果を送信しました。")

if __name__ == "__main__":
    main()
