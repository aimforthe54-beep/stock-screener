# ==============================================================================
# backtest_fx_v16_omen.py [Part 1 / 3]
# FX V16：暴落の予兆診断（ADX・ATR急拡大）＆エントリー見送りフィルター比較検証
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
import numpy as np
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
    up_move = h.diff()
    dn_move = -l.diff()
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
        c, h, l = df["Close"], df["High"], df["Low"]
        ma21 = c.rolling(CFG["BB_PERIOD"]).mean()
        std21 = c.rolling(CFG["BB_PERIOD"]).std(ddof=0)
        df["BB3_UP"] = ma21 + std21 * CFG["BB_STD"]
        df["BB3_LO"] = ma21 - std21 * CFG["BB_STD"]
        df["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        # 4時間足相当ADX（period=56）＆ATR急拡大倍率（ATR14 / 過去100本平均）
        df["ADX_4H"] = calc_adx(df, period=56)
        tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
        atr14 = tr.rolling(14).mean()
        df["ATR_RATIO"] = atr14 / atr14.rolling(100).mean()
        raw_map[tk] = df
        all_times.update(df.index)
    timeline = pd.DatetimeIndex(sorted(all_times))
    return timeline, {tk: df.reindex(timeline) for tk, df in raw_map.items()}
# ==============================================================================
# backtest_fx_v16_omen.py [Part 2 / 3]
# 時系列シミュレーション（ADX上限・ATR倍率上限フィルター対応）
# ==============================================================================
def run_omen_sim(
    timeline: pd.DatetimeIndex,
    aligned: dict[str, pd.DataFrame],
    max_usd: int,
    max_jpy: int,
    max_adx: float = 999.0,
    max_atr_ratio: float = 999.0,
) -> dict[str, Any]:
    equity = float(CFG["INITIAL_CAPITAL"])
    peak_eq = equity
    max_dd_closed = 0.0
    max_dd_float = 0.0
    worst_info: dict[str, Any] = {"dd": 0.0, "ts": None, "details": ""}
    scale_ratio = CFG["SPACE_PIPS"] / 50.0
    nanpin_profit_yen = 1000.0 * scale_ratio
    mini_profit_yen = 100.0 * scale_ratio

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
        if float_dd < max_dd_float:
            max_dd_float = float_dd
            worst_info = {"dd": float_dd, "ts": ts}

        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]) or pd.isna(row["BB3_UP"]):
                continue
            # 予兆フィルター：ADX高騰（強トレンド）またはATR急拡大（異常ボラ）時は新規エントリー見送り
            if (not pd.isna(row["ADX_4H"]) and row["ADX_4H"] >= max_adx) or (not pd.isna(row["ATR_RATIO"]) and row["ATR_RATIO"] >= max_atr_ratio):
                continue
            _, spread_pips, pip_size, _, grp = FX_PAIRS[tk]
            if not (states[tk]["BUY"]["pos"] or states[tk]["SELL"]["pos"]):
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

    wins = [t["pnl"] for t in trades if t["pnl"] > 0]
    losses = [t["pnl"] for t in trades if t["pnl"] <= 0]
    pf = (sum(wins) / abs(sum(losses))) if losses else 99.9
    sl_cnt = sum(1 for t in trades if t["reason"] == "SL")
    return {
        "cnt": len(trades), "wr": (len(wins) / len(trades) * 100.0) if trades else 0.0,
        "pf": pf, "sl": sl_cnt, "mdd": max_dd_float, "mdd_closed": max_dd_closed, "final": equity, "worst_ts": worst_info["ts"],
    }
# ==============================================================================
# backtest_fx_v16_omen.py [Part 3 / 3]
# 2025年3月暴落の指標値診断＆予兆フィルター比較結果出力
# ==============================================================================
def diagnose_march_crash(aligned: dict[str, pd.DataFrame]) -> list[str]:
    lines = ["🔍 **【2025年3月暴落（EUR/USD & GBP/USD）発生時の予兆指標値】**"]
    target_dates = ["2025-03-04 21:00", "2025-03-06 00:00", "2025-03-07 22:00", "2025-03-12 21:00"]
    for dt_str in target_dates:
        ts = pd.Timestamp(dt_str, tz="Asia/Tokyo")
        sub = []
        for tk in ("EURUSD=X", "GBPUSD=X"):
            df = aligned.get(tk)
            if df is not None and ts in df.index:
                r = df.loc[ts]
                sub.append(f"{FX_PAIRS[tk][0]}(ADX4H:{r['ADX_4H']:.1f} / ATR倍率:{r['ATR_RATIO']:.2f}倍)")
        if sub:
            lines.append(f"・`{dt_str}`: " + " | ".join(sub))
    return lines

def main() -> None:
    print("FX V16（暴落の予兆診断＆フィルター検証）：データ取得中...")
    timeline, aligned = fetch_aligned_data()
    if len(timeline) == 0:
        return

    diag_lines = diagnose_march_crash(aligned)

    tests = [
        ("① 相関制限のみ (ドル1+円2)", 1, 2, 999.0, 999.0),
        ("② + ADX4H >= 28 見送り",      1, 2, 28.0,  999.0),
        ("③ + ATR倍率 >= 1.6倍 見送り", 1, 2, 999.0, 1.60),
        ("④ + ADX28 & ATR1.6倍 両方",   1, 2, 28.0,  1.60),
        ("⑤ 厳格(ドル1+円1) + ADX28",   1, 1, 28.0,  999.0),
        ("⑥ 厳格(ドル1+円1) + ATR1.6倍",1, 1, 999.0, 1.60),
    ]

    res_lines = ["\n📊 **FX V16 予兆フィルター追加 比較結果（730日）**"]
    for label, u_cap, j_cap, adx_lim, atr_lim in tests:
        r = run_omen_sim(timeline, aligned, max_usd=u_cap, max_jpy=j_cap, max_adx=adx_lim, max_atr_ratio=atr_lim)
        w_str = r["worst_ts"].strftime("%Y-%m-%d") if r["worst_ts"] else "-"
        res_lines.append(
            f"・**{label}**：{r['cnt']}回 | 勝率 **{r['wr']:.1f}%** (SL {r['sl']}回) | "
            f"PF **{r['pf']:.2f}** | 瞬間DD **`{r['mdd']:.1f}%`** ({w_str}) | 最終 **{r['final']/10000:,.1f}万**"
        )

    full_report = "\n".join(diag_lines + res_lines)
    print(full_report)

    if WEBHOOK_URL:
        requests.post(WEBHOOK_URL, json={"content": full_report[:1950]}, timeout=20)
        print("\nDiscord FXチャンネルにV16検証結果を送信しました。")

if __name__ == "__main__":
    main()
