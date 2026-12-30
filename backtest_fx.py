# ==============================================================================
# backtest_fx_v15_dd_detail.py [Part 1 / 3]
# FX V15：瞬間最大DD（-81.0%）の発生日時・捕まっていた通貨＆段数の特定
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
    aligned: dict[str, pd.DataFrame] = {tk: df.reindex(timeline) for tk, df in raw_map.items()}
    return timeline, aligned


# ==============================================================================
# backtest_fx_v15_dd_detail.py [Part 2 / 3]
# 時系列シミュレーション（毎足の保有ポジション・含み損内訳スナップショット記録）
# ==============================================================================
def run_dd_analysis(timeline: pd.DatetimeIndex, aligned: dict[str, pd.DataFrame], max_active_pairs: int = 5) -> list[dict[str, Any]]:
    equity = float(CFG["INITIAL_CAPITAL"])
    peak_eq = equity
    scale_ratio = CFG["SPACE_PIPS"] / 50.0
    nanpin_profit_yen = 1000.0 * scale_ratio
    mini_profit_yen = 100.0 * scale_ratio

    states: dict[str, dict[str, dict[str, Any]]] = {
        tk: {"BUY": {"pos": [], "last_exit": -999, "mult": 1.0}, "SELL": {"pos": [], "last_exit": -999, "mult": 1.0}}
        for tk in aligned
    }
    dd_events: list[dict[str, Any]] = []

    for i, ts in enumerate(timeline):
        if i < 30:
            continue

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
                    equity += max_loss_base * mult
                    peak_eq = max(peak_eq, equity)
                    st["pos"], st["last_exit"] = [], i
                    continue

                target_base = (CFG["TP1_PIPS"] * tot_lots * yen_per_pip_001) if cnt == 1 else ((nanpin_profit_yen if cnt < 6 else mini_profit_yen) * cnt)
                if pnl_b >= target_base:
                    equity += target_base * mult
                    peak_eq = max(peak_eq, equity)
                    st["pos"], st["last_exit"] = [], i
                    continue

                if cnt < 8:
                    if side == "BUY" and l_px <= min(ep for ep, _ in pos) - space_px:
                        pos.append((min(o_px, min(ep for ep, _ in pos) - space_px) + spread_px, round(pos[-1][1] * 2.0, 2)))
                    elif side == "SELL" and h_px >= max(ep for ep, _ in pos) + space_px:
                        pos.append((max(o_px, max(ep for ep, _ in pos) + space_px) - spread_px, round(pos[-1][1] * 2.0, 2)))

        floating_worst = 0.0
        breakdown: list[str] = []
        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]):
                continue
            pair_name, spread_pips, pip_size, yen_per_pip_001 = FX_PAIRS[tk]
            spread_px = spread_pips * pip_size
            for side in ("BUY", "SELL"):
                st = states[tk][side]
                if not st["pos"]:
                    continue
                mult = st["mult"]
                if side == "BUY":
                    loss = sum(((row["Low"] - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in st["pos"]) * mult
                else:
                    loss = sum((ep - (row["High"] + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in st["pos"]) * mult
                floating_worst += loss
                tot_l = sum(l for _, l in st["pos"]) * mult * 0.01
                breakdown.append(f"{pair_name}[{side} {len(st['pos'])}段/{tot_l:.2f}lot:{loss:+,.0f}円]")

        float_dd = (((equity + floating_worst) - peak_eq) / peak_eq) * 100.0
        if float_dd < -10.0:
            dd_events.append({
                "ts": ts, "day": ts.strftime("%Y-%m-%d"), "dd_pct": float_dd,
                "equity": equity, "peak_eq": peak_eq, "floating": floating_worst,
                "effective_eq": equity + floating_worst, "details": " / ".join(breakdown),
            })

        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]) or pd.isna(row["BB3_UP"]):
                continue
            active_cnt = sum(1 for t_k in states if states[t_k]["BUY"]["pos"] or states[t_k]["SELL"]["pos"])
            if not states[tk]["BUY"]["pos"] and not states[tk]["SELL"]["pos"] and active_cnt >= max_active_pairs:
                continue
            _, spread_pips, pip_size, _ = FX_PAIRS[tk]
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

    return dd_events


# ==============================================================================
# backtest_fx_v15_dd_detail.py [Part 3 / 3]
# ワースト瞬間DDトップ5（日別重複除外）出力・Discord送信
# ==============================================================================
def main() -> None:
    print("FX V15（最大5通貨同時）：瞬間最大DDの発生日時＆内訳を解析中...")
    timeline, aligned = fetch_aligned_data()
    if len(timeline) == 0:
        return

    dd_events = run_dd_analysis(timeline, aligned, max_active_pairs=5)
    if not dd_events:
        print("DD -10%超えのイベントは発生しませんでした。")
        return

    # 日付ごとに最悪の瞬間を1つずつ抽出し、ワースト順にソート
    by_day: dict[str, dict[str, Any]] = {}
    for ev in dd_events:
        d = ev["day"]
        if d not in by_day or ev["dd_pct"] < by_day[d]["dd_pct"]:
            by_day[d] = ev

    worst_list = sorted(by_day.values(), key=lambda x: x["dd_pct"])[:7]

    lines = ["🚨 **FX V15（5通貨同時）瞬間最大DD ワースト発生日時＆ポジション内訳 TOP7**"]
    for idx, w in enumerate(worst_list, 1):
        ts_str = w["ts"].strftime("%Y-%m-%d %H:%M")
        lines.append(
            f"\n**【ワースト {idx}位】 {ts_str} (JST)｜瞬間DD: `{w['dd_pct']:.1f}%`**\n"
            f"・確定残高: `{w['equity']:,.0f}円` (ピーク `{w['peak_eq']:,.0f}円`) → 瞬間有効証拠金: **`{w['effective_eq']:,.0f}円`** (含み損 `{w['floating']:+,.0f}円`)\n"
            f"・保有内訳: {w['details']}"
        )

    report = "\n".join(lines)
    print(report)

    if WEBHOOK_URL:
        requests.post(WEBHOOK_URL, json={"content": report[:1950]}, timeout=20)
        print("\nDiscord FXチャンネルにDDワースト内訳を送信しました。")

if __name__ == "__main__":
    main()


