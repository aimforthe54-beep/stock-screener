# ==============================================================================
# backtest_fx_v18_taper_lot.py [Part 1 / 3]
# FX V18（原資50万スタート）：逓減ステップ（序盤攻め・後半守り）＆ルート複利比較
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
    "INITIAL_CAPITAL": 500_000,
    "MAX_FIRST_LOT": 0.50,
    "PERIOD_1H": "730d",
    "INTERVAL_1H": "1h",
    "BB_PERIOD": 21,
    "BB_STD": 3.0,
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
        c, h, l = df["Close"], df["High"], df["Low"]
        ma21 = c.rolling(CFG["BB_PERIOD"]).mean()
        std21 = c.rolling(CFG["BB_PERIOD"]).std(ddof=0)
        df["BB3_UP"] = ma21 + std21 * CFG["BB_STD"]
        df["BB3_LO"] = ma21 - std21 * CFG["BB_STD"]
        df["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        df["ADX_4H"] = calc_adx(df, period=56)
        raw_map[tk] = df
        all_times.update(df.index)
    timeline = pd.DatetimeIndex(sorted(all_times))
    return timeline, {tk: df.reindex(timeline) for tk, df in raw_map.items()}
# ==============================================================================
# backtest_fx_v18_taper_lot.py [Part 2 / 3]
# ロット倍率計算（一律 / 段階逓減 / 平方根複利）＆シミュレーション実行
# ==============================================================================
def get_lot_mult(equity: float, mode: str) -> float:
    max_m = CFG["MAX_FIRST_LOT"] / 0.01
    if mode == "FLAT_50":
        m = math.floor(equity / 500_000.0)
    elif mode == "FLAT_30":
        m = math.floor(equity / 300_000.0)
    elif mode == "TAPER":
        # 〜90万:30万毎(1〜3) / 〜240万:50万毎(4〜6) / 〜540万:100万毎(7〜9) / 540万〜:200万毎
        if equity < 900_000:
            m = math.floor(equity / 300_000.0)
        elif equity < 2_400_000:
            m = 3 + math.floor((equity - 900_000.0) / 500_000.0)
        elif equity < 5_400_000:
            m = 6 + math.floor((equity - 2_400_000.0) / 1_000_000.0)
        else:
            m = 9 + math.floor((equity - 5_400_000.0) / 2_000_000.0)
    else:  # SQRT（平方根複利：30万基準）
        m = math.floor(math.sqrt(max(0.0, equity) / 300_000.0))
    return min(max_m, max(1.0, float(m)))

def run_taper_sim(timeline: pd.DatetimeIndex, aligned: dict[str, pd.DataFrame], mode: str) -> dict[str, Any]:
    init_cap = float(CFG["INITIAL_CAPITAL"])
    equity = init_cap
    peak_eq = equity
    max_dd_closed = 0.0
    max_dd_float = 0.0
    recover_ts = None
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
                    if recover_ts is None and equity >= init_cap * 2.0:
                        recover_ts = ts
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
            if not pd.isna(row["ADX_4H"]) and row["ADX_4H"] >= CFG["MAX_ADX"]:
                continue
            _, spread_pips, pip_size, _, grp = FX_PAIRS[tk]
            if not (states[tk]["BUY"]["pos"] or states[tk]["SELL"]["pos"]):
                grp_cnt = sum(1 for k in states if FX_PAIRS[k][4] == grp and (states[k]["BUY"]["pos"] or states[k]["SELL"]["pos"]))
                if (grp == "USD_STRAIGHT" and grp_cnt >= CFG["MAX_USD"]) or (grp == "JPY_CROSS" and grp_cnt >= CFG["MAX_JPY"]):
                    continue
            spread_px = spread_pips * pip_size
            cur_mult = get_lot_mult(equity, mode)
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
    end_lot = get_lot_mult(equity, mode) * 0.01
    return {
        "wr": (len(wins) / len(trades) * 100.0) if trades else 0.0, "pf": pf, "sl": sl_cnt,
        "mdd": max_dd_float, "mdd_closed": max_dd_closed, "final": equity,
        "recover_ts": recover_ts, "end_lot": end_lot,
    }
# ==============================================================================
# backtest_fx_v18_taper_lot.py [Part 3 / 3]
# 4つのロット増加モデル比較出力
# ==============================================================================
def main() -> None:
    print("FX V18（原資50万スタート：逓減ステップ＆ルート複利比較）：検証中...")
    timeline, aligned = fetch_aligned_data()
    if len(timeline) == 0:
        return

    start_ts = timeline[120]
    models = [
        ("① 一律 50万ステップ", "FLAT_50"),
        ("② 一律 30万ステップ", "FLAT_30"),
        ("③ 段階逓減 (30→50→100→200万)", "TAPER"),
        ("④ 平方根(ルート)複利 (反比例)", "SQRT"),
    ]

    lines = ["📊 **FX V18 ロット減速（守りの複利）比較結果（原資50万スタート｜730日）**"]
    for label, mode in models:
        r = run_taper_sim(timeline, aligned, mode=mode)
        if r["recover_ts"]:
            days = (r["recover_ts"] - start_ts).days
            rec_str = f"{r['recover_ts'].strftime('%Y-%m-%d')} (**{days/30.4:.1f}ヶ月**)"
        else:
            rec_str = "未達成"
        lines.append(
            f"・**{label}**：PF **{r['pf']:.2f}** | 確定DD {r['mdd_closed']:.1f}% (瞬間 **`{r['mdd']:.1f}%`**) | "
            f"原資回収: {rec_str} | 最終 **{r['final']/10000:,.1f}万** (到達lot:{r['end_lot']:.2f})"
        )

    report = "\n".join(lines)
    print(report)

    if WEBHOOK_URL:
        requests.post(WEBHOOK_URL, json={"content": report[:1950]}, timeout=20)
        print("\nDiscord FXチャンネルにV18検証結果を送信しました。")

if __name__ == "__main__":
    main()
