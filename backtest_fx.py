# ==============================================================================
# backtest_fx_v25_dd_analysis.py [Part 1 / 3]
# FX V25: 瞬間DD(-73.4%)の原因解剖 ＆ 後半逓減ハイブリッド・最終段基準SL比較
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
    "BB_STD": 3.0,
    "REENTRY_BARS": 4,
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
        df["BB3_UP"] = ma21 + std21 * CFG["BB_STD"]
        df["BB3_LO"] = ma21 - std21 * CFG["BB_STD"]
        df["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        df["ADX_4H"] = calc_adx(df, period=56)
        raw_map[tk] = df
        all_times.update(df.index)
    timeline = pd.DatetimeIndex(sorted(all_times))
    return timeline, {tk: df.reindex(timeline) for tk, df in raw_map.items()}
# ==============================================================================
# backtest_fx_v25_dd_analysis.py [Part 2 / 3]
# ロット計算・決済・ナンピン判定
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


def calc_next_lot(pos: list[tuple[float, float]], early_mult: float, late_mult: float, late_start_idx: int) -> float:
    mult = early_mult if len(pos) < late_start_idx else late_mult
    return round(pos[-1][1] * mult, 2)


def run_sim(
    timeline: pd.DatetimeIndex,
    aligned: dict[str, pd.DataFrame],
    early_mult: float = 2.0,
    late_mult: float = 2.0,
    late_start_idx: int = 5,
    last_step_sl_pips: float | None = None,
    record_dd_events: bool = False,
) -> dict[str, Any]:
    init_cap = float(CFG["INITIAL_CAPITAL"])
    equity, peak_eq, max_dd_closed, max_dd_float, recover_ts = init_cap, init_cap, 0.0, 0.0, None
    max_pos, space_pips, mini_start = 8, 85.0, 6
    nanpin_profit_yen, mini_profit_yen = 1000.0 * (space_pips / 50.0), 100.0 * (space_pips / 50.0)

    states: dict[str, dict[str, dict[str, Any]]] = {
        tk: {"BUY": {"pos": [], "last_exit": -999, "mult": 1.0}, "SELL": {"pos": [], "last_exit": -999, "mult": 1.0}}
        for tk in aligned
    }
    trades, dd_events = [], []

    for i, ts in enumerate(timeline):
        if i < 120:
            continue
        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]) or pd.isna(row["BB3_UP"]):
                continue
            _, spread_pips, pip_size, yen_per_pip_001, _ = FX_PAIRS[tk]
            spread_px, space_px = spread_pips * pip_size, space_pips * pip_size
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

                hit_sl = False
                if last_step_sl_pips is not None and cnt == max_pos:
                    last_ep = pos[-1][0]
                    if (side == "BUY" and (l_px - spread_px) <= last_ep - last_step_sl_pips * pip_size) or (
                        side == "SELL" and (h_px + spread_px) >= last_ep + last_step_sl_pips * pip_size
                    ):
                        hit_sl = True
                elif pnl_w <= -(CFG["SL_PIPS"] * tot_lots * yen_per_pip_001):
                    hit_sl = True

                if hit_sl:
                    realized_loss = pnl_w * mult
                    equity += realized_loss
                    peak_eq = max(peak_eq, equity)
                    max_dd_closed = min(max_dd_closed, ((equity - peak_eq) / peak_eq) * 100.0)
                    trades.append({"pnl": realized_loss, "reason": "SL"})
                    st["pos"], st["last_exit"] = [], i
                    continue

                target_base = (CFG["TP1_PIPS"] * tot_lots * yen_per_pip_001) if cnt == 1 else ((nanpin_profit_yen if cnt < mini_start else mini_profit_yen) * cnt)
                if pnl_b >= target_base:
                    equity += target_base * mult
                    peak_eq = max(peak_eq, equity)
                    max_dd_closed = min(max_dd_closed, ((equity - peak_eq) / peak_eq) * 100.0)
                    trades.append({"pnl": target_base * mult, "reason": "TP"})
                    st["pos"], st["last_exit"] = [], i
                    if recover_ts is None and equity >= init_cap * 2.0:
                        recover_ts = ts
                    continue

                if cnt < max_pos:
                    next_unit = calc_next_lot(pos, early_mult, late_mult, late_start_idx)
                    if side == "BUY" and l_px <= min(ep for ep, _ in pos) - space_px:
                        pos.append((min(o_px, min(ep for ep, _ in pos) - space_px) + spread_px, next_unit))
                    elif side == "SELL" and h_px >= max(ep for ep, _ in pos) + space_px:
                        pos.append((max(o_px, max(ep for ep, _ in pos) + space_px) - spread_px, next_unit))
# ==============================================================================
# backtest_fx_v25_dd_analysis.py [Part 3 / 3]
# 含み損チェック・新規エントリー・比較レポート出力（Part 2のforループ内にインデントを合わせて結合）
# ==============================================================================
        floating_worst, breakdown = 0.0, []
        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]):
                continue
            pair_name, spread_pips, pip_size, yen_per_pip_001, _ = FX_PAIRS[tk]
            spread_px = spread_pips * pip_size
            for side in ("BUY", "SELL"):
                st = states[tk][side]
                if not st["pos"]:
                    continue
                mult = st["mult"]
                if side == "BUY":
                    f_pnl = sum(((row["Low"] - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in st["pos"]) * mult
                else:
                    f_pnl = sum((ep - (row["High"] + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in st["pos"]) * mult
                floating_worst += f_pnl
                if f_pnl < -10_000:
                    breakdown.append(f"{pair_name}({side} {len(st['pos'])}段: {f_pnl/10000:+.1f}万)")

        cur_dd_float = (((equity + floating_worst) - peak_eq) / peak_eq) * 100.0
        if cur_dd_float < max_dd_float:
            max_dd_float = cur_dd_float
            if record_dd_events and cur_dd_float <= -30.0:
                dd_events.append({"ts": ts, "dd": cur_dd_float, "equity": equity, "float_yen": floating_worst, "detail": " + ".join(breakdown)})

        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]) or pd.isna(row["BB3_UP"]) or (not pd.isna(row["ADX_4H"]) and row["ADX_4H"] >= CFG["MAX_ADX"]):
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
                if side == "BUY" and row["Low"] < row["BB3_LO"] and sum(1 for a in range(1, 9) if i - a >= 0 and macds[i - a] < 0) < 8:
                    st["mult"], st["pos"] = cur_mult, [(min(row["Open"], row["BB3_LO"]) + spread_px, 1.0)]
                elif side == "SELL" and row["High"] > row["BB3_UP"] and sum(1 for a in range(1, 9) if i - a >= 0 and macds[i - a] > 0) < 8:
                    st["mult"], st["pos"] = cur_mult, [(max(row["Open"], row["BB3_UP"]) - spread_px, 1.0)]

    wins, losses = [t["pnl"] for t in trades if t["pnl"] > 0], [t["pnl"] for t in trades if t["pnl"] <= 0]
    pf = (sum(wins) / abs(sum(losses))) if losses else 99.9
    return {"cnt": len(trades), "wr": (len(wins) / len(trades) * 100.0) if trades else 0.0, "pf": pf, "sl": sum(1 for t in trades if t["reason"] == "SL"), "mdd": max_dd_float, "mdd_closed": max_dd_closed, "final": equity, "recover_ts": recover_ts, "dd_events": dd_events}


def main() -> None:
    print("FX V25（瞬間DD原因解剖 ＆ 後半逓減ハイブリッド・最終段基準SL検証）：データ取得中...")
    timeline, aligned = fetch_aligned_data()
    if len(timeline) == 0:
        return
    start_ts = timeline[120]
    configs = [
        ("① 現行V18 (全段2.0倍 / 平均SL250)",       2.0, 2.0, 5, None,  True),
        ("② 後半逓減 (1-5段2.0倍→6-8段1.6倍)",      2.0, 1.6, 5, None,  False),
        ("③ 最終段SL (全段2.0倍 / 8段目+120pips)",   2.0, 2.0, 5, 120.0, False),
        ("④ ハイブリッド＋最終段SL (②＋③)",         2.0, 1.6, 5, 120.0, False),
    ]
    lines, base_dd_events = ["📊 **FX V25 瞬間DD抑制＆ハイブリッド検証（8段・85pips固定｜730日）**"], []
    for label, e_m, l_m, l_idx, last_sl, rec_dd in configs:
        r = run_sim(timeline, aligned, early_mult=e_m, late_mult=l_m, late_start_idx=l_idx, last_step_sl_pips=last_sl, record_dd_events=rec_dd)
        if rec_dd:
            base_dd_events = r["dd_events"]
        rec_str = f"{r['recover_ts'].strftime('%Y-%m-%d')} (**{(r['recover_ts'] - start_ts).days/30.4:.1f}ヶ月**)" if r["recover_ts"] else "未達成"
        lines.append(f"・**{label}**：{r['cnt']}回 | 勝率 {r['wr']:.1f}% (SL {r['sl']}回) | PF **{r['pf']:.2f}** | 確定DD {r['mdd_closed']:.1f}% (瞬間 **`{r['mdd']:.1f}%`**) | 回収:{rec_str} | 最終 **{r['final']/10000:,.1f}万**")

    lines.append("\n🔍 **【現行V18 瞬間DDワースト更新履歴（-30%以下）】**")
    shown_dates: set[str] = set()
    for ev in reversed(base_dd_events):
        d_key = ev["ts"].strftime("%Y-%m")
        if d_key in shown_dates:
            continue
        shown_dates.add(d_key)
        lines.append(f"・`{ev['ts'].strftime('%Y-%m-%d %H:%M')}` | 瞬間DD **`{ev['dd']:.1f}%`** (残高 {ev['equity']/10000:,.1f}万 / 含み損 {ev['float_yen']/10000:,.1f}万)\n　└ 内訳: {ev['detail']}")
        if len(shown_dates) >= 5:
            break

    report = "\n".join(lines)
    print(report)
    if WEBHOOK_URL:
        requests.post(WEBHOOK_URL, json={"content": report[:1950]}, timeout=20)


if __name__ == "__main__":
    main()
