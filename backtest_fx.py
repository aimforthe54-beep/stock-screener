# ==============================================================================
# backtest_fx_v43_priority_rank.py [Part 1 / 2]
# FX V43: 6ペア単体実力ランキング ＆ 優先順位12パターン総当たり検証
# ==============================================================================
import itertools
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
    "INITIAL_CAPITAL": 500_000, "MAX_FIRST_LOT": 0.50, "PERIOD_1H": "730d", "INTERVAL_1H": "1h",
    "BB_PERIOD": 21, "BB_STD": 2.8, "WAIT_BB_STD": 2.6, "REENTRY_BARS": 4, "SL_PIPS": 250.0,
    "TP1_PIPS": 60.0, "MAX_USD": 1, "MAX_JPY": 2, "MAX_ADX": 28.0, "MAX_STEPS": 8,
    "SPACE_PIPS": 85.0, "MINI_START_STEP": 6, "LATE_START_IDX": 5, "LATE_MULT": 1.6,
    "PREV_BODY_LIMIT_PIPS": 45.0, "MAX_HEDGE_STEP": 4, "EMA200_MAX_DIST_PIPS": 250.0,
}
WEBHOOK_URL = os.environ.get("DISCORD_FX_WEBHOOK_URL", "").strip()

PAIR_META: dict[str, tuple[str, float, float, float, str]] = {
    "EURUSD=X": ("EUR/USD", 0.5, 0.0001, 15.0, "USD_STRAIGHT"),
    "GBPUSD=X": ("GBP/USD", 0.8, 0.0001, 15.0, "USD_STRAIGHT"),
    "USDJPY=X": ("USD/JPY", 0.5, 0.01,   10.0, "JPY_CROSS"),
    "EURJPY=X": ("EUR/JPY", 0.8, 0.01,   10.0, "JPY_CROSS"),
    "AUDJPY=X": ("AUD/JPY", 1.0, 0.01,   10.0, "JPY_CROSS"),
    "EURGBP=X": ("EUR/GBP", 0.8, 0.0001, 19.5, "OTHER"),
}

def calc_indicators(df: pd.DataFrame) -> pd.DataFrame:
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    up_move, dn_move = h.diff(), -l.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    atr56 = tr.ewm(alpha=1.0 / 56.0, adjust=False).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / 56.0, adjust=False).mean() / atr56
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / 56.0, adjust=False).mean() / atr56
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["ADX_4H"] = dx.ewm(alpha=1.0 / 56.0, adjust=False).mean()
    df["EMA200"] = c.ewm(span=200, adjust=False).mean()
    return df

def fetch_data() -> tuple[pd.DatetimeIndex, dict[str, pd.DataFrame]]:
    raw_map: dict[str, pd.DataFrame] = {}
    all_times: set[pd.Timestamp] = set()
    for tk in PAIR_META:
        raw = yf.download(tk, period=CFG["PERIOD_1H"], interval=CFG["INTERVAL_1H"], progress=False)
        if raw is None or raw.empty: continue
        df = raw.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0 if "Close" in df.columns.get_level_values(0) else -1)
        df = df.loc[:, ~df.columns.duplicated()].dropna(subset=["Open", "High", "Low", "Close"])
        if len(df) < 220: continue
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df.index.tz is None else df.index.tz_convert("Asia/Tokyo")
        c = df["Close"]
        ma21, std21 = c.rolling(CFG["BB_PERIOD"]).mean(), c.rolling(CFG["BB_PERIOD"]).std(ddof=0)
        df["BB_UP"], df["BB_LO"] = ma21 + std21 * CFG["BB_STD"], ma21 - std21 * CFG["BB_STD"]
        df["WAIT_UP"], df["WAIT_LO"] = ma21 + std21 * CFG["WAIT_BB_STD"], ma21 - std21 * CFG["WAIT_BB_STD"]
        df["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        raw_map[tk] = calc_indicators(df)
        all_times.update(df.index)
    timeline = pd.DatetimeIndex(sorted(all_times))
    return timeline, {tk: df.reindex(timeline) for tk, df in raw_map.items()}

def get_taper_mult(equity: float) -> float:
    max_m = CFG["MAX_FIRST_LOT"] / 0.01
    if equity < 900_000: m = math.floor(equity / 300_000.0)
    elif equity < 2_400_000: m = 3 + math.floor((equity - 900_000.0) / 500_000.0)
    elif equity < 5_400_000: m = 6 + math.floor((equity - 2_400_000.0) / 1_000_000.0)
    else: m = 9 + math.floor((equity - 5_400_000.0) / 2_000_000.0)
    return min(max_m, max(1.0, float(m)))

def is_guard_locked(ts: pd.Timestamp) -> bool:
    wd, hr, day = ts.weekday(), ts.hour, ts.day
    if wd == 4 and hr >= 21: return True
    if (wd == 4 and 1 <= day <= 7 and hr >= 21) or (wd == 5 and 2 <= day <= 8 and hr == 0): return True
    if day in (12, 13, 14) and wd in (1, 2, 3, 4) and (hr >= 21 or hr <= 2): return True
    if 15 <= day <= 21 and ((wd == 3 and hr <= 4) or (wd == 3 and 13 <= hr <= 16)): return True
    return False
# ==============================================================================
# backtest_fx_v43_priority_rank.py [Part 2 / 2]
# ペア単体実力値 ＆ 全12通りの優先順位総当たり比較
# ==============================================================================
def run_sim(timeline: pd.DatetimeIndex, aligned: dict[str, pd.DataFrame], prio_map: dict[str, int], compound: bool) -> dict[str, Any]:
    init_cap = float(CFG["INITIAL_CAPITAL"])
    equity, peak_eq, max_dd = init_cap, init_cap, 0.0
    max_pos, space_pips, mini_start, late_idx, late_mult = CFG["MAX_STEPS"], CFG["SPACE_PIPS"], CFG["MINI_START_STEP"], CFG["LATE_START_IDX"], CFG["LATE_MULT"]
    nanpin_profit_yen, mini_profit_yen = 1000.0 * (space_pips / 50.0), 100.0 * (space_pips / 50.0)
    ordered_tks = sorted(aligned.keys(), key=lambda k: prio_map[k])
    states = {tk: {"BUY": {"pos": [], "last_exit": -999, "mult": 1.0}, "SELL": {"pos": [], "last_exit": -999, "mult": 1.0}} for tk in ordered_tks}
    trades = []

    for i in range(210, len(timeline)):
        ts = timeline[i]
        cal_locked, is_dawn = is_guard_locked(ts), (6 <= ts.hour <= 8)
        for tk in ordered_tks:
            row = aligned[tk].iloc[i]
            if pd.isna(row["Close"]) or pd.isna(row["BB_UP"]): continue
            _, spread_pips, pip_size, yen_per_pip_001, _ = PAIR_META[tk]
            spread_px, space_px, o_px, h_px, l_px = spread_pips * pip_size, space_pips * pip_size, row["Open"], row["High"], row["Low"]
            for side in ("BUY", "SELL"):
                st = states[tk][side]
                pos: list[tuple[float, float]] = st["pos"]
                if not pos: continue
                mult, tot_lots, cnt = st["mult"], sum(l for _, l in pos), len(pos)
                pnl_w = sum(((l_px - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos) if side == "BUY" else sum((ep - (h_px + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                pnl_b = sum(((h_px - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos) if side == "BUY" else sum((ep - (l_px + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                if pnl_w <= -(CFG["SL_PIPS"] * tot_lots * yen_per_pip_001):
                    loss = pnl_w * mult; equity += loss; peak_eq = max(peak_eq, equity)
                    trades.append({"pnl": loss, "reason": "SL"}); st["pos"], st["last_exit"] = [], i
                    continue
                target_base = (CFG["TP1_PIPS"] * tot_lots * yen_per_pip_001) if cnt == 1 else ((nanpin_profit_yen if cnt < mini_start else mini_profit_yen) * cnt)
                if pnl_b >= target_base:
                    win = target_base * mult; equity += win; peak_eq = max(peak_eq, equity)
                    trades.append({"pnl": win, "reason": "TP"}); st["pos"], st["last_exit"] = [], i
                    continue
                if not is_dawn and cnt < max_pos:
                    next_unit = round(pos[-1][1] * (2.0 if cnt < late_idx else late_mult), 2)
                    if side == "BUY" and l_px <= min(ep for ep, _ in pos) - space_px: pos.append((min(o_px, min(ep for ep, _ in pos) - space_px) + spread_px, next_unit))
                    elif side == "SELL" and h_px >= max(ep for ep, _ in pos) + space_px: pos.append((max(o_px, max(ep for ep, _ in pos) + space_px) - spread_px, next_unit))

        floating_worst = 0.0
        for tk in ordered_tks:
            row = aligned[tk].iloc[i]
            if pd.isna(row["Close"]): continue
            _, spread_pips, pip_size, yen_per_pip_001, _ = PAIR_META[tk]
            spread_px = spread_pips * pip_size
            for side in ("BUY", "SELL"):
                st = states[tk][side]
                if st["pos"]: floating_worst += (sum(((row["Low"] - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in st["pos"]) if side == "BUY" else sum((ep - (row["High"] + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in st["pos"])) * st["mult"]
        dd_val = (equity + floating_worst) - peak_eq
        max_dd = min(max_dd, dd_val if not compound else (dd_val / peak_eq) * 100.0)

        if cal_locked or is_dawn: continue
        for tk in ordered_tks:
            df = aligned[tk]; row = df.iloc[i]
            if pd.isna(row["Close"]) or pd.isna(row["BB_UP"]) or (not pd.isna(row["ADX_4H"]) and row["ADX_4H"] >= CFG["MAX_ADX"]): continue
            _, spread_pips, pip_size, _, grp = PAIR_META[tk]
            if len(ordered_tks) > 1 and not (states[tk]["BUY"]["pos"] or states[tk]["SELL"]["pos"]):
                grp_cnt = sum(1 for k in states if PAIR_META[k][4] == grp and (states[k]["BUY"]["pos"] or states[k]["SELL"]["pos"]))
                for k in ordered_tks:
                    if PAIR_META[k][4] == grp and prio_map[k] < prio_map[tk] and not (states[k]["BUY"]["pos"] or states[k]["SELL"]["pos"]):
                        kr = aligned[k].iloc[i]
                        if not pd.isna(kr["WAIT_LO"]) and (kr["Low"] <= kr["WAIT_LO"] or kr["High"] >= kr["WAIT_UP"]): grp_cnt += 1
                if (grp == "USD_STRAIGHT" and grp_cnt >= CFG["MAX_USD"]) or (grp == "JPY_CROSS" and grp_cnt >= CFG["MAX_JPY"]): continue
            if abs(df.iloc[i - 1]["Close"] - df.iloc[i - 1]["Open"]) / pip_size >= CFG["PREV_BODY_LIMIT_PIPS"]: continue
            spread_px, cur_mult, macds = spread_pips * pip_size, (get_taper_mult(equity) if compound else 1.0), df["MACD"].values
            ema_dist_pips = ((row["Close"] - row["EMA200"]) / pip_size) if not pd.isna(row["EMA200"]) else 0.0
            for side in ("BUY", "SELL"):
                if len(states[tk]["SELL" if side == "BUY" else "BUY"]["pos"]) > CFG["MAX_HEDGE_STEP"]: continue
                if (side == "BUY" and ema_dist_pips <= -CFG["EMA200_MAX_DIST_PIPS"]) or (side == "SELL" and ema_dist_pips >= CFG["EMA200_MAX_DIST_PIPS"]): continue
                st = states[tk][side]
                if st["pos"] or (i - st["last_exit"] <= CFG["REENTRY_BARS"]): continue
                if sum(1 for a in range(1, 9) if i - a >= 0 and (macds[i - a] < 0 if side == "BUY" else macds[i - a] > 0)) >= 8: continue
                if side == "BUY" and row["Low"] < row["BB_LO"]: st["mult"], st["pos"] = cur_mult, [(min(row["Open"], row["BB_LO"]) + spread_px, 1.0)]
                elif side == "SELL" and row["High"] > row["BB_UP"]: st["mult"], st["pos"] = cur_mult, [(max(row["Open"], row["BB_UP"]) - spread_px, 1.0)]

    wins, losses = [t["pnl"] for t in trades if t["pnl"] > 0], [t["pnl"] for t in trades if t["pnl"] <= 0]
    pf = (sum(wins) / abs(sum(losses))) if losses else 99.9
    return {"cnt": len(trades), "pf": pf, "sl": sum(1 for t in trades if t["reason"] == "SL"), "mdd": max_dd, "final": equity}

def main() -> None:
    tl, al = fetch_data()
    lines = ["🏆 **【Step 1】6通貨ペア 単体実力ランキング（730日｜単利0.01lot）**"]
    for tk, meta in PAIR_META.items():
        r = run_sim(tl, {tk: al[tk]}, {tk: 1}, compound=False)
        lines.append(f"・**{meta[0]}**：{r['cnt']}回 | SL {r['sl']}回 | PF **{r['pf']:.2f}** | 瞬間DD {r['mdd']:,.0f}円 | 純益 **+{r['final']-500000:,.0f}円**")

    lines.append("\n📊 **【Step 2】優先順位 全12パターン総当たり（2.6σ予約｜複利本番）**")
    usd_perms = list(itertools.permutations(["EURUSD=X", "GBPUSD=X"]))
    jpy_perms = list(itertools.permutations(["USDJPY=X", "EURJPY=X", "AUDJPY=X"]))
    results = []
    for u_p in usd_perms:
        for j_p in jpy_perms:
            pmap = {"EURGBP=X": 1, u_p[0]: 1, u_p[1]: 2, j_p[0]: 1, j_p[1]: 2, j_p[2]: 3}
            r = run_sim(tl, al, pmap, compound=True)
            u_lbl = f"{PAIR_META[u_p[0]][0]}>{PAIR_META[u_p[1]][0]}"
            j_lbl = f"{PAIR_META[j_p[0]][0][:3]}>{PAIR_META[j_p[1]][0][:3]}>{PAIR_META[j_p[2]][0][:3]}"
            results.append((r["final"], r["pf"], r["sl"], r["mdd"], r["cnt"], f"{u_lbl} | {j_lbl}"))
    results.sort(key=lambda x: x[0], reverse=True)
    for idx, (fin, pf, sl, mdd, cnt, lbl) in enumerate(results, 1):
        lines.append(f"{idx:2d}. **{lbl}**：{cnt}回 | SL {sl} | PF **{pf:.2f}** | 瞬間DD `{mdd:.1f}%` | 最終 **{fin/10000:,.1f}万**")

    report = "\n".join(lines)
    print(report)
    if WEBHOOK_URL: requests.post(WEBHOOK_URL, json={"content": report[:1950]}, timeout=20)

if __name__ == "__main__":
    main()
