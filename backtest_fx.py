# ==============================================================================
# backtest_fx_v40_overfit_check.py [Part 1 / 2]
# FX V40: 両建て上限段数のカーブフィッティング検証（単利固定 & 前後半分割）
# ==============================================================================
import logging
import os
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

CFG = {
    "INITIAL_CAPITAL": 500_000, "PERIOD_1H": "730d", "INTERVAL_1H": "1h",
    "BB_PERIOD": 21, "BB_STD": 2.8, "REENTRY_BARS": 4, "SL_PIPS": 250.0, "TP1_PIPS": 60.0,
    "MAX_USD": 1, "MAX_JPY": 2, "MAX_ADX": 28.0, "MAX_STEPS": 8, "SPACE_PIPS": 85.0,
    "MINI_START_STEP": 6, "LATE_START_IDX": 5, "LATE_MULT": 1.6, "PREV_BODY_LIMIT_PIPS": 45.0,
}
WEBHOOK_URL = os.environ.get("DISCORD_FX_WEBHOOK_URL", "").strip()

BEST6_PAIRS: dict[str, tuple[str, float, float, float, str]] = {
    "USDJPY=X": ("USD/JPY", 0.5, 0.01,   10.0, "JPY_CROSS"),
    "EURJPY=X": ("EUR/JPY", 0.8, 0.01,   10.0, "JPY_CROSS"),
    "AUDJPY=X": ("AUD/JPY", 1.0, 0.01,   10.0, "JPY_CROSS"),
    "EURUSD=X": ("EUR/USD", 0.5, 0.0001, 15.0, "USD_STRAIGHT"),
    "GBPUSD=X": ("GBP/USD", 0.8, 0.0001, 15.0, "USD_STRAIGHT"),
    "EURGBP=X": ("EUR/GBP", 0.8, 0.0001, 19.5, "OTHER"),
}

def calc_adx(df: pd.DataFrame, period: int = 56) -> pd.Series:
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

def fetch_data() -> tuple[pd.DatetimeIndex, dict[str, pd.DataFrame]]:
    raw_map: dict[str, pd.DataFrame] = {}
    all_times: set[pd.Timestamp] = set()
    for tk in BEST6_PAIRS:
        raw = yf.download(tk, period=CFG["PERIOD_1H"], interval=CFG["INTERVAL_1H"], progress=False)
        if raw is None or raw.empty: continue
        df = raw.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0 if "Close" in df.columns.get_level_values(0) else -1)
        df = df.loc[:, ~df.columns.duplicated()].dropna(subset=["Open", "High", "Low", "Close"])
        if len(df) < 150: continue
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df.index.tz is None else df.index.tz_convert("Asia/Tokyo")
        c = df["Close"]
        ma21, std21 = c.rolling(CFG["BB_PERIOD"]).mean(), c.rolling(CFG["BB_PERIOD"]).std(ddof=0)
        df["BB_UP"], df["BB_LO"] = ma21 + std21 * CFG["BB_STD"], ma21 - std21 * CFG["BB_STD"]
        df["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        df["ADX_4H"] = calc_adx(df, period=56)
        raw_map[tk] = df
        all_times.update(df.index)
    timeline = pd.DatetimeIndex(sorted(all_times))
    return timeline, {tk: df.reindex(timeline) for tk, df in raw_map.items()}

def is_guard_locked(ts: pd.Timestamp) -> bool:
    wd, hr, day = ts.weekday(), ts.hour, ts.day
    if (wd == 4 and 1 <= day <= 7 and hr >= 21) or (wd == 5 and 2 <= day <= 8 and hr == 0): return True
    if day in (12, 13, 14) and wd in (1, 2, 3, 4) and (hr >= 21 or hr <= 2): return True
    if 15 <= day <= 21 and ((wd == 3 and hr <= 4) or (wd == 3 and 13 <= hr <= 16)): return True
    return False
# ==============================================================================
# backtest_fx_v40_overfit_check.py [Part 2 / 2]
# 単利固定・期間分割（前半/後半）検証実行
# ==============================================================================
def run_sim_fixed(timeline: pd.DatetimeIndex, aligned: dict[str, pd.DataFrame], start_idx: int, end_idx: int, max_hedge_step: int) -> dict[str, Any]:
    pnl_cum, peak_pnl, max_dd_yen, max_float_dd_yen = 0.0, 0.0, 0.0, 0.0
    max_pos, space_pips, mini_start, late_idx, late_mult = CFG["MAX_STEPS"], CFG["SPACE_PIPS"], CFG["MINI_START_STEP"], CFG["LATE_START_IDX"], CFG["LATE_MULT"]
    nanpin_profit_yen, mini_profit_yen = 1000.0 * (space_pips / 50.0), 100.0 * (space_pips / 50.0)

    states = {tk: {"BUY": {"pos": [], "last_exit": -999}, "SELL": {"pos": [], "last_exit": -999}} for tk in aligned}
    trades, hedge_cnt = [], 0

    for i in range(start_idx, end_idx):
        cal_locked = is_guard_locked(timeline[i])
        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]) or pd.isna(row["BB_UP"]): continue
            _, spread_pips, pip_size, yen_per_pip_001, _ = BEST6_PAIRS[tk]
            spread_px, space_px, o_px, h_px, l_px = spread_pips * pip_size, space_pips * pip_size, row["Open"], row["High"], row["Low"]

            for side in ("BUY", "SELL"):
                st = states[tk][side]
                pos: list[tuple[float, float]] = st["pos"]
                if not pos: continue
                tot_lots, cnt = sum(l for _, l in pos), len(pos)
                pnl_w = sum(((l_px - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos) if side == "BUY" else sum((ep - (h_px + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                pnl_b = sum(((h_px - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos) if side == "BUY" else sum((ep - (l_px + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in pos)

                if pnl_w <= -(CFG["SL_PIPS"] * tot_lots * yen_per_pip_001):
                    pnl_cum += pnl_w; peak_pnl = max(peak_pnl, pnl_cum)
                    max_dd_yen = min(max_dd_yen, pnl_cum - peak_pnl)
                    trades.append({"pnl": pnl_w, "reason": "SL"})
                    st["pos"], st["last_exit"] = [], i
                    continue

                target_base = (CFG["TP1_PIPS"] * tot_lots * yen_per_pip_001) if cnt == 1 else ((nanpin_profit_yen if cnt < mini_start else mini_profit_yen) * cnt)
                if pnl_b >= target_base:
                    pnl_cum += target_base; peak_pnl = max(peak_pnl, pnl_cum)
                    max_dd_yen = min(max_dd_yen, pnl_cum - peak_pnl)
                    trades.append({"pnl": target_base, "reason": "TP"})
                    st["pos"], st["last_exit"] = [], i
                    continue

                if cnt < max_pos:
                    next_unit = round(pos[-1][1] * (2.0 if cnt < late_idx else late_mult), 2)
                    if side == "BUY" and l_px <= min(ep for ep, _ in pos) - space_px:
                        pos.append((min(o_px, min(ep for ep, _ in pos) - space_px) + spread_px, next_unit))
                    elif side == "SELL" and h_px >= max(ep for ep, _ in pos) + space_px:
                        pos.append((max(o_px, max(ep for ep, _ in pos) + space_px) - spread_px, next_unit))

        floating_worst = 0.0
        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]): continue
            _, spread_pips, pip_size, yen_per_pip_001, _ = BEST6_PAIRS[tk]
            spread_px = spread_pips * pip_size
            for side in ("BUY", "SELL"):
                st = states[tk][side]
                if not st["pos"]: continue
                floating_worst += sum(((row["Low"] - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in st["pos"]) if side == "BUY" else sum((ep - (row["High"] + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in st["pos"])
        max_float_dd_yen = min(max_float_dd_yen, (pnl_cum + floating_worst) - peak_pnl)

        if cal_locked: continue
        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]) or pd.isna(row["BB_UP"]) or (not pd.isna(row["ADX_4H"]) and row["ADX_4H"] >= CFG["MAX_ADX"]): continue
            _, spread_pips, pip_size, _, grp = BEST6_PAIRS[tk]
            if not (states[tk]["BUY"]["pos"] or states[tk]["SELL"]["pos"]):
                grp_cnt = sum(1 for k in states if BEST6_PAIRS[k][4] == grp and (states[k]["BUY"]["pos"] or states[k]["SELL"]["pos"]))
                if (grp == "USD_STRAIGHT" and grp_cnt >= CFG["MAX_USD"]) or (grp == "JPY_CROSS" and grp_cnt >= CFG["MAX_JPY"]): continue
            if abs(df.iloc[i - 1]["Close"] - df.iloc[i - 1]["Open"]) / pip_size >= CFG["PREV_BODY_LIMIT_PIPS"]: continue
            spread_px, macds = spread_pips * pip_size, df["MACD"].values
            for side in ("BUY", "SELL"):
                opp_cnt = len(states[tk]["SELL" if side == "BUY" else "BUY"]["pos"])
                if opp_cnt > max_hedge_step: continue
                st = states[tk][side]
                if st["pos"] or (i - st["last_exit"] <= CFG["REENTRY_BARS"]): continue
                if sum(1 for a in range(1, 9) if i - a >= 0 and (macds[i - a] < 0 if side == "BUY" else macds[i - a] > 0)) >= 8: continue
                if side == "BUY" and row["Low"] < row["BB_LO"]:
                    if opp_cnt > 0: hedge_cnt += 1
                    st["pos"] = [(min(row["Open"], row["BB_LO"]) + spread_px, 1.0)]
                elif side == "SELL" and row["High"] > row["BB_UP"]:
                    if opp_cnt > 0: hedge_cnt += 1
                    st["pos"] = [(max(row["Open"], row["BB_UP"]) - spread_px, 1.0)]

    wins, losses = [t["pnl"] for t in trades if t["pnl"] > 0], [t["pnl"] for t in trades if t["pnl"] <= 0]
    pf = (sum(wins) / abs(sum(losses))) if losses else 99.9
    return {"cnt": len(trades), "sl": sum(1 for t in trades if t["reason"] == "SL"), "pf": pf, "float_dd": max_float_dd_yen, "net": pnl_cum}

def main() -> None:
    tl, al = fetch_data()
    mid_idx = 120 + (len(tl) - 120) // 2
    lines = ["🔬 **FX V40 カーブフィッティング検証（単利0.01lot固定）**"]
    for period_name, s_i, e_i in [("【全期間 730日】", 120, len(tl)), ("【前半 365日】", 120, mid_idx), ("【後半 365日】", mid_idx, len(tl))]:
        lines.append(f"\n**{period_name}**")
        for step in (0, 2, 3, 4, 5, 8):
            lbl = "0段(禁止)" if step == 0 else ("8段(無制限)" if step == 8 else f"{step}段まで")
            r = run_sim_fixed(tl, al, s_i, e_i, step)
            lines.append(f"・{lbl}：{r['cnt']}回 | SL {r['sl']}回 | PF **{r['pf']:.2f}** | 瞬間DD **{r['float_dd']:,.0f}円** | 純益 **+{r['net']:,.0f}円**")

    report = "\n".join(lines)
    print(report)
    if WEBHOOK_URL: requests.post(WEBHOOK_URL, json={"content": report[:1950]}, timeout=20)

if __name__ == "__main__":
    main()
