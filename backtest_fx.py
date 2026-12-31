# ==============================================================================
# analyze_macd_v28.py [Part 1 / 2]
# FX V28: 決済段数別（1-2段 / 3-5段 / 6-8段 / SL）のエントリー時MACD傾向分析
# ==============================================================================
import logging
import math
from typing import Any

import numpy as np
import pandas as pd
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
# analyze_macd_v28.py [Part 2 / 2]
# シミュレーション記録・グループ別集計出力
# ==============================================================================
def run_analysis(timeline: pd.DatetimeIndex, aligned: dict[str, pd.DataFrame]) -> pd.DataFrame:
    max_pos, space_pips, mini_start, late_start_idx, late_mult = 8, 85.0, 6, 5, 1.6
    nanpin_profit_yen, mini_profit_yen = 1000.0 * (space_pips / 50.0), 100.0 * (space_pips / 50.0)

    states: dict[str, dict[str, dict[str, Any]]] = {
        tk: {"BUY": {"pos": [], "last_exit": -999, "meta": {}}, "SELL": {"pos": [], "last_exit": -999, "meta": {}}}
        for tk in aligned
    }
    records: list[dict[str, Any]] = []

    for i, ts in enumerate(timeline):
        if i < 120:
            continue
        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]) or pd.isna(row["BB3_UP"]):
                continue
            pair_name, spread_pips, pip_size, yen_per_pip_001, _ = FX_PAIRS[tk]
            spread_px, space_px = spread_pips * pip_size, space_pips * pip_size
            o_px, h_px, l_px = row["Open"], row["High"], row["Low"]

            for side in ("BUY", "SELL"):
                st = states[tk][side]
                pos: list[tuple[float, float]] = st["pos"]
                if not pos:
                    continue
                tot_lots, cnt = sum(l for _, l in pos), len(pos)
                if side == "BUY":
                    pnl_w = sum(((l_px - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                    pnl_b = sum(((h_px - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                else:
                    pnl_w = sum((ep - (h_px + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                    pnl_b = sum((ep - (l_px + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in pos)

                if pnl_w <= -(CFG["SL_PIPS"] * tot_lots * yen_per_pip_001):
                    records.append({**st["meta"], "result": "SL", "steps": cnt, "pair": pair_name, "side": side, "entry_ts": st["meta"]["ts"]})
                    st["pos"], st["last_exit"] = [], i
                    continue

                target_base = (CFG["TP1_PIPS"] * tot_lots * yen_per_pip_001) if cnt == 1 else ((nanpin_profit_yen if cnt < mini_start else mini_profit_yen) * cnt)
                if pnl_b >= target_base:
                    grp_label = "1-2段利確" if cnt <= 2 else ("3-5段利確" if cnt <= 5 else "6-8段利確")
                    records.append({**st["meta"], "result": grp_label, "steps": cnt, "pair": pair_name, "side": side, "entry_ts": st["meta"]["ts"]})
                    st["pos"], st["last_exit"] = [], i
                    continue

                if cnt < max_pos:
                    next_unit = round(pos[-1][1] * (2.0 if cnt < late_start_idx else late_mult), 2)
                    if side == "BUY" and l_px <= min(ep for ep, _ in pos) - space_px:
                        pos.append((min(o_px, min(ep for ep, _ in pos) - space_px) + spread_px, next_unit))
                    elif side == "SELL" and h_px >= max(ep for ep, _ in pos) + space_px:
                        pos.append((max(o_px, max(ep for ep, _ in pos) + space_px) - spread_px, next_unit))

        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]) or pd.isna(row["BB3_UP"]) or (not pd.isna(row["ADX_4H"]) and row["ADX_4H"] >= CFG["MAX_ADX"]):
                continue
            _, spread_pips, pip_size, _, grp = FX_PAIRS[tk]
            if not (states[tk]["BUY"]["pos"] or states[tk]["SELL"]["pos"]):
                grp_cnt = sum(1 for k in states if FX_PAIRS[k][4] == grp and (states[k]["BUY"]["pos"] or states[k]["SELL"]["pos"]))
                if (grp == "USD_STRAIGHT" and grp_cnt >= CFG["MAX_USD"]) or (grp == "JPY_CROSS" and grp_cnt >= CFG["MAX_JPY"]):
                    continue
            spread_px, macds = spread_pips * pip_size, df["MACD"].values
            for side in ("BUY", "SELL"):
                st = states[tk][side]
                if st["pos"] or (i - st["last_exit"] <= CFG["REENTRY_BARS"]):
                    continue
                # pips換算に正規化したMACD値（通貨ペア間の単位差を吸収）
                m1_pips = abs(macds[i - 1]) / pip_size
                m8_pips = abs(macds[i - 8]) / pip_size
                # 順行方向への変化量（プラスが大きいほど逆行トレンドが急加速中）
                accel_pips = (abs(macds[i - 1]) - abs(macds[i - 8])) / pip_size if (macds[i - 1] * macds[i - 8] > 0) else m1_pips

                if side == "BUY" and row["Low"] < row["BB3_LO"]:
                    same_cnt = sum(1 for a in range(1, 9) if i - a >= 0 and macds[i - a] < 0)
                    if same_cnt < 8:
                        st["pos"] = [(min(row["Open"], row["BB3_LO"]) + spread_px, 1.0)]
                        st["meta"] = {"ts": ts, "same_cnt": same_cnt, "m1_pips": m1_pips, "m8_pips": m8_pips, "accel_pips": accel_pips, "adx": row["ADX_4H"]}
                elif side == "SELL" and row["High"] > row["BB3_UP"]:
                    same_cnt = sum(1 for a in range(1, 9) if i - a >= 0 and macds[i - a] > 0)
                    if same_cnt < 8:
                        st["pos"] = [(max(row["Open"], row["BB3_UP"]) - spread_px, 1.0)]
                        st["meta"] = {"ts": ts, "same_cnt": same_cnt, "m1_pips": m1_pips, "m8_pips": m8_pips, "accel_pips": accel_pips, "adx": row["ADX_4H"]}

    return pd.DataFrame(records)


def main() -> None:
    print("FX V28（決済段数別・エントリー時MACD傾向分析）：実行中...")
    timeline, aligned = fetch_aligned_data()
    df_res = run_analysis(timeline, aligned)

    print("\n📊 **【決済結果別：エントリー時指標の平均値・中央値比較】**")
    for grp in ["1-2段利確", "3-5段利確", "6-8段利確", "SL"]:
        sub = df_res[df_res["result"] == grp]
        if sub.empty:
            continue
        print(
            f"・**{grp}** ({len(sub)}回) | 同符号本数: 平均{sub['same_cnt'].mean():.1f}本 | "
            f"MACD(1本前): 平均{sub['m1_pips'].mean():.1f}pips (中央{sub['m1_pips'].median():.1f}) | "
            f"加速幅(1-8本差): 平均{sub['accel_pips'].mean():+.1f}pips | ADX: {sub['adx'].mean():.1f}"
        )

    print("\n🔍 **【6-8段利確 ＆ SL の個別エントリー詳細一覧】**")
    deep = df_res[df_res["result"].isin(["6-8段利確", "SL"])].sort_values("entry_ts")
    for _, r in deep.iterrows():
        print(
            f"・`{r['entry_ts'].strftime('%Y-%m-%d %H:%M')}` {r['pair']} {r['side']} -> **{r['result']}**({r['steps']}段) | "
            f"同符号:{r['same_cnt']}本 | MACD(8本前→1本前): {r['m8_pips']:.1f}→{r['m1_pips']:.1f}pips (差{r['accel_pips']:+.1f}) | ADX:{r['adx']:.1f}"
        )


if __name__ == "__main__":
    main()
