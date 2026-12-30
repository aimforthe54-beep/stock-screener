# ==============================================================================
# backtest_wave3_v2_highpf.py [Part 1 / 3]
# Wave3_Rider V2：クロス円3通貨特化・PF最大化（多段トレーリング＆厳格押し目）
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
    "INITIAL_CAPITAL": 500_000,
    "LOTS": 0.10,            # 単ポジのため0.10lot基準で損益のリアル感を把握
    "PERIOD_1H": "730d",
    "MIN_D1_ADX": 23.0,
}

WEBHOOK_URL = os.environ.get("DISCORD_FX_WEBHOOK_URL", "").strip()

# クロス円3通貨に厳選
JPY_PAIRS: dict[str, tuple[str, float, float, float]] = {
    "USDJPY=X": ("USD/JPY", 0.5, 0.01, 10.0),
    "EURJPY=X": ("EUR/JPY", 0.8, 0.01, 10.0),
    "AUDJPY=X": ("AUD/JPY", 1.0, 0.01, 10.0),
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

def prepare_jpy_df(tk: str) -> pd.DataFrame | None:
    raw = yf.download(tk, period=CFG["PERIOD_1H"], interval="1h", progress=False)
    if raw is None or raw.empty:
        return None
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0 if "Close" in df.columns.get_level_values(0) else -1)
    df = df.loc[:, ~df.columns.duplicated()].dropna(subset=["Open", "High", "Low", "Close"])
    if len(df) < 300:
        return None
    df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df.index.tz is None else df.index.tz_convert("Asia/Tokyo")

    c, h, l = df["Close"], df["High"], df["Low"]
    df["EMA25"] = c.ewm(span=25, adjust=False).mean()
    df["M"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    df["S"] = df["M"].ewm(span=9, adjust=False).mean()
    df["B"] = df["M"] - df["S"]
    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    df["ATR1H"] = tr.rolling(14).mean()
    df["HI_24"] = h.rolling(24).max()
    df["LO_24"] = l.rolling(24).min()

    # 4時間足・日足トレンド（確定足シフト）
    h4 = df.resample("4h").agg({"Close": "last"}).dropna()
    h4["H4_EMA20"] = h4["Close"].ewm(span=20, adjust=False).mean()
    h4["H4_EMA20_P"] = h4["H4_EMA20"].shift(1)
    df = df.join(h4[["H4_EMA20", "H4_EMA20_P"]].shift(1), how="left").ffill()

    d1 = df.resample("1D").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    d1["D1_SMA20"] = d1["Close"].rolling(20).mean()
    d1["D1_SMA20_P"] = d1["D1_SMA20"].shift(1)
    d1["D1_ADX"] = calc_adx(d1, period=14)
    df = df.join(d1[["Close", "D1_SMA20", "D1_SMA20_P", "D1_ADX"]].shift(1).rename(columns={"Close": "D1_C"}), how="left").ffill()
    return df
# ==============================================================================
# backtest_wave3_v2_highpf.py [Part 2 / 3]
# V1ベースライン vs V2（厳格押し目＋H4同調＋多段トレーリング＋早朝除外）
# ==============================================================================
def simulate_wave_mode(tk: str, df: pd.DataFrame, is_v2: bool) -> list[dict[str, Any]]:
    pair_name, spread_pips, pip_size, yen_per_pip_001 = JPY_PAIRS[tk]
    spread_px = spread_pips * pip_size
    lot_mult = CFG["LOTS"] / 0.01
    trades: list[dict[str, Any]] = []

    pos: dict[str, Any] | None = None
    b_arr, m_arr, s_arr = df["B"].values, df["M"].values, df["S"].values
    c_arr, l_arr, h_arr, ema_arr = df["Close"].values, df["Low"].values, df["High"].values, df["EMA25"].values

    for i in range(60, len(df)):
        row = df.iloc[i]
        ts = df.index[i]
        o_px, h_px, l_px = row["Open"], row["High"], row["Low"]
        atr1h = row["ATR1H"]
        if pd.isna(atr1h) or atr1h <= 0 or pd.isna(row["D1_ADX"]) or pd.isna(row["H4_EMA20"]):
            continue

        # 1. 保有ポジション管理
        if pos is not None:
            side, ep, sl, tp, atr_e = pos["side"], pos["ep"], pos["sl"], pos["tp"], pos["atr"]
            if side == "BUY":
                if (l_px - spread_px) <= sl:
                    trades.append({"exit_time": ts, "pair": pair_name, "pnl": ((sl - ep) / pip_size) * yen_per_pip_001 * lot_mult})
                    pos = None
                    continue
                if (h_px - spread_px) >= tp:
                    trades.append({"exit_time": ts, "pair": pair_name, "pnl": ((tp - ep) / pip_size) * yen_per_pip_001 * lot_mult})
                    pos = None
                    continue
                gain_atr = ((h_px - spread_px) - ep) / atr_e
                if not is_v2:
                    if gain_atr >= 2.0:
                        pos["sl"] = max(pos["sl"], ep + atr_e * 0.5)
                else:
                    if gain_atr >= 4.5:
                        pos["sl"] = max(pos["sl"], (h_px - spread_px) - atr_e * 1.4)
                    elif gain_atr >= 3.0:
                        pos["sl"] = max(pos["sl"], ep + atr_e * 1.8)
                    elif gain_atr >= 1.8:
                        pos["sl"] = max(pos["sl"], ep + atr_e * 0.4)
            else:
                if (h_px + spread_px) >= sl:
                    trades.append({"exit_time": ts, "pair": pair_name, "pnl": ((ep - sl) / pip_size) * yen_per_pip_001 * lot_mult})
                    pos = None
                    continue
                if (l_px + spread_px) <= tp:
                    trades.append({"exit_time": ts, "pair": pair_name, "pnl": ((ep - tp) / pip_size) * yen_per_pip_001 * lot_mult})
                    pos = None
                    continue
                gain_atr = (ep - (l_px + spread_px)) / atr_e
                if not is_v2:
                    if gain_atr >= 2.0:
                        pos["sl"] = min(pos["sl"], ep - atr_e * 0.5)
                else:
                    if gain_atr >= 4.5:
                        pos["sl"] = min(pos["sl"], (l_px + spread_px) + atr_e * 1.4)
                    elif gain_atr >= 3.0:
                        pos["sl"] = min(pos["sl"], ep - atr_e * 1.8)
                    elif gain_atr >= 1.8:
                        pos["sl"] = min(pos["sl"], ep - atr_e * 0.4)

        # 2. 新規エントリー判定
        if pos is None:
            if is_v2 and ts.hour in (5, 6, 7):
                continue
            if row["D1_ADX"] < CFG["MIN_D1_ADX"]:
                continue
            d1_bull = (row["D1_C"] > row["D1_SMA20"]) and (row["D1_SMA20"] > row["D1_SMA20_P"])
            d1_bear = (row["D1_C"] < row["D1_SMA20"]) and (row["D1_SMA20"] < row["D1_SMA20_P"])
            if is_v2:
                d1_bull = d1_bull and (row["H4_EMA20"] > row["H4_EMA20_P"])
                d1_bear = d1_bear and (row["H4_EMA20"] < row["H4_EMA20_P"])

            b1, b2, b3, b4 = b_arr[i - 1], b_arr[i - 2], b_arr[i - 3], b_arr[i - 4]
            atr_prev = df["ATR1H"].iloc[i - 1]
            if pd.isna(atr_prev) or atr_prev <= 0:
                continue

            pb_buy = any(l_arr[i - k] <= ema_arr[i - k] for k in range(1, 7))
            pb_sell = any(h_arr[i - k] >= ema_arr[i - k] for k in range(1, 7))
            if is_v2:
                pb_buy = pb_buy and ((df["HI_24"].iloc[i - 1] - min(l_arr[i - 6:i])) >= atr_prev * 1.1)
                pb_sell = pb_sell and ((max(h_arr[i - 6:i]) - df["LO_24"].iloc[i - 1]) >= atr_prev * 1.1)

            buy_w3 = d1_bull and pb_buy and (b2 <= 0 and b1 > 0) and (b2 < b3 or b3 < b4) and (c_arr[i - 1] > ema_arr[i - 1]) and (m_arr[i - 1] > s_arr[i - 1])
            sell_w3 = d1_bear and pb_sell and (b2 >= 0 and b1 < 0) and (b2 > b3 or b3 > b4) and (c_arr[i - 1] < ema_arr[i - 1]) and (m_arr[i - 1] < s_arr[i - 1])

            tp_mult = 8.0 if is_v2 else 3.75
            if buy_w3:
                ep = o_px + spread_px
                pos = {"side": "BUY", "ep": ep, "sl": ep - atr_prev * 1.5, "tp": ep + atr_prev * tp_mult, "atr": atr_prev}
            elif sell_w3:
                ep = o_px - spread_px
                pos = {"side": "SELL", "ep": ep, "sl": ep + atr_prev * 1.5, "tp": ep - atr_prev * tp_mult, "atr": atr_prev}

    return trades
# ==============================================================================
# backtest_wave3_v2_highpf.py [Part 3 / 3]
# クロス円3通貨 V1 vs V2 PF最大化比較出力
# ==============================================================================
def calc_stats(t_list: list[dict[str, Any]], init_cap: float) -> dict[str, Any]:
    if not t_list:
        return {"cnt": 0, "wins": 0, "wr": 0.0, "pf": 0.0, "pnl": 0.0, "mdd": 0.0}
    wins = [t["pnl"] for t in t_list if t["pnl"] > 0]
    losses = [t["pnl"] for t in t_list if t["pnl"] <= 0]
    pf = (sum(wins) / abs(sum(losses))) if losses else 99.9
    eq, peak, mdd = init_cap, init_cap, 0.0
    for t in sorted(t_list, key=lambda x: x["exit_time"]):
        eq += t["pnl"]
        peak = max(peak, eq)
        mdd = min(mdd, ((eq - peak) / peak) * 100.0)
    return {
        "cnt": len(t_list), "wins": len(wins), "wr": (len(wins) / len(t_list)) * 100.0,
        "pf": pf, "pnl": sum(t["pnl"] for t in t_list), "mdd": mdd,
    }

def main() -> None:
    print("Wave3_Rider V2（クロス円3通貨特化・PF最大化検証）：データ取得中...")
    data_map = {tk: df for tk in JPY_PAIRS if (df := prepare_jpy_df(tk)) is not None}

    t_v1, t_v2, pair_lines = [], [], []
    for tk, (p_name, _, _, _) in JPY_PAIRS.items():
        df = data_map.get(tk)
        if df is None:
            continue
        r1 = simulate_wave_mode(tk, df, is_v2=False)
        r2 = simulate_wave_mode(tk, df, is_v2=True)
        t_v1.extend(r1)
        t_v2.extend(r2)
        s1 = calc_stats(r1, float(CFG["INITIAL_CAPITAL"]))
        s2 = calc_stats(r2, float(CFG["INITIAL_CAPITAL"]))
        pair_lines.append(
            f"・{p_name:<7}：[V1] PF {s1['pf']:.2f} ({s1['pnl']:>+8,.0f}円) → **[V2] {s2['cnt']}回({s2['wins']}勝) PF {s2['pf']:.2f} (`{s2['pnl']:>+8,.0f}円`)**"
        )

    tot1 = calc_stats(t_v1, float(CFG["INITIAL_CAPITAL"]))
    tot2 = calc_stats(t_v2, float(CFG["INITIAL_CAPITAL"]))

    lines = [
        f"🌊 **Wave3_Rider クロス円3通貨特化 PF向上比較（730日間 / {CFG['LOTS']:.2f}lot単ポジ）**",
        f"・**V1（前回ベース）**：{tot1['cnt']}回 ({tot1['wins']}勝) | 勝率 {tot1['wr']:.1f}% | PF **{tot1['pf']:.2f}** | DD `{tot1['mdd']:.2f}%` | 純損益 **`{tot1['pnl']:+,.0f}円`**",
        f"・**V2（PF最大化）**：{tot2['cnt']}回 ({tot2['wins']}勝) | 勝率 **{tot2['wr']:.1f}%** | PF **`{tot2['pf']:.2f}`** | DD `{tot2['mdd']:.2f}%` | 純損益 **`{tot2['pnl']:+,.0f}円`**",
        "--- 通貨ペア別内訳（0.10lot換算） ---",
    ] + pair_lines

    report = "\n".join(lines)
    print(report)

    if WEBHOOK_URL:
        requests.post(WEBHOOK_URL, json={"content": report[:1950]}, timeout=20)
        print("\nDiscord FXチャンネルにWave3 V2比較結果を送信しました。")

if __name__ == "__main__":
    main()
