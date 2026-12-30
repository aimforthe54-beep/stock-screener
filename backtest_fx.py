# ==============================================================================
# backtest_v26_trendpro.py [Part 1 / 3]
# MACD_Buddha_V26_TrendPro（H4 ADX>=25 + M15順張り）60日バックテスト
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
    "LOTS": 0.01,
    "PERIOD_15M": "60d",   # yfinanceの15分足上限は60日
    "MIN_H4_ADX": 25.0,
    "SL_ATR_MULT": 1.5,
    "TP_ATR_MULT": 3.0,
    "TRAIL_TRIG_ATR": 2.0,
    "TRAIL_LOCK_ATR": 0.5,
}

WEBHOOK_URL = os.environ.get("DISCORD_FX_WEBHOOK_URL", "").strip()

FX_PAIRS: dict[str, tuple[str, float, float, float]] = {
    "USDJPY=X": ("USD/JPY", 0.5, 0.01,   10.0),
    "EURUSD=X": ("EUR/USD", 0.5, 0.0001, 15.0),
    "GBPUSD=X": ("GBP/USD", 0.8, 0.0001, 15.0),
    "EURJPY=X": ("EUR/JPY", 0.8, 0.01,   10.0),
    "AUDJPY=X": ("AUD/JPY", 1.0, 0.01,   10.0),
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

def prepare_pair_df(tk: str) -> pd.DataFrame | None:
    raw = yf.download(tk, period=CFG["PERIOD_15M"], interval="15m", progress=False)
    if raw is None or raw.empty:
        return None
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0 if "Close" in df.columns.get_level_values(0) else -1)
    df = df.loc[:, ~df.columns.duplicated()].dropna(subset=["Open", "High", "Low", "Close"])
    if len(df) < 200:
        return None
    df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df.index.tz is None else df.index.tz_convert("Asia/Tokyo")

    # 15分足 MACD & ATR(14)
    c, h, l = df["Close"], df["High"], df["Low"]
    df["M"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    df["S"] = df["M"].ewm(span=9, adjust=False).mean()
    df["B"] = df["M"] - df["S"]
    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    df["ATR15"] = tr.rolling(14).mean()

    # 4時間足リサンプリング（確定足シフトして未来参照を完全防止）
    h4 = df.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    h4["H4_MA20"] = h4["Close"].rolling(20).mean()
    h4["H4_MACD"] = h4["Close"].ewm(span=12, adjust=False).mean() - h4["Close"].ewm(span=26, adjust=False).mean()
    h4["H4_ADX"] = calc_adx(h4, period=14)
    h4_shifted = h4[["Close", "H4_MA20", "H4_MACD", "H4_ADX"]].shift(1).rename(columns={"Close": "H4_C"})

    df = df.join(h4_shifted, how="left").ffill()
    return df
# ==============================================================================
# backtest_v26_trendpro.py [Part 2 / 3]
# V26_TrendPro トレード・トレーリングストップ・決済シミュレーション
# ==============================================================================
def simulate_pair(tk: str, df: pd.DataFrame) -> list[dict[str, Any]]:
    pair_name, spread_pips, pip_size, yen_per_pip_001 = FX_PAIRS[tk]
    spread_px = spread_pips * pip_size
    lot_mult = CFG["LOTS"] / 0.01
    trades: list[dict[str, Any]] = []

    pos: dict[str, Any] | None = None
    m_arr = df["M"].values
    s_arr = df["S"].values
    b_arr = df["B"].values

    for i in range(100, len(df)):
        row = df.iloc[i]
        ts = df.index[i]
        o_px, h_px, l_px = row["Open"], row["High"], row["Low"]
        atr15 = row["ATR15"]
        if pd.isna(atr15) or atr15 <= 0 or pd.isna(row["H4_ADX"]):
            continue

        # 1. 保有中ポジションのSL・TP・トレーリングストップ判定
        if pos is not None:
            side = pos["side"]
            ep = pos["ep"]
            sl = pos["sl"]
            tp = pos["tp"]
            atr_entry = pos["atr"]

            if side == "BUY":
                if (l_px - spread_px) <= sl:
                    pnl = ((sl - ep) / pip_size) * yen_per_pip_001 * lot_mult
                    trades.append({"exit_time": ts, "pair": pair_name, "pnl": pnl, "reason": "SL"})
                    pos = None
                    continue
                if (h_px - spread_px) >= tp:
                    pnl = ((tp - ep) / pip_size) * yen_per_pip_001 * lot_mult
                    trades.append({"exit_time": ts, "pair": pair_name, "pnl": pnl, "reason": "TP"})
                    pos = None
                    continue
                if ((h_px - spread_px) - ep) >= atr_entry * CFG["TRAIL_TRIG_ATR"]:
                    new_sl = ep + atr_entry * CFG["TRAIL_LOCK_ATR"]
                    if pos["sl"] < new_sl:
                        pos["sl"] = new_sl
            else:
                if (h_px + spread_px) >= sl:
                    pnl = ((ep - sl) / pip_size) * yen_per_pip_001 * lot_mult
                    trades.append({"exit_time": ts, "pair": pair_name, "pnl": pnl, "reason": "SL"})
                    pos = None
                    continue
                if (l_px + spread_px) <= tp:
                    pnl = ((ep - tp) / pip_size) * yen_per_pip_001 * lot_mult
                    trades.append({"exit_time": ts, "pair": pair_name, "pnl": pnl, "reason": "TP"})
                    pos = None
                    continue
                if (ep - (l_px + spread_px)) >= atr_entry * CFG["TRAIL_TRIG_ATR"]:
                    new_sl = ep - atr_entry * CFG["TRAIL_LOCK_ATR"]
                    if pos["sl"] > new_sl:
                        pos["sl"] = new_sl

        # 2. 新規エントリー判定（前足確定値 i-1 〜 i-4 を参照）
        if pos is None:
            if row["H4_ADX"] < CFG["MIN_H4_ADX"]:
                continue
            is_bull = (row["H4_C"] > row["H4_MA20"]) and (row["H4_MACD"] > 0)
            is_bear = (row["H4_C"] < row["H4_MA20"]) and (row["H4_MACD"] < 0)

            b1, b2, b3, b4 = b_arr[i - 1], b_arr[i - 2], b_arr[i - 3], b_arr[i - 4]
            m1, m2 = m_arr[i - 1], m_arr[i - 2]
            s1, s2 = s_arr[i - 1], s_arr[i - 2]

            buy_sig = (
                (b2 < 0 and b1 > 0 and b2 < b3 and b3 < b4 and m1 > s1 and m1 > m2)
                or (m2 <= s2 and m1 > s1 and b1 > b2 and b2 > b3 and b1 > 0)
            )
            sell_sig = (
                (b2 > 0 and b1 < 0 and b2 > b3 and b3 > b4 and m1 < s1 and m1 < m2)
                or (m2 >= s2 and m1 < s1 and b1 < b2 and b2 < b3 and b1 < 0)
            )

            atr_prev = df["ATR15"].iloc[i - 1]
            if pd.isna(atr_prev) or atr_prev <= 0:
                continue

            if buy_sig and is_bull:
                ep = o_px + spread_px
                pos = {"side": "BUY", "ep": ep, "sl": ep - atr_prev * CFG["SL_ATR_MULT"], "tp": ep + atr_prev * CFG["TP_ATR_MULT"], "atr": atr_prev}
            elif sell_sig and is_bear:
                ep = o_px - spread_px
                pos = {"side": "SELL", "ep": ep, "sl": ep + atr_prev * CFG["SL_ATR_MULT"], "tp": ep - atr_prev * CFG["TP_ATR_MULT"], "atr": atr_prev}

    return trades
# ==============================================================================
# backtest_v26_trendpro.py [Part 3 / 3]
# 通貨別成績・5通貨合算成績レポート出力＆Discord通知
# ==============================================================================
def calc_stats(t_list: list[dict[str, Any]], init_cap: float) -> dict[str, Any]:
    if not t_list:
        return {"cnt": 0, "wins": 0, "wr": 0.0, "pf": 0.0, "pnl": 0.0, "mdd": 0.0}
    wins = [t["pnl"] for t in t_list if t["pnl"] > 0]
    losses = [t["pnl"] for t in t_list if t["pnl"] <= 0]
    pf = (sum(wins) / abs(sum(losses))) if losses else 99.9

    eq = init_cap
    peak = eq
    mdd = 0.0
    for t in sorted(t_list, key=lambda x: x["exit_time"]):
        eq += t["pnl"]
        peak = max(peak, eq)
        mdd = min(mdd, ((eq - peak) / peak) * 100.0)
    return {
        "cnt": len(t_list), "wins": len(wins),
        "wr": (len(wins) / len(t_list)) * 100.0,
        "pf": pf, "pnl": sum(t["pnl"] for t in t_list), "mdd": mdd,
    }

def main() -> None:
    print("MACD_Buddha_V26_TrendPro（M15順張り・60日検証）：データ取得中...")
    all_trades: list[dict[str, Any]] = []
    pair_lines: list[str] = []

    for tk, (p_name, _, _, _) in FX_PAIRS.items():
        df = prepare_pair_df(tk)
        if df is None:
            continue
        t_list = simulate_pair(tk, df)
        all_trades.extend(t_list)
        st = calc_stats(t_list, float(CFG["INITIAL_CAPITAL"]))
        pair_lines.append(
            f"・{p_name:<7}：{st['cnt']:>3}回 ({st['wins']:>2}勝) | 勝率 {st['wr']:>5.1f}% | PF {st['pf']:>4.2f} | 損益 `{st['pnl']:>+8,.0f}円`"
        )

    tot = calc_stats(all_trades, float(CFG["INITIAL_CAPITAL"]))
    lines = [
        f"📊 **MACD_Buddha_V26_TrendPro 検証結果（M15 / 60日間 / {CFG['LOTS']:.2f}lot固定）**",
        f"・**5通貨合計**：**{tot['cnt']}回** ({tot['wins']}勝) | 勝率 **{tot['wr']:.1f}%** | "
        f"PF **{tot['pf']:.2f}** | 最大DD `{tot['mdd']:.2f}%` | 純損益 **`{tot['pnl']:+,.0f}円`**",
        "--- 通貨ペア別内訳 ---",
    ] + pair_lines

    report = "\n".join(lines)
    print(report)

    if WEBHOOK_URL:
        requests.post(WEBHOOK_URL, json={"content": report[:1950]}, timeout=20)
        print("\nDiscord FXチャンネルにV26バックテスト結果を送信しました。")

if __name__ == "__main__":
    main()
