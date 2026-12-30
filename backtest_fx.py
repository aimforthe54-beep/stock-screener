# ==============================================================================
# backtest_wave3_rider.py [Part 1 / 3]
# Wave3_Rider V1：日足第1波 × 1時間足第2波（押し目完了）→ 第3波狙い（730日検証）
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
    "PERIOD_1H": "730d",
    "MIN_D1_ADX": 22.0,
    "SL_ATR_MULT": 1.5,
    "TP_ATR_MULT": 3.75,     # 損小利大 1 : 2.5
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

def prepare_wave_df(tk: str) -> pd.DataFrame | None:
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

    # 1時間足：EMA25（押し目基準）・MACD・ATR(14)
    c, h, l = df["Close"], df["High"], df["Low"]
    df["EMA25"] = c.ewm(span=25, adjust=False).mean()
    df["M"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    df["S"] = df["M"].ewm(span=9, adjust=False).mean()
    df["B"] = df["M"] - df["S"]
    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    df["ATR1H"] = tr.rolling(14).mean()

    # 日足（1D）リサンプリング（前日確定足シフトで未来参照を完全防止）
    d1 = df.resample("1D").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    d1["D1_SMA20"] = d1["Close"].rolling(20).mean()
    d1["D1_SMA20_PREV"] = d1["D1_SMA20"].shift(1)
    d1["D1_ADX"] = calc_adx(d1, period=14)
    d1_shifted = d1[["Close", "D1_SMA20", "D1_SMA20_PREV", "D1_ADX"]].shift(1).rename(columns={"Close": "D1_C"})

    df = df.join(d1_shifted, how="left").ffill()
    return df
# ==============================================================================
# backtest_wave3_rider.py [Part 2 / 3]
# 第1波（日足）× 第2波押し目反転（1時間足）シミュレーション
# ==============================================================================
def simulate_wave3(tk: str, df: pd.DataFrame) -> list[dict[str, Any]]:
    pair_name, spread_pips, pip_size, yen_per_pip_001 = FX_PAIRS[tk]
    spread_px = spread_pips * pip_size
    lot_mult = CFG["LOTS"] / 0.01
    trades: list[dict[str, Any]] = []

    pos: dict[str, Any] | None = None
    b_arr = df["B"].values
    m_arr = df["M"].values
    s_arr = df["S"].values
    c_arr = df["Close"].values
    l_arr = df["Low"].values
    h_arr = df["High"].values
    ema_arr = df["EMA25"].values

    for i in range(60, len(df)):
        row = df.iloc[i]
        ts = df.index[i]
        o_px, h_px, l_px = row["Open"], row["High"], row["Low"]
        atr1h = row["ATR1H"]
        if pd.isna(atr1h) or atr1h <= 0 or pd.isna(row["D1_ADX"]):
            continue

        # 1. 保有ポジション管理（SL / TP / 建値ロックトレーリング）
        if pos is not None:
            side, ep, sl, tp, atr_e = pos["side"], pos["ep"], pos["sl"], pos["tp"], pos["atr"]
            if side == "BUY":
                if (l_px - spread_px) <= sl:
                    trades.append({"exit_time": ts, "pair": pair_name, "pnl": ((sl - ep) / pip_size) * yen_per_pip_001 * lot_mult, "reason": "SL"})
                    pos = None
                    continue
                if (h_px - spread_px) >= tp:
                    trades.append({"exit_time": ts, "pair": pair_name, "pnl": ((tp - ep) / pip_size) * yen_per_pip_001 * lot_mult, "reason": "TP"})
                    pos = None
                    continue
                if ((h_px - spread_px) - ep) >= atr_e * CFG["TRAIL_TRIG_ATR"]:
                    pos["sl"] = max(pos["sl"], ep + atr_e * CFG["TRAIL_LOCK_ATR"])
            else:
                if (h_px + spread_px) >= sl:
                    trades.append({"exit_time": ts, "pair": pair_name, "pnl": ((ep - sl) / pip_size) * yen_per_pip_001 * lot_mult, "reason": "SL"})
                    pos = None
                    continue
                if (l_px + spread_px) <= tp:
                    trades.append({"exit_time": ts, "pair": pair_name, "pnl": ((ep - tp) / pip_size) * yen_per_pip_001 * lot_mult, "reason": "TP"})
                    pos = None
                    continue
                if (ep - (l_px + spread_px)) >= atr_e * CFG["TRAIL_TRIG_ATR"]:
                    pos["sl"] = min(pos["sl"], ep - atr_e * CFG["TRAIL_LOCK_ATR"])

        # 2. 新規エントリー判定（日足第1波 ＋ 1時間足第2波押し目反転）
        if pos is None:
            if row["D1_ADX"] < CFG["MIN_D1_ADX"]:
                continue
            d1_bull = (row["D1_C"] > row["D1_SMA20"]) and (row["D1_SMA20"] > row["D1_SMA20_PREV"])
            d1_bear = (row["D1_C"] < row["D1_SMA20"]) and (row["D1_SMA20"] < row["D1_SMA20_PREV"])

            b1, b2, b3, b4 = b_arr[i - 1], b_arr[i - 2], b_arr[i - 3], b_arr[i - 4]
            # 直近6時間以内にEMA25付近までしっかり押し目/戻り目を作ったか確認
            had_pullback_buy = any(l_arr[i - k] <= ema_arr[i - k] for k in range(1, 7))
            had_pullback_sell = any(h_arr[i - k] >= ema_arr[i - k] for k in range(1, 7))

            # 第2波調整（ヒストグラム負圏沈み込み）からの第3波初動（ゼロライン上抜け＋EMA25回復）
            buy_wave3 = (
                d1_bull and had_pullback_buy
                and (b2 <= 0 and b1 > 0) and (b2 < b3 or b3 < b4)
                and (c_arr[i - 1] > ema_arr[i - 1]) and (m_arr[i - 1] > s_arr[i - 1])
            )
            sell_wave3 = (
                d1_bear and had_pullback_sell
                and (b2 >= 0 and b1 < 0) and (b2 > b3 or b3 > b4)
                and (c_arr[i - 1] < ema_arr[i - 1]) and (m_arr[i - 1] < s_arr[i - 1])
            )

            atr_prev = df["ATR1H"].iloc[i - 1]
            if pd.isna(atr_prev) or atr_prev <= 0:
                continue

            if buy_wave3:
                ep = o_px + spread_px
                pos = {"side": "BUY", "ep": ep, "sl": ep - atr_prev * CFG["SL_ATR_MULT"], "tp": ep + atr_prev * CFG["TP_ATR_MULT"], "atr": atr_prev}
            elif sell_wave3:
                ep = o_px - spread_px
                pos = {"side": "SELL", "ep": ep, "sl": ep + atr_prev * CFG["SL_ATR_MULT"], "tp": ep - atr_prev * CFG["TP_ATR_MULT"], "atr": atr_prev}

    return trades
# ==============================================================================
# backtest_wave3_rider.py [Part 3 / 3]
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
    print("Wave3_Rider V1（日足第1波×1時間足第2波押し目反転・730日検証）：データ取得中...")
    all_trades: list[dict[str, Any]] = []
    pair_lines: list[str] = []

    for tk, (p_name, _, _, _) in FX_PAIRS.items():
        df = prepare_wave_df(tk)
        if df is None:
            continue
        t_list = simulate_wave3(tk, df)
        all_trades.extend(t_list)
        st = calc_stats(t_list, float(CFG["INITIAL_CAPITAL"]))
        pair_lines.append(
            f"・{p_name:<7}：{st['cnt']:>3}回 ({st['wins']:>2}勝) | 勝率 {st['wr']:>5.1f}% | PF {st['pf']:>4.2f} | 損益 `{st['pnl']:>+9,.0f}円`"
        )

    tot = calc_stats(all_trades, float(CFG["INITIAL_CAPITAL"]))
    lines = [
        f"🌊 **Wave3_Rider V1 検証結果（日足×1時間足 第2波押し目狙い｜730日間 / {CFG['LOTS']:.2f}lot）**",
        f"・**5通貨合計**：**{tot['cnt']}回** ({tot['wins']}勝) | 勝率 **{tot['wr']:.1f}%** | "
        f"PF **{tot['pf']:.2f}** | 最大DD `{tot['mdd']:.2f}%` | 純損益 **`{tot['pnl']:+,.0f}円`**",
        "--- 通貨ペア別内訳 ---",
    ] + pair_lines

    report = "\n".join(lines)
    print(report)

    if WEBHOOK_URL:
        requests.post(WEBHOOK_URL, json={"content": report[:1950]}, timeout=20)
        print("\nDiscord FXチャンネルにWave3_Rider検証結果を送信しました。")

if __name__ == "__main__":
    main()
