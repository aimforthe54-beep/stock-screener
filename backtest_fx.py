# ==============================================================================
# backtest_fx_m15_dayscalp.py [Part 1 / 2]
# FX 15分足デイスキャルピング（H1順張り＋M15押し目反転＋建値移動）検証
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
    "INITIAL_CAPITAL": 500_000, "LOT_UNIT": 0.10, "PERIOD_15M": "60d", "INTERVAL_15M": "15m",
    "TP_PIPS": 18.0, "SL_PIPS": 18.0, "BE_TRIGGER_PIPS": 10.0, "BE_LOCK_PIPS": 1.0,
    "MAX_HOLD_BARS": 16, "RSI_PERIOD": 14, "RSI_BUY_MAX": 42.0, "RSI_SELL_MIN": 58.0,
    "H1_EMA_PERIOD": 50, "H1_ADX_MIN": 20.0,
}
WEBHOOK_URL = os.environ.get("DISCORD_FX_WEBHOOK_URL", "").strip()

SCALP_PAIRS: dict[str, tuple[str, float, float, float]] = {
    "USDJPY=X": ("USD/JPY", 0.5, 0.01,   10.0),
    "EURUSD=X": ("EUR/USD", 0.5, 0.0001, 15.0),
    "EURJPY=X": ("EUR/JPY", 0.8, 0.01,   10.0),
}

def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))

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

def fetch_m15_data() -> dict[str, pd.DataFrame]:
    data_map: dict[str, pd.DataFrame] = {}
    for tk in SCALP_PAIRS:
        raw = yf.download(tk, period=CFG["PERIOD_15M"], interval=CFG["INTERVAL_15M"], progress=False)
        if raw is None or raw.empty: continue
        df = raw.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0 if "Close" in df.columns.get_level_values(0) else -1)
        df = df.loc[:, ~df.columns.duplicated()].dropna(subset=["Open", "High", "Low", "Close"])
        if len(df) < 200: continue
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df.index.tz is None else df.index.tz_convert("Asia/Tokyo")

        df["RSI"] = calc_rsi(df["Close"], CFG["RSI_PERIOD"])
        h1 = df.resample("1h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
        h1["H1_EMA"] = h1["Close"].ewm(span=CFG["H1_EMA_PERIOD"], adjust=False).mean()
        h1["H1_EMA_PREV"] = h1["H1_EMA"].shift(1)
        h1["H1_ADX"] = calc_adx(h1, 14)

        h1_shifted = h1[["Close", "H1_EMA", "H1_EMA_PREV", "H1_ADX"]].shift(1)
        h1_aligned = h1_shifted.reindex(df.index, method="ffill")
        df["H1_CLOSE"] = h1_aligned["Close"]
        df["H1_EMA"] = h1_aligned["H1_EMA"]
        df["H1_EMA_PREV"] = h1_aligned["H1_EMA_PREV"]
        df["H1_ADX"] = h1_aligned["H1_ADX"]
        data_map[tk] = df.dropna(subset=["RSI", "H1_EMA_PREV", "H1_ADX"])
    return data_map
# ==============================================================================
# backtest_fx_m15_dayscalp.py [Part 2 / 2]
# シミュレーション実行・ペア別＆総合レポート出力
# ==============================================================================
def run_pair_sim(tk: str, df: pd.DataFrame) -> dict[str, Any]:
    pair_name, spread_pips, pip_size, yen_per_pip_001 = SCALP_PAIRS[tk]
    lot_mult = CFG["LOT_UNIT"] / 0.01
    spread_px = spread_pips * pip_size
    tp_px, sl_px = CFG["TP_PIPS"] * pip_size, CFG["SL_PIPS"] * pip_size
    be_trig_px, be_lock_px = CFG["BE_TRIGGER_PIPS"] * pip_size, CFG["BE_LOCK_PIPS"] * pip_size

    pos: dict[str, Any] | None = None
    trades: list[dict[str, Any]] = []
    eq, peak, max_dd = float(CFG["INITIAL_CAPITAL"]), float(CFG["INITIAL_CAPITAL"]), 0.0

    for i in range(2, len(df)):
        row, prev = df.iloc[i], df.iloc[i - 1]
        ts = df.index[i]
        o_px, h_px, l_px, c_px = row["Open"], row["High"], row["Low"], row["Close"]

        if pos is not None:
            hold = i - pos["entry_idx"]
            side, ep, cur_sl = pos["side"], pos["ep"], pos["sl"]
            if side == "BUY":
                if (l_px - spread_px) <= cur_sl:
                    pnl_pips = (cur_sl - ep) / pip_size
                    reason = "BE" if pos["be_active"] else "SL"
                elif (h_px - spread_px) >= ep + tp_px:
                    pnl_pips, reason = CFG["TP_PIPS"], "TP"
                elif hold >= CFG["MAX_HOLD_BARS"]:
                    pnl_pips, reason = ((c_px - spread_px) - ep) / pip_size, "TIME"
                else:
                    if not pos["be_active"] and (h_px - spread_px) >= ep + be_trig_px:
                        pos["be_active"], pos["sl"] = True, ep + be_lock_px
                    continue
            else:
                if (h_px + spread_px) >= cur_sl:
                    pnl_pips = (ep - cur_sl) / pip_size
                    reason = "BE" if pos["be_active"] else "SL"
                elif (l_px + spread_px) <= ep - tp_px:
                    pnl_pips, reason = CFG["TP_PIPS"], "TP"
                elif hold >= CFG["MAX_HOLD_BARS"]:
                    pnl_pips, reason = (ep - (c_px + spread_px)) / pip_size, "TIME"
                else:
                    if not pos["be_active"] and (l_px + spread_px) <= ep - be_trig_px:
                        pos["be_active"], pos["sl"] = True, ep - be_lock_px
                    continue

            pnl_yen = pnl_pips * yen_per_pip_001 * lot_mult
            eq += pnl_yen
            peak = max(peak, eq)
            max_dd = min(max_dd, eq - peak)
            trades.append({"pnl": pnl_yen, "pips": pnl_pips, "reason": reason})
            pos = None
            continue

        hr = ts.hour
        in_session = (16 <= hr <= 23) or (hr == 0)
        if not in_session or row["H1_ADX"] < CFG["H1_ADX_MIN"]: continue

        up_trend = (row["H1_CLOSE"] > row["H1_EMA"]) and (row["H1_EMA"] > row["H1_EMA_PREV"])
        dn_trend = (row["H1_CLOSE"] < row["H1_EMA"]) and (row["H1_EMA"] < row["H1_EMA_PREV"])

        if up_trend and prev["RSI"] <= CFG["RSI_BUY_MAX"] and prev["Close"] > prev["Open"]:
            ep = o_px + spread_px
            pos = {"side": "BUY", "ep": ep, "sl": ep - sl_px, "entry_idx": i, "be_active": False}
        elif dn_trend and prev["RSI"] >= CFG["RSI_SELL_MIN"] and prev["Close"] < prev["Open"]:
            ep = o_px - spread_px
            pos = {"side": "SELL", "ep": ep, "sl": ep + sl_px, "entry_idx": i, "be_active": False}

    wins = [t["pnl"] for t in trades if t["pnl"] > 0]
    losses = [t["pnl"] for t in trades if t["pnl"] < 0]
    pf = (sum(wins) / abs(sum(losses))) if losses else 99.9
    wr = (len(wins) / len(trades) * 100.0) if trades else 0.0
    return {"pair": pair_name, "cnt": len(trades), "wr": wr, "pf": pf, "dd": max_dd, "net": eq - CFG["INITIAL_CAPITAL"]}

def main() -> None:
    print("FX M15 デイスキャルピング検証（直近60日・0.10lot固定）：データ取得中...")
    dmap = fetch_m15_data()
    lines = ["⚡ **FX 15分足デイスキャルピング検証（直近60日｜0.10lot単発）**"]
    tot_net, tot_cnt = 0.0, 0
    for tk in SCALP_PAIRS:
        if tk not in dmap: continue
        r = run_pair_sim(tk, dmap[tk])
        tot_net += r["net"]
        tot_cnt += r["cnt"]
        lines.append(f"・**{r['pair']}**：{r['cnt']}回 | 勝率 {r['wr']:.1f}% | PF **{r['pf']:.2f}** | 最大DD {r['dd']:,.0f}円 | 純益 **{r['net']:+,.0f}円**")
    lines.append(f"\n📌 **3ペア合計**：{tot_cnt}回 | 60日純益 **`{tot_net:+,.0f}円`**")
    report = "\n".join(lines)
    print(report)
    if WEBHOOK_URL: requests.post(WEBHOOK_URL, json={"content": report[:1950]}, timeout=20)

if __name__ == "__main__":
    main()
