import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PAIRS = ["USDJPY=X", "GBPJPY=X", "CADJPY=X", "EURJPY=X", "NZDJPY=X", "USDCAD=X", "GBPUSD=X"]

def get_pip(t):
    return 0.01 if "JPY" in t else 0.0001

def fetch_h1(ticker):
    df = yf.download(ticker, period="730d", interval="1h", progress=False)
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df.index.tz is None else df.index.tz_convert("Asia/Tokyo")

    c, h, l = df["Close"], df["High"], df["Low"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["ma_s"] = c.ewm(span=20, adjust=False).mean()
    df["ma_m"] = c.ewm(span=50, adjust=False).mean()
    df["ema200"] = c.ewm(span=200, adjust=False).mean()
    df["ma_s_slope"] = df["ma_s"].diff(1)
    df["ma_m_slope"] = df["ma_m"].diff(3)

    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    df["macd"] = e12 - e26
    return df.dropna()

def get_signals(df, use_ema200=True):
    sig = np.zeros(len(df))
    for i in range(30, len(df)):
        hr = df.index[i].hour
        if 6 <= hr <= 8:
            continue
        row = df.iloc[i]
        slope = df["ma_m_slope"].iloc[i-20:i]

        if row["macd"] > 0 and slope.iloc[0] < 0 and row["ma_m_slope"] > 0:
            if not use_ema200 or row["Close"] > row["ema200"]:
                if (df["ma_s"].iloc[i-15:i] > df["ma_m"].iloc[i-15:i]).any():
                    if row["Low"] <= row["ma_m"] and row["Close"] > row["Open"]:
                        sig[i] = 1
        elif row["macd"] < 0 and slope.iloc[0] > 0 and row["ma_m_slope"] < 0:
            if not use_ema200 or row["Close"] < row["ema200"]:
                if (df["ma_s"].iloc[i-15:i] < df["ma_m"].iloc[i-15:i]).any():
                    if row["High"] >= row["ma_m"] and row["Close"] < row["Open"]:
                        sig[i] = -1
    return sig
def sim_high_winrate(df, pip, spread, signals, sl_buf_atr=0.5, half_tp_atr=1.5):
    gp, gl, wins, losses, max_dd, eq = 0.0, 0.0, 0, 0, 0.0, 0.0
    pos = None
    trades = []

    for i in range(1, len(df)):
        row = df.iloc[i]
        ts = df.index[i]
        h, l, c = row["High"], row["Low"], row["Close"]

        if pos is not None:
            atr0 = pos["atr"]
            buf = atr0 * sl_buf_atr
            closed, tot_pnl = False, 0.0

            if pos["side"] == "BUY":
                if not pos["half_done"] and h >= pos["entry"] + atr0 * half_tp_atr:
                    pos["half_done"] = True
                    pos["half_pnl"] = (atr0 * half_tp_atr) / pip * 0.5

                sl_p = pos["entry"] if pos["half_done"] else (pos["entry"] - atr0 * 2.5)
                if l <= sl_p:
                    tot_pnl = pos["half_pnl"] + (sl_p - pos["entry"]) / pip * (0.5 if pos["half_done"] else 1.0)
                    closed = True
                elif (not pos["half_done"] and row["ma_s_slope"] <= 0 and h < row["ma_m"] - buf) or (row["ma_s"] < row["ma_m"] and c > pos["entry"]):
                    tot_pnl = pos["half_pnl"] + (c - pos["entry"]) / pip * (0.5 if pos["half_done"] else 1.0)
                    closed = True

            else:
                if not pos["half_done"] and l <= pos["entry"] - atr0 * half_tp_atr:
                    pos["half_done"] = True
                    pos["half_pnl"] = (atr0 * half_tp_atr) / pip * 0.5

                sl_p = pos["entry"] if pos["half_done"] else (pos["entry"] + atr0 * 2.5)
                if h >= sl_p:
                    tot_pnl = pos["half_pnl"] + (pos["entry"] - sl_p) / pip * (0.5 if pos["half_done"] else 1.0)
                    closed = True
                elif (not pos["half_done"] and row["ma_s_slope"] >= 0 and l > row["ma_m"] + buf) or (row["ma_s"] > row["ma_m"] and c < pos["entry"]):
                    tot_pnl = pos["half_pnl"] + (pos["entry"] - c) / pip * (0.5 if pos["half_done"] else 1.0)
                    closed = True

            if closed:
                if tot_pnl > 0: gp += tot_pnl; wins += 1
                else: gl += abs(tot_pnl); losses += 1
                eq += tot_pnl
                if eq < max_dd: max_dd = eq
                trades.append({"time": ts, "pnl_pips": tot_pnl, "sl_pips": (atr0 * 2.5) / pip})
                pos = None

        if pos is None and signals[i] != 0:
            ent = (c + spread * pip) if signals[i] == 1 else c
            pos = {"side": "BUY" if signals[i] == 1 else "SELL", "entry": ent, "atr": row["atr"], "half_done": False, "half_pnl": 0.0}

    tot = wins + losses
    pf = (gp / gl) if gl > 0 else 99.9
    return {"純pips": gp - gl, "PF": pf, "勝率": (wins/tot*100) if tot else 0, "回数": tot, "最大DD": max_dd}, trades

if __name__ == "__main__":
    print("勝率改善版（EMA200順張り＋SL猶予ATR0.5＋半分利確）スキャン中...")
    rows, all_tr = [], {}
    for t in PAIRS:
        df = fetch_h1(t)
        if df.empty: continue
        sp = 1.2 if "JPY" in t else 1.5
        r, tr = sim_high_winrate(df, get_pip(t), sp, get_signals(df, use_ema200=True))
        p_name = t.replace("=X", "")
        rows.append({"ペア": p_name, **r})
        all_tr[p_name] = tr

    out = pd.DataFrame(rows).sort_values("PF", ascending=False)
    print("\n=== 【勝率改善版：7ペア成績（730日）】 ===")
    print(out.to_string(index=False, formatters={"純pips": "{:+,.1f}".format, "PF": "{:.2f}".format, "勝率": "{:.1f}%".format, "最大DD": "{:+,.1f}".format}))

    good = out[out["PF"] >= 1.20]["ペア"].tolist()
    merged = sorted([tr for p in good for tr in all_tr[p]], key=lambda x: x["time"])
    cap, peak, max_dd_pct = 500000.0, 500000.0, 0.0
    for tr in merged:
        lot = min(max(round(((cap * 0.03) / (tr["sl_pips"] * 1000.0)), 2), 0.01), 15.0)
        cap += tr["pnl_pips"] * (lot / 0.01) * 10.0
        if cap > peak: peak = cap
        dd = (cap - peak) / peak * 100
        if dd < max_dd_pct: max_dd_pct = dd
    print(f"\n【採用ペア({len(good)}ペア: {', '.join(good)}) | リスク3.0%複利（初期50万）】")
    print(f"総回数: {len(merged)}回 | 最終資産: {cap:,.0f}円（純益 {cap-500000:+,.0f}円） | 最大DD: {max_dd_pct:.1f}%")
