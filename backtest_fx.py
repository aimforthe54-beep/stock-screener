import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PAIRS = ["USDJPY=X", "GBPJPY=X", "EURJPY=X"]
TIMEFRAMES = [("15m", "60d"), ("30m", "60d"), ("1h", "730d")]

def get_pip(t):
    return 0.01 if "JPY" in t else 0.0001

def fetch_tf(ticker, interval, period):
    df = yf.download(ticker, period=period, interval=interval, progress=False)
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
    df["ma_s_slope"] = df["ma_s"].diff(1)
    df["ma_m_slope"] = df["ma_m"].diff(3)

    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    df["macd"] = e12 - e26
    return df.dropna()

def get_signals(df):
    sig = np.zeros(len(df))
    for i in range(30, len(df)):
        hr = df.index[i].hour
        if 6 <= hr <= 8:
            continue
        row = df.iloc[i]
        slope = df["ma_m_slope"].iloc[i-20:i]

        if row["macd"] > 0 and slope.iloc[0] < 0 and row["ma_m_slope"] > 0:
            if (df["ma_s"].iloc[i-15:i] > df["ma_m"].iloc[i-15:i]).any():
                if row["Low"] <= row["ma_m"] and row["Close"] > row["Open"]:
                    sig[i] = 1
        elif row["macd"] < 0 and slope.iloc[0] > 0 and row["ma_m_slope"] < 0:
            if (df["ma_s"].iloc[i-15:i] < df["ma_m"].iloc[i-15:i]).any():
                if row["High"] >= row["ma_m"] and row["Close"] < row["Open"]:
                    sig[i] = -1
    return sig
def run_sim(df, pip, spread, signals):
    b_gp, b_gl, b_w, b_l = 0.0, 0.0, 0, 0
    s_gp, s_gl, s_w, s_l = 0.0, 0.0, 0, 0
    max_dd, eq = 0.0, 0.0
    pos = None

    for i in range(1, len(df)):
        row = df.iloc[i]
        h, l, c = row["High"], row["Low"], row["Close"]

        if pos is not None:
            closed, pnl = False, 0.0
            if pos["side"] == "BUY":
                if l <= pos["entry"] - pos["atr"] * 2.5:
                    pnl = -pos["atr"] * 2.5 / pip; closed = True
                elif (row["ma_s_slope"] <= 0 and h < row["ma_m"]) or (row["ma_s"] < row["ma_m"] and c > pos["entry"]):
                    pnl = (c - pos["entry"]) / pip; closed = True
                if closed:
                    if pnl > 0: b_gp += pnl; b_w += 1
                    else: b_gl += abs(pnl); b_l += 1
            else:
                if h >= pos["entry"] + pos["atr"] * 2.5:
                    pnl = -pos["atr"] * 2.5 / pip; closed = True
                elif (row["ma_s_slope"] >= 0 and l > row["ma_m"]) or (row["ma_s"] > row["ma_m"] and c < pos["entry"]):
                    pnl = (pos["entry"] - c) / pip; closed = True
                if closed:
                    if pnl > 0: s_gp += pnl; s_w += 1
                    else: s_gl += abs(pnl); s_l += 1

            if closed:
                eq += pnl
                if eq < max_dd: max_dd = eq
                pos = None

        if pos is None and signals[i] != 0:
            ent = (c + spread * pip) if signals[i] == 1 else c
            pos = {"side": "BUY" if signals[i] == 1 else "SELL", "entry": ent, "atr": row["atr"]}

    gp, gl = b_gp + s_gp, b_gl + s_gl
    tot = b_w + b_l + s_w + s_l
    pf = (gp / gl) if gl > 0 else 99.9
    b_net, s_net = b_gp - b_gl, s_gp - s_gl
    return {"純pips": gp - gl, "PF": pf, "回数": tot, "BUY純pips": b_net, "SELL純pips": s_net, "最大DD": max_dd}

if __name__ == "__main__":
    print("時間足別（15m / 30m / 1h）＆ BUY/SELL分解 スキャン中...")
    rows = []
    for tf, per in TIMEFRAMES:
        for t in PAIRS:
            df = fetch_tf(t, tf, per)
            if df.empty:
                continue
            r = run_sim(df, get_pip(t), 1.2, get_signals(df))
            rows.append({"時間足": f"{tf}({per})", "ペア": t.replace("=X", ""), **r})

    out = pd.DataFrame(rows)
    print("\n=== 【時間足比較 ＆ BUY/SELL内訳】 ===")
    print(out.to_string(index=False, formatters={
        "純pips": "{:+,.1f}".format,
        "PF": "{:.2f}".format,
        "BUY純pips": "{:+,.1f}".format,
        "SELL純pips": "{:+,.1f}".format,
        "最大DD": "{:+,.1f}".format
    }))
