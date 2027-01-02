import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

def fetch_usdjpy():
    df = yf.download("USDJPY=X", period="730d", interval="1h", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df.index.tz is None else df.index.tz_convert("Asia/Tokyo")

    c, h, l, o = df["Close"], df["High"], df["Low"], df["Open"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["ma_s"] = c.ewm(span=20, adjust=False).mean()
    df["ma_m"] = c.ewm(span=50, adjust=False).mean()
    df["ema200"] = c.ewm(span=200, adjust=False).mean()
    df["ma_s_slope"] = df["ma_s"].diff(1)
    df["ma_m_slope"] = df["ma_m"].diff(3)

    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    df["macd"] = e12 - e26
    df["macd_sig"] = df["macd"].ewm(span=9, adjust=False).mean()
    return df.dropna()

def analyze_usdjpy_losses(df):
    pip, sp = 0.01, 1.2
    records = []
    pos = None

    for i in range(30, len(df)):
        row, prev = df.iloc[i], df.iloc[i-1]
        ts = df.index[i]
        h, l, c, o = row["High"], row["Low"], row["Close"], row["Open"]

        if pos is not None:
            closed, pnl = False, 0.0
            if pos["side"] == "BUY":
                if l <= pos["entry"] - pos["atr"] * 2.5:
                    pnl = -pos["atr"] * 2.5 / pip; closed = True
                elif (row["ma_s_slope"] <= 0 and h < row["ma_m"]) or (row["ma_s"] < row["ma_m"] and c > pos["entry"]):
                    pnl = (c - pos["entry"]) / pip; closed = True
            else:
                if h >= pos["entry"] + pos["atr"] * 2.5:
                    pnl = -pos["atr"] * 2.5 / pip; closed = True
                elif (row["ma_s_slope"] >= 0 and l > row["ma_m"]) or (row["ma_s"] > row["ma_m"] and c < pos["entry"]):
                    pnl = (pos["entry"] - c) / pip; closed = True

            if closed:
                pos["pnl"] = pnl
                pos["win"] = 1 if pnl > 0 else 0
                records.append(pos)
                pos = None
            continue

        hr, wd = ts.hour, ts.weekday()
        if (6 <= hr <= 8) or hr == 0 or hr == 16 or hr == 17 or (wd == 4 and hr >= 21):
            continue

        slope = df["ma_m_slope"].iloc[i-20:i]
        prev_mid = (prev["Open"] + prev["Close"]) * 0.5
        atr = row["atr"]
        if atr <= 0:
            continue

        ma_gap_atr = abs(row["ma_s"] - row["ma_m"]) / atr
        prev_range_atr = (prev["High"] - prev["Low"]) / atr
        cur_range_atr = (h - l) / atr

        if row["macd"] > 0 and slope.iloc[0] < 0 and row["ma_m_slope"] > 0:
            if (df["ma_s"].iloc[i-15:i] > df["ma_m"].iloc[i-15:i]).any() and l <= row["ma_m"] and c > o and c > prev_mid:
                pos = {"side": "BUY", "entry": c + sp * pip, "atr": atr, "hr": hr, "wd": wd,
                       "ma_gap": ma_gap_atr, "prev_rng": prev_range_atr, "cur_rng": cur_range_atr,
                       "above_200": 1 if c > row["ema200"] else 0}
        elif row["macd"] < 0 and slope.iloc[0] > 0 and row["ma_m_slope"] < 0:
            if (df["ma_s"].iloc[i-15:i] < df["ma_m"].iloc[i-15:i]).any() and h >= row["ma_m"] and c < o and c < prev_mid:
                pos = {"side": "SELL", "entry": c, "atr": atr, "hr": hr, "wd": wd,
                       "ma_gap": ma_gap_atr, "prev_rng": prev_range_atr, "cur_rng": cur_range_atr,
                       "above_200": 1 if c < row["ema200"] else 0}
    return pd.DataFrame(records)
import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

def fetch_usdjpy():
    df = yf.download("USDJPY=X", period="730d", interval="1h", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df.index.tz is None else df.index.tz_convert("Asia/Tokyo")

    c, h, l, o = df["Close"], df["High"], df["Low"], df["Open"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["ma_s"] = c.ewm(span=20, adjust=False).mean()
    df["ma_m"] = c.ewm(span=50, adjust=False).mean()
    df["ema200"] = c.ewm(span=200, adjust=False).mean()
    df["ma_s_slope"] = df["ma_s"].diff(1)
    df["ma_m_slope"] = df["ma_m"].diff(3)

    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    df["macd"] = e12 - e26
    df["macd_sig"] = df["macd"].ewm(span=9, adjust=False).mean()
    return df.dropna()

def analyze_usdjpy_losses(df):
    pip, sp = 0.01, 1.2
    records = []
    pos = None

    for i in range(30, len(df)):
        row, prev = df.iloc[i], df.iloc[i-1]
        ts = df.index[i]
        h, l, c, o = row["High"], row["Low"], row["Close"], row["Open"]

        if pos is not None:
            closed, pnl = False, 0.0
            if pos["side"] == "BUY":
                if l <= pos["entry"] - pos["atr"] * 2.5:
                    pnl = -pos["atr"] * 2.5 / pip; closed = True
                elif (row["ma_s_slope"] <= 0 and h < row["ma_m"]) or (row["ma_s"] < row["ma_m"] and c > pos["entry"]):
                    pnl = (c - pos["entry"]) / pip; closed = True
            else:
                if h >= pos["entry"] + pos["atr"] * 2.5:
                    pnl = -pos["atr"] * 2.5 / pip; closed = True
                elif (row["ma_s_slope"] >= 0 and l > row["ma_m"]) or (row["ma_s"] > row["ma_m"] and c < pos["entry"]):
                    pnl = (pos["entry"] - c) / pip; closed = True

            if closed:
                pos["pnl"] = pnl
                pos["win"] = 1 if pnl > 0 else 0
                records.append(pos)
                pos = None
            continue

        hr, wd = ts.hour, ts.weekday()
        if (6 <= hr <= 8) or hr == 0 or hr == 16 or hr == 17 or (wd == 4 and hr >= 21):
            continue

        slope = df["ma_m_slope"].iloc[i-20:i]
        prev_mid = (prev["Open"] + prev["Close"]) * 0.5
        atr = row["atr"]
        if atr <= 0:
            continue

        ma_gap_atr = abs(row["ma_s"] - row["ma_m"]) / atr
        prev_range_atr = (prev["High"] - prev["Low"]) / atr
        cur_range_atr = (h - l) / atr

        if row["macd"] > 0 and slope.iloc[0] < 0 and row["ma_m_slope"] > 0:
            if (df["ma_s"].iloc[i-15:i] > df["ma_m"].iloc[i-15:i]).any() and l <= row["ma_m"] and c > o and c > prev_mid:
                pos = {"side": "BUY", "entry": c + sp * pip, "atr": atr, "hr": hr, "wd": wd,
                       "ma_gap": ma_gap_atr, "prev_rng": prev_range_atr, "cur_rng": cur_range_atr,
                       "above_200": 1 if c > row["ema200"] else 0}
        elif row["macd"] < 0 and slope.iloc[0] > 0 and row["ma_m_slope"] < 0:
            if (df["ma_s"].iloc[i-15:i] < df["ma_m"].iloc[i-15:i]).any() and h >= row["ma_m"] and c < o and c < prev_mid:
                pos = {"side": "SELL", "entry": c, "atr": atr, "hr": hr, "wd": wd,
                       "ma_gap": ma_gap_atr, "prev_rng": prev_range_atr, "cur_rng": cur_range_atr,
                       "above_200": 1 if c < row["ema200"] else 0}
    return pd.DataFrame(records)
