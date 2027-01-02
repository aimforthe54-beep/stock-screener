import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PAIRS = [
    "USDJPY=X", "GBPJPY=X", "EURJPY=X", "CADJPY=X", "CHFJPY=X", "AUDJPY=X", "NZDJPY=X",
    "EURUSD=X", "GBPUSD=X", "AUDUSD=X", "USDCAD=X", "USDCHF=X", "EURGBP=X"
]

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
def run_pair(df, pip, spread, signals):
    gp, gl, wins, losses, max_dd, eq = 0.0, 0.0, 0, 0, 0.0, 0.0
    pos = None
    trades = []

    for i in range(1, len(df)):
        row = df.iloc[i]
        ts = df.index[i]
        h, l, c = row["High"], row["Low"], row["Close"]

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
                if pnl > 0: gp += pnl; wins += 1
                else: gl += abs(pnl); losses += 1
                eq += pnl
                if eq < max_dd: max_dd = eq
                trades.append({"time": ts, "pnl_pips": pnl, "sl_pips": (pos["atr"] * 2.5) / pip})
                pos = None

        if pos is None and signals[i] != 0:
            ent = (c + spread * pip) if signals[i] == 1 else c
            pos = {"side": "BUY" if signals[i] == 1 else "SELL", "entry": ent, "atr": row["atr"]}

    tot = wins + losses
    pf = (gp / gl) if gl > 0 else 99.9
    return {"純pips": gp - gl, "PF": pf, "勝率": (wins/tot*100) if tot else 0, "回数": tot, "最大DD": max_dd}, trades

if __name__ == "__main__":
    print("全13ペア 1時間足スキャン ＆ 複数ペア複利シミュレーション中...")
    rows, all_trades = [], {}
    for t in PAIRS:
        df = fetch_h1(t)
        if df.empty:
            continue
        sp = 1.2 if "JPY" in t else 1.5
        res, tr = run_pair(df, get_pip(t), sp, get_signals(df))
        p_name = t.replace("=X", "")
        rows.append({"ペア": p_name, **res})
        all_trades[p_name] = tr

    out = pd.DataFrame(rows).sort_values("PF", ascending=False)
    print("\n=== 【全13ペア 1時間足 期待値ランキング（730日）】 ===")
    print(out.to_string(index=False, formatters={"純pips": "{:+,.1f}".format, "PF": "{:.2f}".format, "勝率": "{:.1f}%".format, "最大DD": "{:+,.1f}".format}))

    for risk_pct in [2.0, 3.0, 5.0]:
        good_pairs = out[out["PF"] >= 1.20]["ペア"].tolist()
        merged = sorted([tr for p in good_pairs for tr in all_trades[p]], key=lambda x: x["time"])
        cap, peak, max_dd_pct = 500000.0, 500000.0, 0.0
        for tr in merged:
            risk_yen = cap * (risk_pct / 100.0)
            lot = min(max(round((risk_yen / (tr["sl_pips"] * 1000.0)), 2), 0.01), 15.0)
            cap += tr["pnl_pips"] * (lot / 0.01) * 10.0
            if cap > peak: peak = cap
            dd = (cap - peak) / peak * 100
            if dd < max_dd_pct: max_dd_pct = dd

        print(f"\n【採用ペア({len(good_pairs)}ペア: {', '.join(good_pairs)}) | リスク{risk_pct}%複利（初期50万）】")
        print(f"総回数: {len(merged)}回 | 最終資産: {cap:,.0f}円（純益 {cap-500000:+,.0f}円） | 最大DD: {max_dd_pct:.1f}%")
