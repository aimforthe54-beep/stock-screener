import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PAIRS = ["EURUSD=X", "EURJPY=X", "USDJPY=X", "GBPUSD=X", "AUDUSD=X", "USDCAD=X", "USDCHF=X"]

def get_pip(t):
    return 0.01 if "JPY" in t else 0.0001

def fetch_prep(ticker):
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
    df["ema200"] = c.ewm(span=200, adjust=False).mean()
    df["ema800"] = c.ewm(span=800, adjust=False).mean()  # 4時間足EMA200相当

    ma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    df["bb_up"] = ma20 + 2.0 * std20
    df["bb_dn"] = ma20 - 2.0 * std20

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))
    return df.dropna()

def backtest_pullback(df, pip, spread, use_mtf=True, eu_ny_only=True, sl_m=1.5, tp_m=3.0):
    gp, gl, wins, losses, max_dd, eq = 0.0, 0.0, 0, 0, 0.0, 0.0
    pos = None

    for i in range(1, len(df)):
        row, prev = df.iloc[i], df.iloc[i - 1]
        hr = df.index[i].hour
        h, l, c = row["High"], row["Low"], row["Close"]

        if pos is not None:
            if pos["side"] == "BUY":
                if l <= pos["sl"]:
                    pnl = (pos["sl"] - pos["entry"]) / pip
                    gl += abs(pnl); losses += 1; eq += pnl; pos = None
                elif h >= pos["tp"]:
                    pnl = (pos["tp"] - pos["entry"]) / pip
                    gp += pnl; wins += 1; eq += pnl; pos = None
            else:
                if h >= pos["sl"]:
                    pnl = (pos["entry"] - pos["sl"]) / pip
                    gl += abs(pnl); losses += 1; eq += pnl; pos = None
                elif l <= pos["tp"]:
                    pnl = (pos["entry"] - pos["tp"]) / pip
                    gp += pnl; wins += 1; eq += pnl; pos = None
            if eq < max_dd:
                max_dd = eq

        if pos is not None:
            continue
        if eu_ny_only and not (16 <= hr <= 23):
            continue
        if 6 <= hr <= 8:
            continue

        up_trend = (c > row["ema200"]) and (not use_mtf or (c > row["ema800"] and row["ema200"] > row["ema800"]))
        dn_trend = (c < row["ema200"]) and (not use_mtf or (c < row["ema800"] and row["ema200"] < row["ema800"]))

        if up_trend and prev["Low"] <= prev["bb_dn"] and prev["rsi"] <= 35 and c > row["Open"]:
            ent = c + spread * pip
            pos = {"side": "BUY", "entry": ent, "sl": ent - row["atr"] * sl_m, "tp": ent + row["atr"] * tp_m}
        elif dn_trend and prev["High"] >= prev["bb_up"] and prev["rsi"] >= 65 and c < row["Open"]:
            ent = c
            pos = {"side": "SELL", "entry": ent, "sl": ent + row["atr"] * sl_m, "tp": ent - row["atr"] * tp_m}

    tot = wins + losses
    wr = (wins / tot * 100) if tot > 0 else 0.0
    pf = (gp / gl) if gl > 0 else 99.9
    return {"純pips": gp - gl, "PF": pf, "勝率": wr, "回数": tot, "最大DDpips": max_dd}

if __name__ == "__main__":
    print("上位足順張り＋BB/RSI押し目戦略 最適化スキャン中...")
    data = {t: fetch_prep(t) for t in PAIRS}

    configs = [
        ("A_原型(H1のみ・全時間・1:1.67)", False, False, 1.5, 2.5),
        ("B_上位足MTF追加(H4合致)", True, False, 1.5, 2.5),
        ("C_欧州NY時間限定(16-23時)", False, True, 1.5, 2.5),
        ("D_MTF＋欧州NY限定(1:1.67)", True, True, 1.5, 2.5),
        ("E_MTF＋欧州NY限定(1:2.0損小利大)", True, True, 1.5, 3.0),
    ]

    for cfg_name, mtf, euny, sl_m, tp_m in configs:
        print(f"\n--- {cfg_name} ---")
        rows = []
        for t in PAIRS:
            if data[t].empty:
                continue
            sp = 1.2 if "JPY" in t else 1.5
            r = backtest_pullback(data[t], get_pip(t), sp, mtf, euny, sl_m, tp_m)
            rows.append({"ペア": t.replace("=X", ""), **r})
        df_r = pd.DataFrame(rows).sort_values("PF", ascending=False)
        print(df_r.to_string(index=False, formatters={
            "純pips": "{:+,.1f}pips".format,
            "PF": "{:.2f}".format,
            "勝率": "{:.1f}%".format,
            "最大DDpips": "{:+,.1f}pips".format
        }))
