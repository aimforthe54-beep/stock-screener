import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PAIRS = ["USDJPY=X", "EURJPY=X", "GBPJPY=X", "EURUSD=X", "AUDUSD=X"]

def get_pip(t):
    return 0.01 if "JPY" in t else 0.0001

def fetch_and_prep(ticker):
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
    df["don_hi"] = h.rolling(40).max().shift(1)
    df["don_lo"] = l.rolling(40).min().shift(1)

    ma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    df["bb_up"] = ma20 + 2.0 * std20
    df["bb_dn"] = ma20 - 2.0 * std20

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))
    return df.dropna()

def sim_fixed_rr(df, pip, spread, signals, sl_mult, tp_mult):
    gp, gl, wins, losses, max_dd, eq = 0.0, 0.0, 0, 0, 0.0, 0.0
    pos = None

    for i in range(1, len(df)):
        row = df.iloc[i]
        h, l = row["High"], row["Low"]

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

        if pos is None and signals[i] != 0:
            atr = row["atr"]
            if signals[i] == 1:
                ent = row["Close"] + spread * pip
                pos = {"side": "BUY", "entry": ent, "sl": ent - atr * sl_mult, "tp": ent + atr * tp_mult}
            else:
                ent = row["Close"]
                pos = {"side": "SELL", "entry": ent, "sl": ent + atr * sl_mult, "tp": ent - atr * tp_mult}

    tot = wins + losses
    wr = (wins / tot * 100) if tot > 0 else 0.0
    pf = (gp / gl) if gl > 0 else 99.9
    return {"純pips": gp - gl, "PF": pf, "勝率": wr, "回数": tot, "最大DDpips": max_dd}
def run_donchian(df, pip, spread):
    sig = np.zeros(len(df))
    for i in range(1, len(df)):
        hr = df.index[i].hour
        if 6 <= hr <= 8:
            continue
        if df["Close"].iloc[i] > df["don_hi"].iloc[i] and df["Close"].iloc[i] > df["ema200"].iloc[i]:
            sig[i] = 1
        elif df["Close"].iloc[i] < df["don_lo"].iloc[i] and df["Close"].iloc[i] < df["ema200"].iloc[i]:
            sig[i] = -1
    return sim_fixed_rr(df, pip, spread, sig, sl_mult=2.0, tp_mult=4.0)

def run_trend_pullback(df, pip, spread):
    sig = np.zeros(len(df))
    for i in range(1, len(df)):
        hr = df.index[i].hour
        if 6 <= hr <= 8:
            continue
        c, ema = df["Close"].iloc[i], df["ema200"].iloc[i]
        # 上昇トレンド中の押し目反転（前足BB下限タッチ＆RSI35以下 -> 当足陽線）
        if c > ema and df["Low"].iloc[i-1] <= df["bb_dn"].iloc[i-1] and df["rsi"].iloc[i-1] <= 35:
            if c > df["Open"].iloc[i]:
                sig[i] = 1
        # 下降トレンド中の戻り売り反転（前足BB上限タッチ＆RSI65以上 -> 当足陰線）
        elif c < ema and df["High"].iloc[i-1] >= df["bb_up"].iloc[i-1] and df["rsi"].iloc[i-1] >= 65:
            if c < df["Open"].iloc[i]:
                sig[i] = -1
    return sim_fixed_rr(df, pip, spread, sig, sl_mult=1.5, tp_mult=2.5)

def run_nakane_anomaly(df, pip, spread):
    gp, gl, wins, losses, max_dd, eq = 0.0, 0.0, 0, 0, 0.0, 0.0
    pos = None
    for i in range(len(df)):
        ts = df.index[i]
        row = df.iloc[i]
        if pos is not None:
            if (row["Low"] - pos["entry"]) / pip <= -50.0:
                gl += 50.0; losses += 1; eq -= 50.0; pos = None
            elif ts.hour >= 10:
                pnl = (row["Open"] - pos["entry"]) / pip
                if pnl > 0: gp += pnl; wins += 1
                else: gl += abs(pnl); losses += 1
                eq += pnl; pos = None
            if eq < max_dd:
                max_dd = eq

        # ゴトー日(5,10,15,20,25,30) または 金曜 の JST 06:00 に買い
        is_goto = (ts.day % 5 == 0) or (ts.weekday() == 4)
        if pos is None and ts.hour == 6 and is_goto:
            pos = {"entry": row["Open"] + spread * pip}

    tot = wins + losses
    wr = (wins / tot * 100) if tot > 0 else 0.0
    pf = (gp / gl) if gl > 0 else 99.9
    return {"純pips": gp - gl, "PF": pf, "勝率": wr, "回数": tot, "最大DDpips": max_dd}

if __name__ == "__main__":
    print("非ナンピン3大戦略 一括スキャン中（730日・1時間足）...")
    rows = []
    for t in PAIRS:
        df = fetch_and_prep(t)
        if df.empty:
            continue
        pip = get_pip(t)
        sp = 1.2 if "JPY" in t else 1.5
        pair_name = t.replace("=X", "")

        for s_name, fn in [("①ドンチャン順張り", run_donchian), ("②トレンド押し目", run_trend_pullback)]:
            r = fn(df, pip, sp)
            rows.append({"戦略": s_name, "ペア": pair_name, **r})

        if pair_name == "USDJPY":
            r3 = run_nakane_anomaly(df, pip, sp)
            rows.append({"戦略": "③東京仲値ゴトー日", "ペア": pair_name, **r3})

    res_df = pd.DataFrame(rows).sort_values("PF", ascending=False)
    print("\n=== 【非ナンピン・固定SL/TP】チャートの優位性ランキング（730日） ===")
    print(res_df.to_string(index=False, formatters={
        "純pips": "{:+,.1f}pips".format,
        "PF": "{:.2f}".format,
        "勝率": "{:.1f}%".format,
        "最大DDpips": "{:+,.1f}pips".format
    }))
