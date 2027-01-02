import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PAIRS = ["USDJPY=X", "EURJPY=X", "EURUSD=X", "GBPUSD=X", "AUDUSD=X", "GBPJPY=X"]

def get_pip(t):
    return 0.01 if "JPY" in t else 0.0001

def fetch_data(ticker):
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

    # 短期MA(20) / 中期MA(50)
    df["ma_s"] = c.ewm(span=20, adjust=False).mean()
    df["ma_m"] = c.ewm(span=50, adjust=False).mean()
    df["ma_s_slope"] = df["ma_s"].diff(1)
    df["ma_m_slope"] = df["ma_m"].diff(3)

    # MACD (12, 26, 9)
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    df["macd"] = e12 - e26
    return df.dropna()

def generate_signals(df):
    sig = np.zeros(len(df))
    for i in range(30, len(df)):
        hr = df.index[i].hour
        if 6 <= hr <= 8:
            continue

        row = df.iloc[i]
        recent_slope = df["ma_m_slope"].iloc[i-20:i]

        # 買い：MACDプラス ＋ 中期MA傾きマイナス->プラス転換 ＋ GC後にヒゲ/DCが中期MAを下回る
        slope_pos = (recent_slope.iloc[0] < 0) and (row["ma_m_slope"] > 0)
        gc_done = (df["ma_s"].iloc[i-15:i] > df["ma_m"].iloc[i-15:i]).any()
        if row["macd"] > 0 and slope_pos and gc_done:
            if row["Low"] <= row["ma_m"] and row["Close"] > row["Open"]:
                sig[i] = 1

        # 売り（対称）：MACDマイナス ＋ 中期MA傾きプラス->マイナス転換 ＋ DC後にヒゲ/GCが中期MAを上回る
        slope_neg = (recent_slope.iloc[0] > 0) and (row["ma_m_slope"] < 0)
        dc_done = (df["ma_s"].iloc[i-15:i] < df["ma_m"].iloc[i-15:i]).any()
        if row["macd"] < 0 and slope_neg and dc_done:
            if row["High"] >= row["ma_m"] and row["Close"] < row["Open"]:
                sig[i] = -1
    return sig
def run_backtest(df, pip, spread, signals, tp_mode="FIXED_ATR", tp_mult=2.5):
    gp, gl, wins, losses, max_dd, eq = 0.0, 0.0, 0, 0, 0.0, 0.0
    pos = None

    for i in range(1, len(df)):
        row = df.iloc[i]
        h, l, c = row["High"], row["Low"], row["Close"]

        if pos is not None:
            closed = False
            pnl = 0.0

            if pos["side"] == "BUY":
                # 1. ご提示のロスカット：短期MAが上向かず(slope<=0) かつ 上ヒゲ(High)が中期MAを下回る
                user_sl = (row["ma_s_slope"] <= 0) and (h < row["ma_m"])
                # 緊急安全ストップ（ATR×2.5逆行時は強制カット）
                hard_sl = (l <= pos["entry"] - pos["atr"] * 2.5)

                if hard_sl:
                    pnl = -pos["atr"] * 2.5 / pip
                    closed = True
                elif user_sl:
                    pnl = (c - pos["entry"]) / pip
                    closed = True
                elif tp_mode == "FIXED_ATR" and h >= pos["tp"]:
                    pnl = (pos["tp"] - pos["entry"]) / pip
                    closed = True
                elif tp_mode == "MA_DC" and row["ma_s"] < row["ma_m"] and c > pos["entry"]:
                    pnl = (c - pos["entry"]) / pip
                    closed = True

            else:  # SELL（対称ロジック）
                user_sl = (row["ma_s_slope"] >= 0) and (l > row["ma_m"])
                hard_sl = (h >= pos["entry"] + pos["atr"] * 2.5)

                if hard_sl:
                    pnl = -pos["atr"] * 2.5 / pip
                    closed = True
                elif user_sl:
                    pnl = (pos["entry"] - c) / pip
                    closed = True
                elif tp_mode == "FIXED_ATR" and l <= pos["tp"]:
                    pnl = (pos["entry"] - pos["tp"]) / pip
                    closed = True
                elif tp_mode == "MA_DC" and row["ma_s"] > row["ma_m"] and c < pos["entry"]:
                    pnl = (pos["entry"] - c) / pip
                    closed = True

            if closed:
                if pnl > 0:
                    gp += pnl; wins += 1
                else:
                    gl += abs(pnl); losses += 1
                eq += pnl
                if eq < max_dd:
                    max_dd = eq
                pos = None

        if pos is None and signals[i] != 0:
            atr = row["atr"]
            if signals[i] == 1:
                ent = c + spread * pip
                pos = {"side": "BUY", "entry": ent, "atr": atr, "tp": ent + atr * tp_mult}
            else:
                ent = c
                pos = {"side": "SELL", "entry": ent, "atr": atr, "tp": ent - atr * tp_mult}

    tot = wins + losses
    wr = (wins / tot * 100) if tot > 0 else 0.0
    pf = (gp / gl) if gl > 0 else 99.9
    return {"純pips": gp - gl, "PF": pf, "勝率": wr, "回数": tot, "最大DDpips": max_dd}

if __name__ == "__main__":
    print("ご提示ロジック（MA+MACD押し目＋動的ロスカット）検証中...")
    rows = []
    for t in PAIRS:
        df = fetch_data(t)
        if df.empty:
            continue
        pip = get_pip(t)
        sp = 1.2 if "JPY" in t else 1.5
        p_name = t.replace("=X", "")
        sig = generate_signals(df)

        r1 = run_backtest(df, pip, sp, sig, tp_mode="FIXED_ATR", tp_mult=2.5)
        rows.append({"利確型": "①ATR×2.5固定利確", "ペア": p_name, **r1})

        r2 = run_backtest(df, pip, sp, sig, tp_mode="MA_DC")
        rows.append({"利確型": "②短期/中期MAクロス利確", "ペア": p_name, **r2})

    out = pd.DataFrame(rows).sort_values("PF", ascending=False)
    print("\n=== 【ご提示ロジック：エントリー＆動的ロスカット検証結果（730日）】 ===")
    print(out.to_string(index=False, formatters={
        "純pips": "{:+,.1f}pips".format,
        "PF": "{:.2f}".format,
        "勝率": "{:.1f}%".format,
        "最大DDpips": "{:+,.1f}pips".format
    }))
