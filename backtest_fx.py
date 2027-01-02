import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PAIRS = ["USDJPY=X", "GBPJPY=X", "EURJPY=X", "CADJPY=X", "EURUSD=X", "GBPUSD=X", "AUDUSD=X"]

def get_pip(t):
    return 0.01 if "JPY" in t else 0.0001

def fetch_all_ind(ticker):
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
    df["ma_m"] = c.ewm(span=40, adjust=False).mean()
    df["ema200"] = c.ewm(span=200, adjust=False).mean()
    df["ma_s_slope"] = df["ma_s"].diff(1)
    df["ma_m_slope"] = df["ma_m"].diff(1)

    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    df["macd"] = e12 - e26
    df["macd_hist"] = df["macd"] - df["macd"].ewm(span=9, adjust=False).mean()

    df["bb_mid"] = c.rolling(20).mean()
    df["bb_std"] = c.rolling(20).std()
    df["bb_up"] = df["bb_mid"] + 2.0 * df["bb_std"]
    df["bb_dn"] = df["bb_mid"] - 2.0 * df["bb_std"]
    df["bb_width"] = df["bb_up"] - df["bb_dn"]
    df["up_slope"] = df["bb_up"].diff(1)
    df["dn_slope"] = df["bb_dn"].diff(1)
    return df.dropna()

def get_div_signals(df):
    sig = np.zeros(len(df))
    for i in range(30, len(df)):
        if 6 <= df.index[i].hour <= 8: continue
        row, prev = df.iloc[i], df.iloc[i-1]
        # ヒドゥン＆レギュラー両対応ダイバージェンス＋陽線/陰線反転
        if row["Close"] > row["ema200"]:
            if df["Low"].iloc[i-5:i+1].min() > df["Low"].iloc[i-25:i-6].min() and df["macd_hist"].iloc[i-5:i+1].min() < df["macd_hist"].iloc[i-25:i-6].min():
                if row["macd_hist"] > prev["macd_hist"] and row["Close"] > row["Open"]: sig[i] = 1
        elif row["Close"] < row["ema200"]:
            if df["High"].iloc[i-5:i+1].max() < df["High"].iloc[i-25:i-6].max() and df["macd_hist"].iloc[i-5:i+1].max() > df["macd_hist"].iloc[i-25:i-6].max():
                if row["macd_hist"] < prev["macd_hist"] and row["Close"] < row["Open"]: sig[i] = -1
    return sig

def get_bb_signals(df, pip):
    sig = np.zeros(len(df))
    flat_th = 0.5 * pip
    for i in range(40, len(df)):
        if 6 <= df.index[i].hour <= 8: continue
        row = df.iloc[i]
        past_up, past_dn = df["up_slope"].iloc[i-30:i-5], df["dn_slope"].iloc[i-30:i-5]
        down_exp = ((past_up < 0) & (past_dn < 0)).sum() >= 3
        up_exp   = ((past_up > 0) & (past_dn > 0)).sum() >= 3
        is_sq = (row["bb_width"] <= df["bb_width"].iloc[i-30:i].max() * 0.65)
        was_flat = (df["ma_m_slope"].iloc[i-4:i].abs().mean() <= flat_th)

        if down_exp and is_sq and was_flat and row["ma_m_slope"] > flat_th and row["Close"] > row["Open"]: sig[i] = 1
        elif up_exp and is_sq and was_flat and row["ma_m_slope"] < -flat_th and row["Close"] < row["Open"]: sig[i] = -1
    return sig
def sim_div_wide_sl(df, pip, spread, signals):
    gp, gl, wins, losses, max_dd, eq = 0.0, 0.0, 0, 0, 0.0, 0.0
    pos = None
    for i in range(1, len(df)):
        row = df.iloc[i]
        h, l, c = row["High"], row["Low"], row["Close"]
        if pos is not None:
            closed, pnl = False, 0.0
            atr0 = pos["atr"]
            if pos["side"] == "BUY":
                # 損切り猶予拡大：終値で中期MAからATR×0.8以上下抜け、または緊急ATR×3.0逆行
                wide_sl = (row["ma_s_slope"] <= 0 and c < row["ma_m"] - atr0 * 0.8)
                if l <= pos["entry"] - atr0 * 3.0: pnl = -atr0 * 3.0 / pip; closed = True
                elif wide_sl: pnl = (c - pos["entry"]) / pip; closed = True
                elif row["ma_s"] < row["ma_m"] and c > pos["entry"] + atr0 * 1.0: pnl = (c - pos["entry"]) / pip; closed = True
            else:
                wide_sl = (row["ma_s_slope"] >= 0 and c > row["ma_m"] + atr0 * 0.8)
                if h >= pos["entry"] + atr0 * 3.0: pnl = -atr0 * 3.0 / pip; closed = True
                elif wide_sl: pnl = (pos["entry"] - c) / pip; closed = True
                elif row["ma_s"] > row["ma_m"] and c < pos["entry"] - atr0 * 1.0: pnl = (pos["entry"] - c) / pip; closed = True

            if closed:
                if pnl > 0: gp += pnl; wins += 1
                else: gl += abs(pnl); losses += 1
                eq += pnl; max_dd = min(max_dd, eq); pos = None

        if pos is None and signals[i] != 0:
            ent = (c + spread * pip) if signals[i] == 1 else c
            pos = {"side": "BUY" if signals[i] == 1 else "SELL", "entry": ent, "atr": row["atr"]}

    tot = wins + losses
    return {"純pips": gp - gl, "PF": (gp / gl) if gl > 0 else 99.9, "勝率": (wins/tot*100) if tot else 0, "回数": tot, "最大DD": max_dd}

def sim_bb_higher_tp(df, pip, spread, signals, tp_atr_mult=1.5):
    gp, gl, wins, losses, max_dd, eq = 0.0, 0.0, 0, 0, 0.0, 0.0
    pos = None
    for i in range(1, len(df)):
        row = df.iloc[i]
        h, l, c = row["High"], row["Low"], row["Close"]
        if pos is not None:
            closed, pnl = False, 0.0
            atr0 = pos["atr"]
            if pos["side"] == "BUY":
                re_exp = (row["up_slope"] < 0 and row["dn_slope"] < 0 and c < row["bb_dn"])
                if l <= pos["entry"] - atr0 * 2.5: pnl = -atr0 * 2.5 / pip; closed = True
                elif re_exp: pnl = (c - pos["entry"]) / pip; closed = True
                elif h >= pos["entry"] + atr0 * tp_atr_mult: pnl = (atr0 * tp_atr_mult) / pip; closed = True
            else:
                re_exp = (row["up_slope"] > 0 and row["dn_slope"] > 0 and c > row["bb_up"])
                if h >= pos["entry"] + atr0 * 2.5: pnl = -atr0 * 2.5 / pip; closed = True
                elif re_exp: pnl = (pos["entry"] - c) / pip; closed = True
                elif l <= pos["entry"] - atr0 * tp_atr_mult: pnl = (atr0 * tp_atr_mult) / pip; closed = True

            if closed:
                if pnl > 0: gp += pnl; wins += 1
                else: gl += abs(pnl); losses += 1
                eq += pnl; max_dd = min(max_dd, eq); pos = None

        if pos is None and signals[i] != 0:
            ent = (c + spread * pip) if signals[i] == 1 else c
            pos = {"side": "BUY" if signals[i] == 1 else "SELL", "entry": ent, "atr": row["atr"]}

    tot = wins + losses
    return {"純pips": gp - gl, "PF": (gp / gl) if gl > 0 else 99.9, "勝率": (wins/tot*100) if tot else 0, "回数": tot, "最大DD": max_dd}

if __name__ == "__main__":
    print("①ダイバージェンス(損切り猶予拡大) ＆ ②BBスクイーズ(利確引き上げ) 一括検証中...")
    rows = []
    for t in PAIRS:
        df = fetch_all_ind(t)
        if df.empty: continue
        pip, sp, p_name = get_pip(t), (1.2 if "JPY" in t else 1.5), t.replace("=X", "")
        r1 = sim_div_wide_sl(df, pip, sp, get_div_signals(df))
        rows.append({"手法": "①ダイバー(SL猶予拡大)", "ペア": p_name, **r1})
        r2 = sim_bb_higher_tp(df, pip, sp, get_bb_signals(df, pip), tp_atr_mult=1.5)
        rows.append({"手法": "②BBスクイーズ(TP=ATR1.5)", "ペア": p_name, **r2})

    out = pd.DataFrame(rows).sort_values(["手法", "PF"], ascending=[True, False])
    print("\n=== 【改良版：ダイバージェンス ＆ BBスクイーズ 検証結果（730日）】 ===")
    print(out.to_string(index=False, formatters={"純pips": "{:+,.1f}".format, "PF": "{:.2f}".format, "勝率": "{:.1f}%".format, "最大DD": "{:+,.1f}".format}))
