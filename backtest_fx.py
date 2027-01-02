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
    df["ma_s_slope"] = df["ma_s"].diff(1)
    df["ma_m_slope"] = df["ma_m"].diff(3)

    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    df["macd"] = e12 - e26
    df["macd_hist"] = df["macd"] - df["macd"].ewm(span=9, adjust=False).mean()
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

def sim_tp_mode(df, pip, spread, signals, mode):
    gp, gl, wins, losses, max_dd, eq = 0.0, 0.0, 0, 0, 0.0, 0.0
    pos = None

    for i in range(1, len(df)):
        row, prev = df.iloc[i], df.iloc[i-1]
        h, l, c = row["High"], row["Low"], row["Close"]

        if pos is not None:
            closed, pnl = False, 0.0
            atr0 = pos["atr"]

            if pos["side"] == "BUY":
                if h >= pos["entry"] + atr0 * 1.5:
                    pos["be_active"] = True
                sl_price = pos["entry"] if (mode == "2_BE_CROSS" and pos["be_active"]) else (pos["entry"] - atr0 * 2.5)

                if l <= sl_price:
                    pnl = (sl_price - pos["entry"]) / pip; closed = True
                elif row["ma_s_slope"] <= 0 and h < row["ma_m"]:
                    pnl = (c - pos["entry"]) / pip; closed = True
                elif mode in ["1_MA_CROSS", "2_BE_CROSS"] and row["ma_s"] < row["ma_m"] and c > pos["entry"]:
                    pnl = (c - pos["entry"]) / pip; closed = True
                elif mode == "3_EMA20_BREAK" and c >= pos["entry"] + atr0 * 1.5 and c < row["ma_s"]:
                    pnl = (c - pos["entry"]) / pip; closed = True
                elif mode == "4_MACD_PEAK" and c >= pos["entry"] + atr0 * 1.5 and row["macd_hist"] < prev["macd_hist"]:
                    pnl = (c - pos["entry"]) / pip; closed = True
                elif mode == "5_FIXED_TP" and h >= pos["entry"] + atr0 * 6.25:
                    pnl = (atr0 * 6.25) / pip; closed = True

            else:  # SELL
                if l <= pos["entry"] - atr0 * 1.5:
                    pos["be_active"] = True
                sl_price = pos["entry"] if (mode == "2_BE_CROSS" and pos["be_active"]) else (pos["entry"] + atr0 * 2.5)

                if h >= sl_price:
                    pnl = (pos["entry"] - sl_price) / pip; closed = True
                elif row["ma_s_slope"] >= 0 and l > row["ma_m"]:
                    pnl = (pos["entry"] - c) / pip; closed = True
                elif mode in ["1_MA_CROSS", "2_BE_CROSS"] and row["ma_s"] > row["ma_m"] and c < pos["entry"]:
                    pnl = (pos["entry"] - c) / pip; closed = True
                elif mode == "3_EMA20_BREAK" and c <= pos["entry"] - atr0 * 1.5 and c > row["ma_s"]:
                    pnl = (pos["entry"] - c) / pip; closed = True
                elif mode == "4_MACD_PEAK" and c <= pos["entry"] - atr0 * 1.5 and row["macd_hist"] > prev["macd_hist"]:
                    pnl = (pos["entry"] - c) / pip; closed = True
                elif mode == "5_FIXED_TP" and l <= pos["entry"] - atr0 * 6.25:
                    pnl = (atr0 * 6.25) / pip; closed = True

            if closed:
                if pnl > 0: gp += pnl; wins += 1
                else: gl += abs(pnl); losses += 1
                eq += pnl
                if eq < max_dd: max_dd = eq
                pos = None

        if pos is None and signals[i] != 0:
            ent = (c + spread * pip) if signals[i] == 1 else c
            pos = {"side": "BUY" if signals[i] == 1 else "SELL", "entry": ent, "atr": row["atr"], "be_active": False}

    tot = wins + losses
    pf = (gp / gl) if gl > 0 else 99.9
    return {"純pips": gp - gl, "PF": pf, "勝率": (wins/tot*100) if tot else 0, "回数": tot, "最大DD": max_dd}

if __name__ == "__main__":
    print("5大・利確トリガー 一括比較スキャン中（厳選7ペア合計）...")
    data = {t: fetch_h1(t) for t in PAIRS}
    sigs = {t: get_signals(data[t]) for t in PAIRS if not data[t].empty}

    modes = [
        ("1_MA_CROSS", "①現行：短期/中期MAクロス"),
        ("2_BE_CROSS", "②建値移動＋MAクロス"),
        ("3_EMA20_BREAK", "③短期EMA20実体割れ"),
        ("4_MACD_PEAK", "④MACDヒストグラム反転"),
        ("5_FIXED_TP", "⑤固定RR(1:2.5)指値"),
    ]

    summary = []
    for m_code, m_label in modes:
        tot_pips, tot_gp_proxy, tot_gl_proxy, tot_tr, worst_dd, wr_list = 0.0, 0.0, 0.0, 0, 0.0, []
        for t in PAIRS:
            if data[t].empty: continue
            sp = 1.2 if "JPY" in t else 1.5
            r = sim_tp_mode(data[t], get_pip(t), sp, sigs[t], m_code)
            tot_pips += r["純pips"]
            tot_tr += r["回数"]
            wr_list.append(r["勝率"])
            if r["最大DD"] < worst_dd: worst_dd = r["最大DD"]
            # 概算PF集計
            if r["純pips"] > 0: tot_gp_proxy += r["純pips"]
            else: tot_gl_proxy += abs(r["純pips"])

        summary.append({
            "利確トリガー": m_label,
            "7ペア合計純pips": tot_pips,
            "平均勝率": np.mean(wr_list),
            "総回数": tot_tr,
            "ワーストDD": worst_dd
        })

    df_sum = pd.DataFrame(summary).sort_values("7ペア合計純pips", ascending=False)
    print("\n=== 【5大・利確トリガー 7ペア合計パフォーマンス比較（730日）】 ===")
    print(df_sum.to_string(index=False, formatters={
        "7ペア合計純pips": "{:+,.1f}pips".format,
        "平均勝率": "{:.1f}%".format,
        "ワーストDD": "{:+,.1f}pips".format
    }))

