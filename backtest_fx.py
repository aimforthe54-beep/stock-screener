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
import pandas as pd
from bt_v6_part1 import fetch_usdjpy, analyze_usdjpy_losses

def eval_sub(sub, name, show_streak=False):
    if len(sub) == 0:
        return
    gp = sub[sub["pnl"] > 0]["pnl"].sum()
    gl = sub[sub["pnl"] < 0]["pnl"].abs().sum()
    pf = gp / gl if gl > 0 else 99.9
    wr = sub["win"].mean() * 100
    if show_streak:
        is_loss = (sub["win"] == 0).astype(int)
        max_lose = is_loss.groupby((is_loss != is_loss.shift()).cumsum()).sum().max()
        print(f"{name:40s} | 回数:{len(sub):3d} | 勝率:{wr:5.1f}% | PF:{pf:5.2f} | 純pips:{gp-gl:+8,.1f} | 最大連敗:{int(max_lose)}連敗")
    else:
        print(f"{name:38s} | 回数:{len(sub):3d} | 勝率:{wr:5.1f}% | PF:{pf:5.2f} | 純pips:{gp-gl:+8,.1f}")

if __name__ == "__main__":
    print("ドル円（USD/JPY）V6トレードの敗北要因を徹底解剖中...")
    df = fetch_usdjpy()
    rdf = analyze_usdjpy_losses(df)

    print("\n=== 【1】買い(BUY) vs 売り(SELL) の成績差 ===")
    eval_sub(rdf, "全体（V6現行）")
    eval_sub(rdf[rdf["side"] == "BUY"], "買い（BUY）のみ")
    eval_sub(rdf[rdf["side"] == "SELL"], "売り（SELL）のみ")

    print("\n=== 【2】曜日別（0=月〜4=金）成績 ===")
    for wd in range(5):
        eval_sub(rdf[rdf["wd"] == wd], f"曜日 {['月曜','火曜','水曜','木曜','金曜'][wd]}")

    print("\n=== 【3】時間帯別（JST）ワースト時間帯トップ5 ===")
    hr_s = rdf.groupby("hr").agg(回数=("pnl", "count"), 勝率=("win", lambda x: x.mean()*100), 純pips=("pnl", "sum"))
    print(hr_s.sort_values("純pips").head(5).to_string(formatters={"勝率": "{:.1f}%".format, "純pips": "{:+,.1f}".format}))

    print("\n=== 【4】敗北エントリー削除フィルターテスト（単体） ===")
    eval_sub(rdf[rdf["ma_gap"] >= 0.15], "① MA団子除外(EMA20-50乖離>=0.15ATR)")
    eval_sub(rdf[rdf["cur_rng"] <= 1.8], "② 暴騰/暴落足飛びつき除外(値幅<=1.8ATR)")
    eval_sub(rdf[rdf["prev_rng"] <= 1.8], "③ 指標乱高下直後除外(前足値幅<=1.8ATR)")
    eval_sub(rdf[(rdf["side"] == "BUY") | ((rdf["side"] == "SELL") & (rdf["above_200"] == 1))], "④ 売りのみEMA200下限定（買いは自由）")

    print("\n=== 【5】EMA200対称性＆時間帯除外 組み合わせ検証（最大連敗数付き） ===")
    c_buy_200 = (rdf["side"] == "BUY") & (rdf["above_200"] == 1)
    c_sell_200 = (rdf["side"] == "SELL") & (rdf["above_200"] == 1)
    c_sym_200 = rdf["above_200"] == 1
    c_asym_200 = (rdf["side"] == "BUY") | c_sell_200

    eval_sub(rdf, "0. V6 現行（EMA200制限なし）", True)
    eval_sub(rdf[c_buy_200], "1. 買いのみ（EMA200上限定）", True)
    eval_sub(rdf[c_sell_200], "2. 売りのみ（EMA200下限定）", True)
    eval_sub(rdf[c_asym_200], "3. 非対称（買い自由 ＋ 売りEMA200下）", True)
    eval_sub(rdf[c_sym_200], "4. 完全対称（買いEMA200上 ＋ 売りEMA200下）", True)
    eval_sub(rdf[c_sym_200 & (rdf["hr"] != 23)], "5. 完全対称 ＋ JST 23時台除外", True)
    eval_sub(rdf[c_sym_200 & (~rdf["hr"].isin([23, 2]))], "6. 完全対称 ＋ JST 23時・2時台除外", True)
