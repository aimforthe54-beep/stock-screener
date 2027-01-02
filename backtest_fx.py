import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PAIRS = ["USDJPY=X", "GBPJPY=X", "CADJPY=X", "EURJPY=X", "NZDJPY=X", "USDCAD=X", "GBPUSD=X"]

def get_pip(t):
    return 0.01 if "JPY" in t else 0.0001

def fetch_features(ticker):
    df = yf.download(ticker, period="730d", interval="1h", progress=False)
    if df.empty: return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df.index.tz is None else df.index.tz_convert("Asia/Tokyo")

    c, h, l, o = df["Close"], df["High"], df["Low"], df["Open"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["ma_s"] = c.ewm(span=20, adjust=False).mean()
    df["ma_m"] = c.ewm(span=50, adjust=False).mean()
    df["ma_s_slope"] = df["ma_s"].diff(1)
    df["ma_m_slope"] = df["ma_m"].diff(3)

    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    df["macd"] = e12 - e26
    df["macd_hist"] = df["macd"] - df["macd"].ewm(span=9, adjust=False).mean()

    # RSI(14) & ADX(14)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pdi = 100 * pd.Series(pdm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / df["atr"]
    ndi = 100 * pd.Series(ndm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / df["atr"]
    df["adx"] = (100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)).ewm(alpha=1/14, adjust=False).mean()
    return df.dropna()

def collect_trade_features(df, pip, spread):
    records = []
    pos = None

    for i in range(30, len(df)):
        row = df.iloc[i]
        ts = df.index[i]
        h, l, c, o = row["High"], row["Low"], row["Close"], row["Open"]

        if pos is not None:
            closed, pnl = False, 0.0
            if pos["side"] == "BUY":
                if l <= pos["entry"] - pos["atr"] * 2.5: pnl = -pos["atr"] * 2.5 / pip; closed = True
                elif (row["ma_s_slope"] <= 0 and h < row["ma_m"]) or (row["ma_s"] < row["ma_m"] and c > pos["entry"]):
                    pnl = (c - pos["entry"]) / pip; closed = True
            else:
                if h >= pos["entry"] + pos["atr"] * 2.5: pnl = -pos["atr"] * 2.5 / pip; closed = True
                elif (row["ma_s_slope"] >= 0 and l > row["ma_m"]) or (row["ma_s"] > row["ma_m"] and c < pos["entry"]):
                    pnl = (pos["entry"] - c) / pip; closed = True

            if closed:
                pos["pnl"] = pnl
                pos["is_win"] = 1 if pnl > 0 else 0
                records.append(pos)
                pos = None
            continue

        if 6 <= ts.hour <= 8: continue
        slope = df["ma_m_slope"].iloc[i-20:i]
        atr = row["atr"]
        if atr <= 0: continue

        # BUYエントリー特徴量記録
        if row["macd"] > 0 and slope.iloc[0] < 0 and row["ma_m_slope"] > 0:
            if (df["ma_s"].iloc[i-15:i] > df["ma_m"].iloc[i-15:i]).any() and l <= row["ma_m"] and c > o:
                pos = {
                    "side": "BUY", "entry": c + spread * pip, "atr": atr, "hour": ts.hour,
                    "slope_norm": abs(row["ma_m_slope"]) / atr,
                    "pen_atr": (row["ma_m"] - l) / atr,
                    "body_atr": abs(c - o) / atr,
                    "adx": row["adx"], "rsi": row["rsi"],
                    "macd_accel": 1 if row["macd_hist"] > df["macd_hist"].iloc[i-1] else 0
                }
        # SELLエントリー特徴量記録
        elif row["macd"] < 0 and slope.iloc[0] > 0 and row["ma_m_slope"] < 0:
            if (df["ma_s"].iloc[i-15:i] < df["ma_m"].iloc[i-15:i]).any() and h >= row["ma_m"] and c < o:
                pos = {
                    "side": "SELL", "entry": c, "atr": atr, "hour": ts.hour,
                    "slope_norm": abs(row["ma_m_slope"]) / atr,
                    "pen_atr": (h - row["ma_m"]) / atr,
                    "body_atr": abs(c - o) / atr,
                    "adx": row["adx"], "rsi": 100.0 - row["rsi"],
                    "macd_accel": 1 if row["macd_hist"] < df["macd_hist"].iloc[i-1] else 0
                }
    return records

if __name__ == "__main__":
    print("全7ペアの勝ち/負けトレード特徴量を解析中...")
    all_rec = []
    for t in PAIRS:
        df = fetch_features(t)
        if df.empty: continue
        sp = 1.2 if "JPY" in t else 1.5
        all_rec.extend(collect_trade_features(df, get_pip(t), sp))

    rdf = pd.DataFrame(all_rec)
    wins = rdf[rdf["is_win"] == 1]
    loss = rdf[rdf["is_win"] == 0]

    print(f"\n=== 【1】勝ちトレード({len(wins)}回) vs 負けトレード({len(loss)}回) エントリー時平均比較 ===")
    cols = ["slope_norm", "pen_atr", "body_atr", "adx", "rsi", "macd_accel"]
    labels = ["中期MA傾きの強さ(ATR比)", "中期MAへの押し目深さ(ATR比)", "反発足の実体大きさ(ATR比)", "ADX(トレンド強度)", "RSI(順張り余力)", "MACDヒストグラム加速率"]
    for col, lbl in zip(cols, labels):
        print(f"{lbl:26s} | 勝ち平均: {wins[col].mean():6.3f} | 負け平均: {loss[col].mean():6.3f}")

    print("\n=== 【2】時間帯別（JST）勝率・純pipsワースト＆ベスト ===")
    hr_grp = rdf.groupby("hour").agg(回数=("pnl", "count"), 勝率=("is_win", lambda x: x.mean()*100), 純pips=("pnl", "sum"))
    print(hr_grp.sort_values("純pips", ascending=True).head(6).to_string(formatters={"勝率": "{:.1f}%".format, "純pips": "{:+,.1f}".format}))

    print("\n=== 【3】フィルター効果テスト（地雷条件を除外した場合の変化） ===")
    tests = [
        ("フィルターなし（原型）", rdf),
        ("① MACDヒストグラム加速中のみ", rdf[rdf["macd_accel"] == 1]),
        ("② ADX >= 20（レンジ相場除外）", rdf[rdf["adx"] >= 20]),
        ("③ 中期MA傾き強め（slope_norm >= 0.05）", rdf[rdf["slope_norm"] >= 0.05]),
        ("④ 反発足の実体しっかり（body_atr >= 0.4）", rdf[rdf["body_atr"] >= 0.4]),
        ("⑤ 押し目深すぎ除外（pen_atr <= 1.0）", rdf[rdf["pen_atr"] <= 1.0]),
    ]
    for name, sub in tests:
        gp = sub[sub["pnl"] > 0]["pnl"].sum()
        gl = sub[sub["pnl"] < 0]["pnl"].abs().sum()
        pf = gp / gl if gl > 0 else 99.9
        print(f"{name:38s} | 回数:{len(sub):3d}回 | 勝率:{sub['is_win'].mean()*100:5.1f}% | PF:{pf:5.2f} | 純pips:{gp-gl:+8,.1f}")

