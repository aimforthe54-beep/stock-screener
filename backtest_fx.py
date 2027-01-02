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
    if df.empty: return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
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
        if 6 <= df.index[i].hour <= 8: continue
        row, slope = df.iloc[i], df["ma_m_slope"].iloc[i-20:i]
        if row["macd"] > 0 and slope.iloc[0] < 0 and row["ma_m_slope"] > 0:
            if (df["ma_s"].iloc[i-15:i] > df["ma_m"].iloc[i-15:i]).any() and row["Low"] <= row["ma_m"] and row["Close"] > row["Open"]:
                sig[i] = 1
        elif row["macd"] < 0 and slope.iloc[0] > 0 and row["ma_m_slope"] < 0:
            if (df["ma_s"].iloc[i-15:i] < df["ma_m"].iloc[i-15:i]).any() and row["High"] >= row["ma_m"] and row["Close"] < row["Open"]:
                sig[i] = -1
    return sig
def run_portfolio_capped(pairs, data, sigs, max_pos=3, risk_pct=3.0):
    common_idx = data[pairs[0]].index
    for t in pairs[1:]: common_idx = common_idx.intersection(data[t].index)

    active = {}
    cap, peak, max_dd_pct, tot_trades = 500000.0, 500000.0, 0.0, 0

    for idx_i, ts in enumerate(common_idx):
        if idx_i < 10: continue

        # 1. 保有中ポジションの決済判定
        for t in list(active.keys()):
            df = data[t]
            row = df.loc[ts]
            pip = get_pip(t)
            pos = active[t]
            h, l, c = row["High"], row["Low"], row["Close"]
            closed, pnl_pips = False, 0.0

            if pos["side"] == "BUY":
                if l <= pos["entry"] - pos["atr"] * 2.5: pnl_pips = -pos["atr"] * 2.5 / pip; closed = True
                elif (row["ma_s_slope"] <= 0 and h < row["ma_m"]) or (row["ma_s"] < row["ma_m"] and c > pos["entry"]):
                    pnl_pips = (c - pos["entry"]) / pip; closed = True
            else:
                if h >= pos["entry"] + pos["atr"] * 2.5: pnl_pips = -pos["atr"] * 2.5 / pip; closed = True
                elif (row["ma_s_slope"] >= 0 and l > row["ma_m"]) or (row["ma_s"] > row["ma_m"] and c < pos["entry"]):
                    pnl_pips = (pos["entry"] - c) / pip; closed = True

            if closed:
                cap += pnl_pips * (pos["lot"] / 0.01) * 10.0
                tot_trades += 1
                if cap > peak: peak = cap
                dd = (cap - peak) / peak * 100.0
                if dd < max_dd_pct: max_dd_pct = dd
                del active[t]

        # 2. 新規エントリー（同時保有数 max_pos 以内に制限）
        for t in pairs:
            if len(active) >= max_pos: break
            if t in active: continue
            df = data[t]
            loc = df.index.get_loc(ts)
            if sigs[t][loc] != 0:
                row = df.iloc[loc]
                pip = get_pip(t)
                sp = 1.2 if "JPY" in t else 1.5
                sl_pips = (row["atr"] * 2.5) / pip
                lot = min(max(round(((cap * (risk_pct / 100.0)) / (sl_pips * 1000.0)), 2), 0.01), 15.0)
                ent = (row["Close"] + sp * pip) if sigs[t][loc] == 1 else row["Close"]
                active[t] = {"side": "BUY" if sigs[t][loc] == 1 else "SELL", "entry": ent, "atr": row["atr"], "lot": lot}

    return {"最終資産": cap, "純益": cap - 500000.0, "最大DD": max_dd_pct, "回数": tot_trades}

if __name__ == "__main__":
    print("同時保有制限（リスク分散）シミュレーション中...")
    data = {t: fetch_h1(t) for t in PAIRS}
    sigs = {t: get_signals(data[t]) for t in PAIRS}
    core4 = ["USDJPY=X", "EURJPY=X", "GBPJPY=X", "NZDJPY=X"]

    configs = [
        ("7ペア・制限なし(7枠)・リスク3%", PAIRS, 7, 3.0),
        ("7ペア・上限3枠制限・リスク3%", PAIRS, 3, 3.0),
        ("厳選4ペア・上限2枠制限・リスク3%", core4, 2, 3.0),
        ("厳選4ペア・上限3枠制限・リスク4%", core4, 3, 4.0),
    ]
    print("\n=== 【最大DD抑制：同時保有枠制限 比較結果（初期50万・730日）】 ===")
    for label, plist, mpos, rpct in configs:
        r = run_portfolio_capped(plist, data, sigs, mpos, rpct)
        print(f"{label:28s} | 最終:{r['最終資産']:10,.0f}円 (純益{r['純益']:+10,.0f}円) | 最大DD:{r['最大DD']:6.1f}% | 回数:{r['回数']}回")
