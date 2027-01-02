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
    df["macd_hist"] = df["macd"] - df["macd"].ewm(span=9, adjust=False).mean()
    return df.dropna()

def get_signals_filtered(df, block_bad_hours=True, req_macd_accel=False, min_body_atr=0.0):
    sig = np.zeros(len(df))
    for i in range(30, len(df)):
        hr = df.index[i].hour
        if 6 <= hr <= 8: continue
        if block_bad_hours and (hr == 0 or hr == 16 or hr == 17): continue

        row = df.iloc[i]
        slope = df["ma_m_slope"].iloc[i-20:i]
        atr = row["atr"]
        if atr <= 0 or abs(row["Close"] - row["Open"]) / atr < min_body_atr: continue

        if row["macd"] > 0 and slope.iloc[0] < 0 and row["ma_m_slope"] > 0:
            if not req_macd_accel or row["macd_hist"] > df["macd_hist"].iloc[i-1]:
                if (df["ma_s"].iloc[i-15:i] > df["ma_m"].iloc[i-15:i]).any() and row["Low"] <= row["ma_m"] and row["Close"] > row["Open"]:
                    sig[i] = 1
        elif row["macd"] < 0 and slope.iloc[0] > 0 and row["ma_m_slope"] < 0:
            if not req_macd_accel or row["macd_hist"] < df["macd_hist"].iloc[i-1]:
                if (df["ma_s"].iloc[i-15:i] < df["ma_m"].iloc[i-15:i]).any() and row["High"] >= row["ma_m"] and row["Close"] < row["Open"]:
                    sig[i] = -1
    return sig
def run_portfolio_sim(pairs, data, sigs, risk_pct=3.0):
    common_idx = data[pairs[0]].index
    for t in pairs[1:]: common_idx = common_idx.intersection(data[t].index)

    active = {}
    cap, peak, max_dd_pct = 500000.0, 500000.0, 0.0
    gp, gl, wins, losses = 0.0, 0.0, 0, 0

    for idx_i, ts in enumerate(common_idx):
        if idx_i < 10: continue
        for t in list(active.keys()):
            row = data[t].loc[ts]
            pip, pos = get_pip(t), active[t]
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
                if pnl_pips > 0: gp += pnl_pips; wins += 1
                else: gl += abs(pnl_pips); losses += 1
                cap += pnl_pips * (pos["lot"] / 0.01) * 10.0
                if cap > peak: peak = cap
                dd = (cap - peak) / peak * 100.0
                if dd < max_dd_pct: max_dd_pct = dd
                del active[t]

        for t in pairs:
            if t in active: continue
            loc = data[t].index.get_loc(ts)
            if sigs[t][loc] != 0:
                row = data[t].iloc[loc]
                pip = get_pip(t)
                sp = 1.2 if "JPY" in t else 1.5
                sl_pips = (row["atr"] * 2.5) / pip
                lot = min(max(round(((cap * (risk_pct / 100.0)) / (sl_pips * 1000.0)), 2), 0.01), 15.0)
                ent = (row["Close"] + sp * pip) if sigs[t][loc] == 1 else row["Close"]
                active[t] = {"side": "BUY" if sigs[t][loc] == 1 else "SELL", "entry": ent, "atr": row["atr"], "lot": lot}

    pf = gp / gl if gl > 0 else 99.9
    wr = wins / (wins + losses) * 100 if (wins + losses) > 0 else 0
    return {"純pips": gp - gl, "PF": pf, "勝率": wr, "回数": wins + losses, "最終資産": cap, "最大DD": max_dd_pct}

if __name__ == "__main__":
    print("地雷フィルター（時間帯除外＋MACD加速＋実体大きさ）効果検証中...")
    data = {t: fetch_h1(t) for t in PAIRS}

    configs = [
        ("0_原型（フィルターなし）", False, False, 0.0),
        ("1_地雷時間(0,16,17時)のみ除外", True, False, 0.0),
        ("2_地雷時間除外 ＋ 実体>=0.4ATR", True, False, 0.4),
        ("3_地雷時間除外 ＋ MACD加速のみ", True, True, 0.0),
    ]
    print("\n=== 【エントリー条件改良版 比較（7ペア・リスク3%複利・初期50万）】 ===")
    for label, bh, ma, mb in configs:
        sigs = {t: get_signals_filtered(data[t], bh, ma, mb) for t in PAIRS}
        r = run_portfolio_sim(PAIRS, data, sigs, risk_pct=3.0)
        print(f"{label:28s} | 純pips:{r['純pips']:+8,.1f} | PF:{r['PF']:4.2f} | 勝率:{r['勝率']:4.1f}% | 回数:{r['回数']:3d} | 最終:{r['最終資産']:10,.0f}円 | DD:{r['最大DD']:5.1f}%")
