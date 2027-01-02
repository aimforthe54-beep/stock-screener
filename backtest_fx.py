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
    df["macd_sig"] = df["macd"].ewm(span=9, adjust=False).mean()
    return df.dropna()

def get_signals_adv(df, mode="BASE"):
    sig = np.zeros(len(df))
    for i in range(30, len(df)):
        hr = df.index[i].hour
        if 6 <= hr <= 8 or hr == 0 or hr == 16 or hr == 17: continue

        row, prev = df.iloc[i], df.iloc[i-1]
        c, o, h, l = row["Close"], row["Open"], row["High"], row["Low"]
        slope = df["ma_m_slope"].iloc[i-20:i]
        body = abs(c - o)

        # BUY基本条件
        if row["macd"] > 0 and slope.iloc[0] < 0 and row["ma_m_slope"] > 0:
            if (df["ma_s"].iloc[i-15:i] > df["ma_m"].iloc[i-15:i]).any() and l <= row["ma_m"] and c > o:
                lower_wick = o - l
                ok = True
                if mode == "1_WICK" and lower_wick < body * 0.8: ok = False
                if mode == "2_KEEP_GC" and row["ma_s"] <= row["ma_m"]: ok = False
                if mode == "3_MACD_SIG" and row["macd"] <= row["macd_sig"]: ok = False
                if mode == "4_PREV_MID" and c <= (prev["Open"] + prev["Close"]) * 0.5: ok = False
                if ok: sig[i] = 1

        # SELL基本条件
        elif row["macd"] < 0 and slope.iloc[0] > 0 and row["ma_m_slope"] < 0:
            if (df["ma_s"].iloc[i-15:i] < df["ma_m"].iloc[i-15:i]).any() and h >= row["ma_m"] and c < o:
                upper_wick = h - o
                ok = True
                if mode == "1_WICK" and upper_wick < body * 0.8: ok = False
                if mode == "2_KEEP_GC" and row["ma_s"] >= row["ma_m"]: ok = False
                if mode == "3_MACD_SIG" and row["macd"] >= row["macd_sig"]: ok = False
                if mode == "4_PREV_MID" and c >= (prev["Open"] + prev["Close"]) * 0.5: ok = False
                if ok: sig[i] = -1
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
    print("追加条件（ヒゲ反発・GC維持・MACDシグナル・前足半値超え）検証中...")
    data = {t: fetch_h1(t) for t in PAIRS}

    configs = [
        ("BASE（地雷時間除外のみ）", "BASE"),
        ("① ヒゲ反発(ヒゲ>=実体0.8倍)", "1_WICK"),
        ("② 短期MA>中期MA維持(DC前限定)", "2_KEEP_GC"),
        ("③ MACD > MACDシグナル限定", "3_MACD_SIG"),
        ("④ 前足実体の半値超え反発", "4_PREV_MID"),
    ]
    print("\n=== 【追加エントリー条件 比較結果（7ペア・リスク3%複利・初期50万）】 ===")
    for label, m in configs:
        sigs = {t: get_signals_adv(data[t], m) for t in PAIRS}
        r = run_portfolio_sim(PAIRS, data, sigs, risk_pct=3.0)
        print(f"{label:28s} | 純pips:{r['純pips']:+8,.1f} | PF:{r['PF']:4.2f} | 勝率:{r['勝率']:4.1f}% | 回数:{r['回数']:3d} | 最終:{r['最終資産']:10,.0f}円 | DD:{r['最大DD']:5.1f}%")
