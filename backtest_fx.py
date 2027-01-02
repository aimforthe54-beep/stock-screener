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
    df["atr_ma"] = df["atr"].rolling(20).mean()
    df["ma_s"] = c.ewm(span=20, adjust=False).mean()
    df["ma_m"] = c.ewm(span=50, adjust=False).mean()
    df["ema200"] = c.ewm(span=200, adjust=False).mean()
    df["ema800"] = c.ewm(span=800, adjust=False).mean()
    df["ma_s_slope"] = df["ma_s"].diff(1)
    df["ma_m_slope"] = df["ma_m"].diff(3)
    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    df["macd"] = e12 - e26
    return df.dropna()

def get_signals_quality(df, mode="V5"):
    sig = np.zeros(len(df))
    for i in range(30, len(df)):
        hr = df.index[i].hour
        if 6 <= hr <= 8 or hr == 0 or hr == 16 or hr == 17: continue

        row, prev = df.iloc[i], df.iloc[i-1]
        c, o, h, l = row["Close"], row["Open"], row["High"], row["Low"]
        slope = df["ma_m_slope"].iloc[i-20:i]
        prev_mid = (prev["Open"] + prev["Close"]) * 0.5

        # BUY基本(V5)
        if row["macd"] > 0 and slope.iloc[0] < 0 and row["ma_m_slope"] > 0:
            if (df["ma_s"].iloc[i-15:i] > df["ma_m"].iloc[i-15:i]).any() and l <= row["ma_m"] and c > o and c > prev_mid:
                ok = True
                if mode == "1_H4_TREND" and not (c > row["ema800"] and row["ema200"] > row["ema800"]): ok = False
                if mode == "2_PERFECT_ORDER" and not (c > row["ma_s"] > row["ma_m"] > row["ema200"]): ok = False
                if mode == "3_FIRST_TOUCH" and (df["Low"].iloc[i-10:i] <= df["ma_m"].iloc[i-10:i]).any(): ok = False
                if mode == "4_ATR_ACTIVE" and row["atr"] <= row["atr_ma"]: ok = False
                if ok: sig[i] = 1

        # SELL基本(V5)
        elif row["macd"] < 0 and slope.iloc[0] > 0 and row["ma_m_slope"] < 0:
            if (df["ma_s"].iloc[i-15:i] < df["ma_m"].iloc[i-15:i]).any() and h >= row["ma_m"] and c < o and c < prev_mid:
                ok = True
                if mode == "1_H4_TREND" and not (c < row["ema800"] and row["ema200"] < row["ema800"]): ok = False
                if mode == "2_PERFECT_ORDER" and not (c < row["ma_s"] < row["ma_m"] < row["ema200"]): ok = False
                if mode == "3_FIRST_TOUCH" and (df["High"].iloc[i-10:i] >= df["ma_m"].iloc[i-10:i]).any(): ok = False
                if mode == "4_ATR_ACTIVE" and row["atr"] <= row["atr_ma"]: ok = False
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
                peak = max(peak, cap); max_dd_pct = min(max_dd_pct, (cap - peak) / peak * 100.0)
                del active[t]

        for t in pairs:
            if t in active: continue
            loc = data[t].index.get_loc(ts)
            if sigs[t][loc] != 0:
                row = data[t].iloc[loc]
                pip = get_pip(t); sp = 1.2 if "JPY" in t else 1.5
                sl_pips = (row["atr"] * 2.5) / pip
                lot = min(max(round(((cap * (risk_pct / 100.0)) / (sl_pips * 1000.0)), 2), 0.01), 15.0)
                ent = (row["Close"] + sp * pip) if sigs[t][loc] == 1 else row["Close"]
                active[t] = {"side": "BUY" if sigs[t][loc] == 1 else "SELL", "entry": ent, "atr": row["atr"], "lot": lot}

    pf = gp / gl if gl > 0 else 99.9
    wr = wins / (wins + losses) * 100 if (wins + losses) > 0 else 0
    return {"純pips": gp - gl, "PF": pf, "勝率": wr, "回数": wins + losses, "最終資産": cap, "最大DD": max_dd_pct}

if __name__ == "__main__":
    print("エントリー選球眼（上位足・パーフェクトオーダー・初押し・ATR）検証中...")
    data = {t: fetch_h1(t) for t in PAIRS}

    configs = [
        ("V5（現在の基準）", "V5"),
        ("① 上位足H4トレンド一致(EMA800)", "1_H4_TREND"),
        ("② パーフェクトオーダー(20>50>200)", "2_PERFECT_ORDER"),
        ("③ 初押し限定(直近10本未タッチ)", "3_FIRST_TOUCH"),
        ("④ ボラ拡大中限定(ATR > 平均ATR)", "4_ATR_ACTIVE"),
    ]
    print("\n=== 【エントリー選球眼 改善テスト（7ペア・リスク3%複利・初期50万）】 ===")
    for label, m in configs:
        sigs = {t: get_signals_quality(data[t], m) for t in PAIRS}
        r = run_portfolio_sim(PAIRS, data, sigs, risk_pct=3.0)
        print(f"{label:32s} | 純pips:{r['純pips']:+8,.1f} | PF:{r['PF']:4.2f} | 勝率:{r['勝率']:4.1f}% | 回数:{r['回数']:3d} | 最終:{r['最終資産']:10,.0f}円 | DD:{r['最大DD']:5.1f}%")
