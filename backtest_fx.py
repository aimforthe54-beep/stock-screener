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

def analyze_regret_sl(df, pip, spread):
    losses = []
    pos = None

    for i in range(30, len(df) - 24):
        row = df.iloc[i]
        h, l, c, o = row["High"], row["Low"], row["Close"], row["Open"]

        if pos is not None:
            closed, pnl, reason = False, 0.0, ""
            if pos["side"] == "BUY":
                if l <= pos["entry"] - pos["atr"] * 2.5:
                    pnl = -pos["atr"] * 2.5 / pip; closed = True; reason = "HARD_SL"
                elif row["ma_s_slope"] <= 0 and h < row["ma_m"]:
                    pnl = (c - pos["entry"]) / pip; closed = True; reason = "DYN_SL"
                elif row["ma_s"] < row["ma_m"] and c > pos["entry"]:
                    pnl = (c - pos["entry"]) / pip; closed = True; reason = "TP"
            else:
                if h >= pos["entry"] + pos["atr"] * 2.5:
                    pnl = -pos["atr"] * 2.5 / pip; closed = True; reason = "HARD_SL"
                elif row["ma_s_slope"] >= 0 and l > row["ma_m"]:
                    pnl = (pos["entry"] - c) / pip; closed = True; reason = "DYN_SL"
                elif row["ma_s"] > row["ma_m"] and c < pos["entry"]:
                    pnl = (pos["entry"] - c) / pip; closed = True; reason = "TP"

            if closed:
                if pnl <= 0:
                    # 決済後24時間以内に本当はどれだけ思惑方向へ伸びたか計測
                    fut = df.iloc[i+1:i+25]
                    if pos["side"] == "BUY":
                        max_fav = (fut["High"].max() - pos["entry"]) / pos["atr"]
                        max_adv = (pos["entry"] - fut["Low"].min()) / pos["atr"]
                    else:
                        max_fav = (pos["entry"] - fut["Low"].min()) / pos["atr"]
                        max_adv = (fut["High"].max() - pos["entry"]) / pos["atr"]
                    losses.append({
                        "reason": reason, "pnl": pnl, "bars_held": i - pos["ent_i"],
                        "max_fav_atr": max_fav, "max_adv_atr": max_adv,
                        "is_regret": 1 if (max_fav >= 2.0 and max_adv < 2.5) else 0,
                        "ent_dist_atr": abs(pos["entry"] - pos["ent_mam"]) / pos["atr"]
                    })
                pos = None
            continue

        hr = df.index[i].hour
        if 6 <= hr <= 8 or hr == 0 or hr == 16 or hr == 17: continue
        slope = df["ma_m_slope"].iloc[i-20:i]
        prev = df.iloc[i-1]
        prev_mid = (prev["Open"] + prev["Close"]) * 0.5

        if row["macd"] > 0 and slope.iloc[0] < 0 and row["ma_m_slope"] > 0:
            if (df["ma_s"].iloc[i-15:i] > df["ma_m"].iloc[i-15:i]).any() and l <= row["ma_m"] and c > o and c > prev_mid:
                pos = {"side": "BUY", "entry": c + spread * pip, "atr": row["atr"], "ent_i": i, "ent_mam": row["ma_m"]}
        elif row["macd"] < 0 and slope.iloc[0] > 0 and row["ma_m_slope"] < 0:
            if (df["ma_s"].iloc[i-15:i] < df["ma_m"].iloc[i-15:i]).any() and h >= row["ma_m"] and c < o and c < prev_mid:
                pos = {"side": "SELL", "entry": c, "atr": row["atr"], "ent_i": i, "ent_mam": row["ma_m"]}
    return losses
def test_sl_tweaks(pairs, data):
    modes = [
        ("V5_現行SL（上ヒゲ中期MA割れ即切り）", "CURRENT"),
        ("① 猶予1：終値(Close)が中期MA割れで損切り", "CLOSE_MAM"),
        ("② 猶予2：エントリー後2本は動的SLを猶予", "GRACE_2BARS"),
        ("③ 猶予3：短期MAが中期MAをDCしたら損切り", "CROSS_SL"),
    ]
    print("\n=== 【損切りルール改善比較（V5エントリー基準・7ペア・複利3%）】 ===")
    for label, mode in modes:
        common_idx = data[pairs[0]].index
        for t in pairs[1:]: common_idx = common_idx.intersection(data[t].index)
        active = {}
        cap, peak, max_dd, gp, gl, wins, losses = 500000.0, 500000.0, 0.0, 0.0, 0.0, 0, 0

        for idx_i, ts in enumerate(common_idx):
            if idx_i < 30: continue
            for t in list(active.keys()):
                row = data[t].loc[ts]
                pip, pos = get_pip(t), active[t]
                h, l, c = row["High"], row["Low"], row["Close"]
                held = idx_i - pos["ent_idx"]
                closed, pnl = False, 0.0

                if pos["side"] == "BUY":
                    dyn_sl = (row["ma_s_slope"] <= 0 and h < row["ma_m"])
                    if mode == "CLOSE_MAM": dyn_sl = (row["ma_s_slope"] <= 0 and c < row["ma_m"])
                    elif mode == "GRACE_2BARS": dyn_sl = (held >= 2 and row["ma_s_slope"] <= 0 and h < row["ma_m"])
                    elif mode == "CROSS_SL": dyn_sl = (row["ma_s"] < row["ma_m"] and c <= pos["entry"])

                    if l <= pos["entry"] - pos["atr"] * 2.5: pnl = -pos["atr"] * 2.5 / pip; closed = True
                    elif dyn_sl: pnl = (c - pos["entry"]) / pip; closed = True
                    elif row["ma_s"] < row["ma_m"] and c > pos["entry"]: pnl = (c - pos["entry"]) / pip; closed = True
                else:
                    dyn_sl = (row["ma_s_slope"] >= 0 and l > row["ma_m"])
                    if mode == "CLOSE_MAM": dyn_sl = (row["ma_s_slope"] >= 0 and c > row["ma_m"])
                    elif mode == "GRACE_2BARS": dyn_sl = (held >= 2 and row["ma_s_slope"] >= 0 and l > row["ma_m"])
                    elif mode == "CROSS_SL": dyn_sl = (row["ma_s"] > row["ma_m"] and c >= pos["entry"])

                    if h >= pos["entry"] + pos["atr"] * 2.5: pnl = -pos["atr"] * 2.5 / pip; closed = True
                    elif dyn_sl: pnl = (pos["entry"] - c) / pip; closed = True
                    elif row["ma_s"] > row["ma_m"] and c < pos["entry"]: pnl = (pos["entry"] - c) / pip; closed = True

                if closed:
                    if pnl > 0: gp += pnl; wins += 1
                    else: gl += abs(pnl); losses += 1
                    cap += pnl * (pos["lot"] / 0.01) * 10.0
                    peak = max(peak, cap); max_dd = min(max_dd, (cap - peak) / peak * 100.0)
                    del active[t]

            for t in pairs:
                if t in active: continue
                loc = data[t].index.get_loc(ts)
                if loc < 30: continue
                hr = ts.hour
                if 6 <= hr <= 8 or hr == 0 or hr == 16 or hr == 17: continue
                row, prev = data[t].iloc[loc], data[t].iloc[loc-1]
                slope = data[t]["ma_m_slope"].iloc[loc-20:loc]
                prev_mid = (prev["Open"] + prev["Close"]) * 0.5
                pip = get_pip(t); sp = 1.2 if "JPY" in t else 1.5
                c, o, h, l = row["Close"], row["Open"], row["High"], row["Low"]

                sig = 0
                if row["macd"] > 0 and slope.iloc[0] < 0 and row["ma_m_slope"] > 0 and (data[t]["ma_s"].iloc[loc-15:loc] > data[t]["ma_m"].iloc[loc-15:loc]).any() and l <= row["ma_m"] and c > o and c > prev_mid: sig = 1
                elif row["macd"] < 0 and slope.iloc[0] > 0 and row["ma_m_slope"] < 0 and (data[t]["ma_s"].iloc[loc-15:loc] < data[t]["ma_m"].iloc[loc-15:loc]).any() and h >= row["ma_m"] and c < o and c < prev_mid: sig = -1
                if sig != 0:
                    sl_p = (row["atr"] * 2.5) / pip
                    lot = min(max(round(((cap * 0.03) / (sl_p * 1000.0)), 2), 0.01), 15.0)
                    active[t] = {"side": "BUY" if sig == 1 else "SELL", "entry": (c + sp * pip) if sig == 1 else c, "atr": row["atr"], "lot": lot, "ent_idx": loc}

        pf = gp / gl if gl > 0 else 99.9
        wr = wins / (wins + losses) * 100 if (wins + losses) > 0 else 0
        print(f"{label:36s} | 純pips:{gp-gl:+8,.1f} | PF:{pf:4.2f} | 勝率:{wr:4.1f}% | 最終:{cap:10,.0f}円 | DD:{max_dd:5.1f}%")

if __name__ == "__main__":
    print("「惜しい損切り（損切り後に伸びた回）」の共通点を解析中...")
    data = {t: fetch_h1(t) for t in PAIRS}
    all_l = []
    for t in PAIRS:
        all_l.extend(analyze_regret_sl(data[t], get_pip(t), 1.2 if "JPY" in t else 1.5))

    ldf = pd.DataFrame(all_l)
    reg = ldf[ldf["is_regret"] == 1]
    true_l = ldf[ldf["is_regret"] == 0]
    print(f"\n=== 【全損切り {len(ldf)}回の内訳】 ===")
    print(f"・惜しい損切り（本当は+2ATR以上伸びた）: {len(reg)}回 ({len(reg)/len(ldf)*100:.1f}%) | 平均保有足数: {reg['bars_held'].mean():.1f}本 | 中期MAからの距離: {reg['ent_dist_atr'].mean():.2f}ATR")
    print(f"・本物のダマシ（損切りして正解だった）   : {len(true_l)}回 ({len(true_l)/len(ldf)*100:.1f}%) | 平均保有足数: {true_l['bars_held'].mean():.1f}本 | 中期MAからの距離: {true_l['ent_dist_atr'].mean():.2f}ATR")
    test_sl_tweaks(PAIRS, data)
