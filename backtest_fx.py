import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

ALL_PAIRS = [
    "USDJPY=X", "EURJPY=X", "EURUSD=X", "EURGBP=X",
    "AUDJPY=X", "GBPUSD=X", "AUDUSD=X", "NZDUSD=X", "CADJPY=X"
]

PORTFOLIOS = {
    "P1_現行6ペア": ["USDJPY=X", "EURJPY=X", "EURUSD=X", "EURGBP=X", "AUDJPY=X", "GBPUSD=X"],
    "P2_新6ペア(AUD/NZD入替)": ["USDJPY=X", "EURJPY=X", "EURUSD=X", "EURGBP=X", "AUDUSD=X", "NZDUSD=X"],
    "P3_新5ペア(USDJPY除外)": ["EURJPY=X", "EURUSD=X", "EURGBP=X", "AUDUSD=X", "NZDUSD=X"],
    "P4_新6ペア(CADJPY入替)": ["USDJPY=X", "EURJPY=X", "EURUSD=X", "EURGBP=X", "AUDUSD=X", "CADJPY=X"],
}

def get_pip(t):
    return 0.01 if "JPY" in t else 0.0001

def fetch_data():
    raw = {}
    for t in ALL_PAIRS:
        df = yf.download(t, period="730d", interval="1h", progress=False)
        if df.empty:
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close"]].dropna()
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df.index.tz is None else df.index.tz_convert("Asia/Tokyo")
        pip = get_pip(t)
        c, h, l = df["Close"], df["High"], df["Low"]
        df["ma21"] = c.rolling(21).mean()
        df["std21"] = c.rolling(21).std()
        df["bb_up"] = df["ma21"] + 2.8 * df["std21"]
        df["bb_dn"] = df["ma21"] - 2.8 * df["std21"]
        df["bb_up_26"] = df["ma21"] + 2.6 * df["std21"]
        df["bb_dn_26"] = df["ma21"] - 2.6 * df["std21"]
        df["ema200"] = c.ewm(span=200, adjust=False).mean()
        e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
        df["macd_hist"] = (e12 - e26) - (e12 - e26).ewm(span=9, adjust=False).mean()
        tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
        df["atr14"] = tr.rolling(14).mean()
        df["atr200"] = tr.rolling(200).mean()
        up, dn = h.diff(), -l.diff()
        pdm = np.where((up > dn) & (up > 0), up, 0.0)
        ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
        atr56 = tr.ewm(alpha=1/56, adjust=False).mean()
        pdi = 100 * pd.Series(pdm, index=df.index).ewm(alpha=1/56, adjust=False).mean() / atr56
        ndi = 100 * pd.Series(ndm, index=df.index).ewm(alpha=1/56, adjust=False).mean() / atr56
        df["adx56"] = (100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)).ewm(alpha=1/56, adjust=False).mean()
        df["prev_body"] = (c.shift(1) - df["Open"].shift(1)).abs() / pip
        raw[t] = df.dropna()
    return raw

def is_guard(ts):
    if 6 <= ts.hour <= 8:
        return True, True
    if ts.weekday() == 4 and ts.hour >= 21:
        return True, False
    if (ts.weekday() == 4 and ts.day <= 7 and ts.hour >= 21) or (ts.weekday() == 5 and ts.day <= 8 and ts.hour == 0):
        return True, False
    is_cpi = (12 <= ts.day <= 14)
    is_fomc = (ts.weekday() in [2, 3] and 15 <= ts.day <= 21)
    if (is_cpi or is_fomc) and ts.hour >= 21:
        return True, False
    if ((13 <= ts.day <= 15) or (ts.weekday() in [3, 4] and 16 <= ts.day <= 22)) and ts.hour <= 2:
        return True, False
    return False, False
def run_portfolio(pairs, raw, jpy_rates, v44_mode=False):
    max_pos = 7 if v44_mode else 8
    lots_tbl = [0.01, 0.02, 0.04, 0.08, 0.16, 0.26, 0.42, 0.67][:max_pos]
    common_idx = raw[pairs[0]].index
    for t in pairs[1:]:
        common_idx = common_idx.intersection(raw[t].index)

    state = {t: {"buys": [], "sells": [], "last_close": -999} for t in pairs}
    gp, gl, sl_cnt, tr_cnt, max_dd = 0.0, 0.0, 0, 0, 0.0

    for idx_i, ts in enumerate(common_idx):
        if idx_i < 10:
            continue
        ent_blk, nan_blk = is_guard(ts)
        cur_unrealized = 0.0

        # 決済・ナンピン・含み損益計算
        for t in pairs:
            df = raw[t]
            loc = df.index.get_loc(ts)
            row = df.iloc[loc]
            pip = get_pip(t)
            jpy_c = 1.0 if t.endswith("JPY=X") else jpy_rates.get(f"{t[3:6]}JPY=X", 150.0)
            pip_val = 1000.0 * pip * jpy_c
            atr_shock = v44_mode and (row["atr14"] > row["atr200"] * 2.2)

            for side, key in [("BUY", "buys"), ("SELL", "sells")]:
                plist = state[t][key]
                if not plist:
                    continue
                n = len(plist)
                tot_lot = sum(p["lot"] for p in plist)
                avg_p = sum(p["price"] * p["lot"] for p in plist) / tot_lot
                best_p = row["High"] if side == "BUY" else row["Low"]
                worst_p = row["Low"] if side == "BUY" else row["High"]
                d_best = (best_p - avg_p) / pip if side == "BUY" else (avg_p - best_p) / pip
                d_worst = (worst_p - avg_p) / pip if side == "BUY" else (avg_p - worst_p) / pip

                if d_worst <= -250.0:
                    gl += 250.0 * (tot_lot / 0.01) * pip_val
                    sl_cnt += 1
                    tr_cnt += 1
                    plist.clear()
                    state[t]["last_close"] = idx_i
                    continue

                tp = 60.0 if n == 1 else ((1700.0 * n) / pip_val if n <= 5 else (170.0 * n) / pip_val)
                if d_best >= tp:
                    gp += tp * (tot_lot / 0.01) * pip_val
                    tr_cnt += 1
                    plist.clear()
                    state[t]["last_close"] = idx_i
                    continue

                cur_unrealized += d_worst * (tot_lot / 0.01) * pip_val

            if not nan_blk and not atr_shock:
                if 0 < len(state[t]["buys"]) < max_pos and (state[t]["buys"][-1]["price"] - row["Low"]) / pip >= 85.0:
                    state[t]["buys"].append({"price": state[t]["buys"][-1]["price"] - 85.0 * pip, "lot": lots_tbl[len(state[t]["buys"])]})
                if 0 < len(state[t]["sells"]) < max_pos and (row["High"] - state[t]["sells"][-1]["price"]) / pip >= 85.0:
                    state[t]["sells"].append({"price": state[t]["sells"][-1]["price"] + 85.0 * pip, "lot": lots_tbl[len(state[t]["sells"])]})

        if cur_unrealized < max_dd:
            max_dd = cur_unrealized

        if ent_blk:
            continue

        # グループ制限 & 2.6σ優先予約待機付き新規エントリー
        usd_cnt = sum(1 for t in pairs if "JPY" not in t and t != "EURGBP=X" and (state[t]["buys"] or state[t]["sells"]))
        jpy_cnt = sum(1 for t in pairs if "JPY" in t and (state[t]["buys"] or state[t]["sells"]))

        for t in pairs:
            df = raw[t]
            loc = df.index.get_loc(ts)
            row, prev = df.iloc[loc], df.iloc[loc - 1]
            pip = get_pip(t)
            spread = 1.2 if "JPY" in t else 1.5
            is_jpy = "JPY" in t
            is_usd = (not is_jpy) and (t != "EURGBP=X")

            if (is_jpy and jpy_cnt >= 2) or (is_usd and usd_cnt >= 1):
                continue
            if (idx_i - state[t]["last_close"]) < 4 or row["adx56"] >= 28.0 or row["prev_body"] >= 45.0:
                continue
            if v44_mode and (row["atr14"] > row["atr200"] * 2.2):
                continue

            hist = df["macd_hist"].iloc[loc-8:loc]
            buy_sig = (prev["Low"] <= prev["bb_dn"] and row["Close"] > row["bb_dn"]) if v44_mode else (row["Low"] <= row["bb_dn"])
            sell_sig = (prev["High"] >= prev["bb_up"] and row["Close"] < row["bb_up"]) if v44_mode else (row["High"] >= row["bb_up"])

            if len(state[t]["buys"]) == 0 and len(state[t]["sells"]) <= 4 and buy_sig:
                if (row["ema200"] - row["bb_dn"]) / pip <= 250.0 and not (hist < 0).all():
                    state[t]["buys"].append({"price": row["Close"] + spread * pip, "lot": 0.01})
                    if is_jpy: jpy_cnt += 1
                    if is_usd: usd_cnt += 1
            if len(state[t]["sells"]) == 0 and len(state[t]["buys"]) <= 4 and sell_sig:
                if (row["bb_up"] - row["ema200"]) / pip <= 250.0 and not (hist > 0).all():
                    state[t]["sells"].append({"price": row["Close"], "lot": 0.01})
                    if is_jpy: jpy_cnt += 1
                    if is_usd: usd_cnt += 1

    pf = min(gp / gl, 99.90) if gl > 0 else 99.90
    return {"純益": gp - gl, "PF": pf, "SL": sl_cnt, "瞬間DD": max_dd, "決済": tr_cnt}

if __name__ == "__main__":
    print("データ取得中（730日・1時間足）...")
    raw = fetch_data()
    jpy_rates = {t: raw[t]["Close"].iloc[-1] for t in raw if t.endswith("JPY=X")}

    print("\n=== 【ルートA】ポートフォリオ入れ替え比較（V43ロジック・単利0.01lot） ===")
    for name, plist in PORTFOLIOS.items():
        r = run_portfolio(plist, raw, jpy_rates, v44_mode=False)
        print(f"{name:22s} | 純益:{r['純益']:+10,.0f}円 | PF:{r['PF']:5.2f} | SL:{r['SL']}回 | 瞬間DD:{r['瞬間DD']:+9,.0f}円 | 決済:{r['決済']}回")

    print("\n=== 【ルートB】暴落検知ブレーキ搭載 V44進化ロジック比較（ATR停止＋反転確認＋7段制限） ===")
    for name, plist in list(PORTFOLIOS.items())[:3]:
        r = run_portfolio(plist, raw, jpy_rates, v44_mode=True)
        print(f"{name:22s} | 純益:{r['純益']:+10,.0f}円 | PF:{r['PF']:5.2f} | SL:{r['SL']}回 | 瞬間DD:{r['瞬間DD']:+9,.0f}円 | 決済:{r['決済']}回")
