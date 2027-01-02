import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PAIRS = [
    "USDJPY=X", "EURJPY=X", "EURUSD=X", "EURGBP=X",  # 現行優等生4ペア
    "AUDJPY=X", "GBPUSD=X",                          # 現行お荷物2ペア
    "USDCAD=X", "USDCHF=X", "AUDUSD=X", "NZDUSD=X",  # ストレート候補
    "CADJPY=X", "CHFJPY=X", "NZDJPY=X", "GBPJPY=X",  # クロス円候補
    "EURAUD=X", "EURCAD=X", "AUDCAD=X", "AUDNZD=X"   # その他クロス候補
]

SPACE_PIPS = 85.0
SL_PIPS = 250.0
TP1_PIPS = 60.0
NANPIN_PROFIT = 1700.0
MINI_PROFIT = 170.0
MAX_POS = 8
MAX_HEDGE_OPP = 4
EMA200_MAX_DIST = 250.0
MAX_ADX = 28.0
MAX_BODY_PIPS = 45.0
REENTRY_BARS = 4

def get_pip_size(ticker):
    return 0.01 if "JPY" in ticker else 0.0001

def fetch_h1(ticker):
    df = yf.download(ticker, period="730d", interval="1h", progress=False)
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo")
    else:
        df.index = df.index.tz_convert("Asia/Tokyo")
    return df

def add_indicators(df, pip):
    c = df["Close"]
    df["ma21"] = c.rolling(21).mean()
    df["std21"] = c.rolling(21).std()
    df["bb_up"] = df["ma21"] + 2.8 * df["std21"]
    df["bb_dn"] = df["ma21"] - 2.8 * df["std21"]
    df["ema200"] = c.ewm(span=200, adjust=False).mean()

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd_hist"] = (ema12 - ema26) - (ema12 - ema26).ewm(span=9, adjust=False).mean()

    h, l = df["High"], df["Low"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr = pd.Series(tr, index=df.index).ewm(alpha=1/56, adjust=False).mean()
    pdi = 100 * pd.Series(pdm, index=df.index).ewm(alpha=1/56, adjust=False).mean() / atr
    ndi = 100 * pd.Series(ndm, index=df.index).ewm(alpha=1/56, adjust=False).mean() / atr
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    df["adx56"] = dx.ewm(alpha=1/56, adjust=False).mean()
    df["prev_body"] = (c.shift(1) - df["Open"].shift(1)).abs() / pip
    return df.dropna()

def check_time_guard(ts):
    if 6 <= ts.hour <= 8:
        return True, True
    if ts.weekday() == 4 and ts.hour >= 21:
        return True, False
    if ts.weekday() == 4 and ts.day <= 7 and ts.hour >= 21:
        return True, False
    if ts.weekday() == 5 and ts.day <= 8 and ts.hour == 0:
        return True, False
    is_cpi = (12 <= ts.day <= 14)
    is_fomc = (ts.weekday() in [2, 3] and 15 <= ts.day <= 21)
    if (is_cpi or is_fomc) and ts.hour >= 21:
        return True, False
    if ((13 <= ts.day <= 15) or (ts.weekday() in [3, 4] and 16 <= ts.day <= 22)) and ts.hour <= 2:
        return True, False
    return False, False
def get_jpy_conv(ticker, jpy_rates):
    if ticker.endswith("JPY=X"):
        return 1.0
    quote = ticker.replace("=X", "")[3:]
    return jpy_rates.get(f"{quote}JPY=X", 150.0)

def run_single_pair(ticker, df, jpy_conv):
    pip = get_pip_size(ticker)
    pip_val = 1000.0 * pip * jpy_conv
    spread = 1.2 if "JPY" in ticker else 1.5
    lots_tbl = [0.01, 0.02, 0.04, 0.08, 0.16, 0.26, 0.42, 0.67]

    buys, sells = [], []
    last_close = -999
    gp, gl, sl_cnt, tr_cnt, max_dd = 0.0, 0.0, 0, 0, 0.0

    for i in range(10, len(df)):
        row = df.iloc[i]
        h, l = row["High"], row["Low"]
        ent_blk, nan_blk = check_time_guard(df.index[i])

        for side, plist in [("BUY", buys), ("SELL", sells)]:
            if not plist:
                continue
            n = len(plist)
            tot_lot = sum(p["lot"] for p in plist)
            avg_p = sum(p["price"] * p["lot"] for p in plist) / tot_lot

            best_p = h if side == "BUY" else l
            worst_p = l if side == "BUY" else h
            d_best = (best_p - avg_p) / pip if side == "BUY" else (avg_p - best_p) / pip
            d_worst = (worst_p - avg_p) / pip if side == "BUY" else (avg_p - worst_p) / pip

            dd = d_worst * (tot_lot / 0.01) * pip_val
            if dd < max_dd:
                max_dd = dd

            if d_worst <= -SL_PIPS:
                gl += SL_PIPS * (tot_lot / 0.01) * pip_val
                sl_cnt += 1
                tr_cnt += 1
                plist.clear()
                last_close = i
                continue

            tp = TP1_PIPS if n == 1 else ((NANPIN_PROFIT * n) / pip_val if n <= 5 else (MINI_PROFIT * n) / pip_val)
            if d_best >= tp:
                gp += tp * (tot_lot / 0.01) * pip_val
                tr_cnt += 1
                plist.clear()
                last_close = i

        if not nan_blk:
            if 0 < len(buys) < MAX_POS and (buys[-1]["price"] - l) / pip >= SPACE_PIPS:
                buys.append({"price": buys[-1]["price"] - SPACE_PIPS * pip, "lot": lots_tbl[len(buys)]})
            if 0 < len(sells) < MAX_POS and (h - sells[-1]["price"]) / pip >= SPACE_PIPS:
                sells.append({"price": sells[-1]["price"] + SPACE_PIPS * pip, "lot": lots_tbl[len(sells)]})

        if ent_blk or (i - last_close) < REENTRY_BARS:
            continue
        if row["adx56"] >= MAX_ADX or row["prev_body"] >= MAX_BODY_PIPS:
            continue

        hist = df["macd_hist"].iloc[i-8:i]
        if len(buys) == 0 and len(sells) <= MAX_HEDGE_OPP:
            if l <= row["bb_dn"] and (row["ema200"] - row["bb_dn"]) / pip <= EMA200_MAX_DIST and not (hist < 0).all():
                buys.append({"price": row["bb_dn"] + spread * pip, "lot": 0.01})
        if len(sells) == 0 and len(buys) <= MAX_HEDGE_OPP:
            if h >= row["bb_up"] and (row["bb_up"] - row["ema200"]) / pip <= EMA200_MAX_DIST and not (hist > 0).all():
                sells.append({"price": row["bb_up"], "lot": 0.01})

    net = gp - gl
    pf = min(gp / gl, 99.90) if gl > 0 else 99.90
    return {"ペア": ticker.replace("=X", ""), "純益": net, "PF": pf, "SL": sl_cnt, "瞬間DD": max_dd, "決済数": tr_cnt}

if __name__ == "__main__":
    print("全18ペア データ取得＆スキャン中...")
    raw = {t: fetch_h1(t) for t in PAIRS}
    jpy_rates = {t: raw[t]["Close"].iloc[-1] for t in PAIRS if t.endswith("JPY=X") and not raw[t].empty}

    res = []
    for t in PAIRS:
        if raw[t].empty:
            continue
        df_ind = add_indicators(raw[t].copy(), get_pip_size(t))
        res.append(run_single_pair(t, df_ind, get_jpy_conv(t, jpy_rates)))

    out = pd.DataFrame(res).sort_values("純益", ascending=False)
    print("\n=== 全18通貨ペア V43単体実力スキャン（単利0.01lot・730日） ===")
    print(out.to_string(index=False, formatters={"純益": "{:+,.0f}円".format, "PF": "{:.2f}".format, "瞬間DD": "{:+,.0f}円".format}))
