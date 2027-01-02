import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

PAIRS = ["USDJPY=X", "GBPJPY=X", "EURJPY=X", "CADJPY=X", "EURUSD=X", "GBPUSD=X", "AUDUSD=X"]

def get_pip(t):
    return 0.01 if "JPY" in t else 0.0001

def fetch_bb_data(ticker):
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

    # BB (期間20, 2.0σ)
    df["bb_mid"] = c.rolling(20).mean()
    df["bb_std"] = c.rolling(20).std()
    df["bb_up"] = df["bb_mid"] + 2.0 * df["bb_std"]
    df["bb_dn"] = df["bb_mid"] - 2.0 * df["bb_std"]
    df["bb_width"] = df["bb_up"] - df["bb_dn"]

    # 上下バンドの傾き（同方向エクスパンション判定用）
    df["up_slope"] = df["bb_up"].diff(1)
    df["dn_slope"] = df["bb_dn"].diff(1)

    # 中期MA(50)とその傾き
    df["ma_m"] = c.ewm(span=50, adjust=False).mean()
    df["ma_m_slope"] = df["ma_m"].diff(3)
    return df.dropna()

def get_bb_squeeze_signals(df, pip):
    sig = np.zeros(len(df))
    flat_th = 2.0 * pip  # フラット判定閾値（2pips以内）

    for i in range(40, len(df)):
        hr = df.index[i].hour
        if 6 <= hr <= 8:
            continue

        row = df.iloc[i]
        # 過去35〜10本前に「上下バンドとも同方向に下落エクスパンション」していたか
        past_up = df["up_slope"].iloc[i-35:i-10]
        past_dn = df["dn_slope"].iloc[i-35:i-10]
        down_exp = ((past_up < 0) & (past_dn < 0)).sum() >= 6

        # 直近でスクイーズ（バンド幅が過去35本最大値の55%以下に収縮）
        max_w = df["bb_width"].iloc[i-35:i].max()
        is_squeeze = (row["bb_width"] <= max_w * 0.55)

        # 中期MA傾きがフラット（直前3本が±flat_th以内）からプラス転換
        prev_slopes = df["ma_m_slope"].iloc[i-4:i].abs()
        was_flat = (prev_slopes <= flat_th).all()
        turned_pos = (row["ma_m_slope"] > flat_th)

        if down_exp and is_squeeze and was_flat and turned_pos and row["Close"] < row["ma_m"]:
            sig[i] = 1

        # 売り（完全対称：上昇エクスパンション -> スクイーズ -> 中期MAフラットからマイナス転換）
        up_exp = ((past_up > 0) & (past_dn > 0)).sum() >= 6
        turned_neg = (row["ma_m_slope"] < -flat_th)
        if up_exp and is_squeeze and was_flat and turned_neg and row["Close"] > row["ma_m"]:
            sig[i] = -1

    return sig
def run_bb_sim(df, pip, spread, signals, tp_mode="MID_MA"):
    gp, gl, wins, losses, max_dd, eq = 0.0, 0.0, 0, 0, 0.0, 0.0
    pos = None

    for i in range(1, len(df)):
        row = df.iloc[i]
        h, l, c = row["High"], row["Low"], row["Close"]

        if pos is not None:
            closed, pnl = False, 0.0
            if pos["side"] == "BUY":
                # 損切り：再びBB上下バンドが同方向（下向き）にエクスパンション、または緊急ATR×2.5逆行
                re_down_exp = (row["up_slope"] < 0 and row["dn_slope"] < 0 and c < row["bb_dn"])
                hard_sl = (l <= pos["entry"] - pos["atr"] * 2.5)
                tp_hit = (h >= row["ma_m"]) if tp_mode == "MID_MA" else (h >= row["bb_up"])

                if hard_sl:
                    pnl = -pos["atr"] * 2.5 / pip; closed = True
                elif re_down_exp:
                    pnl = (c - pos["entry"]) / pip; closed = True
                elif tp_hit and c > pos["entry"]:
                    pnl = (c - pos["entry"]) / pip; closed = True

            else:  # SELL
                re_up_exp = (row["up_slope"] > 0 and row["dn_slope"] > 0 and c > row["bb_up"])
                hard_sl = (h >= pos["entry"] + pos["atr"] * 2.5)
                tp_hit = (l <= row["ma_m"]) if tp_mode == "MID_MA" else (l <= row["bb_dn"])

                if hard_sl:
                    pnl = -pos["atr"] * 2.5 / pip; closed = True
                elif re_up_exp:
                    pnl = (pos["entry"] - c) / pip; closed = True
                elif tp_hit and c < pos["entry"]:
                    pnl = (pos["entry"] - c) / pip; closed = True

            if closed:
                if pnl > 0: gp += pnl; wins += 1
                else: gl += abs(pnl); losses += 1
                eq += pnl
                if eq < max_dd: max_dd = eq
                pos = None

        if pos is None and signals[i] != 0:
            ent = (c + spread * pip) if signals[i] == 1 else c
            pos = {"side": "BUY" if signals[i] == 1 else "SELL", "entry": ent, "atr": row["atr"]}

    tot = wins + losses
    pf = (gp / gl) if gl > 0 else 99.9
    return {"純pips": gp - gl, "PF": pf, "勝率": (wins/tot*100) if tot else 0, "回数": tot, "最大DD": max_dd}

if __name__ == "__main__":
    print("BBエクスパンション->スクイーズ->MA傾き転換 スキャン中...")
    rows = []
    for t in PAIRS:
        df = fetch_bb_data(t)
        if df.empty:
            continue
        pip = get_pip(t)
        sp = 1.2 if "JPY" in t else 1.5
        sig = get_bb_squeeze_signals(df, pip)
        p_name = t.replace("=X", "")

        r1 = run_bb_sim(df, pip, sp, sig, tp_mode="MID_MA")
        rows.append({"利確型": "①中期MA到達で利確(原型)", "ペア": p_name, **r1})

        r2 = run_bb_sim(df, pip, sp, sig, tp_mode="BB_OPP")
        rows.append({"利確型": "②反対側BB(±2σ)まで伸ばし", "ペア": p_name, **r2})

    out = pd.DataFrame(rows).sort_values("PF", ascending=False)
    print("\n=== 【BBスクイーズ＆MA傾き転換 検証結果（730日）】 ===")
    print(out.to_string(index=False, formatters={
        "純pips": "{:+,.1f}".format,
        "PF": "{:.2f}".format,
        "勝率": "{:.1f}%".format,
        "最大DD": "{:+,.1f}".format
    }))
