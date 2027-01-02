# ==============================================================================
# fx_lab_backtest.py [Part 1 / 2]
# スマホ・GitHub Actions用 FX新戦法バックテスト（ドンチャン順張り・仲値アノマリー）
# ==============================================================================
import numpy as np
import pandas as pd
import yfinance as yf

def calc_atr_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(period).mean()

    up = h.diff()
    dn = -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr_s = tr.ewm(alpha=1/period, adjust=False).mean()
    pdi = 100 * pd.Series(pdm, index=df.index).ewm(alpha=1/period, adjust=False).mean() / tr_s
    mdi = 100 * pd.Series(mdm, index=df.index).ewm(alpha=1/period, adjust=False).mean() / tr_s
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    df["adx"] = dx.ewm(alpha=1/period, adjust=False).mean()
    return df

def backtest_donchian_h4(symbol: str, pip_unit: float = 0.01, spread_pips: float = 0.4) -> None:
    raw = yf.download(symbol, period="730d", interval="1h", progress=False)
    if raw is None or raw.empty:
        print(f"[{symbol}] データ取得失敗")
        return
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    # 1時間足 -> 4時間足へ変換
    df = raw.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    df["ema200"] = df["Close"].ewm(span=200, adjust=False).mean()
    df["dc_hi"] = df["High"].rolling(20).max().shift(1)
    df["dc_lo"] = df["Low"].rolling(20).min().shift(1)
    df = calc_atr_adx(df, 14)

    pos = 0
    ep = 0.0
    sl = 0.0
    trades_pips = []

    for i in range(205, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        atr = prev["atr"]
        if pd.isna(atr) or atr <= 0:
            continue

        if pos == 1:
            # 損切り判定
            if row["Low"] <= sl:
                trades_pips.append((sl - ep) / pip_unit - spread_pips)
                pos = 0
                continue
            # トレイリング更新（高値ベース）
            new_sl = row["High"] - atr * 2.5
            if new_sl > sl:
                sl = new_sl
        elif pos == -1:
            if row["High"] >= sl:
                trades_pips.append((ep - sl) / pip_unit - spread_pips)
                pos = 0
                continue
            new_sl = row["Low"] + atr * 2.5
            if new_sl < sl:
                sl = new_sl

        if pos == 0 and prev["adx"] >= 20.0:
            if prev["Close"] > prev["ema200"] and prev["Close"] > prev["dc_hi"]:
                pos = 1
                ep = row["Open"]
                sl = ep - atr * 2.0
            elif prev["Close"] < prev["ema200"] and prev["Close"] < prev["dc_lo"]:
                pos = -1
                ep = row["Open"]
                sl = ep + atr * 2.0

    wins = [p for p in trades_pips if p > 0]
    losses = [p for p in trades_pips if p <= 0]
    pf = (sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0 else 99.9
    print(f"[ドンチャンH4 | {symbol}] 取引: {len(trades_pips)}回 | 勝率: {len(wins)/max(1,len(trades_pips))*100:.1f}% | PF: {pf:.2f} | 累計: {sum(trades_pips):+.1f} pips")
# ==============================================================================
# fx_lab_backtest.py [Part 2 / 2]
# ② 東京仲値（ゴトー日・金曜）アノマリー検証・実行ブロック
# ==============================================================================
def backtest_gotobi_nakane(symbol: str = "USDJPY=X", pip_unit: float = 0.01, spread_pips: float = 0.3) -> None:
    raw = yf.download(symbol, period="730d", interval="1h", progress=False)
    if raw is None or raw.empty:
        return
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw.copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df_jst = df.tz_convert("Asia/Tokyo")

    gotobi_days = {5, 10, 15, 20, 25, 30}
    trades_pips = []

    for i in range(len(df_jst) - 2):
        ts = df_jst.index[i]
        # 朝8:00 JSTの足（8:00〜9:00）の始値で買い -> 9:00 JSTの足（9:00〜10:00、仲値9:55通過）の終値で決済
        if ts.hour == 8 and ts.weekday() < 5:
            is_gotobi = (ts.day in gotobi_days) or (ts.weekday() == 4)  # ゴトー日または金曜
            if not is_gotobi:
                continue
            next_ts = df_jst.index[i + 1]
            if next_ts.hour == 9 and next_ts.date() == ts.date():
                ep = float(df_jst["Open"].iloc[i])
                xp = float(df_jst["Close"].iloc[i + 1])
                pips = ((xp - ep) / pip_unit) - spread_pips
                trades_pips.append(pips)

    wins = [p for p in trades_pips if p > 0]
    losses = [p for p in trades_pips if p <= 0]
    pf = (sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0 else 99.9
    print(f"[仲値アノマリー | {symbol}] 取引: {len(trades_pips)}回 | 勝率: {len(wins)/max(1,len(trades_pips))*100:.1f}% | PF: {pf:.2f} | 累計: {sum(trades_pips):+.1f} pips")

if __name__ == "__main__":
    print("=== FX マーチンなし新戦法 バックテスト（過去730日） ===")
    backtest_donchian_h4("USDJPY=X", pip_unit=0.01, spread_pips=0.3)
    backtest_donchian_h4("EURJPY=X", pip_unit=0.01, spread_pips=0.5)
    backtest_donchian_h4("EURUSD=X", pip_unit=0.0001, spread_pips=0.3)
    backtest_donchian_h4("GBPUSD=X", pip_unit=0.0001, spread_pips=0.5)
    print("-" * 55)
    backtest_gotobi_nakane("USDJPY=X", pip_unit=0.01, spread_pips=0.3)
    backtest_gotobi_nakane("EURJPY=X", pip_unit=0.01, spread_pips=0.5)
