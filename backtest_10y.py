def fetch_hourly_data(codes: list[str]) -> dict[str, pd.DataFrame]:
    """直近730日（約2年）の1時間足データをチャンク分割で取得"""
    hourly_map: dict[str, pd.DataFrame] = {}
    chunk_size = 200  # 1時間足はデータ量が多いため200銘柄ずつ取得
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        data = yf.download(
            chunk,
            period="730d",
            interval="1h",
            group_by="ticker",
            threads=True,
            progress=False,
        )
        if data is None or data.empty:
            continue
        is_multi = isinstance(data.columns, pd.MultiIndex)
        for code in chunk:
            try:
                df_h = data[code].dropna() if is_multi else data.dropna()
                if not df_h.empty:
                    # タイムゾーンをJSTに統一して日付比較しやすくする
                    if df_h.index.tz is None:
                        df_h.index = df_h.index.tz_localize("UTC").tz_convert("Asia/Tokyo")
                    else:
                        df_h.index = df_h.index.tz_convert("Asia/Tokyo")
                    hourly_map[code] = df_h
            except Exception:
                continue
        time.sleep(1.0)  # Yahoo Financeのアクセス制限(Rate Limit)回避
    return hourly_map


def simulate_trade_outcome_hourly(
    df_daily: pd.DataFrame,
    df_hourly: pd.DataFrame,
    sig_idx: int,
    mode: str,
    limit_buy: float,
    sl: float,
    tp: float,
) -> dict[str, Any] | None:
    """1時間足を用いた精密な約定・利確・損切り判定（直近730日分用）"""
    n = len(df_daily)
    if sig_idx + 1 >= n:
        return None

    sig_date = df_daily.index[sig_idx].date()
    end_idx = min(sig_idx + BT_CONFIG["MAX_HOLD_DAYS"], n - 1)
    end_date = df_daily.index[end_idx].date()

    # シグナル翌営業日〜最大保有日までの1時間足を抽出
    mask = (df_hourly.index.date > sig_date) & (df_hourly.index.date <= end_date)
    sub_h = df_hourly.loc[mask]
    if sub_h.empty:
        return None

    first_day = sub_h.index.date[0]
    day1_bars = sub_h[sub_h.index.date == first_day]
    if day1_bars.empty:
        return None

    actual_entry = None
    entry_time = None

    # 1. 翌営業日（day1）の1時間足ごとの約定判定
    for ts, bar in day1_bars.iterrows():
        b_open = float(bar["Open"])
        b_low = float(bar["Low"])

        if mode == "limit":
            # 寄り付き（最初の足）で既に損切りライン以下なら見送り
            if ts == day1_bars.index[0] and b_open <= sl:
                return None
            if b_low <= limit_buy:
                actual_entry = min(b_open, limit_buy)
                entry_time = ts
                break
        else:
            # 成行（direct）は最初の足の始値で約定
            if b_open <= sl:
                return None
            actual_entry = b_open
            entry_time = ts
            break

    if actual_entry is None or entry_time is None:
        return None

    # 2. 約定した時間足（entry_time）以降で、利確と損切りのどちらに先に触れたか判定
    after_entry = sub_h.loc[sub_h.index >= entry_time]
    exit_price = None
    exit_date = None

    for ts, bar in after_entry.iterrows():
        b_open = float(bar["Open"])
        b_high = float(bar["High"])
        b_low = float(bar["Low"])

        # 約定足より後の足で、窓を開けてSL/TPを超えた場合
        if ts > entry_time:
            if b_open <= sl:
                exit_price, exit_date = b_open, pd.Timestamp(ts.date())
                break
            if b_open >= tp:
                exit_price, exit_date = b_open, pd.Timestamp(ts.date())
                break

        # 1時間足の中でSLとTPの両方に触れた場合は保守的にSL優先
        if b_low <= sl:
            exit_price, exit_date = sl, pd.Timestamp(ts.date())
            break
        if b_high >= tp:
            exit_price, exit_date = tp, pd.Timestamp(ts.date())
            break

    # 期間内に決済されなければ最終日の大引け価格で決済
    if exit_price is None:
        last_bar = after_entry.iloc[-1]
        exit_price = float(last_bar["Close"])
        exit_date = pd.Timestamp(after_entry.index[-1].date())

    ret_pct = ((exit_price - actual_entry) / actual_entry) * 100
    return {
        "entry_date": pd.Timestamp(entry_time.date()),
        "exit_date": exit_date,
        "entry_price": actual_entry,
        "ret_pct": ret_pct,
    }
