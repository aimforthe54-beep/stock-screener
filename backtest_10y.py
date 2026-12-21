import io
import subprocess
import sys
import time
from typing import Any

for pkg in ("openpyxl", "xlrd"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

BT_CONFIG = {
    "INITIAL_CAPITAL": 3_000_000,
    "MAX_POSITIONS": 3,
    "HISTORY_PERIOD": "730d",
    "MAX_BUDGET": 1_000_000,
    "MIN_TURNOVER_20D": 500_000_000,
    "MIN_VOL_SELLCLIMAX": 500_000,
    "MAX_KAIRI_5MA": 5.0,
    "MAX_DAILY_GAIN": 3.5,
    "MIN_RR_LIMIT": 1.35,
    "MIN_RR_DIRECT": 1.30,
    "MAX_GAP_UP_PCT": 1.5,
    "PRE_PANIC_CRASH_COUNT": 15,
    "MAX_HOLD_DAYS": 10,
    "TAX_RATE": 0.20315,
    "CHUNK_SIZE": 500,
}

HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "w" * 3 + ".jpx.co.jp"

def get_prime_tickers() -> dict[str, str]:
    try:
        url = f"{JPX_BASE}/markets/statistics-equities/misc/01.html"
        res = requests.get(url, headers=HEADERS, timeout=20)
        res.encoding = res.apparent_encoding
        soup = BeautifulSoup(res.text, "html.parser")
        xls_url = next(
            (
                a["href"] if a["href"].startswith("http") else JPX_BASE + a["href"]
                for a in soup.find_all("a", href=True)
                if "data_j" in a["href"] and a["href"].endswith((".xls", ".xlsx"))
            ),
            f"{JPX_BASE}/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xls",
        )
        xls_data = requests.get(xls_url, headers=HEADERS, timeout=20).content
        df = pd.read_excel(io.BytesIO(xls_data))
        tickers = {}
        for _, row in df.iterrows():
            vals = [str(v).strip() for v in row.values]
            if any("プライム" in v for v in vals):
                for i, v in enumerate(vals):
                    if len(v) == 4 and v.isdigit():
                        tickers[f"{v}.T"] = vals[i + 1] if i + 1 < len(vals) else ""
                        break
        return tickers
    except Exception as e:
        print(f"[Error] 銘柄取得失敗: {e}")
        return {}

def fetch_hourly_data(codes: list[str]) -> dict[str, pd.DataFrame]:
    hourly_map: dict[str, pd.DataFrame] = {}
    chunk_size = 200
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        try:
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
                        if df_h.index.tz is None:
                            df_h.index = df_h.index.tz_localize("UTC").tz_convert("Asia/Tokyo")
                        else:
                            df_h.index = df_h.index.tz_convert("Asia/Tokyo")
                        hourly_map[code] = df_h
                except Exception:
                    continue
        except Exception:
            continue
        time.sleep(1.0)
    return hourly_map

def extract_new_ma25_signals(
    code: str,
    name: str,
    df: pd.DataFrame,
    pre_panic_by_date: dict[Any, int],
) -> list[dict[str, Any]]:
    if len(df) < 100:
        return []

    close = df["Close"]
    open_p = df["Open"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    ma5 = close.rolling(5).mean()
    ma25 = close.rolling(25).mean()
    ma75 = close.rolling(75).mean()
    ma25_5d_ago = ma25.shift(5)
    ma25_slope_5d = ((ma25 - ma25_5d_ago) / ma25_5d_ago) * 100

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    vol_20d = vol.rolling(20).mean()
    turnover_20d = (close * vol).rolling(20).mean()

    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()
    recent_low_3d = low.rolling(3).min()

    signals = []
    dates = df.index
    n = len(df)
    short_code = code.replace(".T", "")

    for i in range(80, n - BT_CONFIG["MAX_HOLD_DAYS"] - 1):
        c_now = float(close.iloc[i])
        c_prev = float(close.iloc[i - 1])
        o_now = float(open_p.iloc[i])
        h_now = float(high.iloc[i])
        l_now = float(low.iloc[i])
        v_20 = float(vol_20d.iloc[i])

        if c_now * 100 > BT_CONFIG["MAX_BUDGET"] or float(turnover_20d.iloc[i]) < BT_CONFIG["MIN_TURNOVER_20D"]:
            continue

        m5 = float(ma5.iloc[i])
        m5_prev = float(ma5.iloc[i - 1])
        m25 = float(ma25.iloc[i])
        m25_prev = float(ma25.iloc[i - 1])
        m75 = float(ma75.iloc[i])
        m75_prev = float(ma75.iloc[i - 1])

        is_rpo = (c_now < m5 < m25 < m75) and (m5 < m5_prev) and (m25 < m25_prev) and (m75 < m75_prev)
        kairi_25 = ((c_now - m25) / m25) * 100
        d_key = dates[i]

        if is_rpo and kairi_25 <= -7.0 and v_20 >= BT_CONFIG["MIN_VOL_SELLCLIMAX"]:
            pre_panic_by_date[d_key] = pre_panic_by_date.get(d_key, 0) + 1

        daily_gain = ((c_now - c_prev) / c_prev) * 100 if c_prev > 0 else 0.0
        kairi_5 = ((c_now - m5) / m5) * 100 if m5 > 0 else 99.0
        if daily_gain >= BT_CONFIG["MAX_DAILY_GAIN"] or kairi_5 >= BT_CONFIG["MAX_KAIRI_5MA"]:
            continue

        macd_now = float(macd.iloc[i])
        macd_prev = float(macd.iloc[i - 1])
        is_rebound = (c_now > o_now) or ((c_now - l_now) > (h_now - c_now))

        # 1. 数日前(2〜7営業日前)にMA5とMA25がGCし、現在もMA5 > MA25
        had_recent_gc = (m5 > m25) and any(
            float(ma5.iloc[i - d]) <= float(ma25.iloc[i - d]) for d in range(2, 8)
        )
        # 2. MACDがプラス圏かつ上向き
        is_macd_positive = (macd_now > 0) and (macd_now >= macd_prev)
        # 3. 下ヒゲがMA25を割り込み、終値はMA25上で陽線反発
        is_ma25_wick_bounce = (l_now < m25) and (c_now >= m25) and (c_now > o_now) and is_rebound
        # 4. MA25の傾きが右肩下がりすぎない（5日変化率が-0.1%以上）
        is_ma25_not_falling_hard = float(ma25_slope_5d.iloc[i]) >= -0.1

        if had_recent_gc and is_macd_positive and is_ma25_wick_bounce and is_ma25_not_falling_hard and m25 > m75:
            atr = float(atr14.iloc[i])
            limit_buy = min(max(c_now - atr * 0.35, c_now * 0.985), c_now * 0.994)
            sl_support = float(recent_low_3d.iloc[i]) * 0.997
            sl_limit = max(min(max(sl_support, limit_buy - atr * 1.2), limit_buy * 0.982), limit_buy * 0.945)
            sl_direct = max(min(max(sl_support, c_now - atr * 1.5), c_now * 0.982), c_now * 0.94)

            rr_limit = (limit_buy * 1.03 - limit_buy) / (limit_buy - sl_limit)
            rr_direct = (c_now * 1.03 - c_now) / (c_now - sl_direct)

            signals.append({
                "ticker": code,
                "code": short_code,
                "name": name,
                "signal_date": d_key,
                "sig_idx": i,
                "c_now": c_now,
                "limit_buy": limit_buy,
                "sl_limit": sl_limit,
                "sl_direct": sl_direct,
                "rr_limit": rr_limit,
                "rr_direct": rr_direct,
            })

    return signals
def simulate_ma25_hourly(
    df_daily: pd.DataFrame,
    df_hourly: pd.DataFrame | None,
    sig_idx: int,
    mode: str,
    c_now: float,
    limit_buy: float,
    sl: float,
) -> dict[str, Any] | None:
    if df_hourly is None or df_hourly.empty:
        return None

    n = len(df_daily)
    if sig_idx + 1 >= n:
        return None

    sig_date = df_daily.index[sig_idx].date()
    end_idx = min(sig_idx + BT_CONFIG["MAX_HOLD_DAYS"], n - 1)
    end_date = df_daily.index[end_idx].date()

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

    for ts, bar in day1_bars.iterrows():
        b_open = float(bar["Open"])
        b_low = float(bar["Low"])

        if mode == "limit":
            if ts == day1_bars.index[0] and b_open <= sl:
                return None
            if b_low <= limit_buy:
                actual_entry = min(b_open, limit_buy)
                entry_time = ts
                break
        else:
            max_allowed_open = c_now * (1.0 + BT_CONFIG["MAX_GAP_UP_PCT"] / 100.0)
            if b_open <= sl or b_open > max_allowed_open:
                return None
            actual_entry = b_open
            entry_time = ts
            break

    if actual_entry is None or entry_time is None:
        return None

    actual_tp = actual_entry * 1.03
    actual_sl = min(sl, actual_entry * 0.982)

    after_entry = sub_h.loc[sub_h.index >= entry_time]
    exit_price = None
    exit_date = None

    for ts, bar in after_entry.iterrows():
        b_open = float(bar["Open"])
        b_high = float(bar["High"])
        b_low = float(bar["Low"])

        if ts > entry_time:
            if b_open <= actual_sl:
                exit_price, exit_date = b_open, pd.Timestamp(ts.date())
                break
            if b_open >= actual_tp:
                exit_price, exit_date = b_open, pd.Timestamp(ts.date())
                break

        if b_low <= actual_sl:
            exit_price, exit_date = actual_sl, pd.Timestamp(ts.date())
            break
        if b_high >= actual_tp:
            exit_price, exit_date = actual_tp, pd.Timestamp(ts.date())
            break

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

def simulate_portfolio(
    outcomes: list[dict[str, Any]],
    pre_panic_by_date: dict[Any, int],
) -> dict[str, Any]:
    filtered = [
        s for s in outcomes
        if pre_panic_by_date.get(s["signal_date"], 0) < BT_CONFIG["PRE_PANIC_CRASH_COUNT"]
    ]
    if not filtered:
        return {}

    sorted_sigs = sorted(filtered, key=lambda x: (x["entry_date"], -x["rr"]))
    all_dates = sorted(list({s["entry_date"] for s in sorted_sigs} | {s["exit_date"] for s in sorted_sigs}))

    sigs_by_entry: dict[Any, list[dict[str, Any]]] = {}
    for s in sorted_sigs:
        sigs_by_entry.setdefault(s["entry_date"], []).append(s)

    cash = float(BT_CONFIG["INITIAL_CAPITAL"])
    max_pos = BT_CONFIG["MAX_POSITIONS"]
    tax_rate = BT_CONFIG["TAX_RATE"]

    active_positions: list[dict[str, Any]] = []
    executed_trades: list[dict[str, Any]] = []
    yearly_profit_gross: dict[int, float] = {}
    peak_equity = cash
    max_dd_pct = 0.0

    for current_date in all_dates:
        yr = current_date.year
        remaining = []
        for pos in active_positions:
            if pos["exit_date"] <= current_date:
                gross_pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
                yearly_profit_gross[yr] = yearly_profit_gross.get(yr, 0.0) + gross_pnl
                cash += pos["invested"] + gross_pnl
                executed_trades.append({**pos, "gross_pnl": gross_pnl})
            else:
                remaining.append(pos)
        active_positions = remaining

        total_equity = cash + sum(p["invested"] for p in active_positions)
        if len(active_positions) < max_pos and current_date in sigs_by_entry:
            for sig in sigs_by_entry[current_date]:
                if len(active_positions) >= max_pos:
                    break
                if any(p["code"] == sig["code"] for p in active_positions):
                    continue

                slot_budget = total_equity / max_pos
                unit_cost = sig["entry_price"] * 100
                lots = int(min(slot_budget, cash) // unit_cost)
                if lots >= 1:
                    invested = lots * unit_cost
                    cash -= invested
                    active_positions.append({**sig, "lots": lots, "invested": invested})

        current_equity = cash + sum(p["invested"] for p in active_positions)
        if current_equity > peak_equity:
            peak_equity = current_equity
        dd = ((current_equity - peak_equity) / peak_equity) * 100
        if dd < max_dd_pct:
            max_dd_pct = dd

    for pos in active_positions:
        yr = pos["exit_date"].year
        gross_pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
        yearly_profit_gross[yr] = yearly_profit_gross.get(yr, 0.0) + gross_pnl
        cash += pos["invested"] + gross_pnl
        executed_trades.append({**pos, "gross_pnl": gross_pnl})

    total_tax = sum(max(0.0, pnl) * tax_rate for pnl in yearly_profit_gross.values())
    wins = [t for t in executed_trades if t["gross_pnl"] > 0]
    losses = [t for t in executed_trades if t["gross_pnl"] <= 0]

    return {
        "count": len(executed_trades),
        "win_rate": (len(wins) / len(executed_trades)) * 100 if executed_trades else 0.0,
        "avg_win": sum(t["ret_pct"] for t in wins) / len(wins) if wins else 0.0,
        "avg_loss": sum(t["ret_pct"] for t in losses) / len(losses) if losses else 0.0,
        "final_gross": cash,
        "final_net": cash - total_tax,
        "max_dd_pct": max_dd_pct,
    }

def main() -> None:
    start_time = time.time()
    tickers = get_prime_tickers()
    if not tickers:
        print("銘柄リストが空のため終了します")
        return

    codes = list(tickers.keys())
    daily_map: dict[str, pd.DataFrame] = {}
    ma25_signals: list[dict[str, Any]] = []
    pre_panic_by_date: dict[Any, int] = {}

    chunk_size = BT_CONFIG["CHUNK_SIZE"]
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        data = yf.download(
            chunk,
            period=BT_CONFIG["HISTORY_PERIOD"],
            group_by="ticker",
            threads=True,
            progress=False,
        )
        if data is None or data.empty:
            continue

        is_multi = isinstance(data.columns, pd.MultiIndex)
        for code in chunk:
            try:
                df = data[code].dropna() if is_multi else data.dropna()
                if len(df) >= 100:
                    daily_map[code] = df
                    sigs = extract_new_ma25_signals(code, tickers[code], df, pre_panic_by_date)
                    ma25_signals.extend(sigs)
            except Exception:
                continue

    sig_tickers = sorted(list({s["ticker"] for s in ma25_signals}))
    print(f"新MA25押し目シグナル総数: {len(ma25_signals)}件（対象: {len(sig_tickers)}銘柄）-> 1時間足取得中...")
    hourly_map = fetch_hourly_data(sig_tickers)

    variants = [
        ("① 新MA25押し目（ATR指値）", "limit", BT_CONFIG["MIN_RR_LIMIT"]),
        ("② 新MA25押し目（寄り付き成行・+1.5%上限）", "direct", BT_CONFIG["MIN_RR_DIRECT"]),
    ]

    print("=" * 72)
    print("■ 【新MA25押し目（GC＋MACDプラス＋下ヒゲ反発＋傾きガード）1時間足単体テスト】")
    print("※直近730日 / 初期資金:300万円 / 最大3銘柄同時保有・100株単元複利")
    print("=" * 72)

    for label, mode, min_rr in variants:
        outcomes: list[dict[str, Any]] = []
        for s in ma25_signals:
            rr_val = s["rr_limit"] if mode == "limit" else s["rr_direct"]
            if rr_val < min_rr:
                continue
            sl_val = s["sl_limit"] if mode == "limit" else s["sl_direct"]
            out = simulate_ma25_hourly(
                daily_map[s["ticker"]],
                hourly_map.get(s["ticker"]),
                s["sig_idx"],
                mode,
                s["c_now"],
                s["limit_buy"],
                sl_val,
            )
            if out is not None:
                outcomes.append({**s, **out, "rr": rr_val})

        res = simulate_portfolio(outcomes, pre_panic_by_date)
        if not res:
            print(f"\n{label}\n・約定なし")
            continue

        print(f"\n{label}")
        print(f"・実約定数：{res['count']:,}回 / 勝率：{res['win_rate']:.1f}%（平均勝ち:{res['avg_win']:+.2f}% / 平均負け:{res['avg_loss']:+.2f}%）")
        print(f"・最大ドローダウン：{res['max_dd_pct']:.1f}%")
        print(f"・最終資産（税引前）：{res['final_gross']/10000:,.1f}万円（税引後：{res['final_net']/10000:,.1f}万円）")

    print("\n" + "=" * 72)
    print(f"完了時間: {time.time() - start_time:.1f}秒")

if __name__ == "__main__":
    main()
