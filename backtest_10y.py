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

def extract_bb_signals(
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
    ma20 = close.rolling(20).mean()
    ma25 = close.rolling(25).mean()
    ma75 = close.rolling(75).mean()
    std20 = close.rolling(20).std()

    bb_upper = ma20 + std20 * 2
    bb_lower = ma20 - std20 * 2
    bb_width = (bb_upper - bb_lower) / ma20
    bb_width_q30 = bb_width.rolling(60).quantile(0.30)

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - (100 / (1 + (gain / loss.replace(0, float("nan")))))

    high_5d_prev = high.rolling(5).max().shift(1)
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
        v_20 = float(vol_20d.iloc[i])

        if c_now * 100 > BT_CONFIG["MAX_BUDGET"] or float(turnover_20d.iloc[i]) < BT_CONFIG["MIN_TURNOVER_20D"]:
            continue

        m5 = float(ma5.iloc[i])
        m5_prev = float(ma5.iloc[i - 1])
        m20 = float(ma20.iloc[i])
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
        macd_sig_now = float(macd_sig.iloc[i])
        r_now = float(rsi.iloc[i])

        # ベース：BBスクイーズ ＋ RSI 45〜65適正圏限定
        if (
            float(bb_width.iloc[i]) <= float(bb_width_q30.iloc[i])
            and macd_now > macd_sig_now
            and macd_now > macd_prev
            and 45.0 <= r_now <= 65.0
            and m25 >= m25_prev * 0.998
            and c_now > m20
        ):
            atr = float(atr14.iloc[i])
            limit_buy = min(max(c_now - atr * 0.35, c_now * 0.985), c_now * 0.994)
            sl_support = float(recent_low_3d.iloc[i]) * 0.997
            sl_limit = max(min(max(sl_support, limit_buy - atr * 1.2), limit_buy * 0.982), limit_buy * 0.945)
            rr_limit = (limit_buy * 1.03 - limit_buy) / (limit_buy - sl_limit)

            if rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]:
                body = c_now - o_now
                upper_wick = h_now - max(c_now, o_now)
                signals.append({
                    "ticker": code,
                    "code": short_code,
                    "name": name,
                    "signal_date": d_key,
                    "sig_idx": i,
                    "limit_buy": limit_buy,
                    "sl_limit": sl_limit,
                    "rr_limit": rr_limit,
                    "cond_a_po": (m5 > m25 > m75) and (m75 > m75_prev),
                    "cond_b_candle": (body > 0) and (upper_wick < body),
                    "cond_c_break5d": c_now >= float(high_5d_prev.iloc[i]),
                })

    return signals
def simulate_bb_hourly(
    df_daily: pd.DataFrame,
    df_hourly: pd.DataFrame | None,
    sig_idx: int,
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

        if ts == day1_bars.index[0] and b_open <= sl:
            return None
        if b_low <= limit_buy:
            actual_entry = min(b_open, limit_buy)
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

    sorted_sigs = sorted(filtered, key=lambda x: (x["entry_date"], -x["rr_limit"]))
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
    bb_signals: list[dict[str, Any]] = []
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
                    sigs = extract_bb_signals(code, tickers[code], df, pre_panic_by_date)
                    bb_signals.extend(sigs)
            except Exception:
                continue

    sig_tickers = sorted(list({s["ticker"] for s in bb_signals}))
    print(f"BB(RSI45-65)候補総数: {len(bb_signals)}件（対象: {len(sig_tickers)}銘柄）-> 1時間足取得中...")
    hourly_map = fetch_hourly_data(sig_tickers)

    all_outcomes: list[dict[str, Any]] = []
    for s in bb_signals:
        out = simulate_bb_hourly(
            daily_map[s["ticker"]],
            hourly_map.get(s["ticker"]),
            s["sig_idx"],
            s["limit_buy"],
            s["sl_limit"],
        )
        if out is not None:
            all_outcomes.append({**s, **out})

    variants = [
        ("① 現行RSI45-65ベース", lambda x: True),
        ("② ＋A: パーフェクトオーダー(5>25>75 & 75上向き)", lambda x: x["cond_a_po"]),
        ("③ ＋B: 陽線かつ上ヒゲ短い(実体 > 上ヒゲ)", lambda x: x["cond_b_candle"]),
        ("④ ＋C: 直近5日高値ブレイク(終値 >= 5日高値)", lambda x: x["cond_c_break5d"]),
        ("⑤ ＋A & B 複合（PO ＋ 上ヒゲ短い陽線）", lambda x: x["cond_a_po"] and x["cond_b_candle"]),
    ]

    print("=" * 72)
    print("■ 【BBスクイーズ(RSI45-65) さらなる勝率向上フィルタ比較（直近730日・1h）】")
    print("※初期資金:300万円 / 最大3銘柄同時保有・100株単元複利 / ATR指値")
    print("=" * 72)

    for label, cond_fn in variants:
        sub_outcomes = [o for o in all_outcomes if cond_fn(o)]
        res = simulate_portfolio(sub_outcomes, pre_panic_by_date)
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
