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
    "MAX_DROP_30D_HIGH": -10.0,
    "MIN_RR_LIMIT": 1.35,
    "MIN_RR_DIRECT": 1.30,
    "MAX_GAP_UP_PCT": 1.5,
    "PANIC_ALERT_COUNT": 8,
    "PRE_PANIC_CRASH_COUNT": 15,
    "MAX_HOLD_DAYS": 10,
    "TAX_RATE": 0.20315,
    "CHUNK_SIZE": 500,
}

HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"

STRATEGY_PRIORITY = {
    "dsc": 1,
    "ma25": 2,
    "rsi": 3,
    "bb": 4,
}

STRATEGY_LABELS = {
    "dsc": "1位:ディープセリクラ(成行)",
    "ma25": "2位:新MA25押し目(指値)",
    "rsi": "3位:RSI押し目",
    "bb": "4位:BBスクイーズ(指値)",
}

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
def simulate_trade_outcome_hourly(
    df_daily: pd.DataFrame,
    df_hourly: pd.DataFrame | None,
    sig_idx: int,
    strategy: str,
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

    if strategy == "dsc":
        actual_tp = actual_entry * 1.07
        actual_sl = min(sl, actual_entry * 0.95)
    else:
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
def extract_raw_candidates(
    code: str,
    name: str,
    df: pd.DataFrame,
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    rsi_entry_type: str = "direct",
    record_stats: bool = False,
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
    ma25_5d_ago = ma25.shift(5)
    ma25_slope_5d = ((ma25 - ma25_5d_ago) / ma25_5d_ago) * 100
    std20 = close.rolling(20).std()

    bb_upper = ma20 + std20 * 2
    bb_lower = ma20 - std20 * 2
    bb_width = (bb_upper - bb_lower) / ma20

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()

    vol_20d = vol.rolling(20).mean()
    vol_spike_3d = vol.rolling(3).max() / vol_20d.replace(0, float("nan"))
    turnover_20d = (close * vol).rolling(20).mean()
    high_30d = high.rolling(30).max()
    bb_width_q30 = bb_width.rolling(60).quantile(0.30)

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - (100 / (1 + (gain / loss.replace(0, float("nan")))))

    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()
    recent_low_3d = low.rolling(3).min()

    raw_signals = []
    dates = df.index
    n = len(df)
    short_code = code.replace(".T", "")

    for i in range(80, n - BT_CONFIG["MAX_HOLD_DAYS"] - 1):
        c_now = float(close.iloc[i])
        c_prev = float(close.iloc[i - 1])
        o_now = float(open_p.iloc[i])
        h_now = float(high.iloc[i])
        l_now = float(low.iloc[i])
        v_now = float(vol.iloc[i])
        v_20 = float(vol_20d.iloc[i])

        if c_now * 100 > BT_CONFIG["MAX_BUDGET"] or float(turnover_20d.iloc[i]) < BT_CONFIG["MIN_TURNOVER_20D"]:
            continue

        vol_ratio = v_now / v_20 if v_20 > 0 else 0.0
        m5 = float(ma5.iloc[i])
        m5_prev = float(ma5.iloc[i - 1])
        m20 = float(ma20.iloc[i])
        m25 = float(ma25.iloc[i])
        m25_prev = float(ma25.iloc[i - 1])
        m75 = float(ma75.iloc[i])
        m75_prev = float(ma75.iloc[i - 1])

        is_rpo = (c_now < m5 < m25 < m75) and (m5 < m5_prev) and (m25 < m25_prev) and (m75 < m75_prev)
        kairi_25 = ((c_now - m25) / m25) * 100
        ma25_slope = ((m25 - m25_prev) / m25_prev) * 100
        is_rebound = (c_now > o_now) or ((c_now - l_now) > (h_now - c_now))
        bar_range = h_now - l_now
        close_pos = ((c_now - l_now) / bar_range) if bar_range > 0 else 0.5
        is_strong_bull_ma25 = (c_now > o_now) and (close_pos >= 0.60)
        d_key = dates[i]

        if record_stats:
            if is_rpo and kairi_25 <= -7.0 and v_20 >= BT_CONFIG["MIN_VOL_SELLCLIMAX"]:
                pre_panic_by_date[d_key] = pre_panic_by_date.get(d_key, 0) + 1

        atr = float(atr14.iloc[i])
        limit_buy = min(max(c_now - atr * 0.35, c_now * 0.985), c_now * 0.994)
        tp_limit = limit_buy * 1.03
        tp_direct = c_now * 1.03
        tp_dsc = c_now * 1.07

        sl_support = float(recent_low_3d.iloc[i]) * 0.997
        sl_direct = max(min(max(sl_support, c_now - atr * 1.5), c_now * 0.982), c_now * 0.94)
        sl_limit = max(min(max(sl_support, limit_buy - atr * 1.2), limit_buy * 0.982), limit_buy * 0.945)
        sl_dsc = min(max(sl_support, c_now * 0.92), c_now * 0.95)

        rr_limit = (tp_limit - limit_buy) / (limit_buy - sl_limit)
        rr_direct = (tp_direct - c_now) / (c_now - sl_direct)
        rr_dsc = (tp_dsc - c_now) / (c_now - sl_dsc)

        candidates: list[tuple[str, str, float, float, float]] = []

        if (
            v_20 >= BT_CONFIG["MIN_VOL_SELLCLIMAX"]
            and is_rpo
            and l_now <= float(bb_lower.iloc[i])
            and float(vol_spike_3d.iloc[i]) >= 1.8
            and is_rebound
            and ma25_slope <= -0.5
            and kairi_25 <= -15.0
        ):
            if record_stats:
                dsc_count_by_date[d_key] = dsc_count_by_date.get(d_key, 0) + 1
            candidates.append(("dsc", "direct", c_now, sl_dsc, rr_dsc))

        daily_gain = ((c_now - c_prev) / c_prev) * 100 if c_prev > 0 else 0.0
        kairi_5 = ((c_now - m5) / m5) * 100 if m5 > 0 else 99.0
        if daily_gain < BT_CONFIG["MAX_DAILY_GAIN"] and kairi_5 < BT_CONFIG["MAX_KAIRI_5MA"]:
            r_now = float(rsi.iloc[i])
            r_prev = float(rsi.iloc[i - 1])
            macd_now = float(macd.iloc[i])
            macd_prev = float(macd.iloc[i - 1])
            macd_sig_now = float(macd_sig.iloc[i])

            had_recent_gc = (m5 > m25) and any(
                float(ma5.iloc[i - d]) <= float(ma25.iloc[i - d]) for d in range(1, 13)
            )
            if (
                had_recent_gc
                and macd_now > 0
                and macd_now >= macd_prev
                and l_now < m25
                and c_now >= m25
                and is_strong_bull_ma25
                and is_rebound
                and float(ma25_slope_5d.iloc[i]) >= -0.1
                and m25 > m75
                and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
            ):
                candidates.append(("ma25", "limit", limit_buy, sl_limit, rr_limit))

            h30 = float(high_30d.iloc[i])
            drop_from_30d = ((c_now - h30) / h30) * 100 if h30 > 0 else -99.0

            if rsi_entry_type == "direct":
                rsi_mode = "direct"
                rsi_lb = c_now
                rsi_sl = sl_direct
                rsi_rr = rr_direct
                rsi_min_rr = BT_CONFIG["MIN_RR_DIRECT"]
            elif rsi_entry_type == "limit_0":
                rsi_mode = "limit"
                rsi_lb = c_now
                rsi_sl = sl_direct
                rsi_rr = rr_direct
                rsi_min_rr = BT_CONFIG["MIN_RR_DIRECT"]
            elif rsi_entry_type == "limit_05":
                rsi_mode = "limit"
                rsi_lb = c_now * 0.995
                rsi_sl = max(min(max(sl_support, rsi_lb - atr * 1.2), rsi_lb * 0.982), rsi_lb * 0.945)
                rsi_rr = (rsi_lb * 1.03 - rsi_lb) / (rsi_lb - rsi_sl)
                rsi_min_rr = BT_CONFIG["MIN_RR_LIMIT"]
            else:
                rsi_mode = "limit"
                rsi_lb = limit_buy
                rsi_sl = sl_limit
                rsi_rr = rr_limit
                rsi_min_rr = BT_CONFIG["MIN_RR_LIMIT"]

            if (
                m75 > m75_prev and m25 > m75 and r_prev <= 42.0 and r_now > r_prev
                and drop_from_30d >= BT_CONFIG["MAX_DROP_30D_HIGH"]
                and c_now > o_now and is_rebound and rsi_rr >= rsi_min_rr
            ):
                candidates.append(("rsi", rsi_mode, rsi_lb, rsi_sl, rsi_rr))

            if (
                float(bb_width.iloc[i]) <= float(bb_width_q30.iloc[i])
                and macd_now > macd_sig_now and macd_now > macd_prev
                and 45.0 <= r_now <= 65.0
                and m25 >= m25_prev * 0.998 and c_now > m20
                and vol_ratio >= 1.2 and c_now > o_now
                and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
            ):
                candidates.append(("bb", "limit", limit_buy, sl_limit, rr_limit))

        if candidates:
            candidates.sort(key=lambda x: STRATEGY_PRIORITY[x[0]])
            st_key, mode, lb, sl_p, rr_val = candidates[0]
            raw_signals.append({
                "ticker": code,
                "code": short_code,
                "name": name,
                "strategy": st_key,
                "signal_date": d_key,
                "sig_idx": i,
                "mode": mode,
                "c_now": c_now,
                "limit_buy": lb,
                "sl": sl_p,
                "rr": rr_val,
                "vol_ratio": vol_ratio,
            })

    return raw_signals
def run_multi_strategy_simulation(
    all_signals: list[dict[str, Any]],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
) -> dict[str, Any]:
    if not all_signals:
        return {}

    filtered_sigs = []
    skipped_by_guard = 0
    for s in all_signals:
        if s["strategy"] == "dsc":
            if dsc_count_by_date.get(s["signal_date"], 0) < BT_CONFIG["PANIC_ALERT_COUNT"]:
                continue
        if s["strategy"] != "dsc":
            if pre_panic_by_date.get(s["signal_date"], 0) >= BT_CONFIG["PRE_PANIC_CRASH_COUNT"]:
                skipped_by_guard += 1
                continue
        filtered_sigs.append(s)

    sorted_sigs = sorted(
        filtered_sigs,
        key=lambda x: (x["entry_date"], STRATEGY_PRIORITY[x["strategy"]], -x["vol_ratio"]),
    )

    all_dates = sorted(
        list({s["entry_date"] for s in sorted_sigs} | {s["exit_date"] for s in sorted_sigs})
    )

    sigs_by_entry: dict[Any, list[dict[str, Any]]] = {}
    for s in sorted_sigs:
        sigs_by_entry.setdefault(s["entry_date"], []).append(s)

    cash = float(BT_CONFIG["INITIAL_CAPITAL"])
    max_pos = BT_CONFIG["MAX_POSITIONS"]
    tax_rate = BT_CONFIG["TAX_RATE"]

    active_positions: list[dict[str, Any]] = []
    executed_trades: list[dict[str, Any]] = []
    yearly_equity: dict[int, float] = {}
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
        yearly_equity[yr] = current_equity

    for pos in active_positions:
        yr = pos["exit_date"].year
        gross_pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
        yearly_profit_gross[yr] = yearly_profit_gross.get(yr, 0.0) + gross_pnl
        cash += pos["invested"] + gross_pnl
        executed_trades.append({**pos, "gross_pnl": gross_pnl})
        yearly_equity[yr] = cash

    total_tax = sum(max(0.0, pnl) * tax_rate for pnl in yearly_profit_gross.values())
    final_gross = cash
    final_net = cash - total_tax

    wins = [t for t in executed_trades if t["gross_pnl"] > 0]
    losses = [t for t in executed_trades if t["gross_pnl"] <= 0]
    win_rate = (len(wins) / len(executed_trades)) * 100 if executed_trades else 0.0
    avg_win = sum(t["ret_pct"] for t in wins) / len(wins) if wins else 0.0
    avg_loss = sum(t["ret_pct"] for t in losses) / len(losses) if losses else 0.0

    gross_profit_sum = sum(t["gross_pnl"] for t in wins)
    gross_loss_sum = abs(sum(t["gross_pnl"] for t in losses))
    pf = (gross_profit_sum / gross_loss_sum) if gross_loss_sum > 0 else 99.9

    by_strategy: dict[str, dict[str, Any]] = {}
    for k in STRATEGY_PRIORITY.keys():
        st_trades = [t for t in executed_trades if t["strategy"] == k]
        st_wins = [t for t in st_trades if t["gross_pnl"] > 0]
        by_strategy[k] = {
            "count": len(st_trades),
            "win_rate": (len(st_wins) / len(st_trades)) * 100 if st_trades else 0.0,
            "pnl": sum(t["gross_pnl"] for t in st_trades),
        }

    return {
        "executed_count": len(executed_trades),
        "skipped_by_guard": skipped_by_guard,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "pf": pf,
        "final_gross": final_gross,
        "final_net": final_net,
        "max_dd_pct": max_dd_pct,
        "yearly_equity": yearly_equity,
        "yearly_profit_gross": yearly_profit_gross,
        "by_strategy": by_strategy,
    }

def print_summary(title: str, res: dict[str, Any]) -> None:
    print("=" * 72)
    print(f"■ {title}")
    print("=" * 72)
    if not res:
        print("・約定なし")
        return
    print(f"・実約定数：{res['executed_count']:,}回（予兆回避スキップ：{res['skipped_by_guard']:,}回）")
    print(f"・全体勝率：{res['win_rate']:.1f}%（平均勝ち:{res['avg_win']:+.2f}% / 平均負け:{res['avg_loss']:+.2f}% / PF:{res['pf']:.2f}）")
    print(f"・最大ドローダウン：{res['max_dd_pct']:.1f}%")
    print(f"・最終資産（税引前）：{res['final_gross']/10000:,.1f}万円")
    print(f"・最終資産（税引後）：{res['final_net']/10000:,.1f}万円")
    print("\n【戦略別パフォーマンス内訳（1時間足ベース）】")
    for k, st in res["by_strategy"].items():
        print(f"  - {STRATEGY_LABELS[k]:<26}：約定 {st['count']:>4}回 / 勝率 {st['win_rate']:>5.1f}% / 損益 {st['pnl']/10000:>+7.1f}万円")

    print("\n【年別資産推移（税引前）】")
    for yr in sorted(res["yearly_equity"].keys()):
        eq = res["yearly_equity"][yr]
        pnl = res["yearly_profit_gross"].get(yr, 0.0)
        print(f"  - {yr}年：年末資産 {eq/10000:>7,.1f}万円 (年間損益 {pnl/10000:>+6,.1f}万円)")

def main() -> None:
    start_time = time.time()
    tickers = get_prime_tickers()
    if not tickers:
        print("銘柄リストが空のため終了します")
        return

    codes = list(tickers.keys())
    daily_map: dict[str, pd.DataFrame] = {}
    raw_direct: list[dict[str, Any]] = []
    raw_lim0: list[dict[str, Any]] = []
    raw_lim05: list[dict[str, Any]] = []
    raw_lim_atr: list[dict[str, Any]] = []
    pre_panic_by_date: dict[Any, int] = {}
    dsc_count_by_date: dict[Any, int] = {}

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
                    raw_direct.extend(extract_raw_candidates(code, tickers[code], df, pre_panic_by_date, dsc_count_by_date, "direct", True))
                    raw_lim0.extend(extract_raw_candidates(code, tickers[code], df, pre_panic_by_date, dsc_count_by_date, "limit_0", False))
                    raw_lim05.extend(extract_raw_candidates(code, tickers[code], df, pre_panic_by_date, dsc_count_by_date, "limit_05", False))
                    raw_lim_atr.extend(extract_raw_candidates(code, tickers[code], df, pre_panic_by_date, dsc_count_by_date, "limit_atr", False))
            except Exception:
                continue

    all_sig_tickers = sorted(list({c["ticker"] for c in (raw_direct + raw_lim0 + raw_lim05 + raw_lim_atr)}))
    print(f"比較検証開始（対象: {len(all_sig_tickers)}銘柄）-> 1時間足取得中...")
    hourly_map = fetch_hourly_data(all_sig_tickers)

    outcome_cache: dict[tuple[str, int, str, str, float], dict[str, Any] | None] = {}

    def eval_candidates(cands: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out_list = []
        for c in cands:
            key = (c["ticker"], c["sig_idx"], c["strategy"], c["mode"], round(c["limit_buy"], 2))
            if key not in outcome_cache:
                outcome_cache[key] = simulate_trade_outcome_hourly(
                    daily_map[c["ticker"]],
                    hourly_map.get(c["ticker"]),
                    c["sig_idx"],
                    c["strategy"],
                    c["mode"],
                    c["c_now"],
                    c["limit_buy"],
                    c["sl"],
                )
            res_o = outcome_cache[key]
            if res_o is not None:
                out_list.append({**c, **res_o})
        return out_list

    res_1 = run_multi_strategy_simulation(eval_candidates(raw_direct), pre_panic_by_date, dsc_count_by_date)
    res_2 = run_multi_strategy_simulation(eval_candidates(raw_lim0), pre_panic_by_date, dsc_count_by_date)
    res_3 = run_multi_strategy_simulation(eval_candidates(raw_lim05), pre_panic_by_date, dsc_count_by_date)
    res_4 = run_multi_strategy_simulation(eval_candidates(raw_lim_atr), pre_panic_by_date, dsc_count_by_date)

    print_summary("① 現行（RSI押し目＝翌朝寄り成行・上限+1.5%）", res_1)
    print()
    print_summary("② RSI指値（前日終値ちょうど 0.0%）", res_2)
    print()
    print_summary("③ RSI指値（前日終値 -0.5%）", res_3)
    print()
    print_summary("④ RSI指値（ATR連動指値：MA25・BBと同じ）", res_4)
    print("=" * 72)
    print(f"完了時間: {time.time() - start_time:.1f}秒")

if __name__ == "__main__":
    main()
