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
    "INITIAL_CAPITAL": 3_000_000,  # 初期資金 300万円
    "MAX_POSITIONS": 3,            # 最大同時保有数（1枠＝総資産の1/3）
    "HISTORY_PERIOD": "10y",       # バックテスト期間：10年
    "MAX_BUDGET": 1_000_000,
    "MIN_TURNOVER_20D": 500_000_000,
    "MIN_VOL_SELLCLIMAX": 500_000,
    "MAX_KAIRI_5MA": 5.0,
    "MAX_DAILY_GAIN": 3.5,
    "MAX_DROP_30D_HIGH": -10.0,    # RSI押し目用：過去30日高値から-10%超崩れた銘柄は除外
    "MIN_RR_LIMIT": 1.35,
    "MIN_RR_DIRECT": 1.30,
    "PANIC_ALERT_COUNT": 8,        # ディープセリクラは同日8件以上発生（総悲観）のみ採用
    "PRE_PANIC_CRASH_COUNT": 15,
    "MAX_HOLD_DAYS": 10,
    "TAX_RATE": 0.20315,
    "CHUNK_SIZE": 500,
}

HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "w" * 3 + ".jpx.co.jp"

STRATEGY_PRIORITY = {
    "dsc": 1,
    "rsi": 2,
    "elliott": 3,
    "sc": 4,
    "ma25": 5,
    "nh": 6,
    "bb": 7,
}

STRATEGY_LABELS = {
    "dsc": "1位:ディープセリクラ(総悲観限定)",
    "rsi": "2位:RSI押し目(30日高値-10%以内)",
    "elliott": "3位:エリオット第3波",
    "sc": "4位:セリクラ",
    "ma25": "5位:MA25押し目",
    "nh": "6位:52週新高値",
    "bb": "7位:BBスクイーズMACD",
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

def simulate_trade_outcome(
    df: pd.DataFrame, sig_idx: int, mode: str, limit_buy: float, sl: float, tp: float
) -> dict[str, Any] | None:
    """翌営業日(sig_idx+1)の約定判定から最大保有日数までの損益をリアル再現"""
    n = len(df)
    if sig_idx + 1 >= n:
        return None

    next_open = float(df["Open"].iloc[sig_idx + 1])
    next_low = float(df["Low"].iloc[sig_idx + 1])

    if mode == "limit":
        if next_low > limit_buy or next_open <= sl:
            return None
        actual_entry = min(next_open, limit_buy)
    else:
        if next_open <= sl:
            return None
        actual_entry = next_open

    entry_date = df.index[sig_idx + 1]
    exit_price = None
    exit_date = None

    max_hold = min(BT_CONFIG["MAX_HOLD_DAYS"], n - (sig_idx + 1))
    for hold in range(max_hold):
        idx = sig_idx + 1 + hold
        d_open = float(df["Open"].iloc[idx])
        d_high = float(df["High"].iloc[idx])
        d_low = float(df["Low"].iloc[idx])
        d_close = float(df["Close"].iloc[idx])

        if hold > 0 and d_open <= sl:
            exit_price, exit_date = d_open, df.index[idx]
            break
        if hold > 0 and d_open >= tp:
            exit_price, exit_date = d_open, df.index[idx]
            break
        if d_low <= sl:
            exit_price, exit_date = sl, df.index[idx]
            break
        if d_high >= tp:
            exit_price, exit_date = tp, df.index[idx]
            break
        if hold == max_hold - 1:
            exit_price, exit_date = d_close, df.index[idx]

    if exit_price is None:
        return None

    ret_pct = ((exit_price - actual_entry) / actual_entry) * 100
    return {
        "entry_date": entry_date,
        "exit_date": exit_date,
        "entry_price": actual_entry,
        "ret_pct": ret_pct,
    }
def extract_all_signals(
    code: str,
    name: str,
    df: pd.DataFrame,
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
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

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()

    vol_20d = vol.rolling(20).mean()
    vol_spike_3d = vol.rolling(3).max() / vol_20d.replace(0, float("nan"))
    turnover_20d = (close * vol).rolling(20).mean()
    high_52w = high.shift(1).rolling(250, min_periods=80).max()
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
        m20 = float(ma20.iloc[i])
        m25 = float(ma25.iloc[i])
        m25_prev = float(ma25.iloc[i - 1])
        m75 = float(ma75.iloc[i])
        m75_prev = float(ma75.iloc[i - 1])

        is_rpo = (c_now < m5 < m25 < m75) and (m5 < m5_prev) and (m25 < m25_prev) and (m75 < m75_prev)
        kairi_25 = ((c_now - m25) / m25) * 100
        ma25_slope = ((m25 - m25_prev) / m25_prev) * 100
        is_rebound = (c_now > o_now) or ((c_now - l_now) > (h_now - c_now))
        d_key = dates[i]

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

        rr_limit = (tp_limit - limit_buy) / (limit_buy - sl_limit)
        rr_direct = (tp_direct - c_now) / (c_now - sl_direct)
        rr_dsc = (tp_dsc - c_now) / (c_now - sl_direct)

        candidates: list[tuple[str, str, float, float, float, float]] = []

        # 1. ディープセリクラ（後で同日8件以上発生の総悲観日のみに絞り込む） & 4. セリクラ
        if (
            v_20 >= BT_CONFIG["MIN_VOL_SELLCLIMAX"]
            and is_rpo
            and l_now <= float(bb_lower.iloc[i])
            and float(vol_spike_3d.iloc[i]) >= 1.8
            and is_rebound
        ):
            if ma25_slope <= -0.5 and kairi_25 <= -15.0 and rr_dsc >= 1.2:
                dsc_count_by_date[d_key] = dsc_count_by_date.get(d_key, 0) + 1
                candidates.append(("dsc", "direct", limit_buy, sl_direct, tp_dsc, rr_dsc))
            elif kairi_25 <= -10.0 and rr_direct >= BT_CONFIG["MIN_RR_DIRECT"]:
                candidates.append(("sc", "direct", limit_buy, sl_direct, tp_direct, rr_direct))

        # 急騰＆高値掴み除外（順張り・押し目系）
        daily_gain = ((c_now - c_prev) / c_prev) * 100 if c_prev > 0 else 0.0
        kairi_5 = ((c_now - m5) / m5) * 100 if m5 > 0 else 99.0
        if daily_gain < BT_CONFIG["MAX_DAILY_GAIN"] and kairi_5 < BT_CONFIG["MAX_KAIRI_5MA"]:
            r_now = float(rsi.iloc[i])
            r_prev = float(rsi.iloc[i - 1])
            macd_now = float(macd.iloc[i])
            macd_prev = float(macd.iloc[i - 1])
            macd_sig_now = float(macd_sig.iloc[i])

            # 2. RSI押し目（75MA上向き × RSI42以下反転 × 過去30日高値からの下落が-10%以内）
            h30 = float(high_30d.iloc[i])
            drop_from_30d = ((c_now - h30) / h30) * 100 if h30 > 0 else -99.0
            if (
                m75 > m75_prev and m25 > m75 and r_prev <= 42.0 and r_now > r_prev
                and drop_from_30d >= BT_CONFIG["MAX_DROP_30D_HIGH"]
                and c_now > o_now and is_rebound and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
            ):
                candidates.append(("rsi", "limit", limit_buy, sl_limit, tp_limit, rr_limit))

            # 3. エリオット第3波初動
            if (
                c_now > o_now and c_now > m5 and c_prev <= m5_prev and c_now > m75
                and m25 > m25_prev and macd_now > macd_prev and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
            ):
                win_start = i - 59
                low_slice = low.iloc[win_start : i - 4]
                w1_start = int(low_slice.values.argmin()) + win_start
                w1_low = float(low.iloc[w1_start])
                if w1_start < i - 2:
                    high_slice = high.iloc[w1_start + 1 : i]
                    if not high_slice.empty:
                        w1_peak = int(high_slice.values.argmax()) + w1_start + 1
                        w1_high = float(high.iloc[w1_peak])
                        if i - w1_peak >= 3 and w1_low > 0:
                            w1_gain = ((w1_high - w1_low) / w1_low) * 100
                            if 15.0 <= w1_gain <= 40.0:
                                pb_low = float(low.iloc[w1_peak + 1 : i + 1].min())
                                ret_fib = (w1_high - pb_low) / (w1_high - w1_low)
                                if 0.45 <= ret_fib <= 0.65:
                                    w1_vol = float(vol.iloc[max(w1_start, w1_peak - 2) : w1_peak + 2].max())
                                    w2_vol = float(vol.iloc[w1_peak + 1 : i].mean())
                                    if w1_vol > 0 and w2_vol <= w1_vol * 0.60:
                                        candidates.append(("elliott", "limit", limit_buy, sl_limit, tp_limit, rr_limit))

            # 5. MA25厳密タッチ
            if m25 > m25_prev and m25 > m75 and r_now <= 50.0 and macd_now > macd_prev and c_now > o_now:
                r_low3 = float(recent_low_3d.iloc[i])
                if (r_low3 <= m25 * 1.005) and (r_low3 >= m25 * 0.97) and c_now > m5 and rr_direct >= BT_CONFIG["MIN_RR_DIRECT"]:
                    candidates.append(("ma25", "direct", limit_buy, sl_direct, tp_direct, rr_direct))
                elif (l_now <= m25 * 1.005) and (c_now >= m25 * 0.985) and is_rebound and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]:
                    candidates.append(("ma25", "limit", limit_buy, sl_limit, tp_limit, rr_limit))

            # 6. 52週新高値ブレイク
            h52 = float(high_52w.iloc[i]) if pd.notna(high_52w.iloc[i]) else 9999999.0
            if c_now > h52 and v_20 > 0 and (float(vol.iloc[i]) / v_20) >= 1.5 and c_now > o_now and (h_now - c_now) <= (c_now - o_now) and rr_direct >= BT_CONFIG["MIN_RR_DIRECT"]:
                candidates.append(("nh", "direct", limit_buy, sl_direct, tp_direct, rr_direct))

            # 7. BBスクイーズ＋MACD
            if (
                float(bb_width.iloc[i]) <= float(bb_width_q30.iloc[i])
                and macd_now > macd_sig_now and macd_now > macd_prev
                and m25 >= m25_prev * 0.998 and c_now > m20 and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
            ):
                candidates.append(("bb", "limit", limit_buy, sl_limit, tp_limit, rr_limit))

        if candidates:
            candidates.sort(key=lambda x: STRATEGY_PRIORITY[x[0]])
            st_key, mode, lb, sl_p, tp_p, rr_val = candidates[0]
            outcome = simulate_trade_outcome(df, i, mode, lb, sl_p, tp_p)
            if outcome is not None:
                signals.append({
                    "strategy": st_key,
                    "signal_date": d_key,
                    "code": short_code,
                    "name": name,
                    "rr": rr_val,
                    **outcome,
                })

    return signals
def run_multi_strategy_simulation(
    all_signals: list[dict[str, Any]],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    use_cash_guard: bool = False,
) -> dict[str, Any]:
    """種銭300万円・最大3銘柄同時保有・100株単元複利（ディープセリクラは総悲観8件以上のみ採用）"""
    if not all_signals:
        return {}

    filtered_sigs = []
    skipped_by_guard = 0
    for s in all_signals:
        # ディープセリクラは同日8件以上発生（総悲観アラート日）のみ採用し、個別悪材料の1〜7件日は除外
        if s["strategy"] == "dsc":
            if dsc_count_by_date.get(s["signal_date"], 0) < BT_CONFIG["PANIC_ALERT_COUNT"]:
                continue

        if use_cash_guard and s["strategy"] != "dsc":
            if pre_panic_by_date.get(s["signal_date"], 0) >= BT_CONFIG["PRE_PANIC_CRASH_COUNT"]:
                skipped_by_guard += 1
                continue
        filtered_sigs.append(s)

    sorted_sigs = sorted(
        filtered_sigs,
        key=lambda x: (x["entry_date"], STRATEGY_PRIORITY[x["strategy"]], -x["rr"]),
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

    years_count = max(len(yearly_equity), 1)
    cagr_net = ((final_net / BT_CONFIG["INITIAL_CAPITAL"]) ** (1.0 / years_count) - 1.0) * 100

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
        "final_gross": final_gross,
        "final_net": final_net,
        "cagr_net": cagr_net,
        "max_dd_pct": max_dd_pct,
        "yearly_equity": yearly_equity,
        "yearly_profit_gross": yearly_profit_gross,
        "by_strategy": by_strategy,
    }

def main() -> None:
    start_time = time.time()
    tickers = get_prime_tickers()
    if not tickers:
        print("銘柄リストが空のため終了します")
        return

    codes = list(tickers.keys())
    all_signals: list[dict[str, Any]] = []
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
                sigs = extract_all_signals(code, tickers[code], df, pre_panic_by_date, dsc_count_by_date)
                all_signals.extend(sigs)
            except Exception:
                continue

    res_full = run_multi_strategy_simulation(all_signals, pre_panic_by_date, dsc_count_by_date, use_cash_guard=False)
    res_guard = run_multi_strategy_simulation(all_signals, pre_panic_by_date, dsc_count_by_date, use_cash_guard=True)
    elapsed = time.time() - start_time

    print("=" * 68)
    print(f"■ 【精鋭7戦略 10年バックテスト結果（30日高値-10%以内＆総悲観限定）】（{elapsed:.1f}秒）")
    print(f"※初期資金:300万円 / 最大3銘柄同時保有・100株単元複利 / Discord通知なし")
    print("=" * 68)

    for label, res in [
        ("【メイン：フル稼働（30日高値-10%以内 ＋ 総悲観8件限定）】", res_full),
        ("【比較：ディープ予兆時は新規買い見送り（現金温存）】", res_guard),
    ]:
        if not res:
            continue
        print(f"\n{label}")
        print(f"・実約定数：{res['executed_count']:,}回（予兆回避スキップ：{res['skipped_by_guard']:,}回）")
        print(f"・勝率：{res['win_rate']:.1f}%（平均勝ち:{res['avg_win']:+.2f}% / 平均負け:{res['avg_loss']:+.2f}%）")
        print(f"・最大ドローダウン：{res['max_dd_pct']:.1f}%")
        print(f"・10年後資産（税引前）：{res['final_gross']/10000:,.1f}万円")
        print(f"・10年後資産（税引後）：{res['final_net']/10000:,.1f}万円（年率CAGR：{res['cagr_net']:+.1f}%）")

    if res_full:
        print("\n" + "-" * 68)
        print("【メイン（フル稼働）戦略別パフォーマンス内訳】")
        for k, st in res_full["by_strategy"].items():
            print(f"・{STRATEGY_LABELS[k]:<28}：約定 {st['count']:>4}回 / 勝率 {st['win_rate']:>5.1f}% / 累計損益 {st['pnl']/10000:>+8.1f}万円")

        print("\n" + "-" * 68)
        print("【メイン（フル稼働）年別資産推移（税引前）】")
        for yr in sorted(res_full["yearly_equity"].keys()):
            eq = res_full["yearly_equity"][yr]
            pnl = res_full["yearly_profit_gross"].get(yr, 0.0)
            print(f"・{yr}年：年末資産 {eq/10000:>8,.1f}万円 (年間損益 {pnl/10000:>+7,.1f}万円)")
    print("=" * 68)

if __name__ == "__main__":
    main()
