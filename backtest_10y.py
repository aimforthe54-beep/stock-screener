import datetime
import io
import logging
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

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

BT_CONFIG = {
    "INITIAL_CAPITAL": 3_000_000,
    "MAX_POSITIONS": 3,
    "HISTORY_PERIOD": "725d",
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
    "PRE_PANIC_RPO_RATIO": 35.0,
    "MAX_HOLD_DAYS": 10,
    "TAX_RATE": 0.20315,
    "CHUNK_SIZE": 400,
}

HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"

def get_prime_tickers() -> dict[str, str]:
    try:
        url = f"{JPX_BASE}/markets/statistics-equities/misc/01.html"
        res = requests.get(url, headers=HEADERS, timeout=25)
        res.raise_for_status()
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
        xls_res = requests.get(xls_url, headers=HEADERS, timeout=25)
        xls_res.raise_for_status()
        df = pd.read_excel(io.BytesIO(xls_res.content))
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

def extract_df(data: pd.DataFrame, code: str) -> pd.DataFrame | None:
    try:
        if isinstance(data.columns, pd.MultiIndex):
            if code in data.columns.get_level_values(0):
                df = data[code].copy()
            elif code in data.columns.get_level_values(1):
                df = data.xs(code, axis=1, level=1).copy()
            else:
                return None
        else:
            df = data.copy()
        req = ["Open", "High", "Low", "Close", "Volume"]
        if not all(c in df.columns for c in req):
            return None
        return df[req].dropna()
    except Exception:
        return None

def fetch_hourly_data(codes: list[str]) -> dict[str, pd.DataFrame]:
    hourly_map: dict[str, pd.DataFrame] = {}
    chunk_size = 200
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        try:
            data = yf.download(
                chunk,
                period=BT_CONFIG["HISTORY_PERIOD"],
                interval="1h",
                group_by="ticker",
                threads=True,
                progress=False,
                auto_adjust=False,
            )
            if data is None or data.empty:
                continue
            for code in chunk:
                df_h = extract_df(data, code)
                if df_h is not None and not df_h.empty:
                    if df_h.index.tz is None:
                        df_h.index = df_h.index.tz_localize("UTC").tz_convert("Asia/Tokyo")
                    else:
                        df_h.index = df_h.index.tz_convert("Asia/Tokyo")
                    hourly_map[code] = df_h
        except Exception:
            continue
        time.sleep(0.8)
    return hourly_map
def extract_all_signals(
    code: str,
    name: str,
    df: pd.DataFrame,
    market_by_date: dict[Any, dict[str, int]],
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
    bb_width = (bb_upper - bb_lower) / ma20.replace(0, float("nan"))
    bb_width_q30 = bb_width.rolling(60).quantile(0.30)

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()

    high_30d = high.rolling(30).max()
    vol_20d = vol.rolling(20).mean()
    vol_spike_3d = vol.rolling(3).max() / vol_20d.replace(0, float("nan"))
    turnover_20d = (close * vol).rolling(20).mean()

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

        if c_now <= 0 or c_prev <= 0:
            continue
        if c_now * 100 > BT_CONFIG["MAX_BUDGET"] or float(turnover_20d.iloc[i]) < BT_CONFIG["MIN_TURNOVER_20D"]:
            continue

        d_key = dates[i]
        m_stat = market_by_date.setdefault(d_key, {"valid": 0, "rpo": 0, "pre_panic": 0, "raw_dsc": 0})
        m_stat["valid"] += 1

        m5 = float(ma5.iloc[i])
        m5_prev = float(ma5.iloc[i - 1])
        m20 = float(ma20.iloc[i])
        m25 = float(ma25.iloc[i])
        m25_prev = float(ma25.iloc[i - 1])
        m25_5d = float(ma25.iloc[i - 5])
        m75 = float(ma75.iloc[i])
        m75_prev = float(ma75.iloc[i - 1])

        is_rpo = (c_now < m5 < m25 < m75) and (m5 < m5_prev) and (m25 < m25_prev) and (m75 < m75_prev)
        kairi_25 = ((c_now - m25) / m25) * 100
        ma25_slope = ((m25 - m25_prev) / m25_prev) * 100
        is_rebound = (c_now > o_now) or ((c_now - l_now) > (h_now - c_now))

        if is_rpo:
            m_stat["rpo"] += 1
            if kairi_25 <= -7.0 and v_20 >= BT_CONFIG["MIN_VOL_SELLCLIMAX"]:
                m_stat["pre_panic"] += 1

        atr = float(atr14.iloc[i])
        r_low_3d = float(recent_low_3d.iloc[i])
        sl_support = r_low_3d * 0.997

        # 1位：ディープセリクラ
        if (
            v_20 >= BT_CONFIG["MIN_VOL_SELLCLIMAX"]
            and is_rpo
            and l_now <= float(bb_lower.iloc[i])
            and float(vol_spike_3d.iloc[i]) >= 1.8
            and is_rebound
            and ma25_slope <= -0.5
            and kairi_25 <= -15.0
        ):
            m_stat["raw_dsc"] += 1
            sl_dsc = min(max(sl_support, c_now * 0.92), c_now * 0.95)
            rr_dsc = (c_now * 1.07 - c_now) / max(c_now - sl_dsc, 0.01)
            signals.append({
                "priority": 1, "strategy": "dsc", "mode": "direct",
                "ticker": code, "code": short_code, "name": name,
                "signal_date": d_key, "sig_idx": i,
                "entry_target": c_now, "tp_mult": 1.07, "sl": sl_dsc, "rr": rr_dsc,
                "above_ma25": c_now > m25,
            })
            continue

        daily_gain = ((c_now - c_prev) / c_prev) * 100
        kairi_5 = ((c_now - m5) / m5) * 100
        if daily_gain >= BT_CONFIG["MAX_DAILY_GAIN"] or kairi_5 >= BT_CONFIG["MAX_KAIRI_5MA"]:
            continue

        macd_now = float(macd.iloc[i])
        macd_prev = float(macd.iloc[i - 1])
        macd_sig_now = float(macd_sig.iloc[i])
        r_now = float(rsi.iloc[i])
        r_prev = float(rsi.iloc[i - 1])

        limit_buy = min(max(c_now - atr * 0.35, c_now * 0.985), c_now * 0.994)
        sl_limit = max(min(max(sl_support, limit_buy - atr * 1.2), limit_buy * 0.982), limit_buy * 0.945)
        rr_limit = (limit_buy * 1.03 - limit_buy) / max(limit_buy - sl_limit, 0.01)

        sl_direct = max(min(max(sl_support, c_now - atr * 1.5), c_now * 0.982), c_now * 0.94)
        rr_direct = (c_now * 1.03 - c_now) / max(c_now - sl_direct, 0.01)

        had_recent_gc = (m5 > m25) and any(
            float(ma5.iloc[i - d]) <= float(ma25.iloc[i - d]) for d in range(1, 13)
        )
        ma25_slope_5d = ((m25 - m25_5d) / m25_5d) * 100 if m25_5d > 0 else 0.0

        # 2位：新MA25押し目
        if (
            had_recent_gc
            and macd_now > 0
            and macd_now >= macd_prev
            and l_now < m25
            and c_now >= m25
            and c_now > o_now
            and is_rebound
            and ma25_slope_5d >= -0.1
            and m25 > m75
            and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
        ):
            signals.append({
                "priority": 2, "strategy": "ma25", "mode": "limit",
                "ticker": code, "code": short_code, "name": name,
                "signal_date": d_key, "sig_idx": i,
                "entry_target": limit_buy, "tp_mult": 1.03, "sl": sl_limit, "rr": rr_limit,
                "above_ma25": c_now > m25,
            })
            continue

        # 3位：RSI押し目
        drop_30d = ((c_now - float(high_30d.iloc[i])) / float(high_30d.iloc[i])) * 100
        if (
            m75 > m75_prev
            and m25 > m75
            and r_prev <= 42.0
            and r_now > r_prev
            and drop_30d >= BT_CONFIG["MAX_DROP_30D_HIGH"]
            and c_now > o_now
            and is_rebound
            and rr_direct >= BT_CONFIG["MIN_RR_DIRECT"]
        ):
            signals.append({
                "priority": 3, "strategy": "rsi", "mode": "direct",
                "ticker": code, "code": short_code, "name": name,
                "signal_date": d_key, "sig_idx": i,
                "entry_target": c_now, "tp_mult": 1.03, "sl": sl_direct, "rr": rr_direct,
                "above_ma25": c_now > m25,
            })
            continue

        # 4位：BBスクイーズ(RSI45-65)
        if (
            pd.notna(bb_width_q30.iloc[i])
            and float(bb_width.iloc[i]) <= float(bb_width_q30.iloc[i])
            and macd_now > macd_sig_now
            and macd_now > macd_prev
            and 45.0 <= r_now <= 65.0
            and m25 >= m25_prev * 0.998
            and c_now > m20
            and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
        ):
            signals.append({
                "priority": 4, "strategy": "bb", "mode": "limit",
                "ticker": code, "code": short_code, "name": name,
                "signal_date": d_key, "sig_idx": i,
                "entry_target": limit_buy, "tp_mult": 1.03, "sl": sl_limit, "rr": rr_limit,
                "above_ma25": c_now > m25,
            })

    return signals
def simulate_trade_hourly(
    df_daily: pd.DataFrame,
    df_hourly: pd.DataFrame | None,
    sig: dict[str, Any],
) -> dict[str, Any] | None:
    if df_hourly is None or df_hourly.empty:
        return None

    sig_idx = sig["sig_idx"]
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
    sl = sig["sl"]
    target = sig["entry_target"]

    if sig["mode"] == "direct":
        first_bar = day1_bars.iloc[0]
        b_open = float(first_bar["Open"])
        max_open = target * (1.0 + BT_CONFIG["MAX_GAP_UP_PCT"] / 100.0)
        if b_open > max_open or b_open <= sl:
            return None
        actual_entry = b_open
        entry_time = day1_bars.index[0]
    else:
        for ts, bar in day1_bars.iterrows():
            b_open = float(bar["Open"])
            b_low = float(bar["Low"])
            if ts == day1_bars.index[0] and b_open <= sl:
                return None
            if b_low <= target:
                actual_entry = min(b_open, target)
                entry_time = ts
                break

    if actual_entry is None or entry_time is None:
        return None

    actual_tp = actual_entry * sig["tp_mult"]
    actual_sl = sl if sig["strategy"] == "dsc" else min(sl, actual_entry * 0.982)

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

def run_portfolio_sim(outcomes: list[dict[str, Any]]) -> dict[str, Any]:
    sorted_sigs = sorted(outcomes, key=lambda x: (x["entry_date"], x["priority"], -x["rr"]))
    all_dates = sorted(list({s["entry_date"] for s in sorted_sigs} | {s["exit_date"] for s in sorted_sigs}))
    sigs_by_entry: dict[Any, list[dict[str, Any]]] = {}
    for s in sorted_sigs:
        sigs_by_entry.setdefault(s["entry_date"], []).append(s)

    cash = float(BT_CONFIG["INITIAL_CAPITAL"])
    max_pos = BT_CONFIG["MAX_POSITIONS"]
    active_positions: list[dict[str, Any]] = []
    executed: list[dict[str, Any]] = []
    yearly_gross: dict[int, float] = {}
    yearly_end_eq: dict[int, float] = {}
    peak_eq = cash
    max_dd = 0.0

    for cur_d in all_dates:
        yr = cur_d.year
        rem = []
        for pos in active_positions:
            if pos["exit_date"] <= cur_d:
                pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
                yearly_gross[yr] = yearly_gross.get(yr, 0.0) + pnl
                cash += pos["invested"] + pnl
                executed.append({**pos, "gross_pnl": pnl})
            else:
                rem.append(pos)
        active_positions = rem

        tot_eq = cash + sum(p["invested"] for p in active_positions)
        if len(active_positions) < max_pos and cur_d in sigs_by_entry:
            for sig in sigs_by_entry[cur_d]:
                if len(active_positions) >= max_pos:
                    break
                if any(p["code"] == sig["code"] for p in active_positions):
                    continue
                unit_cost = sig["entry_price"] * 100
                lots = int(min(tot_eq / max_pos, cash) // unit_cost)
                if lots >= 1:
                    inv = lots * unit_cost
                    cash -= inv
                    active_positions.append({**sig, "lots": lots, "invested": inv})

        cur_eq = cash + sum(p["invested"] for p in active_positions)
        yearly_end_eq[yr] = cur_eq
        if cur_eq > peak_eq:
            peak_eq = cur_eq
        dd = ((cur_eq - peak_eq) / peak_eq) * 100
        if dd < max_dd:
            max_dd = dd

    for pos in active_positions:
        yr = pos["exit_date"].year
        pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
        yearly_gross[yr] = yearly_gross.get(yr, 0.0) + pnl
        cash += pos["invested"] + pnl
        executed.append({**pos, "gross_pnl": pnl})
        yearly_end_eq[yr] = cash

    total_tax = sum(max(0.0, p) * BT_CONFIG["TAX_RATE"] for p in yearly_gross.values())
    wins = [t for t in executed if t["gross_pnl"] > 0]
    losses = [t for t in executed if t["gross_pnl"] <= 0]

    return {
        "executed": executed,
        "count": len(executed),
        "win_rate": (len(wins) / max(len(executed), 1)) * 100,
        "avg_win": sum(t["ret_pct"] for t in wins) / max(len(wins), 1),
        "avg_loss": sum(t["ret_pct"] for t in losses) / max(len(losses), 1),
        "max_dd": max_dd,
        "final_gross": cash,
        "final_net": cash - total_tax,
        "yearly_end_eq": yearly_end_eq,
    }
def print_report(title: str, res: dict[str, Any], skipped_warn: int) -> None:
    print("=" * 72)
    print(f"■ {title}")
    print("=" * 72)
    print(f"・実約定数：{res['count']}回（予兆回避スキップ：{skipped_warn}回）")
    print(f"・全体勝率：{res['win_rate']:.1f}%（平均勝ち:{res['avg_win']:+.2f}% / 平均負け:{res['avg_loss']:+.2f}%）")
    print(f"・最大ドローダウン：{res['max_dd']:.1f}%")
    print(f"・最終資産（税引前）：{res['final_gross']/10000:,.1f}万円")
    print(f"・最終資産（税引後）：{res['final_net']/10000:,.1f}万円")

    print("\n【戦略別パフォーマンス内訳（1時間足ベース）】")
    labels = {
        "dsc": "1位:ディープセリクラ(成行)",
        "ma25": "2位:新MA25押し目(指値)",
        "rsi": "3位:RSI押し目(成行)",
        "bb": "4位:BBスクイーズ(RSI45-65)",
    }
    executed = res["executed"]
    for k, name in labels.items():
        sub = [t for t in executed if t["strategy"] == k]
        w = [t for t in sub if t["gross_pnl"] > 0]
        pnl_sum = sum(t["gross_pnl"] for t in sub) / 10000.0
        wr = (len(w) / len(sub) * 100) if sub else 0.0
        print(f" - {name:<25}：約定 {len(sub):>3}回 / 勝率 {wr:>5.1f}% / 損益 {pnl_sum:>+7.1f}万円")

def main() -> None:
    start_time = time.time()
    tickers = get_prime_tickers()
    if not tickers:
        print("銘柄リストが空のため終了します")
        return

    nk_df = yf.download("^N225", period=BT_CONFIG["HISTORY_PERIOD"], progress=False, auto_adjust=False)
    nk_kairi_map: dict[Any, float] = {}
    if nk_df is not None and not nk_df.empty:
        nk_c = nk_df["Close"].iloc[:, 0] if isinstance(nk_df["Close"], pd.DataFrame) else nk_df["Close"]
        nk_ma25 = nk_c.rolling(25).mean()
        for dt, c_val, m_val in zip(nk_c.index, nk_c, nk_ma25):
            if pd.notna(m_val) and m_val > 0:
                nk_kairi_map[dt] = ((float(c_val) - float(m_val)) / float(m_val)) * 100

    codes = list(tickers.keys())
    daily_map: dict[str, pd.DataFrame] = {}
    raw_signals: list[dict[str, Any]] = []
    market_by_date: dict[Any, dict[str, int]] = {}

    chunk_size = BT_CONFIG["CHUNK_SIZE"]
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        data = yf.download(
            chunk,
            period=BT_CONFIG["HISTORY_PERIOD"],
            group_by="ticker",
            threads=True,
            progress=False,
            auto_adjust=False,
        )
        if data is None or data.empty:
            continue
        for code in chunk:
            df = extract_df(data, code)
            if df is not None and len(df) >= 100:
                daily_map[code] = df
                raw_signals.extend(extract_all_signals(code, tickers[code], df, market_by_date))

    valid_signals = []
    skipped_warn = 0
    for s in raw_signals:
        m = market_by_date.get(s["signal_date"], {"valid": 1, "rpo": 0, "pre_panic": 0, "raw_dsc": 0})
        if s["strategy"] == "dsc":
            if m["raw_dsc"] >= BT_CONFIG["PANIC_ALERT_COUNT"]:
                valid_signals.append(s)
        else:
            rpo_ratio = (m["rpo"] / max(m["valid"], 1)) * 100
            nk_k = nk_kairi_map.get(s["signal_date"], 0.0)
            is_warn = (m["pre_panic"] >= BT_CONFIG["PRE_PANIC_CRASH_COUNT"]) or (
                rpo_ratio >= BT_CONFIG["PRE_PANIC_RPO_RATIO"] and nk_k <= -3.0
            )
            if is_warn:
                skipped_warn += 1
            else:
                valid_signals.append(s)

    sig_tickers = sorted(list({s["ticker"] for s in valid_signals}))
    print(f"シグナル候補: {len(valid_signals)}件（対象: {len(sig_tickers)}銘柄）-> 1時間足取得中...")
    hourly_map = fetch_hourly_data(sig_tickers)

    outcomes_base: list[dict[str, Any]] = []
    for s in valid_signals:
        out = simulate_trade_hourly(daily_map[s["ticker"]], hourly_map.get(s["ticker"]), s)
        if out is not None:
            outcomes_base.append({**s, **out})

    # パターン2：RSI押し目のみ「終値 > 25日線 (above_ma25)」を必須化
    outcomes_ma25_filter = [
        o for o in outcomes_base
        if not (o["strategy"] == "rsi" and not o["above_ma25"])
    ]

    res_base = run_portfolio_sim(outcomes_base)
    res_filtered = run_portfolio_sim(outcomes_ma25_filter)

    print_report("① 現行4戦略ベース（RSI押し目・25日線制限なし）", res_base, skipped_warn)
    print()
    print_report("② 改良版4戦略（RSI押し目に「終値 > 25日線」を追加）", res_filtered, skipped_warn)
    print("=" * 72)
    print(f"完了時間: {time.time() - start_time:.1f}秒")

if __name__ == "__main__":
    main()
