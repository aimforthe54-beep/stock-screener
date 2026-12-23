# ==============================================================================
# backtest_entry_intraday.py [Part 1 / 5]
# 直近730日「1時間足」＆直近60日「5分足」エントリー選別一括比較検証（3本体制）
# ==============================================================================
import io
import logging
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

CONFIG = {
    "INITIAL_CAPITAL": 3_000_000,   # 初期資金300万円
    "MAX_SLOTS": 3,                 # 最大3枠（1枠 = 資産の1/3、上限100万）
    "MAX_BUDGET": 1_000_000,
    "MIN_TURNOVER_20D": 500_000_000,
    "MIN_VOL_SELLCLIMAX": 500_000,
    "MAX_DROP_30D_HIGH": -10.0,
    "MIN_RR_LIMIT": 1.35,
    "MIN_RR_DIRECT": 1.30,
    "MAX_GAP_UP_PCT": 1.5,
    "HOLD_DAYS": 10,                # 10営業日目引け決済
    "EXACT_TOUCH_FILL_PROB": 0.20,  # 指値同値タッチ時の約定確率（20%）
    "TAX_RATE": 0.20315,            # 譲渡益税 20.315%
    "CHUNK_SIZE": 200,
}

HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"


def round_to_tick(price: float, mode: str = "nearest") -> float:
    if price <= 0:
        return 0.0
    if price <= 3000:
        tick = 0.5
    elif price <= 5000:
        tick = 1.0
    elif price <= 30000:
        tick = 5.0
    elif price <= 50000:
        tick = 10.0
    else:
        tick = 50.0

    ratio = price / tick
    if mode == "floor":
        rounded = math.floor(ratio + 1e-9) * tick
    elif mode == "ceil":
        rounded = math.ceil(ratio - 1e-9) * tick
    else:
        rounded = round(ratio) * tick
    return round(rounded, 1)


def get_prime_tickers() -> dict[str, tuple[str, str]]:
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
    sector_col = next((c for c in df.columns if "33業種区分" in str(c)), None)

    tickers: dict[str, tuple[str, str]] = {}
    for _, row in df.iterrows():
        vals = [str(v).strip() for v in row.values]
        if any("プライム" in v for v in vals):
            sector = str(row[sector_col]).strip() if sector_col and pd.notna(row[sector_col]) else "未分類"
            if sector in ("-", "nan", ""):
                sector = "未分類"
            for i, v in enumerate(vals):
                if len(v) == 4 and v.isdigit():
                    name = vals[i + 1] if i + 1 < len(vals) else ""
                    tickers[f"{v}.T"] = (name, sector)
                    break
    return tickers
# ==============================================================================
# backtest_entry_intraday.py [Part 2 / 5]
# ==============================================================================
def normalize_df(raw_df: pd.DataFrame, is_intraday: bool = False) -> pd.DataFrame | None:
    if raw_df is None or raw_df.empty:
        return None
    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        fields = {"Open", "High", "Low", "Close", "Volume"}
        if set(df.columns.get_level_values(0)) & fields:
            df.columns = df.columns.get_level_values(0)
        else:
            df.columns = df.columns.get_level_values(-1)

    df = df.loc[:, ~df.columns.duplicated()].copy()
    req = ["Open", "High", "Low", "Close", "Volume"]
    if not all(c in df.columns for c in req):
        return None

    for c in req:
        s = df[c]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        df[c] = pd.to_numeric(s, errors="coerce")

    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0.0)
    if df.empty:
        return None

    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Tokyo").tz_localize(None)
    df.index = idx if is_intraday else idx.normalize()
    return df


def fetch_universe_and_daily(
    all_tickers: dict[str, tuple[str, str]],
    daily_period: str,
    turnover_min: float,
) -> tuple[dict[str, tuple[str, str]], dict[str, pd.DataFrame], dict[pd.Timestamp, dict[str, Any]]]:
    nk_raw = yf.download("^N225", period=daily_period, interval="1d", progress=False)
    nk_df = normalize_df(nk_raw, is_intraday=False)
    nk_df["MA25"] = nk_df["Close"].rolling(25).mean()
    nk_df["MA25_SLOPE"] = nk_df["MA25"].diff()
    nk_regime: dict[pd.Timestamp, dict[str, Any]] = {}
    for dt, r in nk_df.iterrows():
        nk_regime[dt] = {
            "above_ma25": bool(r["Close"] > r["MA25"]) if pd.notna(r["MA25"]) else True,
            "slope_up": bool(r["MA25_SLOPE"] > 0) if pd.notna(r["MA25_SLOPE"]) else True,
        }

    codes = list(all_tickers.keys())
    target_tickers: dict[str, tuple[str, str]] = {}
    daily_map: dict[str, pd.DataFrame] = {}

    for i in range(0, len(codes), CONFIG["CHUNK_SIZE"]):
        chunk = codes[i : i + CONFIG["CHUNK_SIZE"]]
        data = yf.download(chunk, period=daily_period, interval="1d", group_by="ticker", threads=True, progress=False)
        if data is None or data.empty:
            continue
        for code in chunk:
            try:
                sub = data[code] if isinstance(data.columns, pd.MultiIndex) and code in data.columns.get_level_values(0) else data
                df = normalize_df(sub, is_intraday=False)
                if df is None or len(df) < 85:
                    continue
                t20_max = float((df["Close"] * df["Volume"]).rolling(20).mean().max())
                cl_min = float(df["Close"].min())
                if t20_max >= turnover_min and cl_min * 100 <= CONFIG["MAX_BUDGET"]:
                    target_tickers[code] = all_tickers[code]
                    daily_map[code] = df
            except Exception:
                continue
        time.sleep(0.2)

    return target_tickers, daily_map, nk_regime


def fetch_intraday_bars(
    codes: list[str],
    period: str,
    interval: str,
) -> dict[str, dict[pd.Timestamp, list[tuple[float, float, float, float]]]]:
    intra_by_day: dict[str, dict[pd.Timestamp, list[tuple[float, float, float, float]]]] = {}
    chunk_sz = 100 if interval == "5m" else 200

    for i in range(0, len(codes), chunk_sz):
        chunk = codes[i : i + chunk_sz]
        data = yf.download(chunk, period=period, interval=interval, group_by="ticker", threads=True, progress=False)
        if data is None or data.empty:
            continue
        for code in chunk:
            try:
                sub = data[code] if isinstance(data.columns, pd.MultiIndex) and code in data.columns.get_level_values(0) else data
                df = normalize_df(sub, is_intraday=True)
                if df is None or df.empty:
                    continue
                day_dict: dict[pd.Timestamp, list[tuple[float, float, float, float]]] = {}
                for dt_ts, grp in df.groupby(df.index.normalize()):
                    bars = list(zip(grp["Open"].tolist(), grp["High"].tolist(), grp["Low"].tolist(), grp["Close"].tolist()))
                    day_dict[pd.Timestamp(dt_ts)] = bars
                intra_by_day[code] = day_dict
            except Exception:
                continue
        time.sleep(0.25)

    return intra_by_day
# ==============================================================================
# backtest_entry_intraday.py [Part 3 / 5]
# ==============================================================================
def build_daily_signals(
    target_tickers: dict[str, tuple[str, str]],
    daily_map: dict[str, pd.DataFrame],
    start_date: pd.Timestamp,
) -> dict[pd.Timestamp, list[dict[str, Any]]]:
    daily_signals: dict[pd.Timestamp, list[dict[str, Any]]] = {}

    for code, (name, sector) in target_tickers.items():
        df = daily_map[code]
        close = df["Close"]
        open_s = df["Open"]
        high = df["High"]
        low = df["Low"]
        vol = df["Volume"]

        vol_20d = vol.rolling(20).mean()
        turnover_20d = (close * vol).rolling(20).mean()
        ma5 = close.rolling(5).mean()
        ma20 = close.rolling(20).mean()
        ma25 = close.rolling(25).mean()
        ma75 = close.rolling(75).mean()
        std20 = close.rolling(20).std()
        bb_lower = ma20 - std20 * 2

        macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
        high_30d = high.rolling(30).max()

        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rsi = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))

        tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
        atr14 = tr.rolling(14).mean()
        recent_low_3d = low.rolling(3).min()
        vol_spike_3d = (vol / vol_20d).rolling(3).max()

        dates = df.index
        for idx in range(80, len(df) - 1):
            dt = dates[idx]
            if dt < start_date:
                continue

            cl = float(close.iloc[idx])
            op = float(open_s.iloc[idx])
            hi = float(high.iloc[idx])
            lo = float(low.iloc[idx])
            t_20 = float(turnover_20d.iloc[idx])
            v_20 = float(vol_20d.iloc[idx])

            if cl <= 0 or cl * 100 > CONFIG["MAX_BUDGET"] or t_20 < CONFIG["MIN_TURNOVER_20D"] or v_20 <= 0:
                continue

            atr = float(atr14.iloc[idx])
            r_low3 = float(recent_low_3d.iloc[idx])
            vol_ratio = float(vol.iloc[idx]) / v_20
            v_spike3 = float(vol_spike_3d.iloc[idx])

            m5, m5_p = float(ma5.iloc[idx]), float(ma5.iloc[idx - 1])
            m25, m25_p = float(ma25.iloc[idx]), float(ma25.iloc[idx - 1])
            m25_5d = float(ma25.iloc[idx - 5])
            m75, m75_p = float(ma75.iloc[idx]), float(ma75.iloc[idx - 1])

            bar_range = hi - lo
            close_pos = ((cl - lo) / bar_range) if bar_range > 0 else 0.5
            is_rebound = (cl > op) or ((cl - lo) > (hi - cl))
            is_strong_bull = (cl > op) and (close_pos >= 0.60)
            kairi_25 = ((cl - m25) / m25) * 100
            ma25_slope = ((m25 - m25_p) / m25_p) * 100
            ma25_slope_5d = ((m25 - m25_5d) / m25_5d) * 100

            raw_limit = cl - (atr * 0.35)
            limit_buy = round_to_tick(min(max(raw_limit, cl * 0.985), cl * 0.994), mode="floor")
            max_gap_open = round_to_tick(cl * (1.0 + CONFIG["MAX_GAP_UP_PCT"] / 100.0), mode="floor")

            sl_support = r_low3 * 0.997
            sl_direct = round_to_tick(max(min(max(sl_support, cl - atr * 1.5), cl * 0.982), cl * 0.94), mode="floor")
            sl_dsc = round_to_tick(min(max(sl_support, cl * 0.92), cl * 0.95), mode="floor")
            sl_limit = round_to_tick(max(min(max(sl_support, limit_buy - atr * 1.2), limit_buy * 0.982), limit_buy * 0.945), mode="floor")

            tp_limit = round_to_tick(limit_buy * 1.03, mode="ceil")
            tp_direct = round_to_tick(cl * 1.03, mode="ceil")
            tp_dsc = round_to_tick(cl * 1.07, mode="ceil")

            matched: list[dict[str, Any]] = []

            # ① DSC
            rev_po = (cl < m5 < m25 < m75) and (m5 < m5_p) and (m25 < m25_p) and (m75 < m75_p)
            if (
                v_20 >= CONFIG["MIN_VOL_SELLCLIMAX"]
                and rev_po
                and lo <= float(bb_lower.iloc[idx])
                and v_spike3 >= 1.8
                and is_rebound
                and ma25_slope <= -0.5
                and kairi_25 <= -15.0
            ):
                rr = (tp_dsc - cl) / max(cl - sl_dsc, 0.01)
                matched.append({"strategy": "dsc", "priority": 1, "order_type": "direct", "entry_price": cl, "max_gap_open": max_gap_open, "tp": tp_dsc, "sl": sl_dsc, "rr": rr, "vol_ratio": vol_ratio, "turnover": t_20, "kairi_25": kairi_25})

            # ② MA25
            had_gc = (m5 > m25) and any(float(ma5.iloc[idx - d]) <= float(ma25.iloc[idx - d]) for d in range(1, 13))
            if (
                had_gc
                and float(macd.iloc[idx]) > 0
                and float(macd.iloc[idx]) >= float(macd.iloc[idx - 1])
                and lo < m25
                and cl >= m25
                and is_strong_bull
                and is_rebound
                and ma25_slope_5d >= -0.1
                and m25 > m75
            ):
                rr = (tp_limit - limit_buy) / max(limit_buy - sl_limit, 0.01)
                if rr >= CONFIG["MIN_RR_LIMIT"]:
                    matched.append({"strategy": "ma25", "priority": 2, "order_type": "limit", "entry_price": limit_buy, "max_gap_open": max_gap_open, "tp": tp_limit, "sl": sl_limit, "rr": rr, "vol_ratio": vol_ratio, "turnover": t_20, "kairi_25": kairi_25})

            # ③ RSI
            rsi_n, rsi_p = float(rsi.iloc[idx]), float(rsi.iloc[idx - 1])
            drop_30 = ((cl - float(high_30d.iloc[idx])) / float(high_30d.iloc[idx])) * 100
            if (
                m75 > m75_p
                and m25 > m75
                and rsi_p <= 42.0
                and rsi_n > rsi_p
                and drop_30 >= CONFIG["MAX_DROP_30D_HIGH"]
                and cl > op
                and is_rebound
            ):
                rr = (tp_direct - cl) / max(cl - sl_direct, 0.01)
                if rr >= CONFIG["MIN_RR_DIRECT"]:
                    matched.append({"strategy": "rsi", "priority": 3, "order_type": "direct", "entry_price": cl, "max_gap_open": max_gap_open, "tp": tp_direct, "sl": sl_direct, "rr": rr, "vol_ratio": vol_ratio, "turnover": t_20, "kairi_25": kairi_25})

            if matched:
                top = matched[0]
                top["code"] = code
                top["name"] = name
                top["sector"] = sector
                top["is_duplicate"] = len(matched) > 1
                daily_signals.setdefault(dt, []).append(top)

    return daily_signals
# ==============================================================================
# backtest_entry_intraday.py [Part 4 / 5]
# ==============================================================================
@dataclass
class FilterVariant:
    label: str
    nk_filter: str = "none"         # "none" | "strict_block" | "slot1_cap" | "slope_block"
    sector_limit: int = 99          # 99=制限なし | 1=同業種1銘柄まで
    sort_mode: str = "vol"          # "vol" | "rr" | "turnover" | "composite" | "dup_boost"


def simulate_intraday(
    variant: FilterVariant,
    daily_signals: dict[pd.Timestamp, list[dict[str, Any]]],
    intra_by_day: dict[str, dict[pd.Timestamp, list[tuple[float, float, float, float]]]],
    nk_regime: dict[pd.Timestamp, dict[str, Any]],
    trading_days: list[pd.Timestamp],
) -> tuple[list[dict[str, Any]], list[float], dict[str, int]]:
    rng = np.random.default_rng(42)
    positions: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    equity = float(CONFIG["INITIAL_CAPITAL"])
    equity_curve = [equity]
    order_counts = {"dsc": 0, "ma25": 0, "rsi": 0}

    for d_idx in range(len(trading_days) - 1):
        today = trading_days[d_idx]
        next_day = trading_days[d_idx + 1]

        # 1. 保有中ポジションの決済判定（next_dayの1時間足/5分足バーを順番に走査）
        surviving: list[dict[str, Any]] = []
        for pos in positions:
            bars = intra_by_day.get(pos["code"], {}).get(next_day, [])
            pos["days_held"] += 1
            if not bars:
                surviving.append(pos)
                continue

            exit_price = None
            exit_reason = ""
            for op, hi, lo, cl in bars:
                if op <= pos["sl"]:
                    exit_price, exit_reason = op, "SL"
                    break
                if op >= pos["tp"]:
                    exit_price, exit_reason = op, "TP"
                    break
                if lo <= pos["sl"]:
                    exit_price, exit_reason = pos["sl"], "SL"
                    break
                if hi >= pos["tp"]:
                    exit_price, exit_reason = pos["tp"], "TP"
                    break

            if exit_price is None and pos["days_held"] >= CONFIG["HOLD_DAYS"]:
                exit_price = bars[-1][3]
                exit_reason = "TIME_10D"

            if exit_price is not None:
                pnl = (exit_price - pos["fill_price"]) * pos["shares"]
                equity += pnl
                trades.append({
                    "strategy": pos["strategy"],
                    "pnl": pnl,
                    "reason": exit_reason,
                })
            else:
                surviving.append(pos)

        positions = surviving

        # 2. 新規発注＆約定判定（todayシグナル -> next_day発注）
        candidates = daily_signals.get(today, [])
        if candidates:
            nk_info = nk_regime.get(today, {"above_ma25": True, "slope_up": True})
            max_slots = CONFIG["MAX_SLOTS"]

            allow_trend = True
            if variant.nk_filter == "strict_block" and not nk_info["above_ma25"]:
                allow_trend = False
            elif variant.nk_filter == "slope_block" and not nk_info["slope_up"]:
                allow_trend = False
            elif variant.nk_filter == "slot1_cap" and not nk_info["above_ma25"]:
                max_slots = 1

            filtered = [c for c in candidates if c["strategy"] == "dsc" or allow_trend]

            def sort_key(item: dict[str, Any]) -> tuple[Any, ...]:
                if item["strategy"] == "dsc":
                    return (item["priority"], item["kairi_25"])
                if variant.sort_mode == "rr":
                    return (item["priority"], -item["rr"])
                if variant.sort_mode == "turnover":
                    return (item["priority"], -item["turnover"])
                if variant.sort_mode == "composite":
                    return (item["priority"], -(item["vol_ratio"] * item["rr"]))
                if variant.sort_mode == "dup_boost":
                    return (item["priority"], -(100.0 if item["is_duplicate"] else 0.0) - item["vol_ratio"])
                return (item["priority"], -item["vol_ratio"])

            filtered.sort(key=sort_key)

            held_codes = {p["code"] for p in positions}
            sector_counts: dict[str, int] = {}
            for p in positions:
                sector_counts[p["sector"]] = sector_counts.get(p["sector"], 0) + 1

            for cand in filtered:
                if len(positions) >= max_slots:
                    break
                if cand["code"] in held_codes:
                    continue
                if sector_counts.get(cand["sector"], 0) >= variant.sector_limit:
                    continue

                order_counts[cand["strategy"]] += 1
                bars = intra_by_day.get(cand["code"], {}).get(next_day, [])
                if not bars:
                    continue

                fill_price = None
                fill_bar_idx = -1

                if cand["order_type"] == "direct":
                    op0 = bars[0][0]
                    if op0 <= cand["max_gap_open"]:
                        fill_price = op0
                        fill_bar_idx = 0
                else:
                    lim = cand["entry_price"]
                    for b_i, (op, hi, lo, cl) in enumerate(bars):
                        if op <= lim:
                            fill_price, fill_bar_idx = op, b_i
                            break
                        if lo < lim:
                            fill_price, fill_bar_idx = lim, b_i
                            break
                        if lo == lim and rng.random() < CONFIG["EXACT_TOUCH_FILL_PROB"]:
                            fill_price, fill_bar_idx = lim, b_i
                            break

                if fill_price and fill_price > 0:
                    slot_budget = min(CONFIG["MAX_BUDGET"], equity / CONFIG["MAX_SLOTS"])
                    shares = int(slot_budget // (fill_price * 100)) * 100
                    if shares < 100:
                        continue

                    # 約定したバー以降の当日バーでも利確/損切りを連続判定
                    exit_price = None
                    exit_reason = ""
                    for b_i in range(fill_bar_idx, len(bars)):
                        op, hi, lo, cl = bars[b_i]
                        if b_i > fill_bar_idx and op <= cand["sl"]:
                            exit_price, exit_reason = op, "SL"
                            break
                        if b_i > fill_bar_idx and op >= cand["tp"]:
                            exit_price, exit_reason = op, "TP"
                            break
                        if lo <= cand["sl"]:
                            exit_price, exit_reason = cand["sl"], "SL"
                            break
                        if hi >= cand["tp"]:
                            exit_price, exit_reason = cand["tp"], "TP"
                            break

                    if exit_price is not None:
                        pnl = (exit_price - fill_price) * shares
                        equity += pnl
                        trades.append({"strategy": cand["strategy"], "pnl": pnl, "reason": exit_reason})
                    else:
                        positions.append({
                            "code": cand["code"],
                            "strategy": cand["strategy"],
                            "sector": cand["sector"],
                            "fill_price": fill_price,
                            "shares": shares,
                            "tp": cand["tp"],
                            "sl": cand["sl"],
                            "days_held": 1,
                        })
                        held_codes.add(cand["code"])
                        sector_counts[cand["sector"]] = sector_counts.get(cand["sector"], 0) + 1

        equity_curve.append(equity)

    return trades, equity_curve, order_counts

# ==============================================================================
# backtest_entry_intraday.py [Part 5 / 5]
# ==============================================================================
def print_report(
    title: str,
    variants: list[FilterVariant],
    results_list: list[tuple[list[dict[str, Any]], list[float], dict[str, int]]],
) -> None:
    print("=" * 124)
    print(f"■ {title}")
    print("=" * 124)
    print("【全体ポートフォリオ成績（初期300万円・税引前/後）】")
    print(f"  {'パターン':<32} | {'総約定':>6} | {'全体勝率':>7} | {'PF':>5} | {'最大DD':>7} | {'税引前資産':>9} | {'総損益':>9} | {'税引後資産':>9}")
    print("  " + "-" * 116)

    for v, (trades, eq_curve, _) in zip(variants, results_list):
        df_t = pd.DataFrame(trades) if trades else pd.DataFrame(columns=["strategy", "pnl", "reason"])
        cnt = len(df_t)
        wins = df_t[df_t["pnl"] > 0]
        losses = df_t[df_t["pnl"] <= 0]
        wr = (len(wins) / cnt * 100) if cnt > 0 else 0.0
        gp = float(wins["pnl"].sum())
        gl = abs(float(losses["pnl"].sum()))
        pf = (gp / gl) if gl > 0 else 99.9
        net_pnl = float(df_t["pnl"].sum())
        pre_tax_eq = CONFIG["INITIAL_CAPITAL"] + net_pnl
        post_tax_pnl = net_pnl * (1.0 - CONFIG["TAX_RATE"]) if net_pnl > 0 else net_pnl
        post_tax_eq = CONFIG["INITIAL_CAPITAL"] + post_tax_pnl

        eq_s = pd.Series(eq_curve)
        dd = float(((eq_s - eq_s.cummax()) / eq_s.cummax() * 100).min())

        print(f"  {v.label:<32} | {cnt:>4}回 | {wr:>6.1f}% | {pf:>5.2f} | {dd:>6.1f}% | {pre_tax_eq/10000:>7.1f}万 | {net_pnl/10000:>+7.1f}万 | {post_tax_eq/10000:>7.1f}万")

    print("\n【戦略別の内訳比較（DSC / MA25 / RSI 単体損益）】")
    print(f"  {'パターン':<32} | {'DSC損益(回数)':>14} | {'MA25損益(回数)':>15} | {'RSI損益(回数)':>14} | {'10日満期率':>9}")
    print("  " + "-" * 100)
    for v, (trades, _, _) in zip(variants, results_list):
        df_t = pd.DataFrame(trades) if trades else pd.DataFrame(columns=["strategy", "pnl", "reason"])
        parts = {}
        for st in ("dsc", "ma25", "rsi"):
            sub = df_t[df_t["strategy"] == st]
            s_pnl = float(sub["pnl"].sum()) / 10000
            parts[st] = f"{s_pnl:>+6.1f}万({len(sub):>2})"
        t10 = (len(df_t[df_t["reason"] == "TIME_10D"]) / len(df_t) * 100) if len(df_t) > 0 else 0.0
        print(f"  {v.label:<32} | {parts['dsc']:>14} | {parts['ma25']:>15} | {parts['rsi']:>14} | {t10:>8.1f}%")
    print("=" * 124 + "\n")


def run_stage(
    stage_title: str,
    all_tickers: dict[str, tuple[str, str]],
    daily_period: str,
    intra_period: str,
    intra_interval: str,
    turnover_min: float,
    variants: list[FilterVariant],
) -> None:
    t0 = time.time()
    target_tickers, daily_map, nk_regime = fetch_universe_and_daily(all_tickers, daily_period, turnover_min)
    print(f"{stage_title}（対象: {len(target_tickers)}銘柄）-> データ取得中...")

    intra_by_day = fetch_intraday_bars(list(target_tickers.keys()), period=intra_period, interval=intra_interval)
    valid_days = sorted({d for day_dict in intra_by_day.values() for d in day_dict.keys()})
    start_dt = valid_days[0] if valid_days else pd.Timestamp("2000-01-01")

    daily_signals = build_daily_signals(target_tickers, daily_map, start_dt)
    results_list = [
        simulate_intraday(v, daily_signals, intra_by_day, nk_regime, valid_days)
        for v in variants
    ]

    print_report(stage_title, variants, results_list)
    print(f"完了（処理時間: {time.time() - t0:.1f}秒）\n")


def main() -> None:
    t_all = time.time()
    all_tickers = get_prime_tickers()

    variants = [
        FilterVariant("0. 現行ベース（制限なし・出来高順）"),
        FilterVariant("A1. 日経25MA割れ：MA25/RSI見送り", nk_filter="strict_block"),
        FilterVariant("A2. 日経25MA下向：MA25/RSI見送り", nk_filter="slope_block"),
        FilterVariant("A3. 日経25MA割れ：最大1枠制限", nk_filter="slot1_cap"),
        FilterVariant("B1. 同業種1銘柄制限（保有＋新規）", sector_limit=1),
        FilterVariant("C1. ソート：RR比（リスクリワード）順", sort_mode="rr"),
        FilterVariant("C2. ソート：売買代金（流動性）順", sort_mode="turnover"),
        FilterVariant("C3. ソート：複合スコア(出来高×RR)", sort_mode="composite"),
        FilterVariant("C4. ソート：重複シグナル優先＋出来高", sort_mode="dup_boost"),
        FilterVariant("D1. 日経1枠制限＋同業種1銘柄制限", nk_filter="slot1_cap", sector_limit=1),
        FilterVariant("D2. 日経25MA見送り＋同業種1＋RR順", nk_filter="strict_block", sector_limit=1, sort_mode="rr"),
    ]

    run_stage(
        "1時間足(730日)：エントリー選別一括比較（3本体制：DSC・MA25・RSI）",
        all_tickers,
        daily_period="3y",
        intra_period="730d",
        intra_interval="1h",
        turnover_min=500_000_000,
        variants=variants,
    )

    run_stage(
        "5分足(60日)：エントリー選別一括比較（3本体制：DSC・MA25・RSI）",
        all_tickers,
        daily_period="1y",
        intra_period="60d",
        intra_interval="5m",
        turnover_min=2_500_000_000,  # 60日5分足の高流動性上位（約140〜160銘柄）
        variants=variants,
    )

    print(f"全工程完了（合計処理時間: {time.time() - t_all:.1f}秒）")


if __name__ == "__main__":
    main()
