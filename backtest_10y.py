# ==============================================================================
# backtest_entry_filters.py [Part 1 / 5]
# エントリー選別（日経平均連動フィルター・同業種制限・ソート順変更）一括比較検証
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

BASE_CONFIG = {
    "INITIAL_CAPITAL": 3_000_000,   # 初期資金（1枠最大100万円 × 3枠）
    "MAX_SLOTS": 3,                 # 最大同時保有枠
    "MAX_BUDGET": 1_000_000,        # 1銘柄あたりの上限金額
    "MIN_TURNOVER_20D": 500_000_000,
    "MIN_VOL_SELLCLIMAX": 500_000,
    "MAX_DROP_30D_HIGH": -10.0,
    "MIN_RR_LIMIT": 1.35,
    "MIN_RR_DIRECT": 1.30,
    "MAX_GAP_UP_PCT": 1.5,
    "HOLD_DAYS": 10,                # 10営業日目引け決済
    "SLIPPAGE_PCT": 0.05,           # 片道スリッページ想定（0.05%）
    "CHUNK_SIZE": 300,
    "HISTORY_PERIOD": "2y",         # 検証期間（例: 2年）
    "MAX_TICKERS": 600,             # 高速検証用（全銘柄は None に変更）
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


def get_prime_tickers(limit: int | None = None) -> dict[str, tuple[str, str]]:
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
        if limit and len(tickers) >= limit:
            break
    return tickers
# ==============================================================================
# backtest_entry_filters.py [Part 2 / 5]
# ==============================================================================
def normalize_ohlcv_df(raw_df: pd.DataFrame) -> pd.DataFrame | None:
    if raw_df is None or raw_df.empty:
        return None
    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        field_names = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        if set(df.columns.get_level_values(0)) & field_names:
            df.columns = df.columns.get_level_values(0)
        else:
            df.columns = df.columns.get_level_values(-1)

    df = df.loc[:, ~df.columns.duplicated()].copy()
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in df.columns for col in required):
        return None

    for col in required:
        s = df[col]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        df[col] = pd.to_numeric(s, errors="coerce")

    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0.0)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df if not df.empty else None


def build_signal_cache(
    tickers: dict[str, tuple[str, str]],
    period: str = "2y",
) -> tuple[dict[pd.Timestamp, list[dict[str, Any]]], dict[str, pd.DataFrame], dict[pd.Timestamp, dict[str, Any]]]:
    print("1/3 日経平均データを取得中...")
    nk_raw = yf.download("^N225", period=period, interval="1d", progress=False)
    nk_df = normalize_ohlcv_df(nk_raw)
    nk_df["MA25"] = nk_df["Close"].rolling(25).mean()
    nk_df["MA25_SLOPE"] = nk_df["MA25"].diff()
    nk_regime: dict[pd.Timestamp, dict[str, Any]] = {}
    for dt, r in nk_df.iterrows():
        above_ma25 = bool(r["Close"] > r["MA25"]) if pd.notna(r["MA25"]) else True
        slope_up = bool(r["MA25_SLOPE"] > 0) if pd.notna(r["MA25_SLOPE"]) else True
        nk_regime[dt] = {"above_ma25": above_ma25, "slope_up": slope_up}

    print(f"2/3 対象 {len(tickers)} 銘柄の株価を取得・指標計算中...")
    codes = list(tickers.keys())
    price_map: dict[str, pd.DataFrame] = {}
    daily_signals: dict[pd.Timestamp, list[dict[str, Any]]] = {}

    for i in range(0, len(codes), BASE_CONFIG["CHUNK_SIZE"]):
        chunk = codes[i : i + BASE_CONFIG["CHUNK_SIZE"]]
        data = yf.download(
            chunk,
            period=period,
            interval="1d",
            group_by="ticker",
            threads=True,
            progress=False,
        )
        if data is None or data.empty:
            continue

        for code in chunk:
            try:
                if isinstance(data.columns, pd.MultiIndex):
                    if code in data.columns.get_level_values(0):
                        sub = data[code]
                    elif code in data.columns.get_level_values(1):
                        sub = data.xs(code, axis=1, level=1)
                    else:
                        continue
                else:
                    sub = data
                df = normalize_ohlcv_df(sub)
                if df is None or len(df) < 85:
                    continue

                price_map[code] = df
                name, sector = tickers[code]
                extract_signals_for_ticker(code, name, sector, df, daily_signals)
            except Exception:
                continue
        time.sleep(0.3)

    return daily_signals, price_map, nk_regime
# ==============================================================================
# backtest_entry_filters.py [Part 3 / 5]
# ==============================================================================
def extract_signals_for_ticker(
    code: str,
    name: str,
    sector: str,
    df: pd.DataFrame,
    daily_signals: dict[pd.Timestamp, list[dict[str, Any]]],
) -> None:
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
        cl = float(close.iloc[idx])
        op = float(open_s.iloc[idx])
        hi = float(high.iloc[idx])
        lo = float(low.iloc[idx])
        t_20 = float(turnover_20d.iloc[idx])
        v_20 = float(vol_20d.iloc[idx])

        if cl <= 0 or cl * 100 > BASE_CONFIG["MAX_BUDGET"] or t_20 < BASE_CONFIG["MIN_TURNOVER_20D"] or v_20 <= 0:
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
        max_gap_open = round_to_tick(cl * (1.0 + BASE_CONFIG["MAX_GAP_UP_PCT"] / 100.0), mode="floor")

        sl_support = r_low3 * 0.997
        sl_direct = round_to_tick(max(min(max(sl_support, cl - atr * 1.5), cl * 0.982), cl * 0.94), mode="floor")
        sl_dsc = round_to_tick(min(max(sl_support, cl * 0.92), cl * 0.95), mode="floor")
        sl_limit = round_to_tick(max(min(max(sl_support, limit_buy - atr * 1.2), limit_buy * 0.982), limit_buy * 0.945), mode="floor")

        tp_limit = round_to_tick(limit_buy * 1.03, mode="ceil")
        tp_direct = round_to_tick(cl * 1.03, mode="ceil")
        tp_dsc = round_to_tick(cl * 1.07, mode="ceil")

        matched_strats: list[dict[str, Any]] = []

        # ① DSC判定
        rev_po = (cl < m5 < m25 < m75) and (m5 < m5_p) and (m25 < m25_p) and (m75 < m75_p)
        if (
            v_20 >= BASE_CONFIG["MIN_VOL_SELLCLIMAX"]
            and rev_po
            and lo <= float(bb_lower.iloc[idx])
            and v_spike3 >= 1.8
            and is_rebound
            and ma25_slope <= -0.5
            and kairi_25 <= -15.0
        ):
            rr = (tp_dsc - cl) / max(cl - sl_dsc, 0.01)
            matched_strats.append({
                "strategy": "dsc",
                "priority": 1,
                "order_type": "direct",
                "entry_price": cl,
                "max_gap_open": max_gap_open,
                "tp": tp_dsc,
                "sl": sl_dsc,
                "rr": rr,
                "vol_ratio": vol_ratio,
                "turnover": t_20,
                "kairi_25": kairi_25,
            })

        # ② MA25押し目判定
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
            if rr >= BASE_CONFIG["MIN_RR_LIMIT"]:
                matched_strats.append({
                    "strategy": "ma25",
                    "priority": 2,
                    "order_type": "limit",
                    "entry_price": limit_buy,
                    "max_gap_open": max_gap_open,
                    "tp": tp_limit,
                    "sl": sl_limit,
                    "rr": rr,
                    "vol_ratio": vol_ratio,
                    "turnover": t_20,
                    "kairi_25": kairi_25,
                })

        # ③ RSI押し目判定
        rsi_n, rsi_p = float(rsi.iloc[idx]), float(rsi.iloc[idx - 1])
        drop_30 = ((cl - float(high_30d.iloc[idx])) / float(high_30d.iloc[idx])) * 100
        if (
            m75 > m75_p
            and m25 > m75
            and rsi_p <= 42.0
            and rsi_n > rsi_p
            and drop_30 >= BASE_CONFIG["MAX_DROP_30D_HIGH"]
            and cl > op
            and is_rebound
        ):
            rr = (tp_direct - cl) / max(cl - sl_direct, 0.01)
            if rr >= BASE_CONFIG["MIN_RR_DIRECT"]:
                matched_strats.append({
                    "strategy": "rsi",
                    "priority": 3,
                    "order_type": "direct",
                    "entry_price": cl,
                    "max_gap_open": max_gap_open,
                    "tp": tp_direct,
                    "sl": sl_direct,
                    "rr": rr,
                    "vol_ratio": vol_ratio,
                    "turnover": t_20,
                    "kairi_25": kairi_25,
                })

        if matched_strats:
            top = matched_strats[0]
            top["code"] = code
            top["name"] = name
            top["sector"] = sector
            top["is_duplicate"] = len(matched_strats) > 1
            daily_signals.setdefault(dt, []).append(top)
# ==============================================================================
# backtest_entry_filters.py [Part 4 / 5]
# ==============================================================================
@dataclass
class FilterVariant:
    label: str
    nk_filter: str = "none"         # "none" | "strict_block" | "slot1_cap" | "slope_block"
    sector_limit: int = 99          # 99=制限なし | 1=同業種1銘柄まで（保有中+当日新規）
    sort_mode: str = "vol"          # "vol" | "rr" | "turnover" | "composite" | "dup_boost"


def run_simulation(
    variant: FilterVariant,
    daily_signals: dict[pd.Timestamp, list[dict[str, Any]]],
    price_map: dict[str, pd.DataFrame],
    nk_regime: dict[pd.Timestamp, dict[str, Any]],
) -> dict[str, Any]:
    all_dates = sorted(nk_regime.keys())

    positions: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    equity = float(BASE_CONFIG["INITIAL_CAPITAL"])
    equity_curve = [equity]

    slip = BASE_CONFIG["SLIPPAGE_PCT"] / 100.0

    for d_idx in range(80, len(all_dates) - 1):
        today = all_dates[d_idx]
        next_day = all_dates[d_idx + 1]

        # 1. 保有中ポジションの日次決済判定
        surviving: list[dict[str, Any]] = []
        for pos in positions:
            df = price_map.get(pos["code"])
            if df is None or next_day not in df.index:
                pos["days_held"] += 1
                surviving.append(pos)
                continue

            row = df.loc[next_day]
            op, hi, lo, cl = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
            pos["days_held"] += 1

            exit_price = None
            exit_reason = ""

            if op <= pos["sl"]:
                exit_price = op * (1.0 - slip)
                exit_reason = "SL_GAP"
            elif op >= pos["tp"]:
                exit_price = op * (1.0 - slip)
                exit_reason = "TP_GAP"
            elif lo <= pos["sl"]:
                exit_price = pos["sl"] * (1.0 - slip)
                exit_reason = "SL"
            elif hi >= pos["tp"]:
                exit_price = pos["tp"]
                exit_reason = "TP"
            elif pos["days_held"] >= BASE_CONFIG["HOLD_DAYS"]:
                exit_price = cl * (1.0 - slip)
                exit_reason = "TIME_10D"

            if exit_price is not None:
                pnl = (exit_price - pos["fill_price"]) * pos["shares"]
                equity += pnl
                trades.append({
                    "code": pos["code"],
                    "strategy": pos["strategy"],
                    "sector": pos["sector"],
                    "pnl": pnl,
                    "ret_pct": ((exit_price - pos["fill_price"]) / pos["fill_price"]) * 100,
                    "reason": exit_reason,
                })
            else:
                surviving.append(pos)

        positions = surviving

        # 2. 新規エントリー選別
        candidates = daily_signals.get(today, [])
        if candidates:
            nk_info = nk_regime.get(today, {"above_ma25": True, "slope_up": True})
            max_slots = BASE_CONFIG["MAX_SLOTS"]

            allow_trend_long = True
            if variant.nk_filter == "strict_block" and not nk_info["above_ma25"]:
                allow_trend_long = False
            elif variant.nk_filter == "slope_block" and not nk_info["slope_up"]:
                allow_trend_long = False
            elif variant.nk_filter == "slot1_cap" and not nk_info["above_ma25"]:
                max_slots = 1

            filtered = [
                c for c in candidates
                if c["strategy"] == "dsc" or allow_trend_long
            ]

            def sort_key(item: dict[str, Any]) -> tuple[Any, ...]:
                if item["strategy"] == "dsc":
                    return (item["priority"], item["kairi_25"])
                if variant.sort_mode == "rr":
                    return (item["priority"], -item["rr"])
                elif variant.sort_mode == "turnover":
                    return (item["priority"], -item["turnover"])
                elif variant.sort_mode == "composite":
                    return (item["priority"], -(item["vol_ratio"] * item["rr"]))
                elif variant.sort_mode == "dup_boost":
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

                df_next = price_map.get(cand["code"])
                if df_next is None or next_day not in df_next.index:
                    continue

                r_next = df_next.loc[next_day]
                op_n, lo_n = float(r_next["Open"]), float(r_next["Low"])

                fill_price = None
                if cand["order_type"] == "direct":
                    if op_n <= cand["max_gap_open"]:
                        fill_price = round_to_tick(op_n * (1.0 + slip), mode="ceil")
                else:
                    if op_n <= cand["entry_price"]:
                        fill_price = op_n
                    elif lo_n < cand["entry_price"]:
                        fill_price = cand["entry_price"]

                if fill_price and fill_price > 0:
                    slot_budget = min(BASE_CONFIG["MAX_BUDGET"], equity / BASE_CONFIG["MAX_SLOTS"])
                    shares = int(slot_budget // (fill_price * 100)) * 100
                    if shares >= 100:
                        positions.append({
                            "code": cand["code"],
                            "strategy": cand["strategy"],
                            "sector": cand["sector"],
                            "fill_price": fill_price,
                            "shares": shares,
                            "tp": cand["tp"],
                            "sl": cand["sl"],
                            "days_held": 0,
                        })
                        held_codes.add(cand["code"])
                        sector_counts[cand["sector"]] = sector_counts.get(cand["sector"], 0) + 1

        equity_curve.append(equity)

    return summarize_trades(variant.label, trades, equity_curve)
# ==============================================================================
# backtest_entry_filters.py [Part 5 / 5]
# ==============================================================================
def summarize_trades(label: str, trades: list[dict[str, Any]], equity_curve: list[float]) -> dict[str, Any]:
    if not trades:
        return {
            "条件パターン": label,
            "取引数": 0,
            "勝率(%)": 0.0,
            "PF": 0.0,
            "純損益(円)": 0,
            "最大DD(%)": 0.0,
            "10日切れ(%)": 0.0,
        }

    df_t = pd.DataFrame(trades)
    wins = df_t[df_t["pnl"] > 0]
    losses = df_t[df_t["pnl"] <= 0]
    gross_profit = float(wins["pnl"].sum())
    gross_loss = abs(float(losses["pnl"].sum()))
    pf = gross_profit / gross_loss if gross_loss > 0 else 99.9
    win_rate = (len(wins) / len(df_t)) * 100
    net_pnl = float(df_t["pnl"].sum())
    time_exit_pct = (len(df_t[df_t["reason"] == "TIME_10D"]) / len(df_t)) * 100

    eq_s = pd.Series(equity_curve)
    dd_pct = float(((eq_s - eq_s.cummax()) / eq_s.cummax() * 100).min())

    return {
        "条件パターン": label,
        "取引数": len(df_t),
        "勝率(%)": round(win_rate, 1),
        "PF": round(pf, 2),
        "純損益(円)": int(net_pnl),
        "最大DD(%)": round(dd_pct, 2),
        "10日切れ(%)": round(time_exit_pct, 1),
    }


def main() -> None:
    tickers = get_prime_tickers(limit=BASE_CONFIG["MAX_TICKERS"])
    daily_signals, price_map, nk_regime = build_signal_cache(
        tickers, period=BASE_CONFIG["HISTORY_PERIOD"]
    )

    print("3/3 全バリエーションのバックテストを比較実行中...\n")
    variants = [
        FilterVariant("0. 現行ベース（制限なし・出来高倍率順）"),
        FilterVariant("A1. 日経25MA割れ時：MA25/RSI見送り", nk_filter="strict_block"),
        FilterVariant("A2. 日経25MA下向き時：MA25/RSI見送り", nk_filter="slope_block"),
        FilterVariant("A3. 日経25MA割れ時：最大1枠に制限", nk_filter="slot1_cap"),
        FilterVariant("B1. 同業種1銘柄まで制限（保有＋新規）", sector_limit=1),
        FilterVariant("C1. ソート：RR比（リスクリワード）高い順", sort_mode="rr"),
        FilterVariant("C2. ソート：売買代金（流動性）大きい順", sort_mode="turnover"),
        FilterVariant("C3. ソート：複合スコア（出来高倍率×RR）", sort_mode="composite"),
        FilterVariant("C4. ソート：重複シグナル優先＋出来高順", sort_mode="dup_boost"),
        FilterVariant("D1. 日経1枠制限 ＋ 同業種1銘柄制限", nk_filter="slot1_cap", sector_limit=1),
        FilterVariant("D2. 日経25MA見送り ＋ 同業種1銘柄 ＋ RR順", nk_filter="strict_block", sector_limit=1, sort_mode="rr"),
    ]

    summary_rows = [
        run_simulation(v, daily_signals, price_map, nk_regime)
        for v in variants
    ]

    res_df = pd.DataFrame(summary_rows)
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
