# ==============================================================================
# backtest_entry_select.py [Part 1 / 5]
# 3本体制「エントリー選別（日経連動・同業種制限・ソート順）」一括比較（1h 730d ＆ 5m 60d）
# ==============================================================================
import datetime
import io
import logging
import math
import random
import subprocess
import sys
import time
from typing import Any

for pkg in ("openpyxl", "xlrd"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

BT_CONFIG = {
    "INITIAL_CAPITAL": 3_000_000,
    "MAX_POSITIONS": 3,
    "DAILY_PERIOD": "3y",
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
    "TOUCH_FILL_PROB": 0.20,
    "RANDOM_SEED": 42,
}

HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + ".".join(["www", "jpx", "co", "jp"])

# 比較するエントリー選別バリエーション
ENTRY_VARIANTS = [
    ("base",        "現行ベース（制限なし・出来高順）"),
    ("nk_block",    "A1. 日経25MA割れ：MA25/RSI見送り"),
    ("nk_slope",    "A2. 日経25MA下向：MA25/RSI見送り"),
    ("nk_slot1",    "A3. 日経25MA割れ：最大1枠に制限"),
    ("sec_1",       "B1. 同業種1銘柄制限（保有＋新規）"),
    ("sort_rr",     "C1. ソート：RR比（リスクリワード）順"),
    ("sort_turn",   "C2. ソート：売買代金（流動性）順"),
    ("sort_comp",   "C3. ソート：複合スコア(出来高×RR)"),
    ("sort_dup",    "C4. ソート：重複シグナル優先＋出来高"),
    ("nk1_sec1",    "D1. 日経1枠制限＋同業種1銘柄制限"),
    ("nkb_sec1_rr", "D2. 日経25MA見送り＋同業種1＋RR順"),
]

def round_to_tse_tick(price: float, mode: str = "floor") -> float:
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
    if mode == "ceil":
        rounded = math.ceil(ratio - 1e-9) * tick
    elif mode == "nearest":
        rounded = round(ratio) * tick
    else:
        rounded = math.floor(ratio + 1e-9) * tick
    return round(rounded, 1)

def is_major_sq_week(target_date: datetime.date) -> bool:
    if target_date.month not in (3, 6, 9, 12):
        return False
    first_day = target_date.replace(day=1)
    days_to_fri = (4 - first_day.weekday()) % 7
    second_fri = 1 + days_to_fri + 7
    return (second_fri - 2) <= target_date.day <= second_fri

def get_backtest_regime(
    target_date: datetime.date,
    median_vol_ratio: float | None = None,
) -> dict[str, Any]:
    m, d = target_date.month, target_date.day
    max_slots = BT_CONFIG["MAX_POSITIONS"]

    if (m == 12 and 23 <= d <= 25) or (m == 1 and 4 <= d <= 5):
        max_slots = min(max_slots, 2)
    elif m == 12 and 26 <= d <= 30:
        max_slots = min(max_slots, 1)
    elif (m == 4 and d >= 28) or (m == 5 and d <= 6) or (m == 8 and 11 <= d <= 16):
        max_slots = min(max_slots, 2)

    if is_major_sq_week(target_date):
        max_slots = min(max_slots, 2)

    if median_vol_ratio is not None and median_vol_ratio <= 0.75:
        max_slots = min(max_slots, 2)

    return {"max_slots": max_slots}

def extract_clean_ohlcv(data: pd.DataFrame, code: str, chunk_len: int) -> pd.DataFrame | None:
    if data is None or data.empty:
        return None
    try:
        if isinstance(data.columns, pd.MultiIndex):
            lvl0 = data.columns.get_level_values(0)
            lvl1 = data.columns.get_level_values(1)
            if code in lvl0:
                df = data[code].copy()
            elif code in lvl1:
                df = data.xs(code, axis=1, level=1).copy()
            elif chunk_len == 1:
                df = data.copy()
                df.columns = df.columns.get_level_values(0)
            else:
                return None
        else:
            if chunk_len != 1:
                return None
            df = data.copy()

        df = df.loc[:, ~df.columns.duplicated()].copy()
        req = ["Open", "High", "Low", "Close", "Volume"]
        if not all(c in df.columns for c in req):
            return None
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        return df if not df.empty else None
    except Exception:
        return None

def get_prime_tickers() -> dict[str, tuple[str, str]]:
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
    except Exception as e:
        print(f"[Error] 銘柄取得失敗: {e}")
        return {}

# ==============================================================================
# backtest_entry_select.py [Part 2 / 5]
# ==============================================================================
def fetch_nikkei_regime(period_str: str) -> dict[datetime.date, dict[str, bool]]:
    nk_regime: dict[datetime.date, dict[str, bool]] = {}
    try:
        raw = yf.download("^N225", period=period_str, interval="1d", progress=False)
        df = extract_clean_ohlcv(raw, "^N225", 1)
        if df is None or df.empty:
            return nk_regime
        ma25 = df["Close"].rolling(25).mean()
        slope = ma25.diff()
        for ts, row in df.iterrows():
            d = ts.date()
            above = bool(float(row["Close"]) > float(ma25.loc[ts])) if pd.notna(ma25.loc[ts]) else True
            up = bool(float(slope.loc[ts]) > 0) if pd.notna(slope.loc[ts]) else True
            nk_regime[d] = {"above_ma25": above, "slope_up": up}
    except Exception as e:
        print(f"[Warn] 日経平均取得警告: {e}")
    return nk_regime

def fetch_intraday_data(
    codes: list[str],
    period_str: str,
    interval_str: str,
    chunk_size: int = 150,
) -> dict[str, pd.DataFrame]:
    intraday_map: dict[str, pd.DataFrame] = {}
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        try:
            data = yf.download(
                chunk,
                period=period_str,
                interval=interval_str,
                group_by="ticker",
                threads=True,
                progress=False,
            )
            if data is None or data.empty:
                continue
            for code in chunk:
                df_m = extract_clean_ohlcv(data, code, len(chunk))
                if df_m is not None and not df_m.empty:
                    if df_m.index.tz is None:
                        df_m.index = df_m.index.tz_localize("UTC").tz_convert("Asia/Tokyo")
                    else:
                        df_m.index = df_m.index.tz_convert("Asia/Tokyo")
                    intraday_map[code] = df_m
        except Exception:
            continue
        time.sleep(0.4)
    return intraday_map

def simulate_trade_outcome_intraday(
    df_daily: pd.DataFrame,
    df_intra: pd.DataFrame | None,
    sig_idx: int,
    strategy: str,
    mode: str,
    c_now: float,
    limit_buy: float,
    sl: float,
    rng: random.Random,
) -> dict[str, Any] | None:
    if df_intra is None or df_intra.empty:
        return None

    n = len(df_daily)
    if sig_idx + 1 >= n:
        return None

    sig_date = df_daily.index[sig_idx].date()
    end_idx = min(sig_idx + BT_CONFIG["MAX_HOLD_DAYS"], n - 1)
    end_date = df_daily.index[end_idx].date()

    mask = (df_intra.index.date > sig_date) & (df_intra.index.date <= end_date)
    sub_m = df_intra.loc[mask]
    if sub_m.empty:
        return None

    first_day = sub_m.index.date[0]
    day1_bars = sub_m[sub_m.index.date == first_day]
    if day1_bars.empty:
        return None

    actual_entry = None
    entry_time = None
    tick_limit = round_to_tse_tick(limit_buy, mode="floor")
    tick_sl_init = round_to_tse_tick(sl, mode="floor")

    for ts, bar in day1_bars.iterrows():
        b_open = float(bar["Open"])
        b_low = float(bar["Low"])

        if mode == "limit":
            if ts == day1_bars.index[0] and b_open <= tick_sl_init:
                return None

            if b_open <= tick_limit or b_low < tick_limit - 1e-6:
                actual_entry = min(b_open, tick_limit)
                entry_time = ts
                break
            elif abs(b_low - tick_limit) <= 1e-6:
                if rng.random() < BT_CONFIG["TOUCH_FILL_PROB"]:
                    actual_entry = tick_limit
                    entry_time = ts
                    break
                else:
                    continue
        else:
            max_gap = 2.5 if strategy == "dsc" else BT_CONFIG["MAX_GAP_UP_PCT"]
            max_allowed_open = round_to_tse_tick(c_now * (1.0 + max_gap / 100.0), mode="floor")
            if b_open <= tick_sl_init or b_open > max_allowed_open:
                return None
            actual_entry = b_open
            entry_time = ts
            break

    if actual_entry is None or entry_time is None:
        return None

    if strategy == "dsc":
        actual_tp = round_to_tse_tick(actual_entry * 1.07, mode="ceil")
        actual_sl = round_to_tse_tick(min(sl, actual_entry * 0.95), mode="floor")
    else:
        actual_tp = round_to_tse_tick(actual_entry * 1.03, mode="ceil")
        actual_sl = round_to_tse_tick(min(sl, actual_entry * 0.982), mode="floor")

    after_entry = sub_m.loc[sub_m.index >= entry_time]
    exit_price = None
    exit_date = None
    exit_reason = "TIME"

    for ts, bar in after_entry.iterrows():
        b_open = float(bar["Open"])
        b_high = float(bar["High"])
        b_low = float(bar["Low"])

        if ts > entry_time:
            if b_open <= actual_sl:
                exit_price, exit_date, exit_reason = b_open, pd.Timestamp(ts.date()), "SL"
                break
            if b_open >= actual_tp:
                exit_price, exit_date, exit_reason = b_open, pd.Timestamp(ts.date()), "TP"
                break

        if b_low <= actual_sl:
            exit_price, exit_date, exit_reason = actual_sl, pd.Timestamp(ts.date()), "SL"
            break
        if b_high >= actual_tp:
            exit_price, exit_date, exit_reason = actual_tp, pd.Timestamp(ts.date()), "TP"
            break

    if exit_price is None:
        last_bar = after_entry.iloc[-1]
        exit_price = float(last_bar["Close"])
        exit_date = pd.Timestamp(after_entry.index[-1].date())
        exit_reason = "TIME"

    entry_d = entry_time.date()
    exit_d = exit_date.date()
    trading_days = [d for d in df_daily.index.date if entry_d <= d <= exit_d]
    hold_days = max(1, len(trading_days))

    ret_pct = ((exit_price - actual_entry) / actual_entry) * 100
    return {
        "entry_date": pd.Timestamp(entry_d),
        "exit_date": exit_date,
        "entry_price": actual_entry,
        "ret_pct": ret_pct,
        "exit_reason": exit_reason,
        "hold_days": hold_days,
    }

# ==============================================================================
# backtest_entry_select.py [Part 3 / 5]
# ==============================================================================
def extract_raw_candidates(
    code: str,
    name: str,
    sector: str,
    df: pd.DataFrame,
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    vol_ratios_by_date: dict[Any, list[float]],
    cutoff_date: datetime.date,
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

    bb_lower = ma20 - std20 * 2
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()

    vol_20d = vol.rolling(20).mean()
    vol_spike_3d = vol.rolling(3).max() / vol_20d.replace(0, float("nan"))
    turnover_20d = (close * vol).rolling(20).mean()
    high_30d = high.rolling(30).max()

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

    for i in range(80, n - 1):
        d_key = dates[i]
        if d_key.date() < cutoff_date:
            continue

        c_now = float(close.iloc[i])
        c_prev = float(close.iloc[i - 1])
        o_now = float(open_p.iloc[i])
        h_now = float(high.iloc[i])
        l_now = float(low.iloc[i])
        v_now = float(vol.iloc[i])
        v_20 = float(vol_20d.iloc[i])
        t_20 = float(turnover_20d.iloc[i])

        if c_now * 100 > BT_CONFIG["MAX_BUDGET"] or t_20 < BT_CONFIG["MIN_TURNOVER_20D"]:
            continue

        vol_ratio = v_now / v_20 if v_20 > 0 else 0.0
        vol_ratios_by_date.setdefault(d_key.date(), []).append(vol_ratio)

        m5 = float(ma5.iloc[i])
        m5_prev = float(ma5.iloc[i - 1])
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
        is_strong_bull = (c_now > o_now) and (close_pos >= 0.60)

        if is_rpo and kairi_25 <= -7.0 and v_20 >= BT_CONFIG["MIN_VOL_SELLCLIMAX"]:
            pre_panic_by_date[d_key] = pre_panic_by_date.get(d_key, 0) + 1

        atr = float(atr14.iloc[i])
        limit_buy = round_to_tse_tick(min(max(c_now - atr * 0.35, c_now * 0.985), c_now * 0.994), mode="floor")
        tp_limit = round_to_tse_tick(limit_buy * 1.03, mode="ceil")
        tp_direct = round_to_tse_tick(c_now * 1.03, mode="ceil")
        tp_dsc = round_to_tse_tick(c_now * 1.07, mode="ceil")

        sl_support = float(recent_low_3d.iloc[i]) * 0.997
        sl_direct = round_to_tse_tick(max(min(max(sl_support, c_now - atr * 1.5), c_now * 0.982), c_now * 0.94), mode="floor")
        sl_limit = round_to_tse_tick(max(min(max(sl_support, limit_buy - atr * 1.2), limit_buy * 0.982), limit_buy * 0.945), mode="floor")
        sl_dsc = round_to_tse_tick(min(max(sl_support, c_now * 0.92), c_now * 0.95), mode="floor")

        rr_limit = (tp_limit - limit_buy) / max(limit_buy - sl_limit, 0.01)
        rr_direct = (tp_direct - c_now) / max(c_now - sl_direct, 0.01)
        rr_dsc = (tp_dsc - c_now) / max(c_now - sl_dsc, 0.01)

        candidates: list[tuple[str, str, float, float, float]] = []

        # 1位: DSC
        if (
            v_20 >= BT_CONFIG["MIN_VOL_SELLCLIMAX"]
            and is_rpo
            and l_now <= float(bb_lower.iloc[i])
            and float(vol_spike_3d.iloc[i]) >= 1.8
            and is_rebound
            and ma25_slope <= -0.5
            and kairi_25 <= -15.0
        ):
            dsc_count_by_date[d_key] = dsc_count_by_date.get(d_key, 0) + 1
            candidates.append(("dsc", "direct", c_now, sl_dsc, rr_dsc))

        daily_gain = ((c_now - c_prev) / c_prev) * 100 if c_prev > 0 else 0.0
        kairi_5 = ((c_now - m5) / m5) * 100 if m5 > 0 else 99.0
        if daily_gain < BT_CONFIG["MAX_DAILY_GAIN"] and kairi_5 < BT_CONFIG["MAX_KAIRI_5MA"]:
            r_now = float(rsi.iloc[i])
            r_prev = float(rsi.iloc[i - 1])
            macd_now = float(macd.iloc[i])
            macd_prev = float(macd.iloc[i - 1])

            had_recent_gc = (m5 > m25) and any(
                float(ma5.iloc[i - d]) <= float(ma25.iloc[i - d]) for d in range(1, 13)
            )
            # 2位: MA25押し目
            if (
                had_recent_gc
                and macd_now > 0
                and macd_now >= macd_prev
                and l_now < m25
                and c_now >= m25
                and is_strong_bull
                and is_rebound
                and float(ma25_slope_5d.iloc[i]) >= -0.1
                and m25 > m75
                and rr_limit >= BT_CONFIG["MIN_RR_LIMIT"]
            ):
                candidates.append(("ma25", "limit", limit_buy, sl_limit, rr_limit))

            # 3位: RSI押し目（現行ロジック）
            h30 = float(high_30d.iloc[i])
            drop_from_30d = ((c_now - h30) / h30) * 100 if h30 > 0 else -99.0
            if (
                m75 > m75_prev
                and m25 > m75
                and r_prev <= 42.0
                and r_now > r_prev
                and drop_from_30d >= BT_CONFIG["MAX_DROP_30D_HIGH"]
                and c_now > o_now
                and is_rebound
                and rr_direct >= BT_CONFIG["MIN_RR_DIRECT"]
            ):
                candidates.append(("rsi", "direct", c_now, sl_direct, rr_direct))

        if candidates:
            raw_signals.append({
                "ticker": code,
                "code": short_code,
                "name": name,
                "sector": sector,
                "signal_date": d_key,
                "sig_idx": i,
                "c_now": c_now,
                "vol_ratio": vol_ratio,
                "turnover": t_20,
                "kairi_25": kairi_25,
                "is_duplicate": len(candidates) > 1,
                "candidates": candidates,
            })

    return raw_signals

# ==============================================================================
# backtest_entry_select.py [Part 4 / 5]
# ==============================================================================
def run_simulation_for_variant(
    raw_signals: list[dict[str, Any]],
    resolved_map: dict[tuple[str, Any, str], dict[str, Any]],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    median_vr_map: dict[datetime.date, float],
    nk_regime: dict[datetime.date, dict[str, bool]],
    variant_key: str,
) -> dict[str, Any]:
    prio_map = {"dsc": 1, "ma25": 2, "rsi": 3}
    filtered_sigs = []

    for s in raw_signals:
        valid_cands = [c for c in s["candidates"] if c[0] in prio_map]
        if not valid_cands:
            continue
        valid_cands.sort(key=lambda x: prio_map[x[0]])
        st_key, mode, lb, sl_p, rr_val = valid_cands[0]

        sig_d = s["signal_date"].date()
        nk_info = nk_regime.get(sig_d, {"above_ma25": True, "slope_up": True})

        # 本番ガード：DSCパニック判定＆暴落予兆ガード
        if st_key == "dsc":
            if dsc_count_by_date.get(s["signal_date"], 0) < BT_CONFIG["PANIC_ALERT_COUNT"]:
                continue
        else:
            if pre_panic_by_date.get(s["signal_date"], 0) >= BT_CONFIG["PRE_PANIC_CRASH_COUNT"]:
                continue
            # 日経平均連動ブロック判定
            if variant_key in ("nk_block", "nkb_sec1_rr") and not nk_info["above_ma25"]:
                continue
            if variant_key == "nk_slope" and not nk_info["slope_up"]:
                continue

        outcome = resolved_map.get((s["ticker"], s["signal_date"], st_key))
        if not outcome:
            continue

        filtered_sigs.append({
            "ticker": s["ticker"],
            "code": s["code"],
            "sector": s["sector"],
            "signal_date": s["signal_date"],
            "vol_ratio": s["vol_ratio"],
            "turnover": s["turnover"],
            "kairi_25": s["kairi_25"],
            "rr": rr_val,
            "is_duplicate": s["is_duplicate"],
            "strategy": st_key,
            **outcome,
        })

    # ソートキー決定（戦略優先度を第1キーとし、同一戦略内の順位を変更）
    def sig_sort_key(x: dict[str, Any]) -> tuple[Any, ...]:
        pr = prio_map[x["strategy"]]
        if x["strategy"] == "dsc":
            return (x["entry_date"], pr, x["kairi_25"])
        if variant_key in ("sort_rr", "nkb_sec1_rr"):
            return (x["entry_date"], pr, -x["rr"])
        if variant_key == "sort_turn":
            return (x["entry_date"], pr, -x["turnover"])
        if variant_key == "sort_comp":
            return (x["entry_date"], pr, -(x["vol_ratio"] * x["rr"]))
        if variant_key == "sort_dup":
            dup_bonus = 100.0 if x["is_duplicate"] else 0.0
            return (x["entry_date"], pr, -(dup_bonus + x["vol_ratio"]))
        return (x["entry_date"], pr, -x["vol_ratio"])

    sorted_sigs = sorted(filtered_sigs, key=sig_sort_key)

    all_dates = sorted(
        list({s["entry_date"] for s in sorted_sigs} | {s["exit_date"] for s in sorted_sigs})
    )

    sigs_by_entry: dict[Any, list[dict[str, Any]]] = {}
    for s in sorted_sigs:
        sigs_by_entry.setdefault(s["entry_date"], []).append(s)

    cash = float(BT_CONFIG["INITIAL_CAPITAL"])
    base_max_pos = BT_CONFIG["MAX_POSITIONS"]
    tax_rate = BT_CONFIG["TAX_RATE"]
    sector_limit = 1 if variant_key in ("sec_1", "nk1_sec1", "nkb_sec1_rr") else 99

    active_positions: list[dict[str, Any]] = []
    executed_trades: list[dict[str, Any]] = []
    peak_equity = cash
    max_dd_pct = 0.0

    for current_date in all_dates:
        remaining = []
        for pos in active_positions:
            if pos["exit_date"] <= current_date:
                gross_pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
                cash += pos["invested"] + gross_pnl
                executed_trades.append({**pos, "gross_pnl": gross_pnl})
            else:
                remaining.append(pos)
        active_positions = remaining

        if current_date in sigs_by_entry:
            sig_d = sigs_by_entry[current_date][0]["signal_date"].date()
            max_pos = get_backtest_regime(sig_d, median_vr_map.get(sig_d))["max_slots"]
            if variant_key in ("nk_slot1", "nk1_sec1"):
                nk_info = nk_regime.get(sig_d, {"above_ma25": True})
                if not nk_info["above_ma25"]:
                    max_pos = min(max_pos, 1)
        else:
            max_pos = base_max_pos

        total_equity = cash + sum(p["invested"] for p in active_positions)
        if len(active_positions) < max_pos and current_date in sigs_by_entry:
            sector_counts: dict[str, int] = {}
            for p in active_positions:
                sector_counts[p["sector"]] = sector_counts.get(p["sector"], 0) + 1

            for sig in sigs_by_entry[current_date]:
                if len(active_positions) >= max_pos:
                    break
                if any(p["code"] == sig["code"] for p in active_positions):
                    continue
                if sector_counts.get(sig["sector"], 0) >= sector_limit:
                    continue

                slot_budget = total_equity / base_max_pos
                unit_cost = sig["entry_price"] * 100
                lots = int(min(slot_budget, cash) // unit_cost)
                if lots >= 1:
                    invested = lots * unit_cost
                    cash -= invested
                    active_positions.append({**sig, "lots": lots, "invested": invested})
                    sector_counts[sig["sector"]] = sector_counts.get(sig["sector"], 0) + 1

        current_equity = cash + sum(p["invested"] for p in active_positions)
        if current_equity > peak_equity:
            peak_equity = current_equity
        dd = ((current_equity - peak_equity) / peak_equity) * 100
        if dd < max_dd_pct:
            max_dd_pct = dd

    for pos in active_positions:
        gross_pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
        cash += pos["invested"] + gross_pnl
        executed_trades.append({**pos, "gross_pnl": gross_pnl})

    total_pnl = cash - BT_CONFIG["INITIAL_CAPITAL"]
    final_gross = cash
    final_net = cash - max(0.0, total_pnl) * tax_rate

    wins = [t for t in executed_trades if t["gross_pnl"] > 0]
    losses = [t for t in executed_trades if t["gross_pnl"] <= 0]
    win_rate = (len(wins) / len(executed_trades)) * 100 if executed_trades else 0.0
    gp = sum(t["gross_pnl"] for t in wins)
    gl = abs(sum(t["gross_pnl"] for t in losses))
    pf = (gp / gl) if gl > 0 else 99.9

    strat_summary = {}
    for st in ("dsc", "ma25", "rsi"):
        st_trades = [t for t in executed_trades if t["strategy"] == st]
        st_pnl = sum(t["gross_pnl"] for t in st_trades) / 10000
        strat_summary[st] = f"{st_pnl:>+6.1f}万({len(st_trades):>3})"

    tm_cnt = len([t for t in executed_trades if t["exit_reason"] == "TIME"])
    tm_rate = (tm_cnt / len(executed_trades) * 100) if executed_trades else 0.0

    return {
        "total_trades": len(executed_trades),
        "win_rate": win_rate,
        "pf": pf,
        "max_dd": max_dd_pct,
        "final_gross": final_gross,
        "final_net": final_net,
        "dsc_str": strat_summary["dsc"],
        "ma25_str": strat_summary["ma25"],
        "rsi_str": strat_summary["rsi"],
        "tm_rate": tm_rate,
    }

# ==============================================================================
# backtest_entry_select.py [Part 5 / 5]
# ==============================================================================
def evaluate_timeframe_variants(
    tf_label: str,
    period_str: str,
    interval_str: str,
    days_back: int,
    daily_map: dict[str, pd.DataFrame],
    raw_signals: list[dict[str, Any]],
    pre_panic_by_date: dict[Any, int],
    dsc_count_by_date: dict[Any, int],
    median_vr_map: dict[datetime.date, float],
    nk_regime: dict[datetime.date, dict[str, bool]],
) -> None:
    t_sub = time.time()
    today = datetime.date.today()
    cutoff_d = today - datetime.timedelta(days=days_back)

    sub_signals = [s for s in raw_signals if s["signal_date"].date() >= cutoff_d]
    target_codes = sorted({s["ticker"] for s in sub_signals})

    print(f"直近{days_back}日「{tf_label}」エントリー選別一括検証（対象: {len(target_codes)}銘柄）-> データ取得中...")

    chunk_sz = 150 if interval_str == "1h" else 50
    intra_map = fetch_intraday_data(target_codes, period_str, interval_str, chunk_size=chunk_sz)

    rng = random.Random(BT_CONFIG["RANDOM_SEED"])
    resolved_map: dict[tuple[str, Any, str], dict[str, Any]] = {}

    for s in sub_signals:
        ticker = s["ticker"]
        df_d = daily_map.get(ticker)
        df_i = intra_map.get(ticker)
        if df_d is None or df_i is None:
            continue
        for st_key, mode, lb, sl_p, _ in s["candidates"]:
            outcome = simulate_trade_outcome_intraday(
                df_d, df_i, s["sig_idx"], st_key, mode, s["c_now"], lb, sl_p, rng
            )
            if outcome:
                resolved_map[(ticker, s["signal_date"], st_key)] = outcome

    print("=" * 124)
    print(f"■ {tf_label}({days_back}日)：エントリー選別比較（3本体制：DSC・MA25・RSI）")
    print("=" * 124)
    print("【全体ポートフォリオ成績（初期300万円・税引前/後）】")
    h1 = f"  {'パターン':<32} | {'総約定':>5} | {'全体勝率':>7} | {'PF':>5} | {'最大DD':>6} | {'税引前資産':>9} | {'総損益':>8} | {'税引後資産':>9}"
    print(h1)
    print("  " + "-" * (len(h1) + 12))

    variant_results: list[tuple[str, dict[str, Any]]] = []
    for v_key, v_label in ENTRY_VARIANTS:
        res = run_simulation_for_variant(
            sub_signals,
            resolved_map,
            pre_panic_by_date,
            dsc_count_by_date,
            median_vr_map,
            nk_regime,
            v_key,
        )
        variant_results.append((v_label, res))
        pnl_man = (res["final_gross"] - 3_000_000) / 10000
        print(
            f"  {v_label:<32} | {res['total_trades']:>4}回 | {res['win_rate']:>6.1f}% | "
            f"{res['pf']:>5.2f} | {res['max_dd']:>5.1f}% | {res['final_gross']/10000:>7.1f}万 | "
            f"{pnl_man:>+6.1f}万 | {res['final_net']/10000:>7.1f}万"
        )

    print("\n【戦略別の内訳比較（DSC / MA25 / RSI 単体損益 ＆ 10日満期率）】")
    h2 = f"  {'パターン':<32} | {'DSC損益(回数)':>14} | {'MA25損益(回数)':>14} | {'RSI損益(回数)':>14} | {'10日満期':>8}"
    print(h2)
    print("  " + "-" * (len(h2) + 8))
    for v_label, res in variant_results:
        print(
            f"  {v_label:<32} | {res['dsc_str']:>14} | {res['ma25_str']:>14} | "
            f"{res['rsi_str']:>14} | {res['tm_rate']:>7.1f}%"
        )
    print("=" * 124)
    print(f"完了（処理時間: {time.time() - t_sub:.1f}秒）\n")

def main() -> None:
    t_start = time.time()
    tickers = get_prime_tickers()
    codes = list(tickers.keys())

    nk_regime = fetch_nikkei_regime(BT_CONFIG["DAILY_PERIOD"])
    daily_map: dict[str, pd.DataFrame] = {}

    for i in range(0, len(codes), BT_CONFIG["CHUNK_SIZE"]):
        chunk = codes[i : i + BT_CONFIG["CHUNK_SIZE"]]
        try:
            data = yf.download(
                chunk,
                period=BT_CONFIG["DAILY_PERIOD"],
                interval="1d",
                group_by="ticker",
                threads=True,
                progress=False,
            )
            if data is None or data.empty:
                continue
            for code in chunk:
                df = extract_clean_ohlcv(data, code, len(chunk))
                if df is not None and len(df) >= 100:
                    daily_map[code] = df
        except Exception:
            continue
        time.sleep(0.3)

    pre_panic_by_date: dict[Any, int] = {}
    dsc_count_by_date: dict[Any, int] = {}
    vol_ratios_by_date: dict[Any, list[float]] = {}
    raw_signals: list[dict[str, Any]] = []

    cutoff_730 = datetime.date.today() - datetime.timedelta(days=735)
    for code, df in daily_map.items():
        name, sector = tickers.get(code, ("", "未分類"))
        sigs = extract_raw_candidates(
            code, name, sector, df, pre_panic_by_date, dsc_count_by_date, vol_ratios_by_date, cutoff_730
        )
        raw_signals.extend(sigs)

    median_vr_map = {
        d: float(np.median(vrs)) for d, vrs in vol_ratios_by_date.items() if vrs
    }

    evaluate_timeframe_variants(
        "1時間足", "730d", "1h", 730,
        daily_map, raw_signals, pre_panic_by_date, dsc_count_by_date, median_vr_map, nk_regime
    )

    evaluate_timeframe_variants(
        "5分足", "60d", "5m", 60,
        daily_map, raw_signals, pre_panic_by_date, dsc_count_by_date, median_vr_map, nk_regime
    )

    print(f"全工程完了（合計処理時間: {time.time() - t_start:.1f}秒）")

if __name__ == "__main__":
    main()
