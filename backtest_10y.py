# ==============================================================================
# backtest_intraday_3strategies.py [Part 1 / 4]
# 3本体制（DSC・MA25・RSI）1時間足(730日)＆5分足(60日) 注文約定率＆損益バックテスト
# ==============================================================================
import argparse
import datetime
import io
import logging
import math
import subprocess
import sys
import time
from typing import Any
from zoneinfo import ZoneInfo

for pkg in ("openpyxl", "xlrd", "jpholiday"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import jpholiday
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

JST = ZoneInfo("Asia/Tokyo")

CONFIG = {
    "INITIAL_CAPITAL": 3_000_000,
    "MAX_BUDGET": 1_000_000,
    "MIN_TURNOVER_20D": 500_000_000,
    "MIN_VOL_SELLCLIMAX": 500_000,
    "MAX_KAIRI_5MA": 5.0,
    "MAX_DAILY_GAIN": 3.5,
    "MAX_DROP_30D_HIGH": -10.0,
    "MIN_RR_LIMIT": 1.35,
    "MIN_RR_DIRECT": 1.30,
    "MAX_GAP_UP_PCT": 1.5,
    "PRE_PANIC_CRASH_COUNT": 15,
    "MAX_HOLD_DAYS": 10,
    "TAX_RATE": 0.20315,
    "EXACT_TOUCH_FILL_PROB": 0.20,
    "CHUNK_DAILY": 500,
    "CHUNK_1H": 100,
    "CHUNK_5M": 50,
}

HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"

def is_market_holiday(target_date: datetime.date) -> bool:
    if target_date.weekday() >= 5:
        return True
    if (target_date.month == 12 and target_date.day == 31) or (
        target_date.month == 1 and target_date.day <= 3
    ):
        return True
    return jpholiday.is_holiday(target_date)

def is_major_sq_week(target_date: datetime.date) -> bool:
    if target_date.month not in (3, 6, 9, 12):
        return False
    first_day = target_date.replace(day=1)
    days_to_fri = (4 - first_day.weekday()) % 7
    second_fri = 1 + days_to_fri + 7
    return (second_fri - 2) <= target_date.day <= second_fri

def get_max_slots_for_date(target_date: datetime.date, median_vol_ratio: float | None = None) -> int:
    m, d = target_date.month, target_date.day
    max_slots = 3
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

    return max_slots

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

def normalize_ohlcv_df(raw_df: pd.DataFrame) -> pd.DataFrame | None:
    if raw_df is None or raw_df.empty:
        return None
    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        field_names = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        lvl0 = set(df.columns.get_level_values(0))
        lvl1 = set(df.columns.get_level_values(-1))
        if lvl0 & field_names:
            df.columns = df.columns.get_level_values(0)
        elif lvl1 & field_names:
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
    return df if not df.empty else None

def extract_ticker_df(data: pd.DataFrame, code: str, chunk_len: int) -> pd.DataFrame | None:
    if data is None or data.empty:
        return None
    try:
        if isinstance(data.columns, pd.MultiIndex):
            lvl0 = data.columns.get_level_values(0)
            lvl1 = data.columns.get_level_values(1)
            if code in lvl0:
                sub = data[code]
            elif code in lvl1:
                sub = data.xs(code, axis=1, level=1)
            elif chunk_len == 1:
                sub = data
            else:
                return None
        else:
            if chunk_len != 1:
                return None
            sub = data
        return normalize_ohlcv_df(sub)
    except Exception:
        return None

def get_prime_tickers() -> list[str]:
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

        tickers: list[str] = []
        for _, row in df.iterrows():
            vals = [str(v).strip() for v in row.values]
            if any("プライム" in v for v in vals):
                for v in vals:
                    if len(v) == 4 and v.isdigit():
                        tickers.append(f"{v}.T")
                        break
        return tickers
    except Exception as e:
        print(f"[Error] 銘柄一覧取得失敗: {e}")
        return []
# ==============================================================================
# backtest_intraday_3strategies.py [Part 2 / 4]
# 日足シグナル生成（本番ロジックと同一のベクトル化判定）
# ==============================================================================
def generate_daily_signals_for_stock(
    code: str,
    df: pd.DataFrame,
    min_signal_date: datetime.date,
    daily_stats: dict[datetime.date, dict[str, Any]],
) -> list[dict[str, Any]]:
    if len(df) < 85:
        return []

    idx_dates = [
        ts.tz_convert(JST).date() if getattr(ts, "tzinfo", None) else ts.date()
        for ts in df.index
    ]

    open_s = df["Open"]
    high_s = df["High"]
    low_s = df["Low"]
    close_s = df["Close"]
    vol_s = df["Volume"]

    vol_20d = vol_s.rolling(20).mean()
    turnover_20d = (close_s * vol_s).rolling(20).mean()
    vol_today_ratio = vol_s / vol_20d.replace(0, np.nan)
    vol_spike_3d = vol_s.rolling(3).max() / vol_20d.replace(0, np.nan)

    ma5 = close_s.rolling(5).mean()
    ma20 = close_s.rolling(20).mean()
    ma25 = close_s.rolling(25).mean()
    ma75 = close_s.rolling(75).mean()
    std20 = close_s.rolling(20).std()

    bb_upper = ma20 + std20 * 2
    bb_lower = ma20 - std20 * 2
    bb_width = (bb_upper - bb_lower) / ma20.replace(0, np.nan)
    bb_width_q30 = bb_width.rolling(60).quantile(0.30)

    macd = close_s.ewm(span=12, adjust=False).mean() - close_s.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()

    high_30d = high_s.rolling(30).max()
    drop_from_30d = ((close_s - high_30d) / high_30d.replace(0, np.nan)) * 100

    delta = close_s.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    tr = pd.concat(
        [
            high_s - low_s,
            (high_s - close_s.shift(1)).abs(),
            (low_s - close_s.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()
    recent_low_3d = low_s.rolling(3).min()

    rev_po = (
        (close_s < ma5)
        & (ma5 < ma25)
        & (ma25 < ma75)
        & (ma5 < ma5.shift(1))
        & (ma25 < ma25.shift(1))
        & (ma75 < ma75.shift(1))
    )

    kairi_5 = ((close_s - ma5) / ma5.replace(0, np.nan)) * 100
    kairi_25 = ((close_s - ma25) / ma25.replace(0, np.nan)) * 100
    ma25_slope = ((ma25 - ma25.shift(1)) / ma25.shift(1).replace(0, np.nan)) * 100
    ma25_slope_5d = ((ma25 - ma25.shift(5)) / ma25.shift(5).replace(0, np.nan)) * 100
    daily_gain_pct = ((close_s - close_s.shift(1)) / close_s.shift(1).replace(0, np.nan)) * 100

    cross_up = (ma5 > ma25) & (ma5.shift(1) <= ma25.shift(1))
    had_recent_gc = (ma5 > ma25) & (cross_up.rolling(12).max() > 0)

    bar_range = high_s - low_s
    close_pos = (close_s - low_s) / bar_range.replace(0, np.nan)
    is_strong_bull = (close_s > open_s) & (close_pos >= 0.60)
    is_rebound_bar = (close_s > open_s) | ((close_s - low_s) > (high_s - close_s))

    signals: list[dict[str, Any]] = []

    for i in range(80, len(df) - 1):
        sig_date = idx_dates[i]
        next_date = idx_dates[i + 1]
        if sig_date < min_signal_date:
            continue

        cl = float(close_s.iloc[i])
        if cl <= 0 or cl * 100 > CONFIG["MAX_BUDGET"]:
            continue
        to20 = float(turnover_20d.iloc[i])
        if not np.isfinite(to20) or to20 < CONFIG["MIN_TURNOVER_20D"]:
            continue

        vr = float(vol_today_ratio.iloc[i]) if np.isfinite(vol_today_ratio.iloc[i]) else 0.0
        st = daily_stats.setdefault(sig_date, {"vol_ratios": [], "pre_panic": 0, "bb_excluded": 0})
        st["vol_ratios"].append(vr)

        is_rpo = bool(rev_po.iloc[i])
        k25 = float(kairi_25.iloc[i])
        v20 = float(vol_20d.iloc[i])

        if is_rpo and k25 <= -7.0 and v20 >= CONFIG["MIN_VOL_SELLCLIMAX"]:
            st["pre_panic"] += 1

        atr = float(atr14.iloc[i])
        r_low3 = float(recent_low_3d.iloc[i])
        if not (np.isfinite(atr) and np.isfinite(r_low3)):
            continue

        raw_limit = cl - (atr * 0.35)
        limit_buy = round_to_tick(min(max(raw_limit, cl * 0.985), cl * 0.994), mode="floor")
        sl_support = r_low3 * 0.997
        sl_direct = round_to_tick(max(min(max(sl_support, cl - atr * 1.5), cl * 0.982), cl * 0.94), mode="floor")
        sl_dsc = round_to_tick(min(max(sl_support, cl * 0.92), cl * 0.95), mode="floor")
        sl_limit = round_to_tick(max(min(max(sl_support, limit_buy - atr * 1.2), limit_buy * 0.982), limit_buy * 0.945), mode="floor")

        max_gap_open = round_to_tick(cl * (1.0 + CONFIG["MAX_GAP_UP_PCT"] / 100.0), mode="floor")
        tp_from_limit = round_to_tick(limit_buy * 1.03, mode="ceil")
        tp_direct = round_to_tick(cl * 1.03, mode="ceil")
        tp_dsc = round_to_tick(cl * 1.07, mode="ceil")

        op = float(open_s.iloc[i])
        lo = float(low_s.iloc[i])
        reb = bool(is_rebound_bar.iloc[i])

        # 1位: ディープセリクラ (DSC)
        if (
            v20 >= CONFIG["MIN_VOL_SELLCLIMAX"]
            and is_rpo
            and lo <= float(bb_lower.iloc[i])
            and float(vol_spike_3d.iloc[i]) >= 1.8
            and reb
            and float(ma25_slope.iloc[i]) <= -0.5
            and k25 <= -15.0
        ):
            signals.append({
                "code": code,
                "sig_date": sig_date,
                "entry_date": next_date,
                "strategy": "dsc",
                "order_type": "direct",
                "close": cl,
                "entry_target": cl,
                "max_gap_open": max_gap_open,
                "tp": tp_dsc,
                "sl": sl_dsc,
                "sort_key": k25,
            })
            continue

        if float(kairi_5.iloc[i]) >= CONFIG["MAX_KAIRI_5MA"] or float(daily_gain_pct.iloc[i]) >= CONFIG["MAX_DAILY_GAIN"]:
            continue

        ma25_v = float(ma25.iloc[i])
        ma75_v = float(ma75.iloc[i])
        macd_v = float(macd.iloc[i])
        macd_p = float(macd.iloc[i - 1])
        hit_any = False

        # 2位: 新MA25押し目 (指値)
        if (
            bool(had_recent_gc.iloc[i])
            and macd_v > 0
            and macd_v >= macd_p
            and lo < ma25_v
            and cl >= ma25_v
            and bool(is_strong_bull.iloc[i])
            and reb
            and float(ma25_slope_5d.iloc[i]) >= -0.1
            and ma25_v > ma75_v
        ):
            rr_lim = (tp_from_limit - limit_buy) / max(limit_buy - sl_limit, 0.01)
            if rr_lim >= CONFIG["MIN_RR_LIMIT"]:
                signals.append({
                    "code": code,
                    "sig_date": sig_date,
                    "entry_date": next_date,
                    "strategy": "ma25",
                    "order_type": "limit",
                    "close": cl,
                    "entry_target": limit_buy,
                    "max_gap_open": max_gap_open,
                    "tp": tp_from_limit,
                    "sl": sl_limit,
                    "sort_key": -vr,
                })
                hit_any = True

        # 3位: RSI押し目 (成行)
        if not hit_any:
            rsi_v = float(rsi.iloc[i])
            rsi_p = float(rsi.iloc[i - 1])
            if (
                ma75_v > float(ma75.iloc[i - 1])
                and ma25_v > ma75_v
                and rsi_p <= 42.0
                and rsi_v > rsi_p
                and float(drop_from_30d.iloc[i]) >= CONFIG["MAX_DROP_30D_HIGH"]
                and cl > op
                and reb
            ):
                rr_dir = (tp_direct - cl) / max(cl - sl_direct, 0.01)
                if rr_dir >= CONFIG["MIN_RR_DIRECT"]:
                    signals.append({
                        "code": code,
                        "sig_date": sig_date,
                        "entry_date": next_date,
                        "strategy": "rsi",
                        "order_type": "direct",
                        "close": cl,
                        "entry_target": cl,
                        "max_gap_open": max_gap_open,
                        "tp": tp_direct,
                        "sl": sl_direct,
                        "sort_key": -vr,
                    })
                    hit_any = True

        # BB除外カウント集計（BB条件を満たすが3本体制で除外される件数）
        if not hit_any:
            bw = float(bb_width.iloc[i])
            bw_q = float(bb_width_q30.iloc[i])
            rsi_v = float(rsi.iloc[i])
            if (
                np.isfinite(bw_q)
                and bw <= bw_q
                and macd_v > float(macd_sig.iloc[i])
                and macd_v > macd_p
                and 45.0 <= rsi_v <= 65.0
                and ma25_v >= float(ma25.iloc[i - 1]) * 0.998
                and cl > float(ma20.iloc[i])
                and vr >= 1.2
                and cl > op
            ):
                rr_bb = (tp_from_limit - limit_buy) / max(limit_buy - sl_limit, 0.01)
                if rr_bb >= CONFIG["MIN_RR_LIMIT"]:
                    st["bb_excluded"] += 1

    return signals
# ==============================================================================
# backtest_intraday_3strategies.py [Part 3 / 4]
# 分足・時間足データインデックス化＆1トレード約定〜手仕舞いシミュレーション
# ==============================================================================
def build_intraday_index(df: pd.DataFrame) -> dict[str, Any] | None:
    if df is None or df.empty:
        return None
    ts_jst = df.index.tz_convert(JST) if getattr(df.index, "tzinfo", None) else df.index.tz_localize(JST)
    dates_arr = np.array([t.date() for t in ts_jst])
    unique_dates, start_idx = np.unique(dates_arr, return_index=True)

    day_slices: dict[datetime.date, tuple[int, int]] = {}
    for idx_pos, d in enumerate(unique_dates):
        s = int(start_idx[idx_pos])
        e = int(start_idx[idx_pos + 1]) if idx_pos + 1 < len(unique_dates) else len(df)
        day_slices[d] = (s, e)

    return {
        "dates": list(unique_dates),
        "slices": day_slices,
        "open": df["Open"].to_numpy(dtype=float),
        "high": df["High"].to_numpy(dtype=float),
        "low": df["Low"].to_numpy(dtype=float),
        "close": df["Close"].to_numpy(dtype=float),
    }

def simulate_single_order(
    sig: dict[str, Any],
    intra: dict[str, Any] | None,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """1件の発注に対する約定判定とイグジット結果（未約定なら filled=False）"""
    if intra is None:
        return {"filled": False}

    entry_date = sig["entry_date"]
    slices = intra["slices"]
    if entry_date not in slices:
        return {"filled": False}

    dates_list: list[datetime.date] = intra["dates"]
    try:
        start_day_pos = dates_list.index(entry_date)
    except ValueError:
        return {"filled": False}

    s0, e0 = slices[entry_date]
    op_arr = intra["open"]
    hi_arr = intra["high"]
    lo_arr = intra["low"]
    cl_arr = intra["close"]

    first_open = op_arr[s0]
    tp = sig["tp"]
    sl = sig["sl"]
    filled = False
    fill_price = 0.0
    fill_bar_idx = -1

    if sig["order_type"] == "direct":
        # 寄付き成行：上限超過なら見送り、寄付き時点で既に損切割れなら見送り
        if first_open > sig["max_gap_open"] or first_open <= sl:
            return {"filled": False}
        filled = True
        fill_price = first_open
        fill_bar_idx = s0
    else:
        # 指値買い：寄付きが指値以下なら寄付き価格で約定、そうでなければ当日の安値到達判定
        lim = sig["entry_target"]
        if first_open <= lim:
            if first_open <= sl:
                return {"filled": False}
            filled = True
            fill_price = first_open
            fill_bar_idx = s0
        else:
            for b in range(s0, e0):
                if lo_arr[b] < lim:
                    filled = True
                    fill_price = lim
                    fill_bar_idx = b
                    break
                elif lo_arr[b] == lim:
                    if rng.random() < CONFIG["EXACT_TOUCH_FILL_PROB"]:
                        filled = True
                        fill_price = lim
                        fill_bar_idx = b
                        break

    if not filled:
        return {"filled": False}

    # 約定後のイグジット探索（最大10営業日・大引け強制決済）
    max_day_pos = min(start_day_pos + CONFIG["MAX_HOLD_DAYS"] - 1, len(dates_list) - 1)
    exit_price = cl_arr[slices[dates_list[max_day_pos]][1] - 1]
    exit_date = dates_list[max_day_pos]
    exit_reason = "time"

    for d_pos in range(start_day_pos, max_day_pos + 1):
        cur_d = dates_list[d_pos]
        ds, de = slices[cur_d]
        bar_start = fill_bar_idx if d_pos == start_day_pos else ds

        # 2日目以降の寄付きギャップ判定
        if d_pos > start_day_pos:
            d_open = op_arr[ds]
            if d_open <= sl:
                exit_price = d_open
                exit_date = cur_d
                exit_reason = "sl"
                break
            if d_open >= tp:
                exit_price = d_open
                exit_date = cur_d
                exit_reason = "tp"
                break

        hit_exit = False
        for b in range(bar_start, de):
            # 約定バー自体では寄付き成行以外は同足内の急変スリッページ回避のため次バー以降を主判定、ただし損切割れは即判定
            if b == fill_bar_idx and sig["order_type"] == "limit":
                if lo_arr[b] <= sl:
                    exit_price = sl
                    exit_date = cur_d
                    exit_reason = "sl"
                    hit_exit = True
                    break
                continue

            hit_sl = lo_arr[b] <= sl
            hit_tp = hi_arr[b] >= tp
            if hit_sl and hit_tp:
                # 同一足内同時ヒットは保守的に損切優先
                exit_price = sl
                exit_date = cur_d
                exit_reason = "sl"
                hit_exit = True
                break
            elif hit_sl:
                exit_price = sl
                exit_date = cur_d
                exit_reason = "sl"
                hit_exit = True
                break
            elif hit_tp:
                exit_price = tp
                exit_date = cur_d
                exit_reason = "tp"
                hit_exit = True
                break

        if hit_exit:
            break

    hold_days = (dates_list.index(exit_date) - start_day_pos) + 1
    ret_pct = ((exit_price - fill_price) / fill_price) * 100.0

    return {
        "filled": True,
        "entry_date": entry_date,
        "exit_date": exit_date,
        "fill_price": fill_price,
        "exit_price": exit_price,
        "ret_pct": ret_pct,
        "exit_reason": exit_reason,
        "hold_days": hold_days,
    }
# ==============================================================================
# backtest_intraday_3strategies.py [Part 4A / 4]
# ポートフォリオ枠シミュレーション＆レポート出力（前半）
# ==============================================================================
def run_timeframe_backtest(
    mode_label: str,
    interval: str,
    days_back: int,
    chunk_size: int,
    all_signals: list[dict[str, Any]],
    daily_stats: dict[datetime.date, dict[str, Any]],
) -> None:
    t0 = time.time()
    today = datetime.datetime.now(JST).date()
    cutoff_date = today - datetime.timedelta(days=days_back)

    target_signals = [s for s in all_signals if s["entry_date"] >= cutoff_date]
    target_codes = sorted({s["code"] for s in target_signals})

    print(f"直近{days_back}日「{mode_label}」3本体制 約定率集計（候補: {len(target_signals)}件 / 対象: {len(target_codes)}銘柄）-> {mode_label}取得中...")

    intra_cache: dict[str, dict[str, Any]] = {}
    start_dt = cutoff_date - datetime.timedelta(days=3)

    for i in range(0, len(target_codes), chunk_size):
        chunk = target_codes[i : i + chunk_size]
        try:
            data = yf.download(
                chunk,
                start=start_dt.isoformat(),
                interval=interval,
                group_by="ticker",
                threads=True,
                progress=False,
            )
            if data is None or data.empty:
                continue
            for code in chunk:
                df_c = extract_ticker_df(data, code, len(chunk))
                if df_c is not None:
                    idx_obj = build_intraday_index(df_c)
                    if idx_obj is not None:
                        intra_cache[code] = idx_obj
        except Exception:
            pass
        time.sleep(0.3)

    strat_prio = {"dsc": 1, "ma25": 2, "rsi": 3}
    rng = np.random.default_rng(42)

    bb_excluded_total = sum(
        v.get("bb_excluded", 0)
        for d, v in daily_stats.items()
        if d >= cutoff_date
    )
    panic_avoided_orders = 0

    strat_keys = ["dsc", "ma25", "rsi"]
    order_stats = {
        k: {"orders": 0, "fills": 0, "adopted": 0, "tp": 0, "sl": 0, "tp_days": [], "pnl": 0.0}
        for k in strat_keys
    }

    by_entry_date: dict[datetime.date, list[dict[str, Any]]] = {}
    for sig in target_signals:
        by_entry_date.setdefault(sig["entry_date"], []).append(sig)

    all_trading_dates = sorted(by_entry_date.keys())
    capital = float(CONFIG["INITIAL_CAPITAL"])
    peak_capital = capital
    max_dd_pct = 0.0
    active_positions: list[dict[str, Any]] = []
    adopted_trades: list[dict[str, Any]] = []

    for cur_date in all_trading_dates:
        still_active = []
        for pos in active_positions:
            if pos["exit_date"] < cur_date:
                capital += pos["pnl_yen"]
                if capital > peak_capital:
                    peak_capital = capital
                dd = ((capital - peak_capital) / peak_capital) * 100.0
                if dd < max_dd_pct:
                    max_dd_pct = dd
            else:
                still_active.append(pos)
        active_positions = still_active

        day_sigs = by_entry_date[cur_date]
        sig_date = day_sigs[0]["sig_date"]
        st = daily_stats.get(sig_date, {"vol_ratios": [], "pre_panic": 0})
        med_vr = float(np.median(st["vol_ratios"])) if st["vol_ratios"] else None
        max_slots = get_max_slots_for_date(cur_date, med_vr)
        is_pre_panic = st.get("pre_panic", 0) >= CONFIG["PRE_PANIC_CRASH_COUNT"]

        day_sigs.sort(key=lambda x: (strat_prio[x["strategy"]], x["sort_key"]))

        filled_candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for sig in day_sigs:
            sk = sig["strategy"]
            if is_pre_panic and sk in ("ma25", "rsi"):
                panic_avoided_orders += 1
                continue

            order_stats[sk]["orders"] += 1
            sim = simulate_single_order(sig, intra_cache.get(sig["code"]), rng)
            if sim["filled"]:
                order_stats[sk]["fills"] += 1
                filled_candidates.append((sig, sim))

        available_slots = max(0, max_slots - len(active_positions))
        held_codes = {p["code"] for p in active_positions}

        for sig, sim in filled_candidates:
            if available_slots <= 0:
                break
            if sig["code"] in held_codes:
                continue

            alloc_budget = min(capital / 3.0, float(CONFIG["MAX_BUDGET"]))
            unit_cost = sim["fill_price"] * 100.0
            units = int(alloc_budget // unit_cost)
            if units <= 0:
                continue

            invested = unit_cost * units
            pnl_yen = invested * (sim["ret_pct"] / 100.0)

            sk = sig["strategy"]
            order_stats[sk]["adopted"] += 1
            order_stats[sk]["pnl"] += pnl_yen
            if sim["exit_reason"] == "tp":
                order_stats[sk]["tp"] += 1
                order_stats[sk]["tp_days"].append(sim["hold_days"])
            elif sim["exit_reason"] == "sl":
                order_stats[sk]["sl"] += 1

            pos_record = {
                "code": sig["code"],
                "strategy": sk,
                "exit_date": sim["exit_date"],
                "pnl_yen": pnl_yen,
                "ret_pct": sim["ret_pct"],
            }
            active_positions.append(pos_record)
            adopted_trades.append(pos_record)
            held_codes.add(sig["code"])
            available_slots -= 1

    for pos in active_positions:
        capital += pos["pnl_yen"]
        if capital > peak_capital:
            peak_capital = capital
        dd = ((capital - peak_capital) / peak_capital) * 100.0
        if dd < max_dd_pct:
            max_dd_pct = dd
# ==============================================================================
# backtest_intraday_3strategies.py [Part 4B / 4]
# ポートフォリオ枠シミュレーション＆レポート出力（後半）
# ==============================================================================
    total_adopted = len(adopted_trades)
    wins = [t["ret_pct"] for t in adopted_trades if t["ret_pct"] > 0]
    losses = [t["ret_pct"] for t in adopted_trades if t["ret_pct"] <= 0]
    win_rate = (len(wins) / total_adopted * 100.0) if total_adopted > 0 else 0.0
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    gross_profit = sum(t["pnl_yen"] for t in adopted_trades if t["pnl_yen"] > 0)
    gross_loss = abs(sum(t["pnl_yen"] for t in adopted_trades if t["pnl_yen"] < 0))
    pf = (gross_profit / gross_loss) if gross_loss > 0 else 99.99

    net_pnl = capital - CONFIG["INITIAL_CAPITAL"]
    after_tax_pnl = net_pnl * (1.0 - CONFIG["TAX_RATE"]) if net_pnl > 0 else net_pnl
    final_after_tax = CONFIG["INITIAL_CAPITAL"] + after_tax_pnl

    print("=" * 105)
    print(f"■ {mode_label}({days_back}日)：3本体制（DSC・MA25・RSI）注文約定率＆決済内訳")
    print("=" * 105)
    print(f"・実約定数：{total_adopted}回（BB除外：{bb_excluded_total}件 / 予兆回避：{panic_avoided_orders}回）")
    print(f"・全体勝率：{win_rate:.1f}%（平均勝ち:{avg_win:+.2f}% / 平均負け:{avg_loss:+.2f}% / PF:{pf:.2f}）")
    print(f"・最大ドローダウン：{max_dd_pct:.1f}%")
    print(f"・最終資産（税引前）：{capital / 10000:.1f}万円（損益: {net_pnl / 10000:+.1f}万円）")
    print(f"・最終資産（税引後）：{final_after_tax / 10000:.1f}万円\n")

    print(f"【戦略別・注文約定率＆決済内訳（{mode_label}・3本体制）】")
    print(f"  {'戦略':<24} | {'発注数':>6} | {'約定数':>6} | {'約定率':>7} | {'枠採用':>6} | {'利確率':>7} | {'損切率':>7} | {'平均利確日':>8} | {'合計損益':>8}")
    print("  " + "-" * 111)

    labels_map = {
        "dsc": "1位:ディープセリクラ(成行)",
        "ma25": "2位:新MA25押し目(指値)",
        "rsi": "3位:RSI押し目(成行)",
    }

    tot_orders = tot_fills = tot_adopted = tot_tp = tot_sl = 0
    all_tp_days: list[int] = []
    tot_pnl_all = 0.0

    for sk in strat_keys:
        st = order_stats[sk]
        o_cnt = st["orders"]
        f_cnt = st["fills"]
        a_cnt = st["adopted"]
        tp_cnt = st["tp"]
        sl_cnt = st["sl"]
        pnl_v = st["pnl"]

        fill_rate = (f_cnt / o_cnt * 100.0) if o_cnt > 0 else 0.0
        tp_rate = (tp_cnt / a_cnt * 100.0) if a_cnt > 0 else 0.0
        sl_rate = (sl_cnt / a_cnt * 100.0) if a_cnt > 0 else 0.0
        avg_tp_d = f"{np.mean(st['tp_days']):.1f}日" if st["tp_days"] else "-"

        tot_orders += o_cnt
        tot_fills += f_cnt
        tot_adopted += a_cnt
        tot_tp += tp_cnt
        tot_sl += sl_cnt
        all_tp_days.extend(st["tp_days"])
        tot_pnl_all += pnl_v

        print(
            f"  {labels_map[sk]:<20} | {o_cnt:>5}件 | {f_cnt:>5}件 | {fill_rate:>6.1f}% | "
            f"{a_cnt:>5}回 | {tp_rate:>6.1f}% | {sl_rate:>6.1f}% | {avg_tp_d:>8} | {pnl_v / 10000:>+7.1f}万"
        )

    print("  " + "-" * 111)
    tot_fill_r = (tot_fills / tot_orders * 100.0) if tot_orders > 0 else 0.0
    tot_tp_r = (tot_tp / tot_adopted * 100.0) if tot_adopted > 0 else 0.0
    tot_sl_r = (tot_sl / tot_adopted * 100.0) if tot_adopted > 0 else 0.0
    tot_avg_d = f"{np.mean(all_tp_days):.1f}日" if all_tp_days else "-"
    print(
        f"  {'全体合計':<22} | {tot_orders:>5}件 | {tot_fills:>5}件 | {tot_fill_r:>6.1f}% | "
        f"{tot_adopted:>5}回 | {tot_tp_r:>6.1f}% | {tot_sl_r:>6.1f}% | {tot_avg_d:>8} | {tot_pnl_all / 10000:>+7.1f}万"
    )
    print("=" * 105)
    print(f"\n完了（処理時間: {time.time() - t0:.1f}秒）\n")

def main() -> None:
    parser = argparse.ArgumentParser(description="1時間足＆5分足バックテスト（3本体制）")
    parser.add_argument(
        "--mode",
        choices=["both", "1h", "5m"],
        default="both",
        help="実行する時間足（both / 1h / 5m）",
    )
    args = parser.parse_args()

    tickers = get_prime_tickers()
    if not tickers:
        print("[Abort] 銘柄リスト取得失敗")
        return

    today = datetime.datetime.now(JST).date()
    min_sig_date = today - datetime.timedelta(days=730)
    all_signals: list[dict[str, Any]] = []
    daily_stats: dict[datetime.date, dict[str, Any]] = {}

    for i in range(0, len(tickers), CONFIG["CHUNK_DAILY"]):
        chunk = tickers[i : i + CONFIG["CHUNK_DAILY"]]
        try:
            data = yf.download(
                chunk,
                period="3y",
                interval="1d",
                group_by="ticker",
                threads=True,
                progress=False,
            )
            if data is None or data.empty:
                continue
            for code in chunk:
                df_d = extract_ticker_df(data, code, len(chunk))
                if df_d is not None:
                    sigs = generate_daily_signals_for_stock(
                        code, df_d, min_sig_date, daily_stats
                    )
                    all_signals.extend(sigs)
        except Exception:
            pass
        time.sleep(0.3)

    if args.mode in ("both", "1h"):
        run_timeframe_backtest(
            "1時間足", "1h", 730, CONFIG["CHUNK_1H"], all_signals, daily_stats
        )

    if args.mode in ("both", "5m"):
        run_timeframe_backtest(
            "5分足", "5m", 60, CONFIG["CHUNK_5M"], all_signals, daily_stats
        )

if __name__ == "__main__":
    main()
