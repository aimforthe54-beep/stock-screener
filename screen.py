import csv
import datetime
import io
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from zoneinfo import ZoneInfo

for pkg in ("openpyxl", "xlrd", "jpholiday"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import jpholiday
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

JST = ZoneInfo("Asia/Tokyo")

CONFIG = {
    "MAX_BUDGET": 1_000_000,
    "MIN_TURNOVER_20D": 500_000_000,
    "MIN_VOL_SELLCLIMAX": 500_000,
    "MAX_DAYS_TO_COVER": 3.0,
    "MAX_KAIRI_5MA": 5.0,
    "MAX_DAILY_GAIN": 3.5,
    "MAX_DROP_30D_HIGH": -10.0,
    "MIN_RR_LIMIT": 1.35,
    "MIN_RR_DIRECT": 1.30,
    "MAX_GAP_UP_PCT": 1.5,
    "EARNINGS_WARN_DAYS": 7,
    "PANIC_ALERT_COUNT": 8,
    "PRE_PANIC_CRASH_COUNT": 15,
    "CHUNK_SIZE": 500,
    "HISTORY_PERIOD": "1y",
    "DISCORD_MAX_LEN": 1900,
    "LOG_CSV_PATH": "screening_log.csv",
    "ALLOW_DUPLICATE_SIGNALS": False,
    "THIN_MARKET_BB_MIN_TURNOVER": None,
}

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"

def jst_today() -> datetime.date:
    return datetime.datetime.now(JST).date()

def is_market_holiday(target_date: datetime.date) -> bool:
    if target_date.weekday() >= 5:
        return True
    if (target_date.month == 12 and target_date.day == 31) or (
        target_date.month == 1 and target_date.day <= 3
    ):
        return True
    return jpholiday.is_holiday(target_date)

def get_next_trading_day(base_date: datetime.date) -> datetime.date:
    d = base_date + datetime.timedelta(days=1)
    while is_market_holiday(d):
        d += datetime.timedelta(days=1)
    return d

def fetch_today_market_events(target_date: datetime.date) -> list[str]:
    keywords = ("FOMC", "日銀", "金融政策決定会合", "米雇用統計", "消費者物価指数", "CPI")
    detected: list[str] = []
    check_dates = [target_date, target_date + datetime.timedelta(days=1)]

    for dt in check_dates:
        try:
            url = "https://" + "info.finance.yahoo.co.jp" + f"/fx/marketcalendar/?d={dt.strftime('%Y%m%d')}"
            res = requests.get(url, headers=HEADERS, timeout=12)
            if res.status_code == 200:
                text = BeautifulSoup(res.text, "html.parser").get_text(" ", strip=True)
                for kw in keywords:
                    if kw in text:
                        detected.append(kw)
        except Exception:
            pass

    return list(dict.fromkeys(detected))

def is_major_sq_week(target_date: datetime.date) -> bool:
    if target_date.month not in (3, 6, 9, 12):
        return False
    first_day = target_date.replace(day=1)
    days_to_fri = (4 - first_day.weekday()) % 7
    second_fri = 1 + days_to_fri + 7
    return (second_fri - 2) <= target_date.day <= second_fri

def get_auto_market_regime(
    target_date: datetime.date,
    median_vol_ratio: float | None = None,
) -> dict[str, Any]:
    m, d = target_date.month, target_date.day
    reasons: list[str] = []
    max_slots = 3
    restrict_bb = False

    if (m == 12 and 23 <= d <= 25) or (m == 1 and 4 <= d <= 5):
        reasons.append("年末年始の薄商い・リバランス期")
        max_slots = min(max_slots, 2)
        restrict_bb = True
    elif m == 12 and 26 <= d <= 30:
        reasons.append("年末最終週〜大納会（超薄商い・年越し警戒）")
        max_slots = min(max_slots, 1)
        restrict_bb = True
    elif (m == 4 and d >= 28) or (m == 5 and d <= 6) or (m == 8 and 11 <= d <= 16):
        reasons.append("大型連休・お盆の薄商い期間")
        max_slots = min(max_slots, 2)
        restrict_bb = True

    if is_major_sq_week(target_date):
        reasons.append("メジャーSQ週（乱高下警戒）")
        max_slots = min(max_slots, 2)
        restrict_bb = True

    events = fetch_today_market_events(target_date)
    if events:
        reasons.append(f"重要イベント検知({','.join(events)})")
        max_slots = min(max_slots, 2)
        restrict_bb = True

    if median_vol_ratio is not None and median_vol_ratio <= 0.75:
        reasons.append(f"市場全体の出来高減少(中央値{median_vol_ratio:.2f}倍)")
        max_slots = min(max_slots, 2)
        restrict_bb = True

    return {
        "is_restricted": len(reasons) > 0,
        "reason": " / ".join(reasons) if reasons else "通常相場",
        "max_slots": max_slots,
        "restrict_bb": restrict_bb,
    }
def get_nikkei_status() -> tuple[str, float]:
    try:
        nk = yf.download("^N225", period="3mo", progress=False)
        if nk is None or nk.empty or len(nk) < 25:
            return "地合いデータ取得不可", 0.0
        close_col = nk["Close"]
        if isinstance(close_col, pd.DataFrame):
            close_col = close_col.iloc[:, 0]
        close = close_col.dropna()
        if len(close) < 25:
            return "地合いデータ取得不可", 0.0
        nk_now = float(close.iloc[-1])
        nk_ma25 = float(close.rolling(25).mean().iloc[-1])
        kairi = ((nk_now - nk_ma25) / nk_ma25) * 100
        regime = "上昇トレンド" if nk_now > nk_ma25 else "調整・弱気相場"
        return f"日経平均:{nk_now:,.0f}円 (25MA比:{kairi:+.2f}% / {regime})", kairi
    except Exception:
        return "地合いデータ取得不可", 0.0

def get_prime_tickers() -> dict[str, tuple[str, str]]:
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
        sector_col = next((c for c in df.columns if "33業種区分" in str(c)), None)

        tickers = {}
        for _, row in df.iterrows():
            vals = [str(v).strip() for v in row.values]
            if any("プライム" in v for v in vals):
                sector = str(row[sector_col]).strip() if sector_col and pd.notna(row[sector_col]) else ""
                if sector == "-":
                    sector = ""
                for i, v in enumerate(vals):
                    if len(v) == 4 and v.isdigit():
                        name = vals[i + 1] if i + 1 < len(vals) else ""
                        tickers[f"{v}.T"] = (name, sector)
                        break
        return tickers
    except Exception as e:
        print(f"[Error] 銘柄一覧取得失敗: {e}")
        return {}

def parse_margin_excel(file_url: str) -> dict[str, float]:
    res = requests.get(file_url, headers=HEADERS, timeout=25)
    res.raise_for_status()
    df = pd.read_excel(io.BytesIO(res.content), header=None)

    header_idx = next(
        (
            i
            for i, r in df.iterrows()
            if "コード" in " ".join(r.astype(str))
            and any(k in " ".join(r.astype(str)) for k in ("買残", "買い残"))
        ),
        None,
    )
    if header_idx is None:
        return {}

    df.columns = df.iloc[header_idx].astype(str).str.strip()
    df = df.iloc[header_idx + 1 :]

    code_col = next((c for c in df.columns if "コード" in c), None)
    buy_col = next((c for c in df.columns if ("買残" in c or "買い残" in c) and "前週" not in c), None)
    if not code_col or not buy_col:
        return {}

    out = {}
    for _, r in df.iterrows():
        code = str(r[code_col]).strip()[:4]
        if len(code) == 4 and code.isdigit():
            bv = pd.to_numeric(str(r[buy_col]).replace(",", ""), errors="coerce")
            if pd.notna(bv):
                out[f"{code}.T"] = float(bv)
    return out

def get_margin_data() -> tuple[dict[str, float], dict[str, float]]:
    try:
        url = f"{JPX_BASE}/markets/statistics-equities/margin/04.html"
        res = requests.get(url, headers=HEADERS, timeout=25)
        res.raise_for_status()
        res.encoding = res.apparent_encoding
        soup = BeautifulSoup(res.text, "html.parser")

        links = [
            a["href"] if a["href"].startswith("http") else JPX_BASE + a["href"]
            for a in soup.find_all("a", href=True)
            if a["href"].endswith((".xls", ".xlsx"))
        ][:2]

        curr = parse_margin_excel(links[0]) if len(links) >= 1 else {}
        prev = parse_margin_excel(links[1]) if len(links) >= 2 else {}
        return curr, prev
    except Exception as e:
        print(f"[Error] 信用残取得失敗: {e}")
        return {}, {}

def is_perfect_order(df: pd.DataFrame, reverse: bool = False) -> bool:
    if len(df) < 76:
        return False

    close = df["Close"]
    ma5 = close.rolling(5).mean()
    ma25 = close.rolling(25).mean()
    ma75 = close.rolling(75).mean()

    if not reverse:
        return bool(
            (close.iloc[-1] > ma5.iloc[-1] > ma25.iloc[-1] > ma75.iloc[-1])
            and (ma5.iloc[-1] > ma5.iloc[-2])
            and (ma25.iloc[-1] > ma25.iloc[-2])
            and (ma75.iloc[-1] > ma75.iloc[-2])
        )
    return bool(
        (close.iloc[-1] < ma5.iloc[-1] < ma25.iloc[-1] < ma75.iloc[-1])
        and (ma5.iloc[-1] < ma5.iloc[-2])
        and (ma25.iloc[-1] < ma25.iloc[-2])
        and (ma75.iloc[-1] < ma75.iloc[-2])
    )
def calc_indicators(
    df: pd.DataFrame,
    curr_buy: float | None,
    prev_buy: float | None,
) -> dict[str, Any] | None:
    if len(df) < 80:
        return None

    open_p = float(df["Open"].iloc[-1])
    high_p = float(df["High"].iloc[-1])
    close_p = float(df["Close"].iloc[-1])
    low_p = float(df["Low"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2])
    if close_p <= 0 or prev_close <= 0:
        return None

    vol = df["Volume"]
    vol_20d = float(vol.rolling(20).mean().iloc[-1])
    turnover_20d = float((df["Close"] * vol).rolling(20).mean().iloc[-1])

    if close_p * 100 > CONFIG["MAX_BUDGET"] or turnover_20d < CONFIG["MIN_TURNOVER_20D"]:
        return None

    days_to_cover = (curr_buy / vol_20d) if (curr_buy is not None and vol_20d > 0) else None
    buy_change_pct = (
        ((curr_buy - prev_buy) / prev_buy) * 100
        if (curr_buy is not None and prev_buy and prev_buy > 0)
        else None
    )

    close_s = df["Close"]
    ma5 = close_s.rolling(5).mean()
    ma20 = close_s.rolling(20).mean()
    ma25 = close_s.rolling(25).mean()
    ma75 = close_s.rolling(75).mean()
    std20 = close_s.rolling(20).std()

    bb_upper = ma20 + std20 * 2
    bb_lower = ma20 - std20 * 2
    bb_width = (bb_upper - bb_lower) / ma20.replace(0, float("nan"))

    macd = close_s.ewm(span=12, adjust=False).mean() - close_s.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()

    high_30d = float(df["High"].iloc[-30:].max())
    drop_from_30d = ((close_p - high_30d) / high_30d) * 100 if high_30d > 0 else -99.0

    delta = close_s.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))

    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - close_s.shift(1)).abs(),
            (df["Low"] - close_s.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = float(tr.rolling(14).mean().iloc[-1])
    recent_low_3d = float(df["Low"].iloc[-3:].min())

    raw_limit = close_p - (atr14 * 0.35)
    limit_buy = min(max(raw_limit, close_p * 0.985), close_p * 0.994)
    limit_disc_pct = ((limit_buy - close_p) / close_p) * 100

    sl_support = recent_low_3d * 0.997
    sl_direct = max(min(max(sl_support, close_p - atr14 * 1.5), close_p * 0.982), close_p * 0.94)
    sl_dsc = min(max(sl_support, close_p * 0.92), close_p * 0.95)
    sl_limit = max(min(max(sl_support, limit_buy - atr14 * 1.2), limit_buy * 0.982), limit_buy * 0.945)

    ma5_now = float(ma5.iloc[-1])
    ma5_prev = float(ma5.iloc[-2])
    ma25_now = float(ma25.iloc[-1])
    ma25_prev = float(ma25.iloc[-2])
    ma25_5d_ago = float(ma25.iloc[-6])
    ma75_now = float(ma75.iloc[-1])
    ma75_prev = float(ma75.iloc[-2])

    had_recent_gc = (ma5_now > ma25_now) and any(
        float(ma5.iloc[-1 - d]) <= float(ma25.iloc[-1 - d]) for d in range(1, 13)
    )

    bar_range = high_p - low_p
    close_pos = ((close_p - low_p) / bar_range) if bar_range > 0 else 0.5
    is_strong_bull = (close_p > open_p) and (close_pos >= 0.60)

    return {
        "open": open_p,
        "high": high_p,
        "close": close_p,
        "prev_close": prev_close,
        "daily_gain_pct": ((close_p - prev_close) / prev_close) * 100,
        "drop_from_30d": drop_from_30d,
        "low": low_p,
        "unit_cost_man": (close_p * 100) / 10000.0,
        "turnover_oku": turnover_20d / 100_000_000.0,
        "limit_buy": limit_buy,
        "limit_disc_pct": limit_disc_pct,
        "max_gap_open": close_p * (1.0 + CONFIG["MAX_GAP_UP_PCT"] / 100.0),
        "tp_from_limit": limit_buy * 1.03,
        "tp_direct": close_p * 1.03,
        "tp_dsc": close_p * 1.07,
        "sl_direct": sl_direct,
        "sl_dsc": sl_dsc,
        "sl_limit": sl_limit,
        "vol_20d": vol_20d,
        "vol_today_ratio": float(vol.iloc[-1]) / vol_20d if vol_20d > 0 else 0.0,
        "vol_spike_3d": float(vol.iloc[-3:].max()) / vol_20d if vol_20d > 0 else 0.0,
        "buy_change_pct": buy_change_pct,
        "days_to_cover": days_to_cover,
        "ma5_now": ma5_now,
        "ma5_prev": ma5_prev,
        "ma20_now": float(ma20.iloc[-1]),
        "ma25_now": ma25_now,
        "ma25_prev": ma25_prev,
        "ma75_now": ma75_now,
        "ma75_prev": ma75_prev,
        "ma25_slope": ((ma25_now - ma25_prev) / ma25_prev) * 100 if ma25_prev > 0 else 0.0,
        "ma25_slope_5d": ((ma25_now - ma25_5d_ago) / ma25_5d_ago) * 100 if ma25_5d_ago > 0 else 0.0,
        "had_recent_gc": had_recent_gc,
        "kairi_5": ((close_p - ma5_now) / ma5_now) * 100 if ma5_now > 0 else 0.0,
        "kairi_25": ((close_p - ma25_now) / ma25_now) * 100 if ma25_now > 0 else 0.0,
        "bb_upper_now": float(bb_upper.iloc[-1]),
        "bb_lower_now": float(bb_lower.iloc[-1]),
        "bb_width_now": float(bb_width.iloc[-1]),
        "bb_width_q30": float(bb_width.rolling(60).quantile(0.30).iloc[-1]),
        "macd_now": float(macd.iloc[-1]),
        "macd_prev": float(macd.iloc[-2]),
        "macd_sig_now": float(macd_sig.iloc[-1]),
        "recent_low_3d": recent_low_3d,
        "is_rebound_bar": (close_p > open_p) or ((close_p - low_p) > (high_p - close_p)),
        "is_strong_bull": is_strong_bull,
        "rsi_now": float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else 50.0,
        "rsi_prev": float(rsi.iloc[-2]) if pd.notna(rsi.iloc[-2]) else 50.0,
    }
def format_trade_guide(ind: dict[str, Any], mode: str = "direct") -> tuple[str, float, float]:
    cl = ind["close"]

    if mode == "limit":
        entry = ind["limit_buy"]
        disc = ind["limit_disc_pct"]
        tp = ind["tp_from_limit"]
        sl = ind["sl_limit"]
        denom = max(entry - sl, 0.01)
        sl_pct = ((sl - entry) / entry) * 100
        rr = (tp - entry) / denom
        return f" → 指値({disc:.1f}%):{entry:,.0f} / 利確:{tp:,.0f} / 損切:{sl:,.0f}({sl_pct:.1f}%,RR:{rr:.1f})", rr, sl
    elif mode == "dsc":
        tp = ind["tp_dsc"]
        sl = ind["sl_dsc"]
        denom = max(cl - sl, 0.01)
        sl_pct = ((sl - cl) / cl) * 100
        rr = (tp - cl) / denom
        return f" → 成行(上限{ind['max_gap_open']:,.0f}) / +7%利確:{tp:,.0f} / 深め損切:{sl:,.0f}({sl_pct:.1f}%,RR:{rr:.1f})", rr, sl
    else:
        tp = ind["tp_direct"]
        sl = ind["sl_direct"]
        denom = max(cl - sl, 0.01)
        sl_pct = ((sl - cl) / cl) * 100
        rr = (tp - cl) / denom
        return f" → 成行(上限{ind['max_gap_open']:,.0f}) / +3%利確:{tp:,.0f} / 損切:{sl:,.0f}({sl_pct:.1f}%,RR:{rr:.1f})", rr, sl

def check_deep_sell_climax(
    df: pd.DataFrame,
    ind: dict[str, Any],
    label: str,
    tag: str,
    results: dict[str, list[dict[str, Any]]],
    market_stats: dict[str, Any],
) -> bool:
    if not (
        ind["vol_20d"] >= CONFIG["MIN_VOL_SELLCLIMAX"]
        and is_perfect_order(df, reverse=True)
        and ind["low"] <= ind["bb_lower_now"]
        and ind["vol_spike_3d"] >= 1.8
        and ind["is_rebound_bar"]
        and ind["ma25_slope"] <= -0.5
        and ind["kairi_25"] <= -15.0
    ):
        return False

    market_stats["raw_dsc_count"] += 1

    dtc = ind["days_to_cover"]
    if dtc is not None:
        is_light = dtc <= CONFIG["MAX_DAYS_TO_COVER"]
        is_washed_out = (dtc <= 5.0) and (ind["vol_spike_3d"] >= 2.5)
        if not (is_light or is_washed_out):
            return False

    b_chg = ind["buy_change_pct"]
    m_info = f" / 買残{b_chg:.1f}%" if b_chg is not None else ""
    cl = ind["close"]
    kairi = ind["kairi_25"]
    slope = ind["ma25_slope"]

    guide, rr, sl = format_trade_guide(ind, "dsc")
    ind_copy = dict(ind)
    ind_copy["used_sl"] = sl
    text = f"・{label}：{cl:,.0f}円({ind['unit_cost_man']:.1f}万/代{ind['turnover_oku']:.0f}億) (乖離{kairi:.1f}% / 傾き{slope:.2f}%{m_info}){tag}{guide}"
    results["dsc"].append({"sort": kairi, "code": ind["code"], "text": text, "ind": ind_copy, "sub_tags": []})
    return True

def check_core_pullback_strategies(
    ind: dict[str, Any], label: str, tag: str, vol_sort: float, results: dict[str, list[dict[str, Any]]]
) -> None:
    cl = ind["close"]
    min_rr_limit = CONFIG["MIN_RR_LIMIT"]
    min_rr_direct = CONFIG["MIN_RR_DIRECT"]
    matched: list[tuple[str, dict[str, Any]]] = []

    ma25 = ind["ma25_now"]
    if (
        ind["had_recent_gc"]
        and ind["macd_now"] > 0
        and ind["macd_now"] >= ind["macd_prev"]
        and ind["low"] < ma25
        and cl >= ma25
        and ind["is_strong_bull"]
        and ind["is_rebound_bar"]
        and ind["ma25_slope_5d"] >= -0.1
        and ma25 > ind["ma75_now"]
    ):
        guide, rr, sl = format_trade_guide(ind, "limit")
        if rr >= min_rr_limit:
            ind_copy = dict(ind)
            ind_copy["used_sl"] = sl
            text = f"・{label}：{cl:,.0f}円({ind['unit_cost_man']:.1f}万/代{ind['turnover_oku']:.0f}億) (MA25:{ma25:,.0f}){tag}{guide}"
            matched.append(("ma25", {"sort": vol_sort, "code": ind["code"], "text": text, "ind": ind_copy, "sub_tags": []}))

    if (
        ind["ma75_now"] > ind["ma75_prev"]
        and ind["ma25_now"] > ind["ma75_now"]
        and ind["rsi_prev"] <= 42.0
        and ind["rsi_now"] > ind["rsi_prev"]
        and ind["drop_from_30d"] >= CONFIG["MAX_DROP_30D_HIGH"]
        and cl > ind["open"]
        and ind["is_rebound_bar"]
    ):
        guide, rr, sl = format_trade_guide(ind, "direct")
        if rr >= min_rr_direct:
            ind_copy = dict(ind)
            ind_copy["used_sl"] = sl
            text = f"・{label}：{cl:,.0f}円({ind['unit_cost_man']:.1f}万/代{ind['turnover_oku']:.0f}億) (RSI:{ind['rsi_prev']:.1f}→{ind['rsi_now']:.1f}){tag}{guide}"
            matched.append(("rsi", {"sort": vol_sort, "code": ind["code"], "text": text, "ind": ind_copy, "sub_tags": []}))

    if (
        pd.notna(ind["bb_width_q30"])
        and ind["bb_width_now"] <= ind["bb_width_q30"]
        and ind["macd_now"] > ind["macd_sig_now"]
        and ind["macd_now"] > ind["macd_prev"]
        and 45.0 <= ind["rsi_now"] <= 65.0
        and ind["ma25_now"] >= ind["ma25_prev"] * 0.998
        and cl > ind["ma20_now"]
        and ind["vol_today_ratio"] >= 1.2
        and cl > ind["open"]
    ):
        guide, rr, sl = format_trade_guide(ind, "limit")
        if rr >= min_rr_limit:
            ind_copy = dict(ind)
            ind_copy["used_sl"] = sl
            text = f"・{label}：{cl:,.0f}円({ind['unit_cost_man']:.1f}万/代{ind['turnover_oku']:.0f}億) (RSI:{ind['rsi_now']:.1f}){tag}{guide}"
            matched.append(("bb", {"sort": vol_sort, "code": ind["code"], "text": text, "ind": ind_copy, "sub_tags": []}))

    if not matched:
        return

    if CONFIG["ALLOW_DUPLICATE_SIGNALS"]:
        for key, item in matched:
            results[key].append(item)
    else:
        short_names = {"ma25": "MA25", "rsi": "RSI", "bb": "BB"}
        top_key, top_item = matched[0]
        if len(matched) > 1:
            top_item["sub_tags"] = [short_names[k] for k, _ in matched[1:]]
        results[top_key].append(top_item)

def analyze_stock(
    code: str,
    name_sector: tuple[str, str],
    df: pd.DataFrame,
    curr_m: dict[str, float],
    prev_m: dict[str, float],
    results: dict[str, list[dict[str, Any]]],
    market_stats: dict[str, Any],
) -> None:
    ind = calc_indicators(df, curr_m.get(code), prev_m.get(code))
    if ind is None:
        return

    market_stats["valid_count"] += 1
    market_stats.setdefault("vol_ratios", []).append(ind["vol_today_ratio"])

    if is_perfect_order(df, reverse=True):
        market_stats["rpo_count"] += 1
        if ind["kairi_25"] <= -7.0 and ind["vol_20d"] >= CONFIG["MIN_VOL_SELLCLIMAX"]:
            market_stats["pre_panic_count"] += 1

    name, sector = name_sector
    short_code = code.replace(".T", "")
    ind["code"] = short_code
    ind["name"] = name
    ind["sector"] = sector

    sec_tag = f"[{sector}]" if sector else ""
    label = f"{name}({short_code}){sec_tag}"
    dtc = ind["days_to_cover"]
    vol_r = ind["vol_today_ratio"]
    dtc_str = f"消化{dtc:.1f}日/" if dtc is not None else ""
    tag = f" [{dtc_str}出来高{vol_r:.1f}倍]"
    vol_sort = -vol_r

    hit_dsc = check_deep_sell_climax(df, ind, label, tag, results, market_stats)
    if hit_dsc and not CONFIG["ALLOW_DUPLICATE_SIGNALS"]:
        return

    if ind["kairi_5"] >= CONFIG["MAX_KAIRI_5MA"] or ind["daily_gain_pct"] >= CONFIG["MAX_DAILY_GAIN"]:
        return

    if dtc is not None and dtc > CONFIG["MAX_DAYS_TO_COVER"]:
        return

    check_core_pullback_strategies(ind, label, tag, vol_sort, results)
def fetch_earnings_warning(short_code: str) -> str:
    try:
        t = yf.Ticker(f"{short_code}.T")
        cal = t.calendar
        if not cal or not isinstance(cal, dict) or "Earnings Date" not in cal:
            return ""
        dates = cal["Earnings Date"]
        if not dates:
            return ""
        next_ed = dates[0]
        if isinstance(next_ed, datetime.datetime):
            next_ed = next_ed.date()
        today = jst_today()
        diff = (next_ed - today).days
        if 0 <= diff <= CONFIG["EARNINGS_WARN_DAYS"]:
            return f" ⚠️決算({next_ed.month}/{next_ed.day})"
        return ""
    except Exception:
        return ""

def enrich_and_save_csv(results: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    unique_codes = {
        item["code"]
        for items in results.values()
        for item in items
    }

    earnings_map: dict[str, str] = {}
    if unique_codes:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futures = {c: ex.submit(fetch_earnings_warning, c) for c in unique_codes}
            for c, fut in futures.items():
                earnings_map[c] = fut.result()

    today_str = jst_today().isoformat()
    file_exists = os.path.exists(CONFIG["LOG_CSV_PATH"])
    strategy_names = {
        "dsc": "ディープセリクラ(成行)",
        "ma25": "新MA25押し目(指値)",
        "rsi": "RSI押し目(成行)",
        "bb": "BBスクイーズ(RSI45-65)",
    }

    with open(CONFIG["LOG_CSV_PATH"], "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["日付", "戦略", "重複シグナル", "コード", "銘柄名", "業種", "終値", "注文目安", "利確目安", "損切目安", "買残消化日数", "出来高倍率", "決算警告"])

        for key, items in results.items():
            for item in items:
                c = item["code"]
                ind = item["ind"]
                warn = earnings_map.get(c, "")
                sub_tags = item.get("sub_tags", [])
                sub_str = f" [+{','.join(sub_tags)}]" if sub_tags else ""
                url = "https://" + "kabutan.jp" + "/stock/chart?code=" + str(c)
                item["final_line"] = f"{item['text']}{sub_str}{warn} [チャート](<{url}>)"

                if key in ("ma25", "bb"):
                    entry_val = ind["limit_buy"]
                    tp_val = ind["tp_from_limit"]
                elif key == "dsc":
                    entry_val = ind["close"]
                    tp_val = ind["tp_dsc"]
                else:
                    entry_val = ind["close"]
                    tp_val = ind["tp_direct"]

                writer.writerow([
                    today_str,
                    strategy_names.get(key, key),
                    ",".join(sub_tags),
                    c,
                    ind["name"],
                    ind["sector"],
                    round(ind["close"], 1),
                    round(entry_val, 1),
                    round(tp_val, 1),
                    round(ind.get("used_sl", ind["sl_direct"]), 1),
                    round(ind["days_to_cover"], 2) if ind["days_to_cover"] is not None else "",
                    round(ind["vol_today_ratio"], 2),
                    warn.strip(),
                ])

    return earnings_map

def format_section(title: str, items: list[dict[str, Any]], limit: int = 15) -> str:
    sorted_items = sorted(items, key=lambda x: x["sort"])[:limit]
    if not sorted_items:
        return f"{title}（0件）\n・該当なし"
    lines = [x["final_line"] for x in sorted_items]
    extra = f"\n…ほか {len(items) - limit}件（CSV参照）" if len(items) > limit else ""
    return f"{title}（{len(items)}件）\n" + "\n".join(lines) + extra

def post_discord_with_retry(content: str) -> None:
    if not content.strip():
        return
    for attempt in range(3):
        try:
            res = requests.post(WEBHOOK_URL, json={"content": content}, timeout=15)
            if res.status_code == 429:
                retry_after = float(res.json().get("retry_after", 2.0))
                time.sleep(retry_after + 0.5)
                continue
            res.raise_for_status()
            return
        except Exception as e:
            if attempt == 2:
                print(f"[Error] Discord送信失敗: {e}")
            time.sleep(1.5)

def send_discord(sections: list[str]) -> None:
    if not WEBHOOK_URL:
        print("\n\n".join(sections))
        return

    max_len = CONFIG["DISCORD_MAX_LEN"]
    chunks: list[str] = []

    for sec in sections:
        if len(sec) <= max_len:
            chunks.append(sec)
        else:
            part = ""
            for line in sec.split("\n"):
                if len(part) + len(line) + 1 > max_len:
                    chunks.append(part)
                    part = line
                else:
                    part = f"{part}\n{line}" if part else line
            if part:
                chunks.append(part)

    buffer = ""
    for ch in chunks:
        if len(buffer) + len(ch) + 2 > max_len:
            post_discord_with_retry(buffer)
            time.sleep(0.6)
            buffer = ch
        else:
            buffer = f"{buffer}\n\n{ch}" if buffer else ch

    if buffer:
        post_discord_with_retry(buffer)

def extract_ticker_df(data: pd.DataFrame, code: str) -> pd.DataFrame | None:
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

        req_cols = ["Open", "High", "Low", "Close", "Volume"]
        if not all(c in df.columns for c in req_cols):
            return None
        return df[req_cols].dropna()
    except Exception:
        return None

def main() -> None:
    today = jst_today()
    if is_market_holiday(today):
        print(f"{today.isoformat()} は東証休場日（土日・祝日・年末年始）のためスキップします。")
        return

    start_time = time.time()
    nk_status, _ = get_nikkei_status()
    tickers = get_prime_tickers()
    if not tickers:
        print("銘柄リストが空のため終了します")
        return

    curr_m, prev_m = get_margin_data()
    codes = list(tickers.keys())
    results: dict[str, list[dict[str, Any]]] = {
        k: [] for k in ("dsc", "ma25", "rsi", "bb")
    }
    market_stats: dict[str, Any] = {
        "valid_count": 0,
        "rpo_count": 0,
        "pre_panic_count": 0,
        "raw_dsc_count": 0,
        "vol_ratios": [],
    }

    chunk_size = CONFIG["CHUNK_SIZE"]
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        try:
            data = yf.download(
                chunk,
                period=CONFIG["HISTORY_PERIOD"],
                group_by="ticker",
                threads=True,
                progress=False,
            )
        except Exception as e:
            print(f"[Warn] チャンク取得失敗 ({i}~): {e}")
            continue

        if data is None or data.empty:
            continue

        for code in chunk:
            df = extract_ticker_df(data, code)
            if df is not None and not df.empty:
                analyze_stock(code, tickers[code], df, curr_m, prev_m, results, market_stats)

    now_jst = datetime.datetime.now(JST)
    trade_date = get_next_trading_day(today) if now_jst.hour >= 15 else today

    vol_ratios = market_stats.get("vol_ratios", [])
    median_vol_ratio = float(pd.Series(vol_ratios).median()) if vol_ratios else None
    regime_rule = get_auto_market_regime(trade_date, median_vol_ratio)

    bb_suppressed_count = 0
    if regime_rule["restrict_bb"] and results.get("bb"):
        orig_bb = results["bb"]
        min_to = CONFIG.get("THIN_MARKET_BB_MIN_TURNOVER")
        if min_to is None:
            results["bb"] = []
        else:
            results["bb"] = [
                item for item in orig_bb
                if item["ind"]["turnover_oku"] * 100_000_000 >= min_to
            ]
        bb_suppressed_count = len(orig_bb) - len(results["bb"])

    enrich_and_save_csv(results)

    if regime_rule["is_restricted"]:
        bb_note = (
            f"BBスクイーズ通知停止（{bb_suppressed_count}件除外）"
            if CONFIG.get("THIN_MARKET_BB_MIN_TURNOVER") is None
            else f"BBは売買代金{CONFIG['THIN_MARKET_BB_MIN_TURNOVER']/100_000_000:.0f}億以上のみ（{bb_suppressed_count}件除外）"
        )
        regime_banner = (
            f"🚨 **【取引制限モード稼働中】**\n"
            f"・理由：{regime_rule['reason']}\n"
            f"・推奨最大保有枠：**{regime_rule['max_slots']}枠まで**（通常3枠）\n"
            f"・フィルタ制限：{bb_note}"
        )
    else:
        vol_med_str = f" / 出来高中央値:{median_vol_ratio:.2f}倍" if median_vol_ratio is not None else ""
        regime_banner = f"✅ **【通常運転モード】** 推奨最大保有枠：**3枠**{vol_med_str}"

    panic_alert = ""
    if len(results["dsc"]) >= CONFIG["PANIC_ALERT_COUNT"]:
        panic_alert = "\n🔥 **【全面セリクラ警報】** 市場全体が投げ売り状態です。反発期待値特大！"
    elif market_stats["pre_panic_count"] >= CONFIG["PRE_PANIC_CRASH_COUNT"]:
        panic_alert = f"\n⚠️ **【暴落予兆警戒】** 逆パーフェクトオーダーかつ乖離-7%以下が{market_stats['pre_panic_count']}銘柄発生中"

    elapsed = time.time() - start_time
    header = (
        f"📊 **日本株スイングスクリーニング（{trade_date.isoformat()} 発注用 / 基準:{today.strftime('%m/%d')}引け）**\n"
        f"{nk_status}\n"
        f"{regime_banner}{panic_alert}\n"
        f"対象:{market_stats['valid_count']}銘柄 / 処理:{elapsed:.1f}秒"
    )

    bb_title = (
        "■ ④ BBスクイーズ(指値) [制限中・停止]"
        if (regime_rule["restrict_bb"] and CONFIG.get("THIN_MARKET_BB_MIN_TURNOVER") is None)
        else "■ ④ BBスクイーズ(指値)"
    )

    sections = [
        header,
        format_section("■ ① ディープセリクラ(成行)", results["dsc"]),
        format_section("■ ② 新MA25押し目(指値)", results["ma25"]),
        format_section("■ ③ RSI押し目(成行)", results["rsi"]),
        format_section(bb_title, results["bb"]),
    ]

    send_discord(sections)

if __name__ == "__main__":
    main()
