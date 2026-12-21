import csv
import datetime
import io
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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

CONFIG = {
    "MAX_BUDGET": 1_000_000,
    "MIN_TURNOVER_20D": 500_000_000,
    "MIN_VOL_SELLCLIMAX": 500_000,
    "MAX_DAYS_TO_COVER": 3.0,
    "MAX_KAIRI_5MA": 5.0,          # 5日線乖離 +5%以上は高値掴み防止で除外（セリクラ除く）
    "MAX_DAILY_GAIN": 3.5,         # 当日すでに前日比+3.5%以上急騰した銘柄は除外（セリクラ除く）
    "MIN_RR_LIMIT": 1.35,          # ATR連動指値エントリー時の最低リスクリワード
    "MIN_RR_DIRECT": 1.3,          # 成行エントリー時の最低リスクリワード
    "EARNINGS_WARN_DAYS": 7,       # 決算発表が7日以内なら警告マーク付与
    "PANIC_ALERT_COUNT": 8,        # 8銘柄以上同時発生で「総悲観アラート」発動
    "PRE_PANIC_CRASH_COUNT": 15,   # 急落予備軍15銘柄以上で「ディープ予兆」発動
    "PRE_PANIC_RPO_RATIO": 35.0,   # 逆PO比率35%超＋日経-3%以下で「ディープ予兆」発動
    "CHUNK_SIZE": 500,
    "HISTORY_PERIOD": "7y",
    "DISCORD_MAX_LEN": 1900,
    "LOG_CSV_PATH": "screening_log.csv",
}

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL")
HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "w" * 3 + ".jpx.co.jp"

def get_nikkei_status() -> tuple[str, float]:
    try:
        nk = yf.download("^N225", period="3mo", progress=False)
        if nk is None or nk.empty or len(nk) < 25:
            return "地合いデータ取得不可", 0.0
        close = nk["Close"].squeeze()
        nk_now = float(close.iloc[-1])
        nk_ma25 = float(close.rolling(25).mean().iloc[-1])
        kairi = ((nk_now - nk_ma25) / nk_ma25) * 100
        regime = "上昇トレンド" if nk_now > nk_ma25 else "調整・弱気相場"
        return f"日経平均:{nk_now:,.0f}円 (25MA比:{kairi:+.2f}% / {regime})", kairi
    except Exception:
        return "地合いデータ取得不可", 0.0

def get_prime_tickers() -> dict[str, tuple[str, str]]:
    """東証プライム銘柄の {コード.T: (銘柄名, 33業種区分)} を取得"""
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
    content = requests.get(file_url, headers=HEADERS, timeout=20).content
    df = pd.read_excel(io.BytesIO(content), header=None)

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

    code_col = next(c for c in df.columns if "コード" in c)
    buy_col = next(c for c in df.columns if ("買残" in c or "買い残" in c) and "前週" not in c)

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
        res = requests.get(url, headers=HEADERS, timeout=20)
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
    bb_width = (bb_upper - bb_lower) / ma20

    macd = close_s.ewm(span=12, adjust=False).mean() - close_s.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()

    high_52w = (
        float(df["High"].iloc[-250:-1].max())
        if len(df) >= 250
        else float(df["High"].iloc[:-1].max())
    )

    delta = close_s.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))

    # テクニカル損切り＆ATR連動指値用：ATR(14) & 直近3日安値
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

    # ATR連動の自動指値：1日値幅の35%押しを基本とし、-0.6%〜-1.5%の範囲に自動調整
    raw_limit = close_p - (atr14 * 0.35)
    limit_buy = min(max(raw_limit, close_p * 0.985), close_p * 0.994)
    limit_disc_pct = ((limit_buy - close_p) / close_p) * 100

    sl_support = recent_low_3d * 0.997

    # 成行(終値)基準の損切り：最低-1.8%幅を確保し、最大-6.0%まで
    sl_direct = min(max(sl_support, close_p - atr14 * 1.5), close_p * 0.982)
    sl_direct = max(sl_direct, close_p * 0.94)

    # 指値基準の損切り：指値から最低-1.8%幅を確保し、最大-5.5%まで
    sl_limit = min(max(sl_support, limit_buy - atr14 * 1.2), limit_buy * 0.982)
    sl_limit = max(sl_limit, limit_buy * 0.945)

    ma5_now = float(ma5.iloc[-1])
    ma5_prev = float(ma5.iloc[-2])
    ma25_now = float(ma25.iloc[-1])
    ma25_prev = float(ma25.iloc[-2])
    ma75_now = float(ma75.iloc[-1])
    ma75_prev = float(ma75.iloc[-2])

    return {
        "open": open_p,
        "high": high_p,
        "close": close_p,
        "prev_close": prev_close,
        "daily_gain_pct": ((close_p - prev_close) / prev_close) * 100 if prev_close > 0 else 0.0,
        "low": low_p,
        "unit_cost_man": (close_p * 100) / 10000.0,
        "limit_buy": limit_buy,
        "limit_disc_pct": limit_disc_pct,
        "tp_from_limit": limit_buy * 1.03,
        "tp_direct": close_p * 1.03,
        "tp_dsc": close_p * 1.07,
        "sl_direct": sl_direct,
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
        "ma25_slope": ((ma25_now - ma25_prev) / ma25_prev) * 100,
        "kairi_5": ((close_p - ma5_now) / ma5_now) * 100,
        "kairi_25": ((close_p - ma25_now) / ma25_now) * 100,
        "bb_upper_now": float(bb_upper.iloc[-1]),
        "bb_lower_now": float(bb_lower.iloc[-1]),
        "bb_width_now": float(bb_width.iloc[-1]),
        "bb_width_q30": float(bb_width.rolling(60).quantile(0.30).iloc[-1]),
        "macd_now": float(macd.iloc[-1]),
        "macd_prev": float(macd.iloc[-2]),
        "macd_sig_now": float(macd_sig.iloc[-1]),
        "recent_low_3d": recent_low_3d,
        "is_rebound_bar": (close_p > open_p) or ((close_p - low_p) > (high_p - close_p)),
        "high_52w": high_52w,
        "rsi_now": float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else 50.0,
        "rsi_prev": float(rsi.iloc[-2]) if pd.notna(rsi.iloc[-2]) else 50.0,
    }
def format_trade_guide(ind: dict[str, Any], mode: str = "direct") -> tuple[str, float, float]:
    """エントリー基準の利確・損切り・RR比を計算し、(表示文字列, RR値, 使用損切り価格)を返す"""
    cl = ind["close"]

    if mode == "limit":
        entry = ind["limit_buy"]
        disc = ind["limit_disc_pct"]
        tp = ind["tp_from_limit"]
        sl = ind["sl_limit"]
        sl_pct = ((sl - entry) / entry) * 100
        rr = (tp - entry) / (entry - sl)
        return f" → 指値({disc:.1f}%):{entry:,.0f} / 利確:{tp:,.0f} / 損切:{sl:,.0f}({sl_pct:.1f}%,RR:{rr:.1f})", rr, sl
    elif mode == "dsc":
        tp = ind["tp_dsc"]
        sl = ind["sl_direct"]
        sl_pct = ((sl - cl) / cl) * 100
        rr = (tp - cl) / (cl - sl)
        return f" → 成行 / +7%利確:{tp:,.0f} / 損切:{sl:,.0f}({sl_pct:.1f}%,RR:{rr:.1f})", rr, sl
    else:
        tp = ind["tp_direct"]
        sl = ind["sl_direct"]
        sl_pct = ((sl - cl) / cl) * 100
        rr = (tp - cl) / (cl - sl)
        return f" → 成行 / +3%利確:{tp:,.0f} / 損切:{sl:,.0f}({sl_pct:.1f}%,RR:{rr:.1f})", rr, sl

def check_sell_climax(
    df: pd.DataFrame, ind: dict[str, Any], label: str, results: dict[str, list[dict[str, Any]]]
) -> None:
    if not (
        ind["vol_20d"] >= CONFIG["MIN_VOL_SELLCLIMAX"]
        and is_perfect_order(df, reverse=True)
        and ind["low"] <= ind["bb_lower_now"]
        and ind["vol_spike_3d"] >= 1.8
        and ind["is_rebound_bar"]
    ):
        return

    b_chg = ind["buy_change_pct"]
    m_info = f" / 買残{b_chg:.1f}%" if b_chg is not None else ""
    cl = ind["close"]
    kairi = ind["kairi_25"]
    slope = ind["ma25_slope"]

    if slope <= -0.5 and kairi <= -15.0:
        guide, rr, sl = format_trade_guide(ind, "dsc")
        if rr >= 1.2:
            ind["used_sl"] = sl
            text = f"・{label}：{cl:,.0f}円({ind['unit_cost_man']:.1f}万) (乖離{kairi:.1f}% / 傾き{slope:.2f}%{m_info}){guide}"
            results["dsc"].append({"sort": kairi, "code": ind["code"], "text": text, "ind": ind})
    elif kairi <= -10.0:
        guide, rr, sl = format_trade_guide(ind, "direct")
        if rr >= CONFIG["MIN_RR_DIRECT"]:
            ind["used_sl"] = sl
            text = f"・{label}：{cl:,.0f}円({ind['unit_cost_man']:.1f}万) (乖離{kairi:.1f}%{m_info}){guide}"
            results["sc"].append({"sort": kairi, "code": ind["code"], "text": text, "ind": ind})

def check_elliott_wave3(
    df: pd.DataFrame, ind: dict[str, Any], label: str, tag: str, dtc_sort: float, results: dict[str, list[dict[str, Any]]]
) -> None:
    cl = ind["close"]
    if not (
        cl > ind["open"]
        and cl > ind["ma5_now"]
        and ind["prev_close"] <= ind["ma5_prev"]
        and cl > ind["ma75_now"]
        and ind["ma25_now"] > ind["ma25_prev"]
        and ind["macd_now"] > ind["macd_prev"]
    ):
        return

    win_start = len(df) - 60
    win_end = len(df)
    if win_start < 0:
        return

    low_s, high_s, vol_s = df["Low"], df["High"], df["Volume"]
    low_slice = low_s.iloc[win_start : win_end - 5]
    wave1_start_pos = int(low_slice.values.argmin()) + win_start
    wave1_low = float(low_s.iloc[wave1_start_pos])

    if wave1_start_pos >= win_end - 3:
        return
    high_slice = high_s.iloc[wave1_start_pos + 1 : win_end - 1]
    if high_slice.empty:
        return
    wave1_peak_pos = int(high_slice.values.argmax()) + wave1_start_pos + 1
    wave1_high = float(high_s.iloc[wave1_peak_pos])

    if (win_end - 1) - wave1_peak_pos < 3:
        return

    wave1_gain_pct = ((wave1_high - wave1_low) / wave1_low) * 100
    if not (15.0 <= wave1_gain_pct <= 40.0):
        return

    pullback_low = float(low_s.iloc[wave1_peak_pos + 1 : win_end].min())
    retracement = (wave1_high - pullback_low) / (wave1_high - wave1_low)
    if not (0.45 <= retracement <= 0.65):
        return

    wave1_peak_vol = float(vol_s.iloc[max(wave1_start_pos, wave1_peak_pos - 2) : wave1_peak_pos + 2].max())
    wave2_avg_vol = float(vol_s.iloc[wave1_peak_pos + 1 : win_end - 1].mean())
    if wave1_peak_vol <= 0 or wave2_avg_vol > wave1_peak_vol * 0.60:
        return

    guide, rr, sl = format_trade_guide(ind, "limit")
    if rr < CONFIG["MIN_RR_LIMIT"]:
        return

    ind["used_sl"] = sl
    text = f"・{label}：{cl:,.0f}円({ind['unit_cost_man']:.1f}万) [1波:+{wave1_gain_pct:.0f}%/押し:{retracement*100:.0f}%]{tag}{guide}"
    results["elliott"].append({"sort": dtc_sort, "code": ind["code"], "text": text, "ind": ind})

def check_other_strategies(
    df: pd.DataFrame, ind: dict[str, Any], label: str, tag: str, dtc_sort: float, results: dict[str, list[dict[str, Any]]]
) -> None:
    cl = ind["close"]
    min_rr_limit = CONFIG["MIN_RR_LIMIT"]
    min_rr_direct = CONFIG["MIN_RR_DIRECT"]

    # RSI押し目（実戦主力：ATR連動指値メイン）
    if (
        ind["ma75_now"] > ind["ma75_prev"]
        and ind["ma25_now"] > ind["ma75_now"]
        and ind["rsi_prev"] <= 42.0
        and ind["rsi_now"] > ind["rsi_prev"]
        and cl > ind["open"]
        and ind["is_rebound_bar"]
    ):
        guide, rr, sl = format_trade_guide(ind, "limit")
        if rr >= min_rr_limit:
            ind["used_sl"] = sl
            text = f"・{label}：{cl:,.0f}円({ind['unit_cost_man']:.1f}万) (RSI:{ind['rsi_prev']:.1f}→{ind['rsi_now']:.1f}){tag}{guide}"
            results["rsi"].append({"sort": dtc_sort, "code": ind["code"], "text": text, "ind": ind})

    # MA25厳密タッチ
    ma25 = ind["ma25_now"]
    if (
        ma25 > ind["ma25_prev"]
        and ma25 > ind["ma75_now"]
        and ind["rsi_now"] <= 50.0
        and ind["macd_now"] > ind["macd_prev"]
        and cl > ind["open"]
    ):
        is_touched_3d = (ind["recent_low_3d"] <= ma25 * 1.005) and (ind["recent_low_3d"] >= ma25 * 0.97)
        is_touch_now = (ind["low"] <= ma25 * 1.005) and (cl >= ma25 * 0.985) and ind["is_rebound_bar"]
        if is_touched_3d and cl > ind["ma5_now"]:
            guide, rr, sl = format_trade_guide(ind, "direct")
            if rr >= min_rr_direct:
                ind["used_sl"] = sl
                text = f"・[反発済]{label}：{cl:,.0f}円({ind['unit_cost_man']:.1f}万) (MA25:{ma25:,.0f}){tag}{guide}"
                results["ma25"].append({"sort": dtc_sort, "code": ind["code"], "text": text, "ind": ind})
        elif is_touch_now:
            guide, rr, sl = format_trade_guide(ind, "limit")
            if rr >= min_rr_limit:
                ind["used_sl"] = sl
                text = f"・[タッチ中]{label}：{cl:,.0f}円({ind['unit_cost_man']:.1f}万) (MA25:{ma25:,.0f}){tag}{guide}"
                results["ma25"].append({"sort": dtc_sort + 10.0, "code": ind["code"], "text": text, "ind": ind})

    # 52週新高値ブレイク
    if (
        cl > ind["high_52w"]
        and ind["vol_today_ratio"] >= 1.5
        and cl > ind["open"]
        and (ind["high"] - cl) <= (cl - ind["open"])
    ):
        guide, rr, sl = format_trade_guide(ind, "direct")
        if rr >= min_rr_direct:
            ind["used_sl"] = sl
            text = f"・{label}：{cl:,.0f}円({ind['unit_cost_man']:.1f}万){tag}{guide}"
            results["nh"].append({"sort": dtc_sort, "code": ind["code"], "text": text, "ind": ind})

    # BBスクイーズ＋MACD
    if (
        ind["bb_width_now"] <= ind["bb_width_q30"]
        and ind["macd_now"] > ind["macd_sig_now"]
        and ind["macd_now"] > ind["macd_prev"]
        and ind["ma25_now"] >= ind["ma25_prev"] * 0.998
        and cl > ind["ma20_now"]
    ):
        guide, rr, sl = format_trade_guide(ind, "limit")
        if rr >= min_rr_limit:
            ind["used_sl"] = sl
            text = f"・{label}：{cl:,.0f}円({ind['unit_cost_man']:.1f}万){tag}{guide}"
            results["bb"].append({"sort": dtc_sort, "code": ind["code"], "text": text, "ind": ind})

    # フルPO初日
    if (
        cl <= ind["bb_upper_now"] * 1.01
        and is_perfect_order(df)
        and not is_perfect_order(df.iloc[:-1])
    ):
        agg_rules = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        df_w = df.resample("W-FRI").agg(agg_rules).dropna()
        df_m = df.resample("ME").agg(agg_rules).dropna()
        if is_perfect_order(df_w) and is_perfect_order(df_m):
            guide, rr, sl = format_trade_guide(ind, "direct")
            if rr >= min_rr_direct:
                ind["used_sl"] = sl
                text = f"・{label}：{cl:,.0f}円({ind['unit_cost_man']:.1f}万){tag}{guide}"
                results["po"].append({"sort": dtc_sort, "code": ind["code"], "text": text, "ind": ind})
def analyze_stock(
    code: str,
    name_sector: tuple[str, str],
    df: pd.DataFrame,
    curr_m: dict[str, float],
    prev_m: dict[str, float],
    results: dict[str, list[dict[str, Any]]],
    market_stats: dict[str, int],
) -> None:
    ind = calc_indicators(df, curr_m.get(code), prev_m.get(code))
    if ind is None:
        return

    # 市場全体の地合い・ディープセリクラ予兆集計
    market_stats["valid_count"] += 1
    if is_perfect_order(df, reverse=True):
        market_stats["rpo_count"] += 1
        # 逆POかつ25MA乖離-7%超の急落中銘柄（底打ち前含む）を予備軍としてカウント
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
    tag = f" [消化{dtc:.1f}日]" if dtc is not None else ""
    dtc_sort = dtc if dtc is not None else 999.0

    # セリクラ系は急騰除外・5MA乖離上限の対象外
    check_sell_climax(df, ind, label, results)

    # 高値掴み防止：5日線乖離+5%以上 または 当日すでに前日比+3.5%以上急騰した銘柄を除外
    if ind["kairi_5"] >= CONFIG["MAX_KAIRI_5MA"] or ind["daily_gain_pct"] >= CONFIG["MAX_DAILY_GAIN"]:
        return

    if dtc is not None and dtc > CONFIG["MAX_DAYS_TO_COVER"]:
        return

    check_elliott_wave3(df, ind, label, tag, dtc_sort, results)
    check_other_strategies(df, ind, label, tag, dtc_sort, results)

def fetch_earnings_warning(short_code: str) -> str:
    """ヒットした銘柄のみ決算予定日を高速チェック"""
    try:
        t = yf.Ticker(f"{short_code}.T")
        cal = t.calendar
        if not cal or "Earnings Date" not in cal:
            return ""
        dates = cal["Earnings Date"]
        if not dates:
            return ""
        next_ed = dates[0]
        if isinstance(next_ed, datetime.datetime):
            next_ed = next_ed.date()
        today = datetime.date.today()
        diff = (next_ed - today).days
        if 0 <= diff <= CONFIG["EARNINGS_WARN_DAYS"]:
            return f" ⚠️決算({next_ed.month}/{next_ed.day})"
        return ""
    except Exception:
        return ""

def enrich_and_save_csv(results: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    """ヒット銘柄限定で決算日取得・株探リンク付与・CSVログ保存"""
    unique_codes = {
        item["code"]
        for items in results.values()
        for item in items
    }

    earnings_map: dict[str, str] = {}
    if unique_codes:
        with ThreadPoolExecutor(max_workers=8) as ex:
            futures = {c: ex.submit(fetch_earnings_warning, c) for c in unique_codes}
            for c, fut in futures.items():
                earnings_map[c] = fut.result()

    today_str = datetime.date.today().isoformat()
    file_exists = os.path.exists(CONFIG["LOG_CSV_PATH"])
    strategy_names = {
        "dsc": "ディープセリクラ",
        "rsi": "RSI押し目(ATR指値)",
        "elliott": "エリオット第3波",
        "sc": "セリクラ",
        "ma25": "MA25押し目",
        "nh": "52週新高値",
        "bb": "BBスクイーズMACD",
        "po": "フルPO初日",
    }

    with open(CONFIG["LOG_CSV_PATH"], "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["日付", "戦略", "コード", "銘柄名", "業種", "終値", "指値目安", "利確目安", "損切目安", "買残消化日数", "決算警告"])

        for key, items in results.items():
            for item in items:
                c = item["code"]
                ind = item["ind"]
                warn = earnings_map.get(c, "")
                url = "https://" + "kabutan.jp" + f"/stock/chart?code={c}"
                item["final_line"] = f"{item['text']}{warn} [チャート](<{url}>)"
                writer.writerow([
                    today_str,
                    strategy_names.get(key, key),
                    c,
                    ind["name"],
                    ind["sector"],
                    round(ind["close"], 1),
                    round(ind["limit_buy"], 1),
                    round(ind["tp_from_limit"], 1) if key in ("rsi", "elliott", "bb") else round(ind["tp_direct"], 1),
                    round(ind.get("used_sl", ind["sl_direct"]), 1),
                    round(ind["days_to_cover"], 2) if ind["days_to_cover"] is not None else "",
                    warn.strip(),
                ])

    return earnings_map

def format_section(title: str, items: list[dict[str, Any]], limit: int = 15) -> str:
    sorted_items = sorted(items, key=lambda x: x["sort"])[:limit]
    if not sorted_items:
        return f"{title}（0件）\n・該当なし"
    lines = [x["final_line"] for x in sorted_items]
    return f"{title}（{len(items)}件）\n" + "\n".join(lines)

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
            requests.post(WEBHOOK_URL, json={"content": buffer}, timeout=15)
            time.sleep(0.5)
            buffer = ch
        else:
            buffer = f"{buffer}\n\n{ch}" if buffer else ch

    if buffer:
        requests.post(WEBHOOK_URL, json={"content": buffer}, timeout=15)

def main() -> None:
    start_time = time.time()
    nk_status, nk_kairi = get_nikkei_status()
    tickers = get_prime_tickers()
    if not tickers:
        print("銘柄リストが空のため終了します")
        return

    curr_m, prev_m = get_margin_data()
    codes = list(tickers.keys())
    results: dict[str, list[dict[str, Any]]] = {
        k: [] for k in ("dsc", "rsi", "elliott", "sc", "ma25", "nh", "bb", "po")
    }
    market_stats = {"valid_count": 0, "rpo_count": 0, "pre_panic_count": 0}

    chunk_size = CONFIG["CHUNK_SIZE"]
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        data = yf.download(
            chunk,
            period=CONFIG["HISTORY_PERIOD"],
            group_by="ticker",
            threads=True,
            progress=False,
        )
        if data is None or data.empty:
            continue

        is_multi = isinstance(data.columns, pd.MultiIndex)
        for code in chunk:
            try:
                if is_multi:
                    if code not in data.columns.get_level_values(0):
                        continue
                    df = data[code].dropna()
                else:
                    df = data.dropna()

                analyze_stock(code, tickers[code], df, curr_m, prev_m, results, market_stats)
            except Exception:
                continue

    enrich_and_save_csv(results)

    elapsed = time.time() - start_time
    budget_man = CONFIG["MAX_BUDGET"] // 10000
    turnover_oku = CONFIG["MIN_TURNOVER_20D"] // 100_000_000
    dtc_max = CONFIG["MAX_DAYS_TO_COVER"]

    valid_cnt = max(market_stats["valid_count"], 1)
    rpo_ratio = (market_stats["rpo_count"] / valid_cnt) * 100
    pre_panic_cnt = market_stats["pre_panic_count"]

    dsc_count = len(results["dsc"])
    is_panic_alert = dsc_count >= CONFIG["PANIC_ALERT_COUNT"]
    is_pre_panic = (not is_panic_alert) and (
        pre_panic_cnt >= CONFIG["PRE_PANIC_CRASH_COUNT"]
        or (rpo_ratio >= CONFIG["PRE_PANIC_RPO_RATIO"] and nk_kairi <= -3.0)
    )

    if is_panic_alert:
        alert_banner = (
            f"\n🚨🚨【総悲観アラート発動！ディープセリクラ {dsc_count}銘柄同時発生】🚨🚨\n"
            f"▶ 過去データで勝率ほぼ100%・5日後平均+7〜12%の特大チャンス日！待機資金の集中投入を検討！"
        )
        dsc_title = "🚨【総悲観・特大チャンス】ディープセリクラ（乖離-15%超×底打ち）"
        dsc_limit = 25
    elif is_pre_panic:
        alert_banner = (
            f"\n⚠️⚠️【ディープセリクラ予兆（暴落前夜サイン）検知！】⚠️⚠️\n"
            f"▶ 急落予備軍:{pre_panic_cnt}銘柄 / 逆PO比率:{rpo_ratio:.1f}%（数日以内に総悲観チャンス到来の可能性！新規の押し目買いは控え、現金余力を温存して待機！）"
        )
        dsc_title = "【1位・個別注意】ディープセリクラ（予兆段階のため底打ち確認を優先）"
        dsc_limit = 15
    elif dsc_count > 0:
        alert_banner = f"\n【市場温度】逆PO比率:{rpo_ratio:.1f}% / 急落予備軍:{pre_panic_cnt}銘柄"
        dsc_title = "【1位・個別注意】ディープセリクラ（8件未満のため個別悪材料に注意）"
        dsc_limit = 15
    else:
        alert_banner = f"\n【市場温度】逆PO比率:{rpo_ratio:.1f}% / 急落予備軍:{pre_panic_cnt}銘柄"
        dsc_title = "【1位・勝率74.5%】ディープセリクラ（乖離-15%超×底打ち）"
        dsc_limit = 15

    sections = [
        f"■ 東証プライム全銘柄 朝イチ自動スクリーニング（対象:{len(codes)}銘柄 / 処理:{elapsed:.1f}秒）\n"
        f"【地合い】{nk_status}\n"
        f"※1単元{budget_man}万以下 / 売買代金{turnover_oku}億以上 / 買残消化{dtc_max}日以内 / 当日急騰+{CONFIG['MAX_DAILY_GAIN']:.1f}%未満 / RR{CONFIG['MIN_RR_LIMIT']:.2f}(成行{CONFIG['MIN_RR_DIRECT']:.1f})以上"
        f"{alert_banner}",
        format_section(dsc_title, results["dsc"], dsc_limit),
        format_section("【2位・実戦主力】75MA上向き×RSI42以下反転（ATR連動指値）", results["rsi"], 20),
        format_section("【3位・勝率64.0%】エリオット第3波初動（半値〜61.8%押し×点火初日）", results["elliott"], 15),
        format_section("【4位・勝率61.5%】セリクラ（逆PO×乖離-10%超×底打ち）", results["sc"], 15),
        format_section("【5位・主力押し目】MA25厳密タッチ（反発済・タッチ中）", results["ma25"], 20),
        format_section("【6位・平均+0.66%】52週新高値ブレイク×当日出来高急増", results["nh"], 15),
        format_section("【7位・勝率55.2%】BBスクイーズ＋MACD反転", results["bb"], 15),
        format_section("【8位・参考】日・週・月足 フルPO初日", results["po"], 15),
    ]

    send_discord(sections)

if __name__ == "__main__":
    main()
