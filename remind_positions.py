# ==============================================================================
# manage_positions.py [Part 1 / 4]
# 保有銘柄14:50リマインド（入口基準の出口モード固定・保有株数指定・業種ボラ別TP・配当対応）
# ==============================================================================
import argparse
import datetime
import io
import json
import logging
import math
import os
import re
import time
from typing import Any

import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

BOT_TOKEN = os.environ.get("DISCORD_BOT_TOKEN", "").strip()
POSITION_INPUT_CHANNEL_ID = os.environ.get("DISCORD_POSITION_CHANNEL_ID", "").strip()
WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
BUDGET_CHANNEL_ID = os.environ.get("DISCORD_BUDGET_CHANNEL_ID", "").strip()
SKIP_HOLIDAY = os.environ.get("SKIP_HOLIDAY", "true").strip().lower() == "true"

POSITION_STATE_FILE = "positions.json"
CACHE_CSV_FILE = "prime_tickers_cache.csv"
JST = datetime.timezone(datetime.timedelta(hours=9))
HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"
WEEKDAY_JP = ["月", "火", "水", "木", "金", "土", "日"]


def jst_now() -> datetime.datetime:
    return datetime.datetime.now(JST)


def _nth_monday(year: int, month: int, n: int) -> datetime.date:
    first = datetime.date(year, month, 1)
    offset = (0 - first.weekday()) % 7
    return first + datetime.timedelta(days=offset + (n - 1) * 7)


def _vernal_equinox_day(year: int) -> int:
    return int(20.8431 + 0.242194 * (year - 1980) - int((year - 1980) / 4))


def _autumnal_equinox_day(year: int) -> int:
    return int(23.2488 + 0.242194 * (year - 1980) - int((year - 1980) / 4))


def get_jp_holidays(year: int) -> set[datetime.date]:
    holidays: set[datetime.date] = set()
    fixed = [
        (1, 1), (2, 11), (2, 23), (4, 29), (5, 3), (5, 4), (5, 5),
        (8, 11), (11, 3), (11, 23),
    ]
    for m, d in fixed:
        holidays.add(datetime.date(year, m, d))
    holidays.add(_nth_monday(year, 1, 2))
    holidays.add(_nth_monday(year, 7, 3))
    holidays.add(_nth_monday(year, 9, 3))
    holidays.add(_nth_monday(year, 10, 2))
    holidays.add(datetime.date(year, 3, _vernal_equinox_day(year)))
    holidays.add(datetime.date(year, 9, _autumnal_equinox_day(year)))

    for h in sorted(list(holidays)):
        if h.weekday() == 6:
            sub = h + datetime.timedelta(days=1)
            while sub in holidays:
                sub += datetime.timedelta(days=1)
            holidays.add(sub)
    for h in sorted(list(holidays)):
        if (h + datetime.timedelta(days=2)) in holidays and (h + datetime.timedelta(days=1)) not in holidays:
            holidays.add(h + datetime.timedelta(days=1))
    return holidays


def is_market_holiday(d: datetime.date) -> bool:
    if d.weekday() >= 5:
        return True
    if (d.month == 12 and d.day == 31) or (d.month == 1 and 1 <= d.day <= 3):
        return True
    return d in get_jp_holidays(d.year)


def get_next_trading_day(base_date: datetime.date) -> datetime.date:
    cur = base_date + datetime.timedelta(days=1)
    while is_market_holiday(cur):
        cur += datetime.timedelta(days=1)
    return cur


def count_held_trading_days(buy_date: datetime.date, current_date: datetime.date) -> int:
    if current_date < buy_date:
        return 0
    cur = buy_date
    days = 0
    while cur <= current_date:
        if not is_market_holiday(cur):
            days += 1
        cur += datetime.timedelta(days=1)
    return days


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


def fmt_price(price: float) -> str:
    return f"{price:,.1f}" if (price * 10) % 10 != 0 else f"{int(round(price)):,}"
# ==============================================================================
# manage_positions.py [Part 2 / 4]
# 業種情報・業種ボラ別TP・次回配当額＆保有中の獲得済み配当額取得・TOPIXモード判定
# ==============================================================================
def load_sector_map() -> dict[str, tuple[str, str]]:
    if os.path.exists(CACHE_CSV_FILE):
        try:
            cdf = pd.read_csv(CACHE_CSV_FILE, encoding="utf-8-sig").fillna("")
            return {str(r["ticker"]): (str(r["name"]), str(r["sector"])) for _, r in cdf.iterrows()}
        except Exception:
            pass
    try:
        url = f"{JPX_BASE}/markets/statistics-equities/misc/01.html"
        res = requests.get(url, headers=HEADERS, timeout=25)
        res.encoding = res.apparent_encoding
        soup = BeautifulSoup(res.text, "html.parser")
        xls_url = next(
            (a["href"] if a["href"].startswith("http") else JPX_BASE + a["href"] for a in soup.find_all("a", href=True) if "data_j" in a["href"] and a["href"].endswith((".xls", ".xlsx"))),
            f"{JPX_BASE}/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xls",
        )
        df = pd.read_excel(io.BytesIO(requests.get(xls_url, headers=HEADERS, timeout=25).content))
        tickers = {}
        for _, row in df.iterrows():
            vals = [str(v).strip() for v in row.values]
            if any("プライム" in v for v in vals):
                for i, v in enumerate(vals):
                    if len(v) == 4 and v.isdigit():
                        name = vals[i + 1] if i + 1 < len(vals) else ""
                        sector = vals[i + 4] if i + 4 < len(vals) else ""
                        if sector.isdigit() and i + 5 < len(vals):
                            sector = vals[i + 5]
                        tickers[f"{v}.T"] = (name, sector)
                        break
        return tickers
    except Exception:
        return {}


def estimate_sector_targets(sector: str, sector_map: dict[str, tuple[str, str]], strategy: str) -> tuple[float, float, str]:
    if strategy == "dsc":
        return 7.0, 7.0, "DSC"
    if strategy == "squeeze":
        return 3.0, 2.5, "保ち合い"
    if strategy == "ma5":
        return 3.0, 2.5, "MA5維持"

    sec_codes = [tk for tk, (_, sec) in sector_map.items() if sec == sector][:25]
    if not sec_codes:
        return 3.0, 2.5, "中ボラ"
    try:
        raw = yf.download(sec_codes, period="1mo", group_by="ticker", threads=True, progress=False)
        atr_pcts: list[float] = []
        is_multi = isinstance(raw.columns, pd.MultiIndex)
        for tk in sec_codes:
            sub = raw[tk] if is_multi else raw
            if sub is None or len(sub) < 15:
                continue
            h, l, c = sub["High"], sub["Low"], sub["Close"]
            tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
            atr14 = float(tr.rolling(14).mean().iloc[-1])
            c_now = float(c.iloc[-1])
            if pd.notna(atr14) and c_now > 0:
                atr_pcts.append((atr14 / c_now) * 100.0)
        if atr_pcts:
            avg_atr = sum(atr_pcts) / len(atr_pcts)
            if avg_atr < 2.2:
                return 2.2, 1.8, "低ボラ"
            if avg_atr > 2.8:
                return 4.2, 3.2, "高ボラ"
    except Exception:
        pass
    return 3.0, 2.5, "中ボラ"


def fetch_dividend_status(ticker_code: str, buy_date: datetime.date, today_date: datetime.date, next_td: datetime.date) -> tuple[bool, float, float]:
    """戻り値: (明日が権利落ち日か, 1株予想配当額, 買付日〜今日までに獲得済みの1株配当額)"""
    is_ex_tmrw = False
    next_div_ps = 0.0
    earned_div_ps = 0.0
    try:
        t = yf.Ticker(ticker_code)
        cal = t.calendar
        ex_date = None
        if isinstance(cal, dict):
            ex_d = cal.get("Ex-Dividend Date")
            if isinstance(ex_d, list) and ex_d:
                first = ex_d[0]
                ex_date = first.date() if hasattr(first, "date") else (first if isinstance(first, datetime.date) else None)
            elif hasattr(ex_d, "date"):
                ex_date = ex_d.date()
            elif isinstance(ex_d, datetime.date):
                ex_date = ex_d
            raw_d = cal.get("Dividend Rate") or cal.get("Dividend")
            if isinstance(raw_d, (int, float)) and raw_d > 0:
                next_div_ps = float(raw_d)

        info = t.info or {}
        if ex_date is None:
            ts = info.get("exDividendDate")
            if isinstance(ts, (int, float)) and ts > 0:
                ex_date = datetime.datetime.fromtimestamp(ts, tz=JST).date()
        if next_div_ps <= 0:
            ld = info.get("lastDividendValue")
            if isinstance(ld, (int, float)) and ld > 0:
                next_div_ps = float(ld)

        divs = t.dividends
        if divs is not None and not divs.empty:
            if next_div_ps <= 0:
                next_div_ps = float(divs.iloc[-1])
            for idx_ts, val in divs.items():
                d_ex = idx_ts.date() if hasattr(idx_ts, "date") else idx_ts
                if buy_date < d_ex <= today_date and float(val) > 0:
                    earned_div_ps += float(val)

        if ex_date == next_td:
            is_ex_tmrw = True
        if earned_div_ps <= 0 and ex_date is not None and buy_date < ex_date <= today_date and next_div_ps > 0:
            earned_div_ps = next_div_ps
    except Exception:
        pass
    return is_ex_tmrw, next_div_ps, earned_div_ps


def is_topix_m4_mode() -> bool:
    try:
        raw = yf.download("1306.T", period="3mo", progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        c = raw["Close"]
        now = float(c.iloc[-1])
        ma5 = float(c.rolling(5).mean().iloc[-1])
        ma20 = float(c.rolling(20).mean().iloc[-1])
        std20 = float(c.rolling(20).std().iloc[-1])
        ma25 = float(c.rolling(25).mean().iloc[-1])
        return bool((now > ma5) and (ma5 > ma25) and (now < (ma20 + std20 * 1.5)))
    except Exception:
        return False
# ==============================================================================
# manage_positions.py [Part 3 / 4]
# Discord保有入力（入口モード固定・株数対応）・予算取得・positions.json 同期
# ==============================================================================
def fetch_current_budget(default_budget: int = 1_000_000) -> int:
    if not BOT_TOKEN or not BUDGET_CHANNEL_ID:
        return default_budget
    try:
        host = "discord" + ".com"
        url = f"https://{host}/api/v10/channels/{BUDGET_CHANNEL_ID}/messages?limit=15"
        res = requests.get(url, headers={"Authorization": f"Bot {BOT_TOKEN}"}, timeout=15)
        res.raise_for_status()
        for msg in res.json():
            if msg.get("author", {}).get("bot"):
                continue
            cleaned = msg.get("content", "").replace(",", "").replace("，", "").strip()
            m_oku = re.search(r"(\d+(?:\.\d+)?)\s*億", cleaned)
            if m_oku:
                return int(float(m_oku.group(1)) * 100_000_000)
            m_man = re.search(r"(\d+(?:\.\d+)?)\s*万", cleaned)
            if m_man:
                return int(float(m_man.group(1)) * 10_000)
            m_num = re.search(r"(?<!\d)(\d{6,9})(?!\d)", cleaned)
            if m_num:
                return int(m_num.group(1))
    except Exception:
        pass
    return default_budget


def normalize_position_record(raw_p: dict[str, Any], default_date: datetime.date) -> dict[str, Any] | None:
    if not isinstance(raw_p, dict):
        return None
    code = str(raw_p.get("code") or raw_p.get("ticker", "")).replace(".T", "").strip()
    if not code:
        return None
    buy_val = None
    for k in ("buy_price", "entry_price", "price", "avg_price", "cost"):
        if raw_p.get(k) is not None:
            try:
                buy_val = float(raw_p[k])
                break
            except (TypeError, ValueError):
                continue
    if buy_val is None or buy_val <= 0:
        return None
    b_date_str = str(raw_p.get("buy_date") or raw_p.get("entry_date") or raw_p.get("date") or default_date.isoformat())
    raw_shares = raw_p.get("shares")
    shares_val = int(raw_shares) if isinstance(raw_shares, (int, float)) and int(raw_shares) > 0 else None

    raw_exit_mode = str(raw_p.get("exit_mode", "")).strip().lower()
    exit_mode = raw_exit_mode if raw_exit_mode in ("m4", "fixed") else ""

    return {
        "code": code,
        "ticker": f"{code}.T",
        "name": str(raw_p.get("name", "")),
        "sector": str(raw_p.get("sector", "その他")),
        "buy_price": buy_val,
        "buy_date": b_date_str,
        "strategy": str(raw_p.get("strategy", "rsi")),
        "shares": shares_val,
        "exit_mode": exit_mode,
    }


def load_positions_state(default_date: datetime.date) -> dict[str, Any]:
    if not os.path.exists(POSITION_STATE_FILE):
        return {"last_message_id": None, "positions": []}
    try:
        with open(POSITION_STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            raw_list = data.get("positions", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
            last_id = data.get("last_message_id") if isinstance(data, dict) else None
            cleaned = [norm for item in raw_list if (norm := normalize_position_record(item, default_date)) is not None]
            return {"last_message_id": last_id, "positions": cleaned}
    except Exception:
        pass
    return {"last_message_id": None, "positions": []}


def save_positions_state(state: dict[str, Any]) -> None:
    with open(POSITION_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def parse_strategy_hint(text: str) -> str:
    t = text.lower()
    if "dsc" in t or "セリクラ" in t or "1位" in t:
        return "dsc"
    if "保ち合い" in t or "スクイーズ" in t or "squeeze" in t or "5位" in t:
        return "squeeze"
    if "ma25" in t or "25" in t or "2位" in t:
        return "ma25"
    if "ma5" in t or "3位" in t:
        return "ma5"
    return "rsi"


def parse_exit_mode_hint(text: str, current_is_m4: bool) -> str:
    """Discord入力に明示指定があればそれを優先し、なければ登録時点のTOPIX地合いで固定"""
    t = text.lower()
    if any(k in t for k in ("追従", "m4", "トレール")):
        return "m4"
    if any(k in t for k in ("固定", "通常", "fixed", "oco")):
        return "fixed"
    return "m4" if current_is_m4 else "fixed"


def parse_shares_hint(line_s: str, code: str, buy_price: float) -> int | None:
    m_kabu = re.search(r"(\d+)\s*株", line_s)
    if m_kabu:
        val = int(m_kabu.group(1))
        if val > 0:
            return val
    cleaned = re.sub(r"\d{1,2}/\d{1,2}", " ", line_s)
    skipped_code = False
    skipped_price = False
    for tok in cleaned.split():
        if not skipped_code and tok == code:
            skipped_code = True
            continue
        if not skipped_price:
            try:
                if abs(float(tok) - buy_price) < 1e-6:
                    skipped_price = True
                    continue
            except ValueError:
                pass
        if tok.isdigit():
            val = int(tok)
            if 100 <= val <= 10000 and val % 100 == 0:
                return val
    return None


def sync_positions_from_discord(
    state: dict[str, Any],
    sector_map: dict[str, tuple[str, str]],
    today_date: datetime.date,
    current_is_m4: bool,
) -> dict[str, Any]:
    default_mode = "m4" if current_is_m4 else "fixed"
    positions: list[dict[str, Any]] = state.get("positions", [])
    dirty = False

    for p in positions:
        if p.get("exit_mode") not in ("m4", "fixed"):
            p["exit_mode"] = default_mode
            dirty = True

    if not BOT_TOKEN or not POSITION_INPUT_CHANNEL_ID:
        if dirty:
            save_positions_state(state)
        return state

    try:
        host = "discord" + ".com"
        url = f"https://{host}/api/v10/channels/{POSITION_INPUT_CHANNEL_ID}/messages?limit=30"
        res = requests.get(url, headers={"Authorization": f"Bot {BOT_TOKEN}"}, timeout=15)
        res.raise_for_status()
        msgs = list(reversed(res.json()))
    except Exception as e:
        print(f"[Warn] Discord保有チャンネル取得失敗: {e}")
        if dirty:
            save_positions_state(state)
        return state

    last_id = state.get("last_message_id")
    start_processing = last_id is None

    for msg in msgs:
        mid = str(msg.get("id", ""))
        if not start_processing:
            if mid == str(last_id):
                start_processing = True
            continue
        if msg.get("author", {}).get("bot"):
            state["last_message_id"] = mid
            continue

        for line in msg.get("content", "").strip().splitlines():
            line_s = line.strip()
            if not line_s:
                continue
            if any(w in line_s for w in ("全売却", "全部売却", "リセット", "ノーポジ")):
                positions = []
                continue
            m_sell = re.search(r"(\d{4})\D{0,10}(?:売|決済|利確|損切|手仕舞|撤退)", line_s)
            if m_sell:
                positions = [p for p in positions if str(p.get("code")) != m_sell.group(1)]
                continue
            m_buy = re.search(r"(\d{4})\D{1,12}?(\d+(?:\.\d+)?)", line_s)
            if m_buy and float(m_buy.group(2)) >= 10.0:
                c_add = m_buy.group(1)
                price_add = float(m_buy.group(2))
                shares_add = parse_shares_hint(line_s, c_add, price_add)
                exit_mode_add = parse_exit_mode_hint(line_s, current_is_m4)
                m_dt = re.search(r"(\d{1,2})/(\d{1,2})", line_s)
                if m_dt:
                    mm, dd = int(m_dt.group(1)), int(m_dt.group(2))
                    yr = today_date.year - 1 if (mm == 12 and today_date.month == 1) else today_date.year
                    try:
                        b_date = datetime.date(yr, mm, dd)
                    except ValueError:
                        b_date = today_date
                else:
                    b_date = today_date
                name, sector = sector_map.get(f"{c_add}.T", ("", "その他"))
                positions = [p for p in positions if str(p.get("code")) != c_add]
                positions.append({
                    "code": c_add,
                    "ticker": f"{c_add}.T",
                    "name": name,
                    "sector": sector,
                    "buy_price": price_add,
                    "buy_date": b_date.isoformat(),
                    "strategy": parse_strategy_hint(line_s),
                    "shares": shares_add,
                    "exit_mode": exit_mode_add,
                })
        state["last_message_id"] = mid

    state["positions"] = positions
    save_positions_state(state)
    return state


def fetch_realtime_quote(ticker_code: str) -> tuple[float | None, float | None]:
    try:
        raw = yf.download(ticker_code, period="5d", interval="1d", progress=False)
        if raw is None or raw.empty:
            return None, None
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        return float(raw["Close"].iloc[-1]), float(raw["High"].iloc[-1])
    except Exception:
        return None, None
# ==============================================================================
# manage_positions.py [Part 4 / 4]
# 14:50 大引け前リマインド判定（入口固定モード適用）・獲得配当＆実質損益表示・Discord送信
# ==============================================================================
def send_discord(lines: list[str]) -> None:
    if not WEBHOOK_URL:
        print("\n".join(lines))
        return
    res = requests.post(WEBHOOK_URL, json={"content": "\n".join(lines)[:1900]}, timeout=20)
    res.raise_for_status()


def main() -> None:
    parser = argparse.ArgumentParser(description="保有銘柄 14:50 大引け前リマインド")
    parser.add_argument("--force", action="store_true", help="休場日でも強制実行する")
    args = parser.parse_args()

    now_jst = jst_now()
    today_date = now_jst.date()
    if SKIP_HOLIDAY and not args.force and is_market_holiday(today_date):
        print(f"[{today_date}] 東証休場日のためスキップします。")
        return

    budget = fetch_current_budget(1_000_000)
    sector_map = load_sector_map()
    current_is_m4 = is_topix_m4_mode()

    state = load_positions_state(today_date)
    state = sync_positions_from_discord(state, sector_map, today_date, current_is_m4)
    positions = state.get("positions", [])

    if not positions:
        print(f"[{today_date}] 保有銘柄なし（14:50リマインド通知をスキップ）")
        return

    next_td = get_next_trading_day(today_date)
    topix_mode_txt = "🔥利益追従" if current_is_m4 else "🛡️固定利確"
    date_str = f"{today_date.year}-{today_date.month:02d}-{today_date.day:02d}({WEEKDAY_JP[today_date.weekday()]})"

    is_after_close = (now_jst.hour > 15) or (now_jst.hour == 15 and now_jst.minute >= 30)
    delay_prefix = "⚠️**【遅延通知・大引け後】** " if is_after_close else ""

    lines = [
        f"{delay_prefix}⏰ **【14:50 大引け前チェック】保有銘柄モニタリング** `{date_str}`｜参考TOPIX: {topix_mode_txt}（各銘柄は入口モード固定）",
    ]

    for idx, p in enumerate(positions, 1):
        code = str(p["code"])
        ticker = f"{code}.T"
        name, sec_from_map = sector_map.get(ticker, (p.get("name", ""), p.get("sector", "その他")))
        disp_name = name or p.get("name", "")
        sector = sec_from_map or p.get("sector", "その他")
        buy_p = float(p["buy_price"])
        st = p.get("strategy", "rsi")

        pos_exit_mode = p.get("exit_mode")
        if pos_exit_mode in ("m4", "fixed"):
            pos_is_m4 = (pos_exit_mode == "m4")
        else:
            pos_is_m4 = current_is_m4
        pos_mode_badge = "🔥追従固定" if pos_is_m4 else "🛡️固定利確"

        try:
            buy_d = datetime.date.fromisoformat(str(p["buy_date"]))
        except Exception:
            buy_d = today_date

        held_days = count_held_trading_days(buy_d, today_date)
        now_p, today_high = fetch_realtime_quote(ticker)
        fixed_tp_pct, trig_pct, vol_label = estimate_sector_targets(sector, sector_map, st)
        fixed_tp_price = round_to_tick(buy_p * (1.0 + fixed_tp_pct / 100.0), mode="ceil")
        trig_price = round_to_tick(buy_p * (1.0 + trig_pct / 100.0), mode="ceil")
        cut5_price = round_to_tick(buy_p * 1.005, mode="ceil")

        saved_shares = p.get("shares")
        if isinstance(saved_shares, int) and saved_shares > 0:
            est_shares = saved_shares
            shares_label = f"{est_shares}株"
        else:
            est_shares = max(100, math.floor(budget / (buy_p * 100)) * 100) if buy_p * 100 <= budget else 100
            shares_label = f"推定{est_shares}株"

        is_ex_div_tmrw, next_div_ps, earned_div_ps = fetch_dividend_status(ticker, buy_d, today_date, next_td)

        if now_p is not None and buy_p > 0:
            cap_pct = ((now_p - buy_p) / buy_p) * 100.0
            cap_yen = (now_p - buy_p) * est_shares
            if earned_div_ps > 0:
                div_yen = earned_div_ps * est_shares
                tot_yen = cap_yen + div_yen
                tot_pct = ((now_p + earned_div_ps - buy_p) / buy_p) * 100.0
                judge = "実質プラス圏" if tot_yen >= 0 else "配当込みでもマイナス"
                price_txt = (
                    f"現在値: **{fmt_price(now_p)}円**（買値: {fmt_price(buy_p)}円 / {shares_label}）\n"
                    f"　└ 損益内訳: 株価のみ {cap_pct:+.2f}%({cap_yen:+,.0f}円) ＋ 💰獲得配当 **+{earned_div_ps:.1f}円/株(+{div_yen:,.0f}円)** ＝ **実質 {tot_pct:+.2f}%({tot_yen:+,.0f}円｜{judge})**"
                )
            else:
                price_txt = f"現在値: **{fmt_price(now_p)}円** ({cap_pct:+.2f}% / {cap_yen:+,.0f}円)｜買値: {fmt_price(buy_p)}円（{shares_label}）"
        else:
            price_txt = f"買値: **{fmt_price(buy_p)}円**（{shares_label} / 現在値取得不可）"

        alerts: list[str] = []

        if is_ex_div_tmrw:
            if next_div_ps > 0:
                tmrw_div_yen = next_div_ps * est_shares
                alerts.append(f"💰 **【明日が権利落ち日】** 跨いで保有すると予想配当 **+{next_div_ps:.1f}円/株（{shares_label}で約+{tmrw_div_yen:,.0f}円）** を獲得できます！")
            else:
                alerts.append("💰 **【明日が権利落ち日】** 跨いで保有すると配当獲得の権利が確定します。")

        if held_days >= 10:
            alerts.append("🚨 **【10営業日目・最終期限】ルール通り本日大引け（引成）で全株手仕舞いしてください！**")
        elif held_days == 5 and pos_is_m4 and st != "dsc":
            if now_p is not None and now_p < cut5_price:
                alerts.append(f"⚠️ **【5営業日目・資金効率撤退】** 現在値が撤退ライン（`{fmt_price(cut5_price)}円` / +0.5%）未満です。ルール通り **本日引成で撤退** してください！")
            else:
                alerts.append(f"✅ **【5営業日目クリア】** 撤退ライン（`{fmt_price(cut5_price)}円`）を上回っています。引き続き利益追従で保有継続（残り{10 - held_days}営業日）")

        if pos_is_m4 and now_p is not None:
            peak_ref = max(now_p, today_high or now_p)
            if peak_ref >= trig_price:
                trail_sl = round_to_tick(peak_ref * 0.990, mode="floor")
                alerts.append(f"🔥 **【利益追従トリガー到達】** [{vol_label}]基準（`{fmt_price(trig_price)}円` / +{trig_pct:.1f}%）を突破！逆指値を高値-1.0%の **`{fmt_price(trail_sl)}円`** へ引き上げてください！")
            else:
                alerts.append(f"・利益追従トリガー[{vol_label}]: **`{fmt_price(trig_price)}円`** (+{trig_pct:.1f}%) まであと {((trig_price - now_p) / now_p * 100):+.1f}%（最終期限まで残り{max(0, 10 - held_days)}営業日）")
        elif not pos_is_m4:
            alerts.append(f"・固定利確指値[{vol_label}]: **`{fmt_price(fixed_tp_price)}円`** (+{fixed_tp_pct:.1f}%) で継続（最終期限まで残り{max(0, 10 - held_days)}営業日）")

        lines.append(f"\n{idx}. [{code}] {disp_name}（{sector}｜保有 **{held_days}営業日目**｜{pos_mode_badge}）\n{price_txt}")
        for al in alerts:
            lines.append(f"　└ {al}")

    send_discord(lines)
    print(f"[{today_date}] 14:50リマインド送信完了（保有{len(positions)}銘柄 / 入口固定モード）")


if __name__ == "__main__":
    main()
