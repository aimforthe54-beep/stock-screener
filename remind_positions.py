# ==============================================================================
# manage_positions.py [Part 1 / 5]
# 設定・休日判定・呼値Tick丸め・営業日計算
# ==============================================================================
import os
import re
import csv
import json
import math
import datetime
import requests
import yfinance as yf
import pandas as pd

BOT_TOKEN = os.environ["DISCORD_BOT_TOKEN"]
INPUT_CHANNEL_ID = os.environ["DISCORD_CHANNEL_ID"]
SCREENING_CHANNEL_ID = "1584101344090787933"
NOTIFY_CHANNEL_ID = "1585818208886067290"
STATE_FILE = "positions.json"
LOG_CSV_PATH = "screening_log.csv"
JST = datetime.timezone(datetime.timedelta(hours=9))

JP_HOLIDAYS = {
    "2026-01-01", "2026-01-02", "2026-01-03", "2026-01-12", "2026-02-11",
    "2026-02-23", "2026-03-20", "2026-04-29", "2026-05-03", "2026-05-04",
    "2026-05-05", "2026-05-06", "2026-07-20", "2026-08-11", "2026-09-21",
    "2026-09-22", "2026-09-23", "2026-10-12", "2026-11-03", "2026-11-23",
    "2026-12-31",
    "2027-01-01", "2027-01-02", "2027-01-03", "2027-01-11", "2027-02-11",
    "2027-02-23", "2027-03-22", "2027-04-29", "2027-05-03", "2027-05-04",
    "2027-05-05", "2027-07-19", "2027-08-11", "2027-09-20", "2027-09-23",
    "2027-10-11", "2027-11-03", "2027-11-23", "2027-12-31",
}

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
    if price <= 3000 and (price % 1 != 0):
        return f"{price:,.1f}"
    return f"{price:,.0f}"

def is_tse_business_day(d: datetime.date) -> bool:
    if d.weekday() >= 5:
        return False
    return d.strftime("%Y-%m-%d") not in JP_HOLIDAYS

def add_tse_business_days(start_date: datetime.date, n: int) -> datetime.date:
    cur = start_date
    added = 0
    while added < n:
        cur += datetime.timedelta(days=1)
        if is_tse_business_day(cur):
            added += 1
    return cur

def count_tse_business_days(start_date: datetime.date, end_date: datetime.date) -> int:
    if end_date <= start_date:
        return 1
    cur = start_date
    days = 1
    while cur < end_date:
        cur += datetime.timedelta(days=1)
        if is_tse_business_day(cur):
            days += 1
    return days
# ==============================================================================
# manage_positions.py [Part 2 / 5]
# 状態保存・Discord通信・スクリーニング推奨履歴からの自動戦略判定
# ==============================================================================
def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"processed_msg_ids": [], "positions": []}

def save_state(state: dict):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

def fetch_discord_messages(channel_id: str, limit: int = 50) -> list:
    host = "discord.com"
    url = f"https://{host}/api/v10/channels/{channel_id}/messages?limit={limit}"
    headers = {"Authorization": f"Bot {BOT_TOKEN}"}
    res = requests.get(url, headers=headers, timeout=15)
    res.raise_for_status()
    msgs = res.json()
    msgs.reverse()
    return msgs

def send_discord_message(channel_id: str, content: str):
    host = "discord.com"
    url = f"https://{host}/api/v10/channels/{channel_id}/messages"
    headers = {"Authorization": f"Bot {BOT_TOKEN}", "Content-Type": "application/json"}
    res = requests.post(url, headers=headers, json={"content": content}, timeout=15)
    res.raise_for_status()

def detect_strategy_from_history(code: str, screening_msgs: list) -> str | None:
    """スクリーニング投稿チャンネルとCSVログから該当コードの推奨戦略(DSC/M4/通常)を自動判定"""
    for msg in reversed(screening_msgs):
        content = msg.get("content", "")
        if f"[{code}]" not in content:
            continue
        is_m4_post = "利益追従" in content
        for line in content.splitlines():
            if f"[{code}]" in line:
                if "1位" in line or "ディープセリクラ" in line:
                    return "DSC"
                return "M4" if is_m4_post else "通常"

    if os.path.exists(LOG_CSV_PATH):
        try:
            with open(LOG_CSV_PATH, "r", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            for row in reversed(rows):
                if str(row.get("code", "")).strip().upper() == code:
                    if str(row.get("strategy", "")).strip().lower() == "dsc":
                        return "DSC"
                    return None
        except Exception:
            pass
    return None

def judge_topix_mode(target_date_str: str) -> str:
    try:
        df = yf.download("1306.T", period="3mo", interval="1d", progress=False)
        if df.empty or len(df) < 26:
            return "M4"
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index = pd.to_datetime(df.index).strftime("%Y-%m-%d")
        df["MA5"] = df["Close"].rolling(5).mean()
        df["MA25"] = df["Close"].rolling(25).mean()
        df["STD20"] = df["Close"].rolling(20).std()
        df["BB_UP15"] = df["Close"].rolling(20).mean() + 1.5 * df["STD20"]
        sub = df[df.index <= target_date_str]
        row = df.iloc[-1] if sub.empty else sub.iloc[-1]
        close_v = float(row["Close"])
        ma5_v = float(row["MA5"])
        ma25_v = float(row["MA25"])
        bb15_v = float(row["BB_UP15"])
        if (close_v > ma5_v > ma25_v) and (close_v < bb15_v):
            return "M4"
        return "通常"
    except Exception:
        return "M4"

# ==============================================================================
# manage_positions.py [Part 3 / 5]
# 銘柄情報取得（株価・高値・決算日）＆約定メッセージ解析（DSC自動判定対応）
# ==============================================================================
def get_stock_info(code: str, entry_date_str: str):
    ticker_str = f"{code}.T"
    t = yf.Ticker(ticker_str)
    name = code
    try:
        info = t.info
        name = info.get("shortName") or info.get("longName") or code
    except Exception:
        pass
    current_price = None
    high_since_entry = None
    try:
        hist = yf.download(ticker_str, start=entry_date_str, interval="1d", progress=False)
        if not hist.empty:
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = hist.columns.get_level_values(0)
            current_price = float(hist["Close"].iloc[-1])
            high_since_entry = float(hist["High"].max())
    except Exception:
        pass
    earnings_date = None
    try:
        cal = t.calendar
        if isinstance(cal, dict) and "Earnings Date" in cal:
            ed_list = cal["Earnings Date"]
            if ed_list:
                ed = ed_list[0]
                earnings_date = ed.strftime("%Y-%m-%d") if hasattr(ed, "strftime") else str(ed)[:10]
    except Exception:
        pass
    return name, current_price, high_since_entry, earnings_date

def parse_and_update(state: dict, messages: list, screening_msgs: list, today: datetime.date):
    processed = set(state.get("processed_msg_ids", []))
    positions = state.get("positions", [])
    for msg in messages:
        msg_id = msg["id"]
        if msg_id in processed:
            continue
        if msg.get("author", {}).get("bot"):
            processed.add(msg_id)
            continue
        text = msg.get("content", "").strip()
        if not text:
            processed.add(msg_id)
            continue
        ts = datetime.datetime.fromisoformat(msg["timestamp"]).astimezone(JST)
        default_date_str = ts.strftime("%Y-%m-%d")
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            del_match = re.search(r"\b([0-9A-Za-z]{4})\b.*(?:決済|売却|利確|損切|del|close)", line, re.IGNORECASE)
            del_match2 = re.search(r"(?:del|close|決済|売却)\s*\b([0-9A-Za-z]{4})\b", line, re.IGNORECASE)
            if del_match or del_match2:
                code = (del_match or del_match2).group(1).upper()
                positions = [p for p in positions if p["code"] != code]
                continue
            m = re.match(r"^([0-9A-Za-z]{4})\s+([0-9]+(?:\.[0-9]+)?)(.*)$", line)
            if m:
                code = m.group(1).upper()
                entry_price = float(m.group(2))
                rest = m.group(3).strip()
                entry_date_str = default_date_str
                d_iso = re.search(r"(20\d{2}-\d{1,2}-\d{1,2})", rest)
                d_md = re.search(r"(\d{1,2})/(\d{1,2})", rest)
                if d_iso:
                    parts = [int(x) for x in d_iso.group(1).split("-")]
                    entry_date_str = datetime.date(parts[0], parts[1], parts[2]).strftime("%Y-%m-%d")
                elif d_md:
                    mo, da = int(d_md.group(1)), int(d_md.group(2))
                    entry_date_str = datetime.date(today.year, mo, da).strftime("%Y-%m-%d")

                if re.search(r"DSC|セリクラ", rest, re.IGNORECASE):
                    mode = "DSC"
                elif re.search(r"M4|追従", rest, re.IGNORECASE):
                    mode = "M4"
                elif re.search(r"通常|固定", rest):
                    mode = "通常"
                else:
                    detected = detect_strategy_from_history(code, screening_msgs)
                    mode = detected if detected else judge_topix_mode(entry_date_str)

                entry_dt = datetime.date.fromisoformat(entry_date_str)
                day5_dt = add_tse_business_days(entry_dt, 4)
                day10_dt = add_tse_business_days(entry_dt, 9)
                positions = [p for p in positions if p["code"] != code]
                positions.append({
                    "code": code,
                    "entry_price": entry_price,
                    "entry_date": entry_date_str,
                    "mode": mode,
                    "day5_date": day5_dt.strftime("%Y-%m-%d"),
                    "day10_date": day10_dt.strftime("%Y-%m-%d"),
                    "alert_triggered": False,
                    "max_high": entry_price,
                })
        processed.add(msg_id)
    state["processed_msg_ids"] = list(processed)[-200:]
    state["positions"] = positions


# ==============================================================================
# manage_positions.py [Part 4 / 5]
# 14:50レポート作成前半（DSC建値ガード・決算・10日目満期・M4追従判定）
# ==============================================================================
def build_report(state: dict, today: datetime.date) -> str:
    today_str = today.strftime("%Y-%m-%d")
    positions = state.get("positions", [])
    if not positions:
        return f"📋 **【14:50 ポジション管理】({today_str})**\n現在保有中の登録銘柄はありません。"

    urgent_alerts = []
    status_lines = []

    for p in positions:
        code = p["code"]
        entry = float(p["entry_price"])
        mode = p["mode"]
        entry_dt = datetime.date.fromisoformat(p["entry_date"])
        hold_days = count_tse_business_days(entry_dt, today)
        name, cur_price, high_since, earnings_date = get_stock_info(code, p["entry_date"])

        if high_since is not None and high_since > p.get("max_high", entry):
            p["max_high"] = high_since
        max_high = max(float(p.get("max_high", entry)), entry)

        pnl_pct = ((cur_price - entry) / entry * 100) if cur_price else 0.0
        cur_str = f"{fmt_price(cur_price)}円 ({pnl_pct:+.2f}%)" if cur_price else "取得中"

        if earnings_date:
            ed_dt = datetime.date.fromisoformat(earnings_date)
            d_chk = ed_dt - datetime.timedelta(days=1)
            while not is_tse_business_day(d_chk):
                d_chk -= datetime.timedelta(days=1)
            if today_str == d_chk.strftime("%Y-%m-%d"):
                urgent_alerts.append(
                    f"🚨 **[{code} {name}] 明日({earnings_date})が決算発表日です！本日大引け（引成）で手仕舞いしてください。**"
                )

        if today_str >= p["day10_date"] or hold_days >= 10:
            urgent_alerts.append(
                f"⏰ **[{code} {name}] 10営業日目満期（{p['day10_date']}）です！本日大引け（引成）で強制手仕舞いしてください。**"
            )

        if mode == "DSC":
            be_trig = round_to_tick(entry * 1.030, mode="ceil")
            be_stop = round_to_tick(entry * 1.002, mode="ceil")
            tp_dsc = round_to_tick(entry * 1.070, mode="ceil")
            sl_dsc = round_to_tick(entry * 0.950, mode="floor")
            if max_high >= be_trig:
                if not p.get("alert_triggered", False):
                    p["alert_triggered"] = True
                    urgent_alerts.append(
                        f"🛡️ **[{code} {name}] DSC +3.0%到達！（高値 {fmt_price(max_high)}円）→ 逆指値を建値+0.2%（{fmt_price(be_stop)}円）へ引上済か確認！**"
                    )
                mode_detail = f"🔥DSC（🛡️建値ガード済: **{fmt_price(be_stop)}円** / 利確+7%: {fmt_price(tp_dsc)}円 / 満期: {p['day10_date']}）"
            else:
                mode_detail = f"🔥DSC（🛡️+3%アラート: {fmt_price(be_trig)}円→建値{fmt_price(be_stop)}円 / 利確: {fmt_price(tp_dsc)}円 / 初期SL: {fmt_price(sl_dsc)}円 / 満期: {p['day10_date']}）"


# ==============================================================================
# manage_positions.py [Part 5 / 5]
# 14:50レポート作成後半（M4追従・固定利確判定＆メイン実行）
# ==============================================================================
        elif mode == "M4":
            alert_line = round_to_tick(entry * 1.025, mode="ceil")
            day5_line = round_to_tick(entry * 1.005, mode="ceil")

            if today_str == p["day5_date"]:
                if cur_price is not None and cur_price < day5_line:
                    urgent_alerts.append(
                        f"⚠️ **[{code} {name}] 5営業日目撤退ライン（{fmt_price(day5_line)}円）未満です！大引け（引成）で撤退してください。**"
                    )
                else:
                    urgent_alerts.append(
                        f"✅ **[{code} {name}] 5営業日目クリア（現在値 {cur_str} >= {fmt_price(day5_line)}円）。継続保有OK！**"
                    )

            if max_high >= alert_line:
                trail_stop = round_to_tick(max_high * 0.99, mode="floor")
                if not p.get("alert_triggered", False):
                    p["alert_triggered"] = True
                    urgent_alerts.append(
                        f"🔔 **[{code} {name}] +2.5%到達！（高値 {fmt_price(max_high)}円）→ 楽天証券でトレーリングストップ（幅1.0% / 逆指値成売り {fmt_price(trail_stop)}円）へ切替！**"
                    )
                mode_detail = f"🚀利益追従（🔔到達済 / 逆指値成売り目安: **{fmt_price(trail_stop)}円** / 満期: {p['day10_date']}）"
            else:
                mode_detail = f"🚀利益追従（🔔目標: {fmt_price(alert_line)}円 / 5日目({p['day5_date']})撤退: {fmt_price(day5_line)}円 / 満期: {p['day10_date']}）"
        else:
            tp_line = round_to_tick(entry * 1.03, mode="ceil")
            mode_detail = f"🎯固定利確（+3%指値売り: {fmt_price(tp_line)}円 / 満期: {p['day10_date']}）"

        ed_info = f" / 決算予定: {earnings_date}" if earnings_date else ""
        status_lines.append(
            f"・**{code} {name}**（{hold_days}営業日目）\n"
            f"  約定: {fmt_price(entry)}円 → 現在: {cur_str}\n"
            f"  {mode_detail}{ed_info}"
        )

    header = f"📊 **【14:50 ポジション管理リマインド】({today_str})**"
    parts = [header]
    if urgent_alerts:
        parts.append("\n🔥 **【本日の重要アクション】**\n" + "\n".join(urgent_alerts))
    parts.append("\n📌 **【保有銘柄一覧】**\n" + "\n".join(status_lines))
    return "\n".join(parts)

def main():
    now_jst = datetime.datetime.now(JST)
    today = now_jst.date()
    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    if event_name != "workflow_dispatch" and not is_tse_business_day(today):
        print("本日は東証休場日のためスキップします。")
        return
    state = load_state()
    messages = fetch_discord_messages(INPUT_CHANNEL_ID)
    try:
        screening_msgs = fetch_discord_messages(SCREENING_CHANNEL_ID, limit=30)
    except Exception:
        screening_msgs = []
    parse_and_update(state, messages, screening_msgs, today)
    report = build_report(state, today)
    save_state(state)
    send_discord_message(NOTIFY_CHANNEL_ID, report)
    print("リマインド送信完了")

if __name__ == "__main__":
    main()
