# ==============================================================================
# fx_auto_guard.py [Part 1 / 2]
# FX自動緊急停止ガード V4.2（コラム記事誤検知除外・日時パース安全化版）
# ==============================================================================
import datetime
from email.utils import parsedate_to_datetime
import json
import os
import unicodedata
import urllib.parse
import xml.etree.ElementTree as ET
import requests

STATE_FILE = "fx_emergency.json"
JST = datetime.timezone(datetime.timedelta(hours=9))
WEBHOOK_URL = os.environ.get("DISCORD_FX_GUARD_WEBHOOK_URL", "").strip()
BOT_TOKEN = os.environ.get("DISCORD_BOT_TOKEN", "").strip()
FX_CHANNEL_ID = os.environ.get("DISCORD_FX_GUARD_CHANNEL_ID", "").strip()

HEARTBEAT_TIMEOUT_MIN = 45
PRE_EVENT_STOP_MIN = 60.0    # 超重要指標の60分前から新規1段目を停止
POST_EVENT_STOP_MIN = 90.0   # 発表の90分後まで新規1段目を停止
NEWS_COOLDOWN_MIN = 90.0     # 突発介入・関税ニュース検知後の停止時間（分）

TARGET_CURRENCIES = ("USD", "JPY", "EUR", "GBP", "AUD")
MAJOR_EVENTS = (
    "Non-Farm", "Nonfarm", "NFP", "CPI", "Consumer Price Index", "PCE",
    "FOMC", "Federal Funds Rate", "Interest Rate Decision", "Monetary Policy",
    "BOJ", "Bank of Japan", "ECB", "BOE", "RBA",
)
SHOCK_NEWS_KEYWORDS = (
    "為替介入", "レートチェック", "円買い介入", "円売り介入", "財務官",
    "FRB議長", "日銀総裁", "緊急会合", "臨時会合", "利上げ決定", "利下げ決定",
    "相互関税", "追加関税", "緊急関税",
)
COLUMN_EXCLUDE_WORDS = (
    "コラム", "特集", "展望", "振り返", "なぜ", "歴史", "大国",
    "検証", "解説", "インタビュー", "社説", "寄稿", "アフター", "見通し",
)

def normalize_cmd(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip().lower()

def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                data.setdefault("fail_counts", {"calendar": 0})
                data.setdefault("heartbeat_alerted", False)
                data.setdefault("news_stop_until", "")
                data.setdefault("news_reason", "")
                data.setdefault("manual_stop", False)
                return data
        except Exception:
            pass
    return {
        "status": "NORMAL", "reason": "", "updated_at": "", "last_msg_id": None,
        "fail_counts": {"calendar": 0}, "heartbeat_alerted": False,
        "news_stop_until": "", "news_reason": "", "manual_stop": False,
    }

def save_state(state: dict) -> None:
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

def notify_discord(msg: str) -> None:
    text = msg[:1900]
    if WEBHOOK_URL:
        try:
            r = requests.post(WEBHOOK_URL, json={"content": text}, timeout=15)
            r.raise_for_status()
            return
        except Exception as e:
            print(f"[Warn] Webhook送信失敗: {e}")
    if BOT_TOKEN and FX_CHANNEL_ID:
        try:
            host = "discord" + ".com"
            url = f"https://{host}/api/v10/channels/{FX_CHANNEL_ID}/messages"
            r = requests.post(url, headers={"Authorization": f"Bot {BOT_TOKEN}", "Content-Type": "application/json"}, json={"content": text}, timeout=15)
            r.raise_for_status()
        except Exception as e:
            print(f"[Warn] Bot送信失敗: {e}")

def extract_full_text(m: dict) -> str:
    parts = [m.get("content", "")]
    for emb in m.get("embeds", []):
        parts.extend([str(emb.get("title", "")), str(emb.get("description", ""))])
        for fld in emb.get("fields", []):
            parts.append(f"{fld.get('name', '')} {fld.get('value', '')}")
    return "\n".join(parts).strip()
# ==============================================================================
# fx_auto_guard.py [Part 2 / 2]
# Discord監視・休場判定・指標＆RSS監視・メイン処理
# ==============================================================================
def check_discord_and_heartbeat(state: dict, now_utc: datetime.datetime) -> tuple[str | None, bool, float | None]:
    if not BOT_TOKEN or not FX_CHANNEL_ID:
        return None, False, None
    try:
        host = "discord" + ".com"
        url = f"https://{host}/api/v10/channels/{FX_CHANNEL_ID}/messages?limit=30"
        res = requests.get(url, headers={"Authorization": f"Bot {BOT_TOKEN}"}, timeout=15)
        res.raise_for_status()
        msgs = list(reversed(res.json()))
        last_id = state.get("last_msg_id")
        started = (last_id is None) or (str(last_id) not in [str(m.get("id", "")) for m in msgs])

        decision, ask_status, latest_mt4_dt = None, False, None
        for m in msgs:
            mid = str(m.get("id", ""))
            full_txt = extract_full_text(m)
            is_bot = bool(m.get("author", {}).get("bot") or m.get("webhook_id"))
            if is_bot and ("有効証拠金" in full_txt or "残高" in full_txt or "MT4" in full_txt):
                ts = m.get("timestamp", "")
                if ts:
                    latest_mt4_dt = datetime.datetime.fromisoformat(ts).astimezone(datetime.timezone.utc)
            if not started:
                if mid == str(last_id):
                    started = True
                continue
            if is_bot or len(m.get("content", "").strip()) >= 25:
                state["last_msg_id"] = mid
                continue
            low = normalize_cmd(m.get("content", ""))
            if any(w in low for w in ("停止", "stop", "ストップ", "緊急停止")):
                decision = "MANUAL_STOP"
            elif any(w in low for w in ("再開", "解除", "start", "normal", "稼働")):
                decision = "MANUAL_RESUME"
            elif any(w in low for w in ("確認", "稼働状況", "状況", "状態", "status", "?")):
                ask_status = True
            state["last_msg_id"] = mid

        silent_min = (now_utc - latest_mt4_dt).total_seconds() / 60.0 if latest_mt4_dt else None
        return decision, ask_status, silent_min
    except Exception as e:
        print(f"[Warn] Discord読み取りエラー: {e}")
        return None, False, None

def is_fx_market_open(now_utc: datetime.datetime) -> bool:
    if (now_utc.month == 12 and now_utc.day == 25) or (now_utc.month == 1 and now_utc.day == 1):
        return False
    wd = now_utc.weekday()
    if wd == 5:
        return False
    if wd == 6 and now_utc.hour < 21:
        return False
    return True

def check_upcoming_economic_event(now_utc: datetime.datetime) -> tuple[str | None, bool]:
    try:
        cal_host = "nfs.faireconomy" + ".media"
        res = requests.get(f"https://{cal_host}/ff_calendar_thisweek.json", timeout=12)
        res.raise_for_status()
        events = res.json()
        if not isinstance(events, list):
            return None, False
        for ev in events:
            if ev.get("impact") != "High" or ev.get("country") not in TARGET_CURRENCIES:
                continue
            title = str(ev.get("title", ""))
            if not any(k.lower() in title.lower() for k in MAJOR_EVENTS):
                continue
            ev_dt = datetime.datetime.fromisoformat(str(ev.get("date", ""))).astimezone(datetime.timezone.utc)
            diff_min = (ev_dt - now_utc).total_seconds() / 60.0
            if -POST_EVENT_STOP_MIN <= diff_min <= PRE_EVENT_STOP_MIN:
                return f"超重要指標({ev.get('country')} {title})", True
        return None, True
    except Exception as e:
        print(f"[Warn] 経済指標カレンダー取得失敗: {e}")
        return None, False

def check_shock_news_rss(state: dict, now_utc: datetime.datetime) -> str | None:
    stop_until_str = state.get("news_stop_until", "")
    if stop_until_str:
        try:
            until_dt = datetime.datetime.fromisoformat(stop_until_str)
            if now_utc < until_dt:
                return state.get("news_reason", "突発ニュース警戒継続中")
        except Exception:
            pass
    try:
        q = urllib.parse.quote("為替介入 OR レートチェック OR 財務官 OR FRB議長 OR 日銀総裁 OR 追加関税 OR 相互関税")
        rss_host = "news.google" + ".com"
        rss_url = f"https://{rss_host}/rss/search?q={q}&hl=ja&gl=JP&ceid=JP:ja"
        res = requests.get(rss_url, timeout=10)
        if res.status_code == 200:
            root = ET.fromstring(res.text)
            for item in root.findall(".//item")[:5]:
                title = item.findtext("title") or ""
                pub_str = item.findtext("pubDate") or ""
                if not pub_str or any(ng in title for ng in COLUMN_EXCLUDE_WORDS):
                    continue
                if not any(k in title for k in SHOCK_NEWS_KEYWORDS):
                    continue
                pub_dt = parsedate_to_datetime(pub_str).astimezone(datetime.timezone.utc)
                if 0 <= (now_utc - pub_dt).total_seconds() / 60.0 <= 30.0:
                    until = now_utc + datetime.timedelta(minutes=NEWS_COOLDOWN_MIN)
                    reason = f"突発ニュース検知({title[:28]}...)"
                    state["news_stop_until"] = until.isoformat()
                    state["news_reason"] = reason
                    return reason
    except Exception as e:
        print(f"[Warn] ニュースRSS確認スキップ: {e}")
    return None

def format_status_report(state: dict) -> str:
    st = state.get("status", "NORMAL")
    reason = state.get("reason") or "なし"
    updated = state.get("updated_at") or "不明"
    if st == "NORMAL":
        return f"🟢 **【FX自動売買ガード：稼働中（NORMAL）】**\n・直近の理由: {reason}\n・最終確認: `{updated}`"
    return f"🚨 **【FX自動売買ガード：新規停止中（STOP）】**\n・停止理由: {reason}\n・最終確認: `{updated}`"

def main() -> None:
    now_jst = datetime.datetime.now(JST)
    now_utc = now_jst.astimezone(datetime.timezone.utc)
    state = load_state()
    prev_status = state.get("status", "NORMAL")
    fails = state.setdefault("fail_counts", {"calendar": 0})

    manual, ask_status, silent_min = check_discord_and_heartbeat(state, now_utc)
    if manual == "MANUAL_STOP":
        state.update({"status": "STOP", "manual_stop": True, "reason": "Discord手動緊急停止", "updated_at": now_jst.isoformat(), "heartbeat_alerted": False})
        save_state(state)
        notify_discord("🚨 **【FX手動停止ロック発動】** `再開` または `start` を送信するまで新規1段目を完全停止します。")
        return
    if manual == "MANUAL_RESUME":
        state.update({"status": "NORMAL", "manual_stop": False, "reason": "Discord手動再開", "updated_at": now_jst.isoformat(), "heartbeat_alerted": False, "news_stop_until": ""})
        save_state(state)
        notify_discord("✅ **【FX手動停止解除】** ロックを解除し、通常稼働（NORMAL）に戻しました。")
        return

    if state.get("manual_stop", False):
        state.update({"status": "STOP", "reason": "Discord手動緊急停止（ロック維持中）", "updated_at": now_jst.isoformat()})
        save_state(state)
        if ask_status:
            notify_discord(format_status_report(state))
        return

    if state.get("status") == "NORMAL" and is_fx_market_open(now_utc) and silent_min is not None:
        if silent_min >= HEARTBEAT_TIMEOUT_MIN and not state.get("heartbeat_alerted", False):
            notify_discord(f"⚠️ **【自宅PC・MT4通信断の疑い】** MT4からの報告が `{int(silent_min)}分` 途絶えています。")
            state["heartbeat_alerted"] = True
        elif silent_min < HEARTBEAT_TIMEOUT_MIN:
            state["heartbeat_alerted"] = False

    cal_reason, cal_ok = check_upcoming_economic_event(now_utc)
    fails["calendar"] = 0 if cal_ok else fails.get("calendar", 0) + 1
    if fails["calendar"] == 2:
        notify_discord("⚠️ **【監視エラー警告】** 経済指標カレンダーの取得に連続失敗しました。")

    stop_reason = cal_reason or check_shock_news_rss(state, now_utc)
    if stop_reason:
        state.update({"status": "STOP", "reason": stop_reason, "updated_at": now_jst.isoformat()})
        save_state(state)
        if prev_status != "STOP":
            notify_discord(f"🚨 **【FX自動緊急停止】** `{stop_reason}` のため、MT4へ新規1段目ロックを発信しました。")
    else:
        if prev_status == "STOP":
            state.update({"status": "NORMAL", "reason": "警戒時間帯終了・自動復旧", "updated_at": now_jst.isoformat()})
            save_state(state)
            notify_discord("✅ **【FX自動復旧】** 警戒時間帯が終了したため、通常稼働（NORMAL）へ自動復帰しました。")
        else:
            state["updated_at"] = now_jst.isoformat()
            save_state(state)

    if ask_status:
        notify_discord(format_status_report(state))

if __name__ == "__main__":
    main()
