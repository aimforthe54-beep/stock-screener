# ==============================================================================
# fx_auto_guard.py [Part 1 / 2]
# FX自動緊急停止ガード（金融突発ニュース・重要経済指標・Discordコマンド・状況確認対応）
# ==============================================================================
import datetime
import json
import os
import xml.etree.ElementTree as ET
import requests

STATE_FILE = "fx_emergency.json"
JST = datetime.timezone(datetime.timedelta(hours=9))
WEBHOOK_URL = os.environ.get("DISCORD_FX_GUARD_WEBHOOK_URL", "").strip()
BOT_TOKEN = os.environ.get("DISCORD_BOT_TOKEN", "").strip()
FX_CHANNEL_ID = os.environ.get("DISCORD_FX_GUARD_CHANNEL_ID", "").strip()

DANGER_KEYWORDS = (
    "為替介入", "レートチェック", "緊急利上げ", "緊急利下げ", "緊急会合",
    "金融危機", "破綻",
    "currency intervention", "emergency rate", "flash crash",
)

HIGH_IMPACT_EVENTS = (
    "Non-Farm", "Nonfarm", "NFP", "CPI", "Consumer Price Index",
    "FOMC", "Interest Rate Decision", "BOJ", "Bank of Japan",
)

def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                data.setdefault("fail_counts", {"news": 0, "calendar": 0})
                return data
        except Exception:
            pass
    return {
        "status": "NORMAL",
        "reason": "",
        "updated_at": "",
        "last_msg_id": None,
        "fail_counts": {"news": 0, "calendar": 0},
    }

def save_state(state: dict) -> None:
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

def notify_discord(msg: str, reply_to_channel: bool = False) -> None:
    text = msg[:1900]
    if WEBHOOK_URL:
        try:
            requests.post(WEBHOOK_URL, json={"content": text}, timeout=15)
        except Exception:
            pass
    if reply_to_channel and BOT_TOKEN and FX_CHANNEL_ID:
        try:
            host = "discord" + ".com"
            url = f"https://{host}/api/v10/channels/{FX_CHANNEL_ID}/messages"
            requests.post(
                url,
                headers={"Authorization": f"Bot {BOT_TOKEN}", "Content-Type": "application/json"},
                json={"content": text},
                timeout=15,
            )
        except Exception:
            pass

def check_discord_commands(state: dict) -> tuple[str | None, bool]:
    """戻り値: (手動指示 'MANUAL_STOP'/'MANUAL_RESUME'/None, 状況確認リクエスト有無)"""
    if not BOT_TOKEN or not FX_CHANNEL_ID:
        return None, False
    try:
        host = "discord" + ".com"
        url = f"https://{host}/api/v10/channels/{FX_CHANNEL_ID}/messages?limit=15"
        res = requests.get(url, headers={"Authorization": f"Bot {BOT_TOKEN}"}, timeout=15)
        res.raise_for_status()
        msgs = list(reversed(res.json()))
        last_id = state.get("last_msg_id")
        started = last_id is None
        decision = None
        ask_status = False

        for m in msgs:
            mid = str(m.get("id", ""))
            if not started:
                if mid == str(last_id):
                    started = True
                continue
            if m.get("author", {}).get("bot"):
                state["last_msg_id"] = mid
                continue
            txt = m.get("content", "").strip()
            low = txt.lower()
            if any(w in txt for w in ("緊急停止", "全決済", "ストップ", "STOP")):
                decision = "MANUAL_STOP"
            elif any(w in txt for w in ("再開", "解除", "NORMAL")):
                decision = "MANUAL_RESUME"
            elif any(w in low for w in ("確認", "稼働状況", "状況", "状態", "status")):
                ask_status = True
            state["last_msg_id"] = mid
        return decision, ask_status
    except Exception as e:
        print(f"[Warn] Discord読み取りエラー: {e}")
        return None, False
# ==============================================================================
# fx_auto_guard.py [Part 2 / 2]
# ニュース・経済指標チェック・状況返信・メイン判定
# ==============================================================================
def check_breaking_news() -> tuple[str | None, bool]:
    g_host = "news.google" + ".com"
    rss_urls = [
        f"https://{g_host}/rss/search?q=%E7%82%BA%E6%9B%BF%E4%BB%8B%E5%85%A5+OR+%E3%83%AC%E3%83%BC%E3%83%88%E3%83%81%E3%82%A7%E3%83%83%E3%82%AF+OR+%E7%B7%8A%E6%80%A5%E4%BC%9A%E5%90%88&hl=ja&gl=JP&ceid=JP:ja",
        f"https://{g_host}/rss/search?q=currency+intervention+OR+emergency+rate+OR+flash+crash&hl=en-US&gl=US&ceid=US:en",
    ]
    any_success = False
    for url in rss_urls:
        try:
            res = requests.get(url, timeout=12)
            res.raise_for_status()
            root = ET.fromstring(res.text)
            items = root.findall(".//item")
            any_success = True
            for item in items[:5]:
                title = (item.findtext("title") or "").strip()
                if any(kw.lower() in title.lower() for kw in DANGER_KEYWORDS):
                    return f"突発ニュース検知: {title[:90]}", True
        except Exception as e:
            print(f"[Warn] ニュースRSS取得失敗: {e}")
            continue
    return None, any_success

def check_upcoming_economic_event(now_utc: datetime.datetime) -> tuple[str | None, bool]:
    try:
        cal_host = "nfs.faireconomy" + ".media"
        res = requests.get(f"https://{cal_host}/ff_calendar_thisweek.json", timeout=12)
        res.raise_for_status()
        events = res.json()
        if not isinstance(events, list):
            return None, False

        for ev in events:
            if ev.get("impact") != "High":
                continue
            if ev.get("country") not in ("USD", "JPY", "EUR", "GBP", "AUD"):
                continue
            title = str(ev.get("title", ""))
            if not any(k.lower() in title.lower() for k in HIGH_IMPACT_EVENTS):
                continue
            dt_str = str(ev.get("date", ""))
            ev_dt = datetime.datetime.fromisoformat(dt_str).astimezone(datetime.timezone.utc)
            diff_min = (ev_dt - now_utc).total_seconds() / 60.0
            if -30.0 <= diff_min <= 45.0:
                return f"重要経済指標({ev.get('country')} {title})", True
        return None, True
    except Exception as e:
        print(f"[Warn] 経済指標カレンダー取得失敗: {e}")
        return None, False

def format_status_report(state: dict) -> str:
    st = state.get("status", "NORMAL")
    reason = state.get("reason") or "なし"
    updated = state.get("updated_at") or "不明"
    if st == "NORMAL":
        return f"🟢 **【現在のFX自動売買ステータス：稼働中（NORMAL）】**\n・直近の理由: {reason}\n・最終チェック時刻: `{updated}`"
    return f"🚨 **【現在のFX自動売買ステータス：停止中（STOP）】**\n・停止理由: {reason}\n・最終チェック時刻: `{updated}`"

def main() -> None:
    now_jst = datetime.datetime.now(JST)
    now_utc = now_jst.astimezone(datetime.timezone.utc)
    state = load_state()
    prev_status = state.get("status", "NORMAL")
    fails = state.setdefault("fail_counts", {"news": 0, "calendar": 0})

    manual, ask_status = check_discord_commands(state)
    if manual == "MANUAL_STOP":
        state.update({"status": "STOP", "reason": "Discord手動緊急停止", "updated_at": now_jst.isoformat()})
        save_state(state)
        notify_discord("🚨 **【FX緊急停止発動】** Discordコマンドにより全ポジション決済＆新規停止を指示しました。", reply_to_channel=True)
        return
    if manual == "MANUAL_RESUME":
        state.update({"status": "NORMAL", "reason": "Discord手動再開", "updated_at": now_jst.isoformat()})
        save_state(state)
        notify_discord("✅ **【FX自動売買再開】** 緊急停止を解除し、通常稼働（NORMAL）に戻しました。", reply_to_channel=True)
        return

    news_reason, news_ok = check_breaking_news()
    cal_reason, cal_ok = check_upcoming_economic_event(now_utc)

    if not news_ok:
        fails["news"] = fails.get("news", 0) + 1
        if fails["news"] == 2:
            notify_discord("⚠️ **【監視エラー警告】** ニュース速報（Google News RSS）の取得に連続失敗しました。")
    else:
        fails["news"] = 0

    if not cal_ok:
        fails["calendar"] = fails.get("calendar", 0) + 1
        if fails["calendar"] == 2:
            notify_discord("⚠️ **【監視エラー警告】** 経済指標カレンダーの取得に連続失敗しました。")
    else:
        fails["calendar"] = 0

    danger_reason = news_reason or cal_reason
    if danger_reason:
        state.update({"status": "STOP", "reason": danger_reason, "updated_at": now_jst.isoformat()})
        save_state(state)
        if prev_status != "STOP":
            notify_discord(f"🚨 **【FX自動緊急停止】** `{danger_reason}` を検知したため、MT4へ全決済＆新規ロックを発信しました。", reply_to_channel=True)
    else:
        if prev_status == "STOP" and state.get("reason") != "Discord手動緊急停止":
            state.update({"status": "NORMAL", "reason": "警戒時間帯終了・自動復旧", "updated_at": now_jst.isoformat()})
            save_state(state)
            notify_discord("✅ **【FX自動復旧】** 重要指標・警戒時間帯が終了したため、通常稼働（NORMAL）へ自動復帰しました。", reply_to_channel=True)
        else:
            state["updated_at"] = now_jst.isoformat()
            save_state(state)

    if ask_status:
        notify_discord(format_status_report(state), reply_to_channel=True)

if __name__ == "__main__":
    main()
