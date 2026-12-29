# ==============================================================================
# fx_auto_guard.py [Part 1 / 2]
# FX自動緊急停止ガード（重要経済指標・Discordコマンド・長文誤反応防止対応）
# ==============================================================================
import datetime
import json
import os
import requests

STATE_FILE = "fx_emergency.json"
JST = datetime.timezone(datetime.timedelta(hours=9))
WEBHOOK_URL = os.environ.get("DISCORD_FX_GUARD_WEBHOOK_URL", "").strip()
BOT_TOKEN = os.environ.get("DISCORD_BOT_TOKEN", "").strip()
FX_CHANNEL_ID = os.environ.get("DISCORD_FX_GUARD_CHANNEL_ID", "").strip()

HIGH_IMPACT_EVENTS = (
    "Non-Farm", "Nonfarm", "NFP", "CPI", "Consumer Price Index",
    "FOMC", "Interest Rate Decision", "BOJ", "Bank of Japan",
)

def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                data.setdefault("fail_counts", {"calendar": 0})
                return data
        except Exception:
            pass
    return {
        "status": "NORMAL",
        "reason": "",
        "updated_at": "",
        "last_msg_id": None,
        "fail_counts": {"calendar": 0},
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
            r = requests.post(
                url,
                headers={"Authorization": f"Bot {BOT_TOKEN}", "Content-Type": "application/json"},
                json={"content": text},
                timeout=15,
            )
            r.raise_for_status()
        except Exception as e:
            print(f"[Warn] Bot送信失敗: {e}")

def check_discord_commands(state: dict) -> tuple[str | None, bool]:
    if not BOT_TOKEN or not FX_CHANNEL_ID:
        return None, False
    try:
        host = "discord" + ".com"
        url = f"https://{host}/api/v10/channels/{FX_CHANNEL_ID}/messages?limit=15"
        res = requests.get(url, headers={"Authorization": f"Bot {BOT_TOKEN}"}, timeout=15)
        res.raise_for_status()
        msgs = list(reversed(res.json()))
        last_id = state.get("last_msg_id")

        msg_ids = [str(m.get("id", "")) for m in msgs]
        started = (last_id is None) or (str(last_id) not in msg_ids)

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
            # 20文字以上の長文（マニュアルやメモ等）はコマンド誤爆防止のため無視する
            if len(txt) >= 20:
                state["last_msg_id"] = mid
                continue
            low = txt.lower()
            if any(w in txt for w in ("緊急停止", "全決済", "ストップ", "STOP")):
                decision = "MANUAL_STOP"
            elif any(w in txt for w in ("再開", "解除", "NORMAL")):
                decision = "MANUAL_RESUME"
            elif any(w in low for w in ("確認", "稼働状況", "状況", "状態", "status", "?")):
                ask_status = True
            state["last_msg_id"] = mid
        return decision, ask_status
    except Exception as e:
        print(f"[Warn] Discord読み取りエラー: {e}")
        return None, False

# ==============================================================================
# fx_auto_guard.py [Part 2 / 2]
# 重要経済指標チェック・ステータス表示・メイン処理
# ==============================================================================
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
        return f"🟢 **【FX自動売買ガード：稼働中（NORMAL）】**\n・直近の理由: {reason}\n・最終確認: `{updated}`"
    return f"🚨 **【FX自動売買ガード：停止中（STOP）】**\n・停止理由: {reason}\n・最終確認: `{updated}`"

def main() -> None:
    now_jst = datetime.datetime.now(JST)
    now_utc = now_jst.astimezone(datetime.timezone.utc)
    state = load_state()
    prev_status = state.get("status", "NORMAL")
    fails = state.setdefault("fail_counts", {"calendar": 0})

    manual, ask_status = check_discord_commands(state)

    if manual == "MANUAL_STOP":
        state.update({"status": "STOP", "reason": "Discord手動緊急停止", "updated_at": now_jst.isoformat()})
        save_state(state)
        notify_discord("🚨 **【FX緊急停止発動】** Discordコマンドにより全ポジション決済＆新規停止を指示しました。")
        return
    if manual == "MANUAL_RESUME":
        state.update({"status": "NORMAL", "reason": "Discord手動再開", "updated_at": now_jst.isoformat()})
        save_state(state)
        notify_discord("✅ **【FX自動売買再開】** 緊急停止を解除し、通常稼働（NORMAL）に戻しました。")
        return

    cal_reason, cal_ok = check_upcoming_economic_event(now_utc)
    if not cal_ok:
        fails["calendar"] = fails.get("calendar", 0) + 1
        if fails["calendar"] == 2:
            notify_discord("⚠️ **【監視エラー警告】** 経済指標カレンダーの取得に連続失敗しました。")
    else:
        fails["calendar"] = 0

    if cal_reason:
        state.update({"status": "STOP", "reason": cal_reason, "updated_at": now_jst.isoformat()})
        save_state(state)
        if prev_status != "STOP":
            notify_discord(f"🚨 **【FX自動緊急停止】** `{cal_reason}` の時間帯に入ったため、MT4へ新規ロックを発信しました。")
    else:
        if prev_status == "STOP" and state.get("reason") != "Discord手動緊急停止":
            state.update({"status": "NORMAL", "reason": "警戒時間帯終了・自動復旧", "updated_at": now_jst.isoformat()})
            save_state(state)
            notify_discord("✅ **【FX自動復旧】** 重要指標の警戒時間帯が終了したため、通常稼働（NORMAL）へ自動復帰しました。")
        else:
            state["updated_at"] = now_jst.isoformat()
            save_state(state)

    if ask_status:
        notify_discord(format_status_report(state))

if __name__ == "__main__":
    main()
