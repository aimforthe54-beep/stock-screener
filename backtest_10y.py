import datetime
import io
import os
import subprocess
import sys
import time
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

BT_CONFIG = {
    "INITIAL_CAPITAL": 3_000_000,  # 初期資金 300万円
    "MAX_POSITIONS": 3,            # 最大同時保有数（1枠＝総資金の1/3）
    "HISTORY_PERIOD": "10y",       # バックテスト期間：10年
    "MAX_BUDGET": 1_000_000,
    "MIN_TURNOVER_20D": 500_000_000,
    "MAX_KAIRI_5MA": 5.0,
    "MAX_DAILY_GAIN": 3.5,
    "MIN_RR_LIMIT": 1.5,           # RR 1.5以上のみエントリー
    "MAX_HOLD_DAYS": 10,           # 10営業日以内に利確・損切りに届かなければ手仕舞い
    "TAX_RATE": 0.20315,           # 譲渡益課税 20.315%
    "CHUNK_SIZE": 500,
}

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL")
HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "w" * 3 + ".jpx.co.jp"

def get_prime_tickers() -> dict[str, str]:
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
        tickers = {}
        for _, row in df.iterrows():
            vals = [str(v).strip() for v in row.values]
            if any("プライム" in v for v in vals):
                for i, v in enumerate(vals):
                    if len(v) == 4 and v.isdigit():
                        tickers[f"{v}.T"] = vals[i + 1] if i + 1 < len(vals) else ""
                        break
        return tickers
    except Exception as e:
        print(f"[Error] 銘柄取得失敗: {e}")
        return {}

def extract_rsi_signals(code: str, name: str, df: pd.DataFrame) -> list[dict[str, Any]]:
    """10年分の全営業日から『75MA上向き×RSI42以下反転（RR1.5以上）』の全トレード候補を抽出"""
    if len(df) < 100:
        return []

    close = df["Close"]
    open_p = df["Open"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    ma5 = close.rolling(5).mean()
    ma25 = close.rolling(25).mean()
    ma75 = close.rolling(75).mean()
    turnover_20d = (close * vol).rolling(20).mean()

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

    signals = []
    dates = df.index
    n = len(df)

    # 80日目から最終日の10営業日前までスキャン
    for i in range(80, n - BT_CONFIG["MAX_HOLD_DAYS"] - 1):
        c_now = float(close.iloc[i])
        c_prev = float(close.iloc[i - 1])
        o_now = float(open_p.iloc[i])
        h_now = float(high.iloc[i])
        l_now = float(low.iloc[i])

        if c_now * 100 > BT_CONFIG["MAX_BUDGET"] or float(turnover_20d.iloc[i]) < BT_CONFIG["MIN_TURNOVER_20D"]:
            continue

        # 急騰＆高値掴み除外
        daily_gain = ((c_now - c_prev) / c_prev) * 100 if c_prev > 0 else 0.0
        m5 = float(ma5.iloc[i])
        kairi_5 = ((c_now - m5) / m5) * 100 if m5 > 0 else 99.0
        if daily_gain >= BT_CONFIG["MAX_DAILY_GAIN"] or kairi_5 >= BT_CONFIG["MAX_KAIRI_5MA"]:
            continue

        # 75MA上向き × RSI42以下反転 × 陽線/反発バー
        m25 = float(ma25.iloc[i])
        m75 = float(ma75.iloc[i])
        m75_prev = float(ma75.iloc[i - 1])
        r_now = float(rsi.iloc[i])
        r_prev = float(rsi.iloc[i - 1])
        is_rebound = (c_now > o_now) or ((c_now - l_now) > (h_now - c_now))

        if not (m75 > m75_prev and m25 > m75 and r_prev <= 42.0 and r_now > r_prev and c_now > o_now and is_rebound):
            continue

        # ATR連動指値 & テクニカル損切り & RR判定
        atr = float(atr14.iloc[i])
        limit_buy = min(max(c_now - atr * 0.35, c_now * 0.985), c_now * 0.994)
        tp = limit_buy * 1.03
        sl_support = float(recent_low_3d.iloc[i]) * 0.997
        sl = max(min(max(sl_support, limit_buy - atr * 1.2), limit_buy * 0.982), limit_buy * 0.945)

        rr = (tp - limit_buy) / (limit_buy - sl)
        if rr < BT_CONFIG["MIN_RR_LIMIT"]:
            continue

        # 翌営業日(i+1)に指値が刺さるか判定（安値が指値以下、かつ寄付が損切り割れでない）
        next_open = float(open_p.iloc[i + 1])
        next_low = float(low.iloc[i + 1])
        if next_low > limit_buy or next_open <= sl:
            continue

        actual_entry = min(next_open, limit_buy)  # ギャップダウン時は寄付約定でリアル再現
        entry_date = dates[i + 1]

        # 約定日(i+1)〜最大保有日数までの利確・損切り判定
        exit_price = None
        exit_date = None
        outcome = "TIME"

        for hold in range(0, BT_CONFIG["MAX_HOLD_DAYS"]):
            idx = i + 1 + hold
            d_open = float(open_p.iloc[idx])
            d_high = float(high.iloc[idx])
            d_low = float(low.iloc[idx])
            d_close = float(close.iloc[idx])

            # 当日約定の場合は寄付後の値動きで判定、翌日以降はギャップも考慮
            if hold > 0 and d_open <= sl:
                exit_price = d_open
                exit_date = dates[idx]
                outcome = "LOSS"
                break
            if hold > 0 and d_open >= tp:
                exit_price = d_open
                exit_date = dates[idx]
                outcome = "WIN"
                break
            if d_low <= sl:
                exit_price = sl
                exit_date = dates[idx]
                outcome = "LOSS"
                break
            if d_high >= tp:
                exit_price = tp
                exit_date = dates[idx]
                outcome = "WIN"
                break
            if hold == BT_CONFIG["MAX_HOLD_DAYS"] - 1:
                exit_price = d_close
                exit_date = dates[idx]
                outcome = "WIN" if exit_price > actual_entry else "LOSS"

        ret_pct = ((exit_price - actual_entry) / actual_entry) * 100
        signals.append({
            "code": code.replace(".T", ""),
            "name": name,
            "entry_date": entry_date,
            "exit_date": exit_date,
            "entry_price": actual_entry,
            "ret_pct": ret_pct,
            "outcome": outcome,
            "rr": rr,
        })

    return signals
def run_portfolio_simulation(all_signals: list[dict[str, Any]]) -> dict[str, Any]:
    """種銭300万円・最大3銘柄同時保有・100株単元制約ありのリアル複利シミュレーション"""
    if not all_signals:
        return {}

    # 約定日順（同日の場合はRRが高い順）に並べる
    sorted_sigs = sorted(all_signals, key=lambda x: (x["entry_date"], -x["rr"]))

    all_dates = sorted(
        list({s["entry_date"] for s in sorted_sigs} | {s["exit_date"] for s in sorted_sigs})
    )

    sigs_by_entry: dict[Any, list[dict[str, Any]]] = {}
    for s in sorted_sigs:
        sigs_by_entry.setdefault(s["entry_date"], []).append(s)

    cash = float(BT_CONFIG["INITIAL_CAPITAL"])
    max_pos = BT_CONFIG["MAX_POSITIONS"]
    tax_rate = BT_CONFIG["TAX_RATE"]

    active_positions: list[dict[str, Any]] = []
    executed_trades: list[dict[str, Any]] = []
    yearly_equity: dict[int, float] = {}
    yearly_profit_gross: dict[int, float] = {}

    peak_equity = cash
    max_dd_pct = 0.0

    for current_date in all_dates:
        yr = current_date.year

        # 1. 手仕舞い日に到達したポジションを決済
        remaining = []
        for pos in active_positions:
            if pos["exit_date"] <= current_date:
                gross_pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
                yearly_profit_gross[yr] = yearly_profit_gross.get(yr, 0.0) + gross_pnl
                cash += pos["invested"] + gross_pnl
                executed_trades.append({
                    **pos,
                    "gross_pnl": gross_pnl,
                })
            else:
                remaining.append(pos)
        active_positions = remaining

        # 2. 空き枠があれば新規エントリー（総資産の1/3を上限に100株単位で買付）
        total_equity = cash + sum(p["invested"] for p in active_positions)
        if len(active_positions) < max_pos and current_date in sigs_by_entry:
            for sig in sigs_by_entry[current_date]:
                if len(active_positions) >= max_pos:
                    break
                # 同一銘柄の重複保有は避ける
                if any(p["code"] == sig["code"] for p in active_positions):
                    continue

                slot_budget = total_equity / max_pos
                unit_cost = sig["entry_price"] * 100
                lots = int(min(slot_budget, cash) // unit_cost)
                if lots >= 1:
                    invested = lots * unit_cost
                    cash -= invested
                    active_positions.append({
                        **sig,
                        "lots": lots,
                        "invested": invested,
                    })

        # 3. ドローダウン＆年末資産の記録
        current_equity = cash + sum(p["invested"] for p in active_positions)
        if current_equity > peak_equity:
            peak_equity = current_equity
        dd = ((current_equity - peak_equity) / peak_equity) * 100
        if dd < max_dd_pct:
            max_dd_pct = dd
        yearly_equity[yr] = current_equity

    # 残存ポジションがあれば強制決済
    for pos in active_positions:
        yr = pos["exit_date"].year
        gross_pnl = pos["invested"] * (pos["ret_pct"] / 100.0)
        yearly_profit_gross[yr] = yearly_profit_gross.get(yr, 0.0) + gross_pnl
        cash += pos["invested"] + gross_pnl
        executed_trades.append({**pos, "gross_pnl": gross_pnl})
        yearly_equity[yr] = cash

    # 税引後の実質最終資産を概算（利益が出た年の利益に20.315%課税）
    total_tax = sum(max(0.0, pnl) * tax_rate for pnl in yearly_profit_gross.values())
    final_gross = cash
    final_net = cash - total_tax

    wins = [t for t in executed_trades if t["gross_pnl"] > 0]
    losses = [t for t in executed_trades if t["gross_pnl"] <= 0]
    win_rate = (len(wins) / len(executed_trades)) * 100 if executed_trades else 0.0
    avg_win = sum(t["ret_pct"] for t in wins) / len(wins) if wins else 0.0
    avg_loss = sum(t["ret_pct"] for t in losses) / len(losses) if losses else 0.0

    years_count = max(len(yearly_equity), 1)
    cagr_net = ((final_net / BT_CONFIG["INITIAL_CAPITAL"]) ** (1.0 / years_count) - 1.0) * 100

    return {
        "total_signals": len(all_signals),
        "executed_count": len(executed_trades),
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "final_gross": final_gross,
        "final_net": final_net,
        "total_tax": total_tax,
        "cagr_net": cagr_net,
        "max_dd_pct": max_dd_pct,
        "yearly_equity": yearly_equity,
        "yearly_profit_gross": yearly_profit_gross,
    }

def send_discord_text(text: str) -> None:
    if not WEBHOOK_URL:
        print(text)
        return
    requests.post(WEBHOOK_URL, json={"content": text[:1950]}, timeout=15)

def main() -> None:
    start_time = time.time()
    tickers = get_prime_tickers()
    if not tickers:
        print("銘柄リストが空のため終了します")
        return

    codes = list(tickers.keys())
    all_signals: list[dict[str, Any]] = []

    chunk_size = BT_CONFIG["CHUNK_SIZE"]
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        data = yf.download(
            chunk,
            period=BT_CONFIG["HISTORY_PERIOD"],
            group_by="ticker",
            threads=True,
            progress=False,
        )
        if data is None or data.empty:
            continue

        is_multi = isinstance(data.columns, pd.MultiIndex)
        for code in chunk:
            try:
                df = data[code].dropna() if is_multi else data.dropna()
                sigs = extract_rsi_signals(code, tickers[code], df)
                all_signals.extend(sigs)
            except Exception:
                continue

    res = run_portfolio_simulation(all_signals)
    elapsed = time.time() - start_time

    if not res:
        send_discord_text("バックテスト対象シグナルが0件でした。")
        return

    yr_lines = []
    for yr in sorted(res["yearly_equity"].keys()):
        eq = res["yearly_equity"][yr]
        pnl = res["yearly_profit_gross"].get(yr, 0.0)
        yr_lines.append(f"・{yr}年：年末資産 {eq/10000:,.1f}万円 (年間損益 {pnl/10000:+,.1f}万円)")

    report = (
        f"■ 【10年バックテスト結果】75MA上向き×RSI42以下反転（ATR指値 / RR {BT_CONFIG['MIN_RR_LIMIT']}以上）\n"
        f"※初期資金:300万円 / 最大3銘柄分散・100株単元複利 / 処理:{elapsed:.1f}秒\n\n"
        f"【総合パフォーマンス（10年間）】\n"
        f"・全シグナル数：{res['total_signals']:,}回 / 実約定数：{res['executed_count']:,}回\n"
        f"・勝率：{res['win_rate']:.1f}%（平均勝ち:{res['avg_win']:+.2f}% / 平均負け:{res['avg_loss']:+.2f}%）\n"
        f"・最大ドローダウン：{res['max_dd_pct']:.1f}%\n"
        f"・10年後資産（税引前）：**{res['final_gross']/10000:,.1f}万円**\n"
        f"・10年後資産（税引後）：**{res['final_net']/10000:,.1f}万円**（年率CAGR：{res['cagr_net']:+.1f}%）\n\n"
        f"【年別推移（税引前ベース）】\n" + "\n".join(yr_lines)
    )

    send_discord_text(report)

if __name__ == "__main__":
    main()
