import datetime
import io
import logging
import time
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

CONFIG = {
    "INITIAL_CAPITAL": 3_000_000,
    "MAX_SLOTS": 3,
    "MAX_BUDGET": 1_000_000,
    "MIN_TURNOVER_20D": 500_000_000,
    "MIN_VOL_SELLCLIMAX": 500_000,
    "MAX_KAIRI_5MA": 5.0,
    "MAX_DAILY_GAIN": 3.5,
    "MAX_DROP_30D_HIGH": -10.0,
    "MIN_RR_LIMIT": 1.35,
    "MIN_RR_DIRECT": 1.30,
    "MAX_GAP_UP_PCT": 1.5,
    "HOLD_DAYS": 10,
    "COST_RATE": 0.001,  # 往復スリッページ・コスト想定 0.1%
    "TAX_RATE": 0.20315,
}

HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"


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
    max_slots = CONFIG["MAX_SLOTS"]
    restrict_bb = False

    if (m == 12 and 23 <= d <= 25) or (m == 1 and 4 <= d <= 5):
        max_slots = min(max_slots, 2)
        restrict_bb = True
    elif m == 12 and 26 <= d <= 30:
        max_slots = min(max_slots, 1)
        restrict_bb = True
    elif (m == 4 and d >= 28) or (m == 5 and d <= 6) or (m == 8 and 11 <= d <= 16):
        max_slots = min(max_slots, 2)
        restrict_bb = True

    if is_major_sq_week(target_date):
        max_slots = min(max_slots, 2)
        restrict_bb = True

    if median_vol_ratio is not None and median_vol_ratio <= 0.75:
        max_slots = min(max_slots, 2)
        restrict_bb = True

    return {
        "is_restricted": restrict_bb,
        "max_slots": max_slots,
        "restrict_bb": restrict_bb,
    }
def get_prime_codes() -> list[str]:
    url = f"{JPX_BASE}/markets/statistics-equities/misc/01.html"
    res = requests.get(url, headers=HEADERS, timeout=25)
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
    df = pd.read_excel(io.BytesIO(xls_res.content))
    codes = []
    for _, row in df.iterrows():
        vals = [str(v).strip() for v in row.values]
        if any("プライム" in v for v in vals):
            for v in vals:
                if len(v) == 4 and v.isdigit():
                    codes.append(f"{v}.T")
                    break
    return codes


def generate_daily_signals(code: str, df_d: pd.DataFrame) -> tuple[list[dict[str, Any]], pd.Series]:
    if len(df_d) < 85:
        return [], pd.Series(dtype=float)

    c = df_d["Close"]
    o = df_d["Open"]
    h = df_d["High"]
    l = df_d["Low"]
    v = df_d["Volume"]

    vol_20d = v.rolling(20).mean()
    turnover_20d = (c * v).rolling(20).mean()
    vol_ratio = v / vol_20d.replace(0, np.nan)

    ma5 = c.rolling(5).mean()
    ma20 = c.rolling(20).mean()
    ma25 = c.rolling(25).mean()
    ma75 = c.rolling(75).mean()
    std20 = c.rolling(20).std()

    bb_upper = ma20 + std20 * 2
    bb_lower = ma20 - std20 * 2
    bb_width = (bb_upper - bb_lower) / ma20.replace(0, np.nan)
    bb_q30 = bb_width.rolling(60).quantile(0.30)

    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    low_3d = l.rolling(3).min()
    high_30d = h.rolling(30).max()
    vol_spike_3d = v.rolling(3).max() / vol_20d.replace(0, np.nan)

    signals = []
    dates = df_d.index
    for i in range(80, len(df_d) - 1):
        cl = float(c.iloc[i])
        if cl <= 0 or cl * 100 > CONFIG["MAX_BUDGET"] or float(turnover_20d.iloc[i]) < CONFIG["MIN_TURNOVER_20D"]:
            continue

        op = float(o.iloc[i])
        hi = float(h.iloc[i])
        lo = float(l.iloc[i])
        prev_cl = float(c.iloc[i - 1])
        vr = float(vol_ratio.iloc[i]) if pd.notna(vol_ratio.iloc[i]) else 0.0
        atr = float(atr14.iloc[i])
        l3 = float(low_3d.iloc[i])
        ma25_now = float(ma25.iloc[i])
        ma75_now = float(ma75.iloc[i])
        kairi_25 = ((cl - ma25_now) / ma25_now) * 100
        ma25_slope = ((ma25_now - float(ma25.iloc[i - 1])) / float(ma25.iloc[i - 1])) * 100
        is_rebound = (cl > op) or ((cl - lo) > (hi - cl))
        sig_date = dates[i].date()
        next_date = dates[i + 1].date()

        # 1. ディープセリクラ
        rpo = (
            cl < float(ma5.iloc[i]) < ma25_now < ma75_now
            and float(ma5.iloc[i]) < float(ma5.iloc[i - 1])
            and ma25_now < float(ma25.iloc[i - 1])
            and ma75_now < float(ma75.iloc[i - 1])
        )
        if (
            float(vol_20d.iloc[i]) >= CONFIG["MIN_VOL_SELLCLIMAX"]
            and rpo and lo <= float(bb_lower.iloc[i])
            and float(vol_spike_3d.iloc[i]) >= 1.8 and is_rebound
            and ma25_slope <= -0.5 and kairi_25 <= -15.0
        ):
            sl = min(max(l3 * 0.997, cl * 0.92), cl * 0.95)
            signals.append({
                "sig_date": sig_date, "entry_date": next_date, "code": code,
                "strat": "dsc", "mode": "direct", "prev_close": cl,
                "entry": cl, "max_open": cl * 1.015, "tp": cl * 1.07, "sl": sl,
                "sort": kairi_25,
            })
            continue

        kairi_5 = ((cl - float(ma5.iloc[i])) / float(ma5.iloc[i])) * 100
        daily_gain = ((cl - prev_cl) / prev_cl) * 100
        if kairi_5 >= CONFIG["MAX_KAIRI_5MA"] or daily_gain >= CONFIG["MAX_DAILY_GAIN"]:
            continue

        limit_buy = min(max(cl - atr * 0.35, cl * 0.985), cl * 0.994)
        sl_support = l3 * 0.997
        sl_limit = max(min(max(sl_support, limit_buy - atr * 1.2), limit_buy * 0.982), limit_buy * 0.945)
        sl_direct = max(min(max(sl_support, cl - atr * 1.5), cl * 0.982), cl * 0.94)

        # 2. 新MA25押し目
        had_gc = (float(ma5.iloc[i]) > ma25_now) and any(
            float(ma5.iloc[i - d]) <= float(ma25.iloc[i - d]) for d in range(1, 13)
        )
        bar_rng = hi - lo
        strong_bull = (cl > op) and (((cl - lo) / bar_rng) >= 0.60 if bar_rng > 0 else False)
        slope_5d = ((ma25_now - float(ma25.iloc[i - 5])) / float(ma25.iloc[i - 5])) * 100
        if (
            had_gc and float(macd.iloc[i]) > 0 and float(macd.iloc[i]) >= float(macd.iloc[i - 1])
            and lo < ma25_now and cl >= ma25_now and strong_bull and is_rebound
            and slope_5d >= -0.1 and ma25_now > ma75_now
        ):
            tp = limit_buy * 1.03
            if (tp - limit_buy) / max(limit_buy - sl_limit, 0.01) >= CONFIG["MIN_RR_LIMIT"]:
                signals.append({
                    "sig_date": sig_date, "entry_date": next_date, "code": code,
                    "strat": "ma25", "mode": "limit", "prev_close": cl,
                    "entry": limit_buy, "max_open": cl * 1.015, "tp": tp, "sl": sl_limit,
                    "sort": -vr,
                })
                continue

        # 3. RSI押し目
        drop_30d = ((cl - float(high_30d.iloc[i])) / float(high_30d.iloc[i])) * 100
        if (
            ma75_now > float(ma75.iloc[i - 1]) and ma25_now > ma75_now
            and float(rsi.iloc[i - 1]) <= 42.0 and float(rsi.iloc[i]) > float(rsi.iloc[i - 1])
            and drop_30d >= CONFIG["MAX_DROP_30D_HIGH"] and cl > op and is_rebound
        ):
            tp = cl * 1.03
            if (tp - cl) / max(cl - sl_direct, 0.01) >= CONFIG["MIN_RR_DIRECT"]:
                signals.append({
                    "sig_date": sig_date, "entry_date": next_date, "code": code,
                    "strat": "rsi", "mode": "direct", "prev_close": cl,
                    "entry": cl, "max_open": cl * 1.015, "tp": tp, "sl": sl_direct,
                    "sort": -vr,
                })
                continue

        # 4. BBスクイーズ
        if (
            pd.notna(bb_q30.iloc[i]) and float(bb_width.iloc[i]) <= float(bb_q30.iloc[i])
            and float(macd.iloc[i]) > float(macd_sig.iloc[i]) and float(macd.iloc[i]) > float(macd.iloc[i - 1])
            and 45.0 <= float(rsi.iloc[i]) <= 65.0 and ma25_now >= float(ma25.iloc[i - 1]) * 0.998
            and cl > float(ma20.iloc[i]) and vr >= 1.2 and cl > op
        ):
            tp = limit_buy * 1.03
            if (tp - limit_buy) / max(limit_buy - sl_limit, 0.01) >= CONFIG["MIN_RR_LIMIT"]:
                signals.append({
                    "sig_date": sig_date, "entry_date": next_date, "code": code,
                    "strat": "bb", "mode": "limit", "prev_close": cl,
                    "entry": limit_buy, "max_open": cl * 1.015, "tp": tp, "sl": sl_limit,
                    "sort": -vr,
                })

    return signals, vol_ratio.iloc[80:]
def simulate_portfolio(
    signals_by_date: dict[datetime.date, list[dict[str, Any]]],
    hourly_map: dict[str, pd.DataFrame],
    all_dates: list[datetime.date],
    median_vr_map: dict[datetime.date, float],
    use_regime_filter: bool = False,
) -> dict[str, Any]:
    cash = float(CONFIG["INITIAL_CAPITAL"])
    positions: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    equity_curve: list[float] = []
    skipped_regime = 0

    for idx, cur_date in enumerate(all_dates):
        # 1. 保有中ポジションの1時間足エグジット判定
        still_open = []
        for pos in positions:
            df_h = hourly_map.get(pos["code"])
            day_bars = df_h[df_h.index.date == cur_date] if df_h is not None else pd.DataFrame()
            exited = False

            if not day_bars.empty:
                for _, bar in day_bars.iterrows():
                    op, hi, lo, cl = float(bar["Open"]), float(bar["High"]), float(bar["Low"]), float(bar["Close"])
                    if op <= pos["sl"]:
                        exit_p = op
                        exited = True
                    elif op >= pos["tp"]:
                        exit_p = op
                        exited = True
                    elif lo <= pos["sl"]:
                        exit_p = pos["sl"]
                        exited = True
                    elif hi >= pos["tp"]:
                        exit_p = pos["tp"]
                        exited = True
                    if exited:
                        break

                if not exited and (idx - pos["entry_idx"]) >= CONFIG["HOLD_DAYS"]:
                    exit_p = float(day_bars["Close"].iloc[-1])
                    exited = True

            if exited:
                gross_pnl = (exit_p - pos["fill_price"]) * pos["shares"]
                cost = (pos["fill_price"] + exit_p) * pos["shares"] * CONFIG["COST_RATE"]
                net_pnl = gross_pnl - cost
                cash += pos["fill_price"] * pos["shares"] + net_pnl
                ret_pct = ((exit_p - pos["fill_price"]) / pos["fill_price"] - CONFIG["COST_RATE"] * 2) * 100
                trades.append({
                    "strat": pos["strat"], "pnl": net_pnl, "ret_pct": ret_pct, "exit_date": cur_date
                })
            else:
                still_open.append(pos)
        positions = still_open

        # 2. 新規エントリー判定（前日シグナル分）
        cands = sorted(signals_by_date.get(cur_date, []), key=lambda x: x["sort"])
        prev_date = all_dates[idx - 1] if idx > 0 else cur_date
        regime = (
            get_backtest_regime(cur_date, median_vr_map.get(prev_date))
            if use_regime_filter
            else {"max_slots": CONFIG["MAX_SLOTS"], "restrict_bb": False}
        )
        max_slots = regime["max_slots"]

        for sig in cands:
            if len(positions) >= max_slots:
                break
            if any(p["code"] == sig["code"] for p in positions):
                continue
            if regime["restrict_bb"] and sig["strat"] == "bb":
                skipped_regime += 1
                continue

            df_h = hourly_map.get(sig["code"])
            day_bars = df_h[df_h.index.date == cur_date] if df_h is not None else pd.DataFrame()
            if day_bars.empty:
                continue

            first_open = float(day_bars["Open"].iloc[0])
            fill_price = None

            if sig["mode"] == "direct":
                if first_open <= sig["max_open"]:
                    fill_price = first_open
            else:
                if first_open <= sig["entry"]:
                    fill_price = first_open
                elif float(day_bars["Low"].min()) <= sig["entry"]:
                    fill_price = sig["entry"]

            if fill_price is None or fill_price <= 0:
                continue

            shares = int(min(CONFIG["MAX_BUDGET"], cash) // (fill_price * 100)) * 100
            if shares < 100:
                continue

            cash -= fill_price * shares
            positions.append({
                "code": sig["code"], "strat": sig["strat"], "fill_price": fill_price,
                "shares": shares, "tp": sig["tp"], "sl": sig["sl"], "entry_idx": idx,
            })

        # 評価額記録
        mtm = cash
        for pos in positions:
            df_h = hourly_map.get(pos["code"])
            day_bars = df_h[df_h.index.date == cur_date] if df_h is not None else pd.DataFrame()
            last_p = float(day_bars["Close"].iloc[-1]) if not day_bars.empty else pos["fill_price"]
            mtm += last_p * pos["shares"]
        equity_curve.append(mtm)

    eq = pd.Series(equity_curve)
    dd = ((eq - eq.cummax()) / eq.cummax()) * 100
    wins = [t["ret_pct"] for t in trades if t["pnl"] > 0]
    losses = [t["ret_pct"] for t in trades if t["pnl"] <= 0]
    gross_win = sum(t["pnl"] for t in trades if t["pnl"] > 0)
    gross_loss = abs(sum(t["pnl"] for t in trades if t["pnl"] <= 0))
    pf = gross_win / gross_loss if gross_loss > 0 else 99.9
    final_pre = equity_curve[-1] if equity_curve else CONFIG["INITIAL_CAPITAL"]
    total_profit = final_pre - CONFIG["INITIAL_CAPITAL"]
    final_post = CONFIG["INITIAL_CAPITAL"] + (total_profit * (1 - CONFIG["TAX_RATE"]) if total_profit > 0 else total_profit)

    return {
        "trades": trades,
        "count": len(trades),
        "skipped_regime": skipped_regime,
        "win_rate": (len(wins) / len(trades) * 100) if trades else 0.0,
        "avg_win": np.mean(wins) if wins else 0.0,
        "avg_loss": np.mean(losses) if losses else 0.0,
        "pf": pf,
        "mdd": float(dd.min()) if not dd.empty else 0.0,
        "final_pre": final_pre,
        "final_post": final_post,
    }
def print_report(title: str, res: dict[str, Any]) -> None:
    print("=" * 72)
    print(f"■ {title}")
    print("=" * 72)
    print(f"・実約定数：{res['count']}回（制限モード除外BB：{res['skipped_regime']}件）")
    print(f"・全体勝率：{res['win_rate']:.1f}%（平均勝ち:{res['avg_win']:+.2f}% / 平均負け:{res['avg_loss']:+.2f}% / PF:{res['pf']:.2f}）")
    print(f"・最大ドローダウン：{res['mdd']:.1f}%")
    print(f"・最終資産（税引前）：{res['final_pre']/10000:.1f}万円")
    print(f"・最終資産（税引後）：{res['final_post']/10000:.1f}万円")

    df_t = pd.DataFrame(res["trades"])
    if not df_t.empty:
        print("\n【戦略別パフォーマンス内訳】")
        names = {"dsc": "ディープセリクラ", "ma25": "新MA25押し目", "rsi": "RSI押し目", "bb": "BBスクイーズ"}
        for k, label in names.items():
            sub = df_t[df_t["strat"] == k]
            if len(sub) > 0:
                wr = (sub["pnl"] > 0).mean() * 100
                pnl_man = sub["pnl"].sum() / 10000
                print(f"  - {label:<12}：約定 {len(sub):3d}回 / 勝率 {wr:5.1f}% / 損益 {pnl_man:+7.1f}万円")
    print("")


def main() -> None:
    t0 = time.time()
    codes = get_prime_codes()
    print(f"プライム銘柄取得: {len(codes)}社 -> 日足取得中...")

    signals_by_date: dict[datetime.date, list[dict[str, Any]]] = {}
    vr_by_date: dict[datetime.date, list[float]] = {}
    candidate_codes: set[str] = set()

    for i in range(0, len(codes), 400):
        chunk = codes[i : i + 400]
        data_d = yf.download(chunk, period="730d", interval="1d", group_by="ticker", threads=True, progress=False)
        for code in chunk:
            try:
                df_d = data_d[code].dropna() if isinstance(data_d.columns, pd.MultiIndex) else data_d.dropna()
                sigs, vr_s = generate_daily_signals(code, df_d)
                for s in sigs:
                    signals_by_date.setdefault(s["entry_date"], []).append(s)
                    candidate_codes.add(code)
                for dt, val in vr_s.items():
                    if pd.notna(val):
                        vr_by_date.setdefault(dt.date(), []).append(float(val))
            except Exception:
                continue

    median_vr_map = {dt: float(np.median(vals)) for dt, vals in vr_by_date.items() if vals}
    cand_list = sorted(candidate_codes)
    print(f"シグナル発生銘柄: {len(cand_list)}社 -> 1時間足（730日）取得中...")

    hourly_map: dict[str, pd.DataFrame] = {}
    all_dates_set: set[datetime.date] = set()

    for i in range(0, len(cand_list), 200):
        chunk = cand_list[i : i + 200]
        data_h = yf.download(chunk, period="730d", interval="1h", group_by="ticker", threads=True, progress=False)
        for code in chunk:
            try:
                df_h = data_h[code].dropna() if isinstance(data_h.columns, pd.MultiIndex) else data_h.dropna()
                if not df_h.empty:
                    if df_h.index.tz is not None:
                        df_h.index = df_h.index.tz_convert("Asia/Tokyo")
                    hourly_map[code] = df_h
                    all_dates_set.update(df_h.index.date)
            except Exception:
                continue

    all_dates = sorted(all_dates_set)
    res_base = simulate_portfolio(signals_by_date, hourly_map, all_dates, median_vr_map, use_regime_filter=False)
    res_regime = simulate_portfolio(signals_by_date, hourly_map, all_dates, median_vr_map, use_regime_filter=True)

    print_report("① 現行（制限なし・最大3枠）", res_base)
    print_report("② 取引制限モード追加（薄商い・SQ・出来高細り時：枠縮小＋BB停止）", res_regime)
    print(f"完了時間: {time.time() - t0:.1f}秒")


if __name__ == "__main__":
    main()
