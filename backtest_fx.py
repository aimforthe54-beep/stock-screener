# ==============================================================================
# backtest_fx_v18_taper_monthly.py [Part 1 / 3]
# FX V18（段階逓減ステップ・原資50万スタート）月別成績・資産・DD詳細一覧
# ==============================================================================
import logging
import math
import os
import subprocess
import sys
from typing import Any

for pkg in ("matplotlib",):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import requests
import yfinance as yf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

CFG = {
    "INITIAL_CAPITAL": 500_000,
    "MAX_FIRST_LOT": 0.50,
    "PERIOD_1H": "730d",
    "INTERVAL_1H": "1h",
    "BB_PERIOD": 21,
    "BB_STD": 3.0,
    "REENTRY_BARS": 4,
    "SPACE_PIPS": 85.0,
    "SL_PIPS": 250.0,
    "TP1_PIPS": 60.0,
    "MAX_USD": 1,
    "MAX_JPY": 2,
    "MAX_ADX": 28.0,
}

WEBHOOK_URL = os.environ.get("DISCORD_FX_WEBHOOK_URL", "").strip()

FX_PAIRS: dict[str, tuple[str, float, float, float, str]] = {
    "USDJPY=X": ("USD/JPY", 0.5, 0.01,   10.0, "JPY_CROSS"),
    "EURUSD=X": ("EUR/USD", 0.5, 0.0001, 15.0, "USD_STRAIGHT"),
    "GBPUSD=X": ("GBP/USD", 0.8, 0.0001, 15.0, "USD_STRAIGHT"),
    "EURJPY=X": ("EUR/JPY", 0.8, 0.01,   10.0, "JPY_CROSS"),
    "AUDJPY=X": ("AUD/JPY", 1.0, 0.01,   10.0, "JPY_CROSS"),
}

def calc_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    up_move, dn_move = h.diff(), -l.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    atr_s = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr_s
    minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr_s
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1.0 / period, adjust=False).mean()

def fetch_aligned_data() -> tuple[pd.DatetimeIndex, dict[str, pd.DataFrame]]:
    raw_map: dict[str, pd.DataFrame] = {}
    all_times: set[pd.Timestamp] = set()
    for tk in FX_PAIRS:
        raw = yf.download(tk, period=CFG["PERIOD_1H"], interval=CFG["INTERVAL_1H"], progress=False)
        if raw is None or raw.empty:
            continue
        df = raw.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0 if "Close" in df.columns.get_level_values(0) else -1)
        df = df.loc[:, ~df.columns.duplicated()].dropna(subset=["Open", "High", "Low", "Close"])
        if len(df) < 150:
            continue
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Tokyo") if df.index.tz is None else df.index.tz_convert("Asia/Tokyo")
        c, h, l = df["Close"], df["High"], df["Low"]
        ma21 = c.rolling(CFG["BB_PERIOD"]).mean()
        std21 = c.rolling(CFG["BB_PERIOD"]).std(ddof=0)
        df["BB3_UP"] = ma21 + std21 * CFG["BB_STD"]
        df["BB3_LO"] = ma21 - std21 * CFG["BB_STD"]
        df["MACD"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        df["ADX_4H"] = calc_adx(df, period=56)
        raw_map[tk] = df
        all_times.update(df.index)
    timeline = pd.DatetimeIndex(sorted(all_times))
    return timeline, {tk: df.reindex(timeline) for tk, df in raw_map.items()}
# ==============================================================================
# backtest_fx_v18_taper_monthly.py [Part 2 / 3]
# 段階逓減ステップ（30→50→100→200万）シミュレーション＆月次トラッキング
# ==============================================================================
def get_taper_mult(equity: float) -> float:
    max_m = CFG["MAX_FIRST_LOT"] / 0.01
    if equity < 900_000:
        m = math.floor(equity / 300_000.0)
    elif equity < 2_400_000:
        m = 3 + math.floor((equity - 900_000.0) / 500_000.0)
    elif equity < 5_400_000:
        m = 6 + math.floor((equity - 2_400_000.0) / 1_000_000.0)
    else:
        m = 9 + math.floor((equity - 5_400_000.0) / 2_000_000.0)
    return min(max_m, max(1.0, float(m)))

def run_taper_monthly(timeline: pd.DatetimeIndex, aligned: dict[str, pd.DataFrame]) -> dict[str, Any]:
    equity = float(CFG["INITIAL_CAPITAL"])
    peak_eq = equity
    max_dd_closed = 0.0
    max_dd_float = 0.0
    scale_ratio = CFG["SPACE_PIPS"] / 50.0
    nanpin_profit_yen = 1000.0 * scale_ratio
    mini_profit_yen = 100.0 * scale_ratio

    states: dict[str, dict[str, dict[str, Any]]] = {
        tk: {"BUY": {"pos": [], "last_exit": -999, "mult": 1.0}, "SELL": {"pos": [], "last_exit": -999, "mult": 1.0}}
        for tk in aligned
    }
    trades: list[dict[str, Any]] = []
    monthly_rec: dict[str, dict[str, float]] = {}

    for i, ts in enumerate(timeline):
        if i < 120:
            continue
        ym = ts.strftime("%Y-%m")
        m_rec = monthly_rec.setdefault(ym, {"closed_dd": 0.0, "float_dd": 0.0, "lot": 0.01, "dd_eq": equity})

        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]) or pd.isna(row["BB3_UP"]):
                continue
            _, spread_pips, pip_size, yen_per_pip_001, _ = FX_PAIRS[tk]
            spread_px = spread_pips * pip_size
            space_px = CFG["SPACE_PIPS"] * pip_size
            o_px, h_px, l_px = row["Open"], row["High"], row["Low"]

            for side in ("BUY", "SELL"):
                st = states[tk][side]
                pos: list[tuple[float, float]] = st["pos"]
                if not pos:
                    continue
                mult = st["mult"]
                tot_lots = sum(l for _, l in pos)
                cnt = len(pos)

                if side == "BUY":
                    pnl_w = sum(((l_px - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                    pnl_b = sum(((h_px - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                else:
                    pnl_w = sum((ep - (h_px + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in pos)
                    pnl_b = sum((ep - (l_px + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in pos)

                max_loss_base = -(CFG["SL_PIPS"] * tot_lots * yen_per_pip_001)
                if pnl_w <= max_loss_base:
                    real_pnl = max_loss_base * mult
                    equity += real_pnl
                    peak_eq = max(peak_eq, equity)
                    c_dd = ((equity - peak_eq) / peak_eq) * 100.0
                    max_dd_closed = min(max_dd_closed, c_dd)
                    m_rec["closed_dd"] = min(m_rec["closed_dd"], c_dd)
                    trades.append({"exit_time": ts, "pnl": real_pnl, "reason": "SL"})
                    st["pos"], st["last_exit"] = [], i
                    continue

                target_base = (CFG["TP1_PIPS"] * tot_lots * yen_per_pip_001) if cnt == 1 else ((nanpin_profit_yen if cnt < 6 else mini_profit_yen) * cnt)
                if pnl_b >= target_base:
                    real_pnl = target_base * mult
                    equity += real_pnl
                    peak_eq = max(peak_eq, equity)
                    c_dd = ((equity - peak_eq) / peak_eq) * 100.0
                    max_dd_closed = min(max_dd_closed, c_dd)
                    m_rec["closed_dd"] = min(m_rec["closed_dd"], c_dd)
                    trades.append({"exit_time": ts, "pnl": real_pnl, "reason": "TP"})
                    st["pos"], st["last_exit"] = [], i
                    continue

                if cnt < 8:
                    if side == "BUY" and l_px <= min(ep for ep, _ in pos) - space_px:
                        pos.append((min(o_px, min(ep for ep, _ in pos) - space_px) + spread_px, round(pos[-1][1] * 2.0, 2)))
                    elif side == "SELL" and h_px >= max(ep for ep, _ in pos) + space_px:
                        pos.append((max(o_px, max(ep for ep, _ in pos) + space_px) - spread_px, round(pos[-1][1] * 2.0, 2)))

        floating_worst = 0.0
        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]):
                continue
            _, spread_pips, pip_size, yen_per_pip_001, _ = FX_PAIRS[tk]
            spread_px = spread_pips * pip_size
            for side in ("BUY", "SELL"):
                st = states[tk][side]
                if not st["pos"]:
                    continue
                mult = st["mult"]
                if side == "BUY":
                    floating_worst += sum(((row["Low"] - spread_px) - ep) / pip_size * yen_per_pip_001 * l for ep, l in st["pos"]) * mult
                else:
                    floating_worst += sum((ep - (row["High"] + spread_px)) / pip_size * yen_per_pip_001 * l for ep, l in st["pos"]) * mult

        float_dd = (((equity + floating_worst) - peak_eq) / peak_eq) * 100.0
        max_dd_float = min(max_dd_float, float_dd)
        if float_dd < m_rec["float_dd"]:
            m_rec["float_dd"] = float_dd
            m_rec["dd_eq"] = equity

        for tk, df in aligned.items():
            row = df.iloc[i]
            if pd.isna(row["Close"]) or pd.isna(row["BB3_UP"]):
                continue
            if not pd.isna(row["ADX_4H"]) and row["ADX_4H"] >= CFG["MAX_ADX"]:
                continue
            _, spread_pips, pip_size, _, grp = FX_PAIRS[tk]
            if not (states[tk]["BUY"]["pos"] or states[tk]["SELL"]["pos"]):
                grp_cnt = sum(1 for k in states if FX_PAIRS[k][4] == grp and (states[k]["BUY"]["pos"] or states[k]["SELL"]["pos"]))
                if (grp == "USD_STRAIGHT" and grp_cnt >= CFG["MAX_USD"]) or (grp == "JPY_CROSS" and grp_cnt >= CFG["MAX_JPY"]):
                    continue
            spread_px = spread_pips * pip_size
            cur_mult = get_taper_mult(equity)
            m_rec["lot"] = cur_mult * 0.01
            macds = df["MACD"].values
            for side in ("BUY", "SELL"):
                st = states[tk][side]
                if st["pos"] or (i - st["last_exit"] <= CFG["REENTRY_BARS"]):
                    continue
                if side == "BUY" and row["Low"] < row["BB3_LO"]:
                    if sum(1 for a in range(1, 9) if i - a >= 0 and macds[i - a] < 0) < 8:
                        st["mult"] = cur_mult
                        st["pos"].append((min(row["Open"], row["BB3_LO"]) + spread_px, 1.0))
                elif side == "SELL" and row["High"] > row["BB3_UP"]:
                    if sum(1 for a in range(1, 9) if i - a >= 0 and macds[i - a] > 0) < 8:
                        st["mult"] = cur_mult
                        st["pos"].append((max(row["Open"], row["BB3_UP"]) - spread_px, 1.0))

    wins = [t["pnl"] for t in trades if t["pnl"] > 0]
    losses = [t["pnl"] for t in trades if t["pnl"] <= 0]
    pf = (sum(wins) / abs(sum(losses))) if losses else 99.9
    sl_cnt = sum(1 for t in trades if t["reason"] == "SL")
    return {
        "cnt": len(trades), "wr": (len(wins) / len(trades) * 100.0) if trades else 0.0,
        "pf": pf, "sl": sl_cnt, "mdd": max_dd_float, "mdd_closed": max_dd_closed,
        "final": equity, "trades": trades, "monthly_rec": monthly_rec,
    }
# ==============================================================================
# backtest_fx_v18_taper_monthly.py [Part 3 / 3]
# 月別成績表（取引・勝利・稼働lot・利益・残高・確定DD・瞬間DD）出力
# ==============================================================================
def build_monthly_table(res: dict[str, Any], initial_cap: float) -> list[str]:
    df_t = pd.DataFrame(res["trades"])
    df_t["ym"] = df_t["exit_time"].dt.strftime("%Y-%m")
    df_t["is_win"] = df_t["pnl"] > 0
    m_rec = res["monthly_rec"]

    all_yms = sorted(set(df_t["ym"].unique()) | set(m_rec.keys()))
    lines = [
        "=" * 94,
        f"{'年月':<8} | {'取引':>4} | {'勝利':>4} | {'lot':>4} | {'月間利益額':>11} | {'月末残高':>11} | {'確定DD':>7} | {'瞬間DD':>7}",
        "-" * 94,
    ]
    cum_eq = initial_cap
    for ym in all_yms:
        grp = df_t[df_t["ym"] == ym]
        cnt = int(len(grp))
        wins = int(grp["is_win"].sum()) if cnt > 0 else 0
        m_pnl = float(grp["pnl"].sum()) if cnt > 0 else 0.0
        cum_eq += m_pnl
        rec = m_rec.get(ym, {})
        lot_v = rec.get("lot", 0.01)
        c_dd = rec.get("closed_dd", 0.0)
        f_dd = rec.get("float_dd", 0.0)
        lines.append(
            f"{ym:<8} | {cnt:>3}回 | {wins:>3}勝 | {lot_v:>4.2f} | {m_pnl:>+10,.0f}円 | {cum_eq:>10,.0f}円 | {c_dd:>6.1f}% | {f_dd:>6.1f}%"
        )
    lines.append("=" * 94)
    return lines

def main() -> None:
    print("FX V18（段階逓減ステップ・原資50万スタート）月別詳細を集計中...")
    timeline, aligned = fetch_aligned_data()
    if len(timeline) == 0:
        return

    res = run_taper_monthly(timeline, aligned)
    header = [
        "📊 **FX V18 段階逓減ステップ 月別成績＆DD詳細（原資50万スタート｜730日）**",
        f"・**全体成績**：{res['cnt']}回 | 勝率 **{res['wr']:.1f}%** (SL {res['sl']}回) | "
        f"PF **{res['pf']:.2f}** | 確定最大DD **`{res['mdd_closed']:.1f}%`** (瞬間最大DD **`{res['mdd']:.1f}%`**) | 最終 **{res['final']/10000:,.1f}万**",
    ]
    table_lines = build_monthly_table(res, float(CFG["INITIAL_CAPITAL"]))

    for l in header + [""] + table_lines:
        print(l)

    if WEBHOOK_URL:
        msg = "\n".join(header) + "\n```text\n" + "\n".join(table_lines[:22]) + "\n```"
        requests.post(WEBHOOK_URL, json={"content": msg[:1950]}, timeout=20)
        if len(table_lines) > 22:
            msg2 = "```text\n" + "\n".join(table_lines[22:]) + "\n```"
            requests.post(WEBHOOK_URL, json={"content": msg2[:1950]}, timeout=20)
        print("Discord FXチャンネルにV18月別詳細を送信しました。")

if __name__ == "__main__":
    main()
