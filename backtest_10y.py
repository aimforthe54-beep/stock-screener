# ==============================================================================
# lab_backtest.py [Part 1 / 3]
# 新戦法バックテスト（決算発表日厳密照合・出尽くし急落リバウンド検証）
# ==============================================================================
from concurrent.futures import ThreadPoolExecutor
import datetime
import io
import time
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

JPX_BASE = "https://" + "www." + "jpx.co.jp"
HEADERS = {"User-Agent": "Mozilla/5.0"}

def get_prime_sample_tickers(limit: int = 400) -> list[str]:
    url = f"{JPX_BASE}/markets/statistics-equities/misc/01.html"
    fallback_xls = f"{JPX_BASE}/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xls"
    try:
        res = requests.get(url, headers=HEADERS, timeout=20)
        res.encoding = res.apparent_encoding
        soup = BeautifulSoup(res.text, "html.parser")
        xls_url = next(
            (
                a["href"] if a["href"].startswith("http") else JPX_BASE + a["href"]
                for a in soup.find_all("a", href=True)
                if "data_j" in a["href"] and a["href"].endswith((".xls", ".xlsx"))
            ),
            fallback_xls,
        )
        xls_data = requests.get(xls_url, headers=HEADERS, timeout=20).content
        df = pd.read_excel(io.BytesIO(xls_data))
        codes = []
        for _, row in df.iterrows():
            vals = [str(v).strip() for v in row.values]
            if any("プライム" in v for v in vals):
                for v in vals:
                    if len(v) == 4 and v.isdigit():
                        codes.append(f"{v}.T")
                        break
        return codes[:limit]
    except Exception as e:
        print(f"[Warn] JPX取得失敗: {e}")
        return ["7203.T", "8306.T", "6758.T", "9984.T", "8035.T", "6861.T", "9432.T", "4063.T", "6501.T", "8058.T"]

def fetch_past_earnings_dates(code: str) -> set[datetime.date]:
    dates: set[datetime.date] = set()
    try:
        edf = yf.Ticker(code).earnings_dates
        if edf is not None and not edf.empty:
            for ts in edf.index:
                d = ts.date() if hasattr(ts, "date") else ts
                dates.add(d)
    except Exception:
        pass
    return dates

def normalize_df(raw: pd.DataFrame, code: str) -> pd.DataFrame | None:
    if raw is None or raw.empty:
        return None
    try:
        sub = raw[code] if isinstance(raw.columns, pd.MultiIndex) and code in raw.columns.get_level_values(0) else raw
        sub = sub.dropna(subset=["Open", "High", "Low", "Close"]).copy()
        return sub if len(sub) >= 100 else None
    except Exception:
        return None
# ==============================================================================
# lab_backtest.py [Part 2 / 3]
# 月末月初アノマリー ＋ 候補銘柄限定・決算発表日照合ロジック
# ==============================================================================
def backtest_month_turn_anomaly(period: str = "2y") -> None:
    print("=== ① 月末月初アノマリー検証（1306.T TOPIX連動ETF / 過去2年） ===")
    df = yf.download("1306.T", period=period, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Open", "Close"]).copy()
    df["ym"] = df.index.to_period("M")

    trades = []
    months = sorted(df["ym"].unique())
    for i in range(len(months) - 1):
        cur_m = df[df["ym"] == months[i]]
        next_m = df[df["ym"] == months[i + 1]]
        if cur_m.empty or next_m.empty:
            continue
        buy_p = float(cur_m["Close"].iloc[-1])
        sell_p = float(next_m["Close"].iloc[0])
        trades.append(((sell_p - buy_p) / buy_p) * 100.0)

    if not trades:
        return
    wins = [r for r in trades if r > 0]
    losses = [r for r in trades if r <= 0]
    pf = (sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0 else 99.9
    print(f"試行回数: {len(trades)}回 | 勝率: {len(wins)/len(trades)*100:.1f}% | PF: {pf:.2f} | 平均損益: {np.mean(trades):+.2f}% | 累計単利: {sum(trades):+.2f}%\n")

def backtest_earnings_crash_rebound(tickers: list[str], period: str = "2y") -> None:
    print(f"=== ③ 決算後出尽くし急落リバウンド検証（対象{len(tickers)}銘柄 / 過去2年） ===")
    raw_candidates: list[dict] = []
    chunk_size = 100

    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i : i + chunk_size]
        data = yf.download(chunk, period=period, group_by="ticker", threads=True, progress=False)
        for code in chunk:
            df = normalize_df(data, code)
            if df is None:
                continue
            dates = [ts.date() for ts in df.index]
            c, o, h, l, v = df["Close"].values, df["Open"].values, df["High"].values, df["Low"].values, df["Volume"].values
            ma75 = pd.Series(c).rolling(75).mean().values
            vol20 = pd.Series(v).rolling(20).mean().values
            turnover20 = pd.Series(c * v).rolling(20).mean().values
            ret1d = pd.Series(c).pct_change().values * 100.0

            idx = 80
            while idx < len(df) - 8:
                if turnover20[idx] < 500_000_000 or np.isnan(ma75[idx]):
                    idx += 1
                    continue
                trend_ok = (ma75[idx] > ma75[idx - 5]) and (c[idx] >= ma75[idx] * 0.95)
                crash_k = next(
                    (k for k in range(1, 4) if (ret1d[idx - k] <= -8.0) and (v[idx - k] >= vol20[idx - k] * 2.5)),
                    None,
                )
                rebound_bar = (c[idx] > o[idx]) and (c[idx] > c[idx - 1])

                if trend_ok and crash_k is not None and rebound_bar:
                    ep = o[idx + 1]
                    if ep <= 0 or ep > c[idx] * 1.02:
                        idx += 1
                        continue
                    tp, sl = ep * 1.06, ep * 0.96
                    exit_ret = None
                    for hold in range(1, 8):
                        d_i = idx + hold
                        if l[d_i] <= sl:
                            exit_ret = -4.0
                            break
                        if h[d_i] >= tp:
                            exit_ret = 6.0
                            break
                        if hold == 7:
                            exit_ret = ((c[d_i] - ep) / ep) * 100.0
                    if exit_ret is not None:
                        crash_idx = idx - crash_k
                        prev_td = dates[crash_idx - 1] if crash_idx >= 1 else dates[crash_idx]
                        raw_candidates.append({
                            "code": code,
                            "crash_date": dates[crash_idx],
                            "prev_td": prev_td,
                            "entry_date": dates[idx + 1],
                            "ret": exit_ret,
                        })
                        idx += 5
                        continue
                idx += 1
        time.sleep(0.5)

    unique_codes = sorted({x["code"] for x in raw_candidates})
    print(f"チャート条件合致: {len(raw_candidates)}件（{len(unique_codes)}銘柄）→ 該当銘柄のみ過去決算日を照合中...")
# ==============================================================================
# lab_backtest.py [Part 3 / 3]
# 決算日一致トレードの抽出・比較レポート出力
# ==============================================================================
    earnings_map: dict[str, set[datetime.date]] = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        fut_map = {ex.submit(fetch_past_earnings_dates, code): code for code in unique_codes}
        for fut, code in fut_map.items():
            earnings_map[code] = fut.result()

    earnings_verified = []
    non_earnings = []
    for cand in raw_candidates:
        ed_set = earnings_map.get(cand["code"], set())
        # 急落当日(場中決算)または前営業日(引け後決算)がカレンダー上の決算日と一致するか判定
        is_post_earnings = any(
            (cand["prev_td"] <= ed <= cand["crash_date"])
            for ed in ed_set
        )
        if is_post_earnings:
            earnings_verified.append(cand)
        else:
            non_earnings.append(cand)

    def _print_stats(label: str, items: list[dict]) -> None:
        if not items:
            print(f"[{label}] 該当トレード: 0件")
            return
        rets = [x["ret"] for x in items]
        wins = [r for r in rets if r > 0]
        losses = [r for r in rets if r <= 0]
        pf = (sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0 else 99.9
        print(f"[{label}] 取引数: {len(rets)}回 | 勝率: {len(wins)/len(rets)*100:.1f}% | PF: {pf:.2f} | 平均損益: {np.mean(rets):+.2f}%")

    print("\n--- 検証結果比較 ---")
    _print_stats("決算発表直後（本命）", earnings_verified)
    _print_stats("決算以外の急落（参考）", non_earnings)
    if earnings_verified:
        print("\n直近の決算後リバウンド成立例（最大5件）:")
        for sample in earnings_verified[-5:]:
            print(f" ・{sample['code']} | 急落日:{sample['crash_date']} -> 買付日:{sample['entry_date']} | 損益:{sample['ret']:+.2f}%")

if __name__ == "__main__":
    backtest_month_turn_anomaly(period="2y")
    sample_tickers = get_prime_sample_tickers(limit=400)
    backtest_earnings_crash_rebound(sample_tickers, period="2y")
