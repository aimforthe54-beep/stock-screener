import concurrent.futures
import io
import subprocess
import sys
import time

for pkg in ("openpyxl", "xlrd"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import pandas as pd
import requests
from bs4 import BeautifulSoup

CONFIG = {
    "MAX_BUDGET": 1_000_000,
    "MIN_TURNOVER_20D": 500_000_000,
    "LOOKBACK_START": 10,  # 10営業日前（約2週間前）
    "LOOKBACK_END": 5,     # 5営業日前（約1週間前）
    "MAX_WORKERS": 10,     # 同時接続数を10に制限してブロック回避
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}
JPX_BASE = "https://" + "w" * 3 + ".jpx.co.jp"

def get_prime_tickers() -> dict[str, str]:
    url = f"{JPX_BASE}/markets/statistics-equities/misc/01.html"
    res = requests.get(url, headers=HEADERS, timeout=15)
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
    xls_data = requests.get(xls_url, headers=HEADERS, timeout=15).content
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

def fetch_chart_direct(code: str) -> pd.DataFrame | None:
    """yfinanceを使わずYahoo FinanceのAPIから直接JSONを取得（厳密なタイムアウト保証）"""
    url = f"https://yahoo.com{code}?range=3mo&interval=1d"
    try:
        res = requests.get(url, headers=HEADERS, timeout=8)
        if res.status_code != 200:
            return None
        data = res.json()
        result = data["chart"]["result"][0]
        timestamps = result["timestamp"]
        quote = result["indicators"]["quote"][0]

        df = pd.DataFrame({
            "Open": quote["open"],
            "High": quote["high"],
            "Low": quote["low"],
            "Close": quote["close"],
            "Volume": quote["volume"],
        }, index=pd.to_datetime(timestamps, unit="s", utc=True).tz_convert("Asia/Tokyo"))
        return df.dropna()
    except Exception:
        return None

def check_past_rsi_hits(code: str, name: str, df: pd.DataFrame) -> list[dict]:
    if df is None or len(df) < 55:
        return []

    close_s = df["Close"]
    open_s = df["Open"]
    high_s = df["High"]
    low_s = df["Low"]
    vol_s = df["Volume"]

    turnover_20d = (close_s * vol_s).rolling(20).mean()
    ma25 = close_s.rolling(25).mean()
    ma25_slope = ((ma25 - ma25.shift(1)) / ma25.shift(1)) * 100
    ma25_slope_3d = ma25_slope.shift(3)

    delta = close_s.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))

    hits = []
    latest_close = float(close_s.iloc[-1])

    for offset in range(CONFIG["LOOKBACK_START"], CONFIG["LOOKBACK_END"] - 1, -1):
        idx = -1 - offset
        if abs(idx) >= len(df) - 30:
            continue

        cl = float(close_s.iloc[idx])
        op = float(open_s.iloc[idx])
        hi = float(high_s.iloc[idx])
        lo = float(low_s.iloc[idx])
        to_20 = float(turnover_20d.iloc[idx])

        if cl * 100 > CONFIG["MAX_BUDGET"] or pd.isna(to_20) or to_20 < CONFIG["MIN_TURNOVER_20D"]:
            continue

        s_now = float(ma25_slope.iloc[idx])
        s_3d = float(ma25_slope_3d.iloc[idx])
        r_now = float(rsi.iloc[idx])
        r_prev = float(rsi.iloc[idx - 1])

        if any(pd.isna(v) for v in (s_now, s_3d, r_now, r_prev)):
            continue

        is_rebound = (cl > op) or ((cl - lo) > (hi - cl))
        is_slope_improving = (s_now > s_3d) and (s_now >= -0.3)

        if (
            is_slope_improving
            and r_prev <= 35.0
            and r_now > r_prev
            and cl > op
            and is_rebound
        ):
            sig_date = df.index[idx].strftime("%Y-%m-%d")
            close_5d_later = float(close_s.iloc[idx + 5])
            ret_5d = ((close_5d_later - cl) / cl) * 100
            ret_now = ((latest_close - cl) / cl) * 100

            hits.append({
                "date": sig_date,
                "code": code.replace(".T", ""),
                "name": name,
                "sig_close": cl,
                "ret_5d": ret_5d,
                "ret_now": ret_now,
                "rsi_prev": r_prev,
                "rsi_now": r_now,
                "slope": s_now,
            })
    return hits

def process_single(item: tuple[str, str]) -> list[dict]:
    code, name = item
    df = fetch_chart_direct(code)
    return check_past_rsi_hits(code, name, df) if df is not None else []

def main() -> None:
    start = time.time()
    print("1. 銘柄一覧を取得中...", flush=True)
    tickers = get_prime_tickers()
    items = list(tickers.items())
    print(f"   対象: {len(items)}銘柄", flush=True)

    all_hits = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=CONFIG["MAX_WORKERS"]) as executor:
        for idx, res in enumerate(executor.map(process_single, items), 1):
            all_hits.extend(res)
            if idx % 300 == 0 or idx == len(items):
                print(f"2. 進捗: {idx}/{len(items)}銘柄完了 ({time.time() - start:.1f}秒)", flush=True)

    all_hits.sort(key=lambda x: (x["date"], x["code"]))
    print(f"\n■ 過去2週間〜1週間前のRSI底打ち該当銘柄（計 {len(all_hits)} 件 / 処理 {time.time() - start:.1f}秒）\n", flush=True)

    if not all_hits:
        print("該当銘柄はありませんでした。", flush=True)
        return

    wins_5d = sum(1 for h in all_hits if h["ret_5d"] > 0)
    avg_5d = sum(h["ret_5d"] for h in all_hits) / len(all_hits)
    print(f"【5営業日後の成績】勝率: {wins_5d}/{len(all_hits)} ({wins_5d/len(all_hits)*100:.1f}%) / 平均騰落率: {avg_5d:+.2f}%\n", flush=True)

    for h in all_hits:
        print(
            f"{h['date']} | {h['name']} ({h['code']}) | 点灯時:{h['sig_close']:,.0f}円 "
            f"| 5日後:{h['ret_5d']:+.2f}% | 現在:{h['ret_now']:+.2f}% "
            f"(RSI:{h['rsi_prev']:.1f}→{h['rsi_now']:.1f}, 25MA傾き:{h['slope']:+.2f}%)",
            flush=True,
        )

if __name__ == "__main__":
    main()
