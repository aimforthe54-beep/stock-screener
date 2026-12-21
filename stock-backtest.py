import io
import subprocess
import sys
import time
from collections import Counter

for pkg in ("openpyxl", "xlrd"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

CONFIG = {
    "MAX_BUDGET": 1_000_000,
    "MIN_TURNOVER_20D": 500_000_000,
    "MIN_VOL_SELLCLIMAX": 500_000,
    "CHUNK_SIZE": 500,
    "HISTORY_PERIOD": "3y",
    "LOOKBACK_START": 480,
    "LOOKBACK_END": 10,
}

HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "w" * 3 + ".jpx.co.jp"

def get_prime_tickers() -> dict[str, str]:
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

def analyze_dsc_distribution(code: str, name: str, df: pd.DataFrame, all_dates: list[str], hits: list[dict]) -> None:
    if len(df) < 570:
        return

    close_s = df["Close"]
    open_s = df["Open"]
    high_s = df["High"]
    low_s = df["Low"]
    vol_s = df["Volume"]

    vol_20d = vol_s.rolling(20).mean()
    turnover_20d = (close_s * vol_s).rolling(20).mean()
    ma5 = close_s.rolling(5).mean()
    ma20 = close_s.rolling(20).mean()
    ma25 = close_s.rolling(25).mean()
    ma75 = close_s.rolling(75).mean()
    std20 = close_s.rolling(20).std()

    bb_lower = ma20 - std20 * 2
    vol_max_3d = vol_s.rolling(3).max()

    rev_po_daily = (
        (close_s < ma5)
        & (ma5 < ma25)
        & (ma25 < ma75)
        & (ma5 < ma5.shift(1))
        & (ma25 < ma25.shift(1))
        & (ma75 < ma75.shift(1))
    )

    for offset in range(CONFIG["LOOKBACK_START"], CONFIG["LOOKBACK_END"] - 1, -1):
        idx = -1 - offset
        if abs(idx) >= len(df) - 80:
            continue

        cl = float(close_s.iloc[idx])
        op = float(open_s.iloc[idx])
        hi = float(high_s.iloc[idx])
        lo = float(low_s.iloc[idx])
        v20 = float(vol_20d.iloc[idx])
        to20 = float(turnover_20d.iloc[idx])

        if cl * 100 > CONFIG["MAX_BUDGET"] or pd.isna(to20) or to20 < CONFIG["MIN_TURNOVER_20D"] or v20 < CONFIG["MIN_VOL_SELLCLIMAX"]:
            continue

        m25_n = float(ma25.iloc[idx])
        m25_p = float(ma25.iloc[idx - 1])
        bb_l = float(bb_lower.iloc[idx])
        if any(pd.isna(v) for v in (m25_n, m25_p, bb_l)):
            continue

        is_rebound = (cl > op) or ((cl - lo) > (hi - cl))
        vol_spike_3d = float(vol_max_3d.iloc[idx]) / v20
        slope_25 = ((m25_n - m25_p) / m25_p) * 100
        kairi_25 = ((cl - m25_n) / m25_n) * 100

        if (
            bool(rev_po_daily.iloc[idx])
            and lo <= bb_l
            and vol_spike_3d >= 1.8
            and is_rebound
            and slope_25 <= -0.5
            and kairi_25 <= -15.0
        ):
            close_5d = float(close_s.iloc[idx + 5])
            ret_5d = ((close_5d - cl) / cl) * 100
            hits.append({
                "date": df.index[idx].strftime("%Y-%m-%d"),
                "code": code.replace(".T", ""),
                "name": name,
                "ret_5d": ret_5d,
            })

def main() -> None:
    start = time.time()
    print("1. 銘柄一覧取得中...", flush=True)
    tickers = get_prime_tickers()
    codes = list(tickers.keys())

    # 全営業日カレンダー用にトヨタ(7203.T)を取得
    ref_df = yf.download("7203.T", period=CONFIG["HISTORY_PERIOD"], progress=False)
    all_dates = [
        d.strftime("%Y-%m-%d")
        for d in ref_df.index[-CONFIG["LOOKBACK_START"] - 1 : -CONFIG["LOOKBACK_END"]]
    ]

    hits = []
    chunk_size = CONFIG["CHUNK_SIZE"]
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        print(f"2. 分析中 ({i+1}〜{min(i+chunk_size, len(codes))}件)...", flush=True)
        data = yf.download(chunk, period=CONFIG["HISTORY_PERIOD"], group_by="ticker", threads=True, progress=False)
        if data is None or data.empty:
            continue
        is_multi = isinstance(data.columns, pd.MultiIndex)
        for code in chunk:
            try:
                df = data[code].dropna() if is_multi else data.dropna()
                analyze_dsc_distribution(code, tickers[code], df, all_dates, hits)
            except Exception:
                continue

    date_counts = Counter(h["date"] for h in hits)
    active_days = len(date_counts)
    total_days = len(all_dates)

    # 空白期間（連続ゼロ日数）の計算
    max_dry_spell = 0
    current_dry = 0
    dry_spells = []
    for d in all_dates:
        if d not in date_counts:
            current_dry += 1
        else:
            if current_dry > 0:
                dry_spells.append(current_dry)
                max_dry_spell = max(max_dry_spell, current_dry)
            current_dry = 0

    avg_dry = sum(dry_spells) / len(dry_spells) if dry_spells else 0

    print(f"\n■ ディープセリクラ 過去2年間（{total_days}営業日）の発生偏り分析（処理 {time.time() - start:.1f}秒）\n", flush=True)
    print(f"・総シグナル数       ：{len(hits)}件", flush=True)
    print(f"・実際に発生した日数 ：{active_days}日 / {total_days}営業日（発生確率 {active_days/total_days*100:.1f}%）", flush=True)
    print(f"・発生日の平均銘柄数 ：1回あたり平均 {len(hits)/active_days:.1f}銘柄まとまって発生", flush=True)
    print(f"・空白期間（待ち時間）：平均 {avg_dry:.1f}営業日（約{avg_dry/5:.1f}週間） / 最長 {max_dry_spell}営業日ゼロ", flush=True)

    print("\n【集中発生ランキング TOP10（同じ日に何銘柄まとめて来たか）】", flush=True)
    for dt, cnt in date_counts.most_common(10):
        day_hits = [h for h in hits if h["date"] == dt]
        avg_r = sum(h["ret_5d"] for h in day_hits) / cnt
        sample_names = ", ".join(f"{h['name']}({h['ret_5d']:+.1f}%)" for h in day_hits[:3])
        print(f"  {dt}：{cnt:2d}銘柄同時発生 | 5日後平均:{avg_r:+.2f}% | 例: {sample_names}", flush=True)

    print("\n【月別の発生件数（偏りの確認）】", flush=True)
    month_counts = Counter(h["date"][:7] for h in hits)
    for ym in sorted(month_counts.keys()):
        print(f"  {ym}：{month_counts[ym]:3d}件 {'■' * min(40, month_counts[ym])}", flush=True)

if __name__ == "__main__":
    main()
