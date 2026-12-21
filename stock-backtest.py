import io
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

CONFIG = {
    "MAX_BUDGET": 1_000_000,
    "MIN_TURNOVER_20D": 500_000_000,
    "MAX_DAYS_TO_COVER": 3.0,
    "CHUNK_SIZE": 500,
    "HISTORY_PERIOD": "1y",
    "LOOKBACK_START": 40,  # 40営業日前（約2ヶ月前）
    "LOOKBACK_END": 5,     # 5営業日前（約1週間前）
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

def parse_margin_excel(file_url: str) -> dict[str, tuple[float, float | None]]:
    content = requests.get(file_url, headers=HEADERS, timeout=20).content
    df = pd.read_excel(io.BytesIO(content), header=None)

    header_idx = next(
        (
            i
            for i, r in df.iterrows()
            if "コード" in " ".join(r.astype(str))
            and any(k in " ".join(r.astype(str)) for k in ("買残", "買い残"))
        ),
        None,
    )
    if header_idx is None:
        return {}

    df.columns = df.iloc[header_idx].astype(str).str.strip()
    df = df.iloc[header_idx + 1 :]

    code_col = next(c for c in df.columns if "コード" in c)
    buy_col = next(c for c in df.columns if ("買残" in c or "買い残" in c) and "前週" not in c)
    sell_col = next(
        (c for c in df.columns if ("売残" in c or "売り残" in c) and "前週" not in c), None
    )

    out = {}
    for _, r in df.iterrows():
        code = str(r[code_col]).strip()[:4]
        if len(code) == 4 and code.isdigit():
            bv = pd.to_numeric(str(r[buy_col]).replace(",", ""), errors="coerce")
            sv = (
                pd.to_numeric(str(r[sell_col]).replace(",", ""), errors="coerce")
                if sell_col
                else None
            )
            if pd.notna(bv):
                out[f"{code}.T"] = (float(bv), float(sv) if pd.notna(sv) else None)
    return out

def get_margin_data() -> tuple[dict, dict]:
    try:
        url = f"{JPX_BASE}/markets/statistics-equities/margin/04.html"
        res = requests.get(url, headers=HEADERS, timeout=20)
        res.encoding = res.apparent_encoding
        soup = BeautifulSoup(res.text, "html.parser")

        links = [
            a["href"] if a["href"].startswith("http") else JPX_BASE + a["href"]
            for a in soup.find_all("a", href=True)
            if a["href"].endswith((".xls", ".xlsx"))
        ][:2]

        curr = parse_margin_excel(links[0]) if len(links) >= 1 else {}
        prev = parse_margin_excel(links[1]) if len(links) >= 2 else {}
        return curr, prev
    except Exception:
        return {}, {}
def test_high_winrate_models(
    code: str,
    name: str,
    df: pd.DataFrame,
    curr_margin: tuple[float | None, float | None],
    records: dict[str, list[dict]],
) -> None:
    if len(df) < 90:
        return

    close_s = df["Close"]
    open_s = df["Open"]
    high_s = df["High"]
    low_s = df["Low"]
    vol_s = df["Volume"]

    vol_20d = vol_s.rolling(20).mean()
    turnover_20d = (close_s * vol_s).rolling(20).mean()
    ma20 = close_s.rolling(20).mean()
    ma25 = close_s.rolling(25).mean()
    ma75 = close_s.rolling(75).mean()
    std20 = close_s.rolling(20).std()

    bb_width = (std20 * 4) / ma20
    bb_width_q30 = bb_width.rolling(60).quantile(0.30)

    macd = close_s.ewm(span=12, adjust=False).mean() - close_s.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()

    delta = close_s.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))

    curr_buy, curr_sell = curr_margin
    margin_ratio = (curr_buy / curr_sell) if (curr_buy is not None and curr_sell and curr_sell > 0) else None
    latest_close = float(close_s.iloc[-1])
    short_code = code.replace(".T", "")

    for offset in range(CONFIG["LOOKBACK_START"], CONFIG["LOOKBACK_END"] - 1, -1):
        idx = -1 - offset
        if abs(idx) >= len(df) - 76:
            continue

        cl = float(close_s.iloc[idx])
        op = float(open_s.iloc[idx])
        hi = float(high_s.iloc[idx])
        lo = float(low_s.iloc[idx])
        v20 = float(vol_20d.iloc[idx])
        to20 = float(turnover_20d.iloc[idx])

        if cl * 100 > CONFIG["MAX_BUDGET"] or pd.isna(to20) or to20 < CONFIG["MIN_TURNOVER_20D"] or v20 <= 0:
            continue

        dtc = (curr_buy / v20) if curr_buy is not None else None
        if dtc is not None and dtc > CONFIG["MAX_DAYS_TO_COVER"]:
            continue

        m20_n = float(ma20.iloc[idx])
        m25_n = float(ma25.iloc[idx])
        m25_p = float(ma25.iloc[idx - 1])
        m75_n = float(ma75.iloc[idx])
        m75_p = float(ma75.iloc[idx - 1])
        r_now = float(rsi.iloc[idx])
        r_prev = float(rsi.iloc[idx - 1])
        bb_w = float(bb_width.iloc[idx])
        bb_q30 = float(bb_width_q30.iloc[idx])
        macd_n = float(macd.iloc[idx])
        macd_p = float(macd.iloc[idx - 1])
        macd_s = float(macd_sig.iloc[idx])

        if any(pd.isna(v) for v in (m20_n, m25_n, m25_p, m75_n, m75_p, r_now, r_prev, bb_w, bb_q30)):
            continue

        vol_ratio = float(vol_s.iloc[idx]) / v20
        prev_high = float(high_s.iloc[idx - 1])
        prev_cl = float(close_s.iloc[idx - 1])
        prev_op = float(open_s.iloc[idx - 1])
        prev2_cl = float(close_s.iloc[idx - 2])
        prev2_op = float(open_s.iloc[idx - 2])

        is_2d_red_then_green = (prev2_cl < prev2_op) and (prev_cl < prev_op) and (cl > op) and (cl > prev_high)
        is_uptrend_75 = (m75_n > m75_p) and (m25_n > m75_n)

        sig_date = df.index[idx].strftime("%Y-%m-%d")
        close_5d = float(close_s.iloc[idx + 5])
        ret_5d = ((close_5d - cl) / cl) * 100
        ret_now = ((latest_close - cl) / cl) * 100

        def add_rec(key: str) -> None:
            records[key].append({
                "date": sig_date,
                "code": short_code,
                "name": name,
                "close": cl,
                "ret_5d": ret_5d,
                "ret_now": ret_now,
            })

        # モデルA：75MA上向き × RSI38以下反転 × 出来高1.5倍以上（大口の買い戻し）
        if is_uptrend_75 and r_prev <= 38.0 and r_now > r_prev and cl > op and vol_ratio >= 1.5:
            add_rec("model_a")

        # モデルB：BBスクイーズ × MACD反転 × 出来高1.5倍以上 × 前日高値超え
        if (
            bb_w <= bb_q30
            and macd_n > macd_s
            and macd_n > macd_p
            and m25_n >= m25_p
            and cl > m20_n
            and vol_ratio >= 1.5
            and cl > prev_high
            and cl > op
        ):
            add_rec("model_b")

        # モデルC：75MA上向き × 25MA付近（±2.5%）× 2日連続陰線後の前日高値超え陽線
        if (
            is_uptrend_75
            and (low_s.iloc[idx - 1] <= m25_n * 1.025)
            and (cl >= m25_n * 0.975)
            and is_2d_red_then_green
        ):
            add_rec("model_c")

        # モデルD：モデルC ＋ 需給超軽量（消化1.5日以内 または 信用倍率2.0倍以下）
        is_light_margin = (dtc is not None and dtc <= 1.5) or (margin_ratio is not None and margin_ratio <= 2.0)
        if (
            is_uptrend_75
            and (low_s.iloc[idx - 1] <= m25_n * 1.025)
            and (cl >= m25_n * 0.975)
            and is_2d_red_then_green
            and is_light_margin
        ):
            add_rec("model_d")

def main() -> None:
    start = time.time()
    print("1. 銘柄一覧・信用残を取得中...", flush=True)
    tickers = get_prime_tickers()
    curr_m, _ = get_margin_data()
    codes = list(tickers.keys())
    print(f"   対象: {len(codes)}銘柄 ({time.time() - start:.1f}秒)", flush=True)

    records: dict[str, list[dict]] = {k: [] for k in ("model_a", "model_b", "model_c", "model_d")}
    titles = {
        "model_a": "【モデルA】75MA上向き×RSI38以下×出来高1.5倍",
        "model_b": "【モデルB】BBスクイーズ×MACD×出来高1.5倍×高値超え",
        "model_c": "【モデルC】75MA上向き×25MA付近×2日陰線後の包み陽線",
        "model_d": "【モデルD】モデルC＋超軽量需給（消化1.5日以内or倍率2倍以下）",
    }

    chunk_size = CONFIG["CHUNK_SIZE"]
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        t0 = time.time()
        print(f"2. 過去2ヶ月検証中 ({i+1}〜{min(i+chunk_size, len(codes))}件)...", end=" ", flush=True)
        data = yf.download(
            chunk,
            period=CONFIG["HISTORY_PERIOD"],
            group_by="ticker",
            threads=True,
            progress=False,
        )
        if data is None or data.empty:
            print("データ空", flush=True)
            continue

        is_multi = isinstance(data.columns, pd.MultiIndex)
        for code in chunk:
            try:
                df = data[code].dropna() if is_multi else data.dropna()
                test_high_winrate_models(code, tickers[code], df, curr_m.get(code, (None, None)), records)
            except Exception:
                continue
        print(f"完了 ({time.time() - t0:.1f}秒)", flush=True)

    print(f"\n■ 勝率70%探索 過去2ヶ月バックテスト結果（処理 {time.time() - start:.1f}秒）\n", flush=True)

    for key, title in titles.items():
        recs = records[key]
        if not recs:
            print(f"{title}：該当 0 件", flush=True)
            continue
        wins = sum(1 for r in recs if r["ret_5d"] > 0)
        avg_5d = sum(r["ret_5d"] for r in recs) / len(recs)
        avg_now = sum(r["ret_now"] for r in recs) / len(recs)
        print(
            f"{title}：{len(recs)}件 | 5日後勝率: {wins}/{len(recs)} ({wins/len(recs)*100:.1f}%) "
            f"| 5日後平均: {avg_5d:+.2f}% | 現在まで平均: {avg_now:+.2f}%",
            flush=True,
        )
        for r in sorted(recs, key=lambda x: x["date"], reverse=True)[:5]:
            print(
                f"   └ {r['date']} {r['name']}({r['code']}) {r['close']:,.0f}円 → 5日後:{r['ret_5d']:+.2f}% / 現在:{r['ret_now']:+.2f}%",
                flush=True,
            )

if __name__ == "__main__":
    main()
