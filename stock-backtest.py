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
    "LOOKBACK_START": 45,  # 45営業日前（約2ヶ月前）
    "LOOKBACK_END": 10,    # 10営業日後まで追跡するため10営業日前まで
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

    out = {}
    for _, r in df.iterrows():
        code = str(r[code_col]).strip()[:4]
        if len(code) == 4 and code.isdigit():
            bv = pd.to_numeric(str(r[buy_col]).replace(",", ""), errors="coerce")
            if pd.notna(bv):
                out[f"{code}.T"] = (float(bv), None)
    return out

def get_margin_data() -> dict:
    try:
        url = f"{JPX_BASE}/markets/statistics-equities/margin/04.html"
        res = requests.get(url, headers=HEADERS, timeout=20)
        res.encoding = res.apparent_encoding
        soup = BeautifulSoup(res.text, "html.parser")

        links = [
            a["href"] if a["href"].startswith("http") else JPX_BASE + a["href"]
            for a in soup.find_all("a", href=True)
            if a["href"].endswith((".xls", ".xlsx"))
        ][:1]

        return parse_margin_excel(links[0]) if links else {}
    except Exception:
        return {}

def get_nikkei_bull_dates() -> set[str]:
    """日経平均が25日移動平均線より上にあった日付（上昇地合い日）を取得"""
    try:
        nk = yf.download("^N225", period="1y", progress=False)
        if nk is None or nk.empty:
            return set()
        close = nk["Close"].squeeze()
        ma25 = close.rolling(25).mean()
        bull_df = close[close > ma25]
        return {d.strftime("%Y-%m-%d") for d in bull_df.index}
    except Exception:
        return set()
def evaluate_trade(
    df: pd.DataFrame, idx: int, sig_date: str, nk_bull_dates: set[str], stats: dict[str, list]
) -> None:
    cl = float(df["Close"].iloc[idx])
    future = df.iloc[idx + 1 : idx + 11]  # 翌営業日〜10営業日後
    if len(future) < 10:
        return

    # ルール1：【基準】5営業日後の終値で勝敗
    close_5d = float(df["Close"].iloc[idx + 5])
    stats["base_5d"].append(close_5d > cl)

    # ルール2：【+3%利確】10営業日以内に高値で一度でも+3.0%に到達（その前に-5.0%損切りに触れたら負け）
    tp_price = cl * 1.03
    sl_price = cl * 0.95
    won_tp = False
    for _, row in future.iterrows():
        if float(row["Low"]) <= sl_price:
            won_tp = False
            break
        if float(row["High"]) >= tp_price:
            won_tp = True
            break
    stats["tp3_sl5"].append(won_tp)

    # ルール4：【地合い＋+3%利確】日経平均が25日線より上の日だけエントリー
    if sig_date in nk_bull_dates:
        stats["nk_bull_tp3"].append(won_tp)

    # ルール3：【翌日-1.5%指値＋+3%利確】翌日安値が-1.5%以下なら約定し、そこから10日以内に+3%到達で勝ち
    limit_buy = cl * 0.985
    if float(future["Low"].iloc[0]) <= limit_buy:
        tp_lim = limit_buy * 1.03
        sl_lim = limit_buy * 0.95
        won_lim = False
        for d_i in range(1, len(future)):
            row = future.iloc[d_i]
            if float(row["Low"]) <= sl_lim:
                won_lim = False
                break
            if float(row["High"]) >= tp_lim:
                won_lim = True
                break
        stats["limit_tp3"].append(won_lim)

def test_practical_rules(
    code: str,
    df: pd.DataFrame,
    curr_buy: float | None,
    nk_bull_dates: set[str],
    all_stats: dict[str, dict[str, list]],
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

        is_rebound = (cl > op) or ((cl - lo) > (hi - cl))
        sig_date = df.index[idx].strftime("%Y-%m-%d")

        # 1. BBスクイーズ＋MACD（出来高条件なし・一番好成績だったロジック）
        if (
            bb_w <= bb_q30
            and macd_n > macd_s
            and macd_n > macd_p
            and m25_n >= m25_p * 0.998
            and cl > m20_n
        ):
            evaluate_trade(df, idx, sig_date, nk_bull_dates, all_stats["bb"])

        # 2. 75MA上向き×RSI42以下反転（出来高条件なし）
        if (
            m75_n > m75_p
            and m25_n > m75_n
            and r_prev <= 42.0
            and r_now > r_prev
            and cl > op
            and is_rebound
        ):
            evaluate_trade(df, idx, sig_date, nk_bull_dates, all_stats["rsi"])

        # 3. MA25押し目（厳密タッチ・RSI50以下）
        if (
            m25_n > m25_p
            and m25_n > m75_n
            and r_now <= 50.0
            and macd_n > macd_p
            and cl > op
            and (lo <= m25_n * 1.005)
            and (cl >= m25_n * 0.985)
            and is_rebound
        ):
            evaluate_trade(df, idx, sig_date, nk_bull_dates, all_stats["ma25"])

def main() -> None:
    start = time.time()
    print("1. 銘柄一覧・信用残・日経平均地合いを取得中...", flush=True)
    tickers = get_prime_tickers()
    curr_m = get_margin_data()
    nk_bull_dates = get_nikkei_bull_dates()
    codes = list(tickers.keys())
    print(f"   対象: {len(codes)}銘柄 / 上昇地合い日数: {len(nk_bull_dates)}日 ({time.time() - start:.1f}秒)", flush=True)

    def make_bucket() -> dict[str, list]:
        return {"base_5d": [], "tp3_sl5": [], "limit_tp3": [], "nk_bull_tp3": []}

    all_stats = {"bb": make_bucket(), "rsi": make_bucket(), "ma25": make_bucket()}
    titles = {
        "bb": "【戦略1】BBスクイーズ＋MACD",
        "rsi": "【戦略2】75MA上向き×RSI42以下押し目",
        "ma25": "【戦略3】MA25厳密タッチ押し目",
    }

    chunk_size = CONFIG["CHUNK_SIZE"]
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        t0 = time.time()
        print(f"2. 過去2ヶ月シミュレーション中 ({i+1}〜{min(i+chunk_size, len(codes))}件)...", end=" ", flush=True)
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
                curr_buy = curr_m.get(code, (None, None))[0]
                test_practical_rules(code, df, curr_buy, nk_bull_dates, all_stats)
            except Exception:
                continue
        print(f"完了 ({time.time() - t0:.1f}秒)", flush=True)

    print(f"\n■ 実戦ルール別 勝率シミュレーション結果（処理 {time.time() - start:.1f}秒）\n", flush=True)

    rule_labels = [
        ("base_5d", "① 基準（5日後終値で決済）"),
        ("tp3_sl5", "② 利確（10日以内に+3%到達 / -5%損切）"),
        ("limit_tp3", "③ 指値（翌日-1.5%指値約定 → +3%利確）"),
        ("nk_bull_tp3", "④ 地合（日経25MA上のみ → +3%利確）"),
    ]

    for key, title in titles.items():
        print(f"=== {title} ===", flush=True)
        for r_key, r_name in rule_labels:
            arr = all_stats[key][r_key]
            if not arr:
                print(f"  {r_name}：該当 0 件", flush=True)
                continue
            wins = sum(1 for x in arr if x)
            print(f"  {r_name}：勝率 {wins}/{len(arr)} ({wins/len(arr)*100:.1f}%)", flush=True)
        print("", flush=True)

if __name__ == "__main__":
    main()
