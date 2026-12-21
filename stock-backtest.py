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
    "MIN_VOL_SELLCLIMAX": 500_000,
    "MAX_DAYS_TO_COVER": 3.0,
    "CHUNK_SIZE": 500,
    "HISTORY_PERIOD": "7y",
    "LOOKBACK_START": 20,  # 20営業日前（約1ヶ月前）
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

def is_perfect_order(df: pd.DataFrame, reverse: bool = False) -> bool:
    if len(df) < 76:
        return False
    close = df["Close"]
    ma5 = close.rolling(5).mean()
    ma25 = close.rolling(25).mean()
    ma75 = close.rolling(75).mean()

    if not reverse:
        return bool(
            (close.iloc[-1] > ma5.iloc[-1] > ma25.iloc[-1] > ma75.iloc[-1])
            and (ma5.iloc[-1] > ma5.iloc[-2])
            and (ma25.iloc[-1] > ma25.iloc[-2])
            and (ma75.iloc[-1] > ma75.iloc[-2])
        )
    return bool(
        (close.iloc[-1] < ma5.iloc[-1] < ma25.iloc[-1] < ma75.iloc[-1])
        and (ma5.iloc[-1] < ma5.iloc[-2])
        and (ma25.iloc[-1] < ma25.iloc[-2])
        and (ma75.iloc[-1] < ma75.iloc[-2])
    )
def backtest_stock(
    code: str,
    name: str,
    df: pd.DataFrame,
    curr_margin: tuple[float | None, float | None],
    prev_margin: tuple[float | None, float | None],
    records: dict[str, list[dict]],
) -> None:
    if len(df) < 100:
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

    bb_upper = ma20 + std20 * 2
    bb_lower = ma20 - std20 * 2
    bb_width = (bb_upper - bb_lower) / ma20
    bb_width_q30 = bb_width.rolling(60).quantile(0.30)

    macd = close_s.ewm(span=12, adjust=False).mean() - close_s.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()

    delta = close_s.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))

    curr_buy, curr_sell = curr_margin
    prev_buy, prev_sell = prev_margin
    margin_ratio = (curr_buy / curr_sell) if (curr_buy is not None and curr_sell and curr_sell > 0) else None
    sell_up = curr_sell is not None and prev_sell is not None and curr_sell > prev_sell
    buy_dn = curr_buy is not None and prev_buy is not None and curr_buy < prev_buy

    latest_close = float(close_s.iloc[-1])
    short_code = code.replace(".T", "")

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

        if cl * 100 > CONFIG["MAX_BUDGET"] or pd.isna(to20) or to20 < CONFIG["MIN_TURNOVER_20D"] or v20 <= 0:
            continue

        m5_n = float(ma5.iloc[idx])
        m20_n = float(ma20.iloc[idx])
        m25_n = float(ma25.iloc[idx])
        m25_p = float(ma25.iloc[idx - 1])
        m75_n = float(ma75.iloc[idx])
        m75_p = float(ma75.iloc[idx - 1])

        if any(pd.isna(v) for v in (m5_n, m20_n, m25_n, m25_p, m75_n, m75_p)):
            continue

        slope_now = ((m25_n - m25_p) / m25_p) * 100
        kairi_25 = ((cl - m25_n) / m25_n) * 100
        is_rebound = (cl > op) or ((cl - lo) > (hi - cl))
        vol_today_ratio = float(vol_s.iloc[idx]) / v20
        vol_spike_3d = float(vol_s.iloc[idx - 2 : idx + 1].max()) / v20
        vol_spike_5d = float(vol_s.iloc[idx - 4 : idx + 1].max()) / v20
        recent_low_3d = float(low_s.iloc[idx - 2 : idx + 1].min())

        macd_n = float(macd.iloc[idx])
        macd_p = float(macd.iloc[idx - 1])
        macd_s = float(macd_sig.iloc[idx])
        bb_u = float(bb_upper.iloc[idx])
        bb_l = float(bb_lower.iloc[idx])
        bb_w = float(bb_width.iloc[idx])
        bb_q30 = float(bb_width_q30.iloc[idx])
        r_now = float(rsi.iloc[idx])
        r_prev = float(rsi.iloc[idx - 1])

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

        df_sub = df.iloc[: idx + 1]
        df_sub_prev = df.iloc[: idx]

        # 1. セリクラ・ディープセリクラ
        if (
            v20 >= CONFIG["MIN_VOL_SELLCLIMAX"]
            and is_perfect_order(df_sub, reverse=True)
            and lo <= bb_l
            and vol_spike_3d >= 1.8
            and is_rebound
        ):
            if slope_now <= -0.5 and kairi_25 <= -15.0:
                add_rec("dsc")
            elif kairi_25 <= -10.0:
                add_rec("sc")

        dtc = (curr_buy / v20) if curr_buy is not None else None
        if dtc is not None and dtc > CONFIG["MAX_DAYS_TO_COVER"]:
            continue

        # 2. 踏み上げ
        if margin_ratio is not None and cl > m25_n and vol_spike_5d >= 1.3:
            if (margin_ratio < 1.0 and (sell_up or buy_dn)) or (margin_ratio <= 4.0 and sell_up and buy_dn):
                add_rec("sqz")

        # 3. フルPO（【改善】今日初めて日足POになった初日限定＝高値掴み防止）
        if (
            cl <= bb_u * 1.01
            and is_perfect_order(df_sub)
            and not is_perfect_order(df_sub_prev)
        ):
            agg_rules = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
            df_w = df_sub.resample("W-FRI").agg(agg_rules).dropna()
            df_m = df_sub.resample("ME").agg(agg_rules).dropna()
            if is_perfect_order(df_w) and is_perfect_order(df_m):
                add_rec("po")

        # 4. 押し目MA25（【改善】陰線タッチ除外＆陽線反発・5日線奪還に厳選）
        if (
            m5_n > m25_n
            and m25_n > m25_p
            and m25_n > m75_n
            and macd_n > macd_p
            and cl > op  # 陽線引け必須
        ):
            is_touched_3d = (recent_low_3d <= m25_n * 1.02) and (recent_low_3d >= m25_n * 0.97)
            is_touch_now = (lo <= m25_n * 1.015) and (cl >= m25_n * 0.985) and is_rebound
            if (is_touched_3d and cl > m5_n) or is_touch_now:
                add_rec("ma25")

        # 5. BBスクイーズ＋MACD
        if (
            bb_w <= bb_q30
            and macd_n > macd_s
            and macd_n > macd_p
            and m25_n >= m25_p * 0.998
            and cl > m20_n
        ):
            add_rec("bb")

        # 6. 新高値ブレイク
        start_52w = max(0, len(df_sub) - 250)
        high_52w = float(high_s.iloc[start_52w : len(df_sub) - 1].max())
        if (
            cl > high_52w
            and vol_today_ratio >= 1.5
            and cl > op
            and (hi - cl) <= (cl - op)
        ):
            add_rec("nh")

        # 7. RSI押し目（【改善】75MA上向き上昇トレンド中の深い押し目＝RSI42以下反転）
        if (
            m75_n > m75_p
            and m25_n > m75_n
            and r_prev <= 42.0
            and r_now > r_prev
            and cl > op
            and is_rebound
        ):
            add_rec("rsi")

def main() -> None:
    start = time.time()
    print("1. 銘柄一覧・信用残を取得中...", flush=True)
    tickers = get_prime_tickers()
    curr_m, prev_m = get_margin_data()
    codes = list(tickers.keys())
    print(f"   対象: {len(codes)}銘柄 ({time.time() - start:.1f}秒)", flush=True)

    records: dict[str, list[dict]] = {
        k: [] for k in ("po", "ma25", "bb", "nh", "rsi", "sc", "dsc", "sqz")
    }
    titles = {
        "po": "【順張り】フルPO（初日限定）",
        "ma25": "【押し目】MA25（厳選反発限定）",
        "bb": "【初動】BBスクイーズ＋MACD",
        "nh": "【新高値】52週高値ブレイク",
        "rsi": "【RSI押し目】75MA上向き×RSI42以下反転",
        "sc": "【セリクラ】逆PO×乖離-10%超",
        "dsc": "【ディープセリクラ】乖離-15%超",
        "sqz": "【踏み上げ】需給急良化",
    }

    chunk_size = CONFIG["CHUNK_SIZE"]
    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        t0 = time.time()
        print(f"2. 株価取得＆過去検証中 ({i+1}〜{min(i+chunk_size, len(codes))}件)...", end=" ", flush=True)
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
                backtest_stock(
                    code,
                    tickers[code],
                    df,
                    curr_m.get(code, (None, None)),
                    prev_m.get(code, (None, None)),
                    records,
                )
            except Exception:
                continue
        print(f"完了 ({time.time() - t0:.1f}秒)", flush=True)

    print(f"\n■ 改善版 全8戦略 過去1ヶ月〜1週間前 バックテスト結果（処理 {time.time() - start:.1f}秒）\n", flush=True)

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
