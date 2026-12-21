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
import yfinance as yf
from bs4 import BeautifulSoup

CONFIG = {
    "MAX_BUDGET": 1_000_000,
    "MIN_TURNOVER_20D": 500_000_000,
    "MIN_VOL_SELLCLIMAX": 500_000,
    "MAX_DAYS_TO_COVER": 3.0,
    "CHUNK_SIZE": 500,
    "HISTORY_PERIOD": "7y",  # 月足PO(75ヶ月)＋2年検証用に本番と同じ7年を取得
    "LOOKBACK_START": 480,   # 約2年前（480営業日前）
    "LOOKBACK_END": 10,      # 10営業日後まで追跡するため10営業日前まで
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
def evaluate_trade(df: pd.DataFrame, idx: int, stats: dict[str, list]) -> None:
    cl = float(df["Close"].iloc[idx])
    future = df.iloc[idx + 1 : idx + 11]
    if len(future) < 10:
        return

    # 1. 5日後終値決済
    close_5d = float(df["Close"].iloc[idx + 5])
    ret_5d = ((close_5d - cl) / cl) * 100
    stats["ret_5d"].append(ret_5d)

    # 2. 10日以内 +3%利確 / -5%損切り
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

    # 3. 翌日 -1.5% 指値約定 → +3%利確 / -5%損切り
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


def test_strict_two_years(
    df: pd.DataFrame,
    curr_margin: tuple[float | None, float | None],
    prev_margin: tuple[float | None, float | None],
    all_stats: dict[str, dict[str, list]],
) -> None:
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

    recent_low_3d = low_s.rolling(3).min()
    vol_max_3d = vol_s.rolling(3).max()
    vol_max_5d = vol_s.rolling(5).max()

    po_daily = (
        (close_s > ma5)
        & (ma5 > ma25)
        & (ma25 > ma75)
        & (ma5 > ma5.shift(1))
        & (ma25 > ma25.shift(1))
        & (ma75 > ma75.shift(1))
    )
    rev_po_daily = (
        (close_s < ma5)
        & (ma5 < ma25)
        & (ma25 < ma75)
        & (ma5 < ma5.shift(1))
        & (ma25 < ma25.shift(1))
        & (ma75 < ma75.shift(1))
    )

    curr_buy, curr_sell = curr_margin
    prev_buy, prev_sell = prev_margin
    margin_ratio = (curr_buy / curr_sell) if (curr_buy is not None and curr_sell and curr_sell > 0) else None
    sell_up = curr_sell is not None and prev_sell is not None and curr_sell > prev_sell
    buy_dn = curr_buy is not None and prev_buy is not None and curr_buy < prev_buy

    agg_rules = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}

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
        r_now = float(rsi.iloc[idx])
        r_prev = float(rsi.iloc[idx - 1])
        bb_u = float(bb_upper.iloc[idx])
        bb_l = float(bb_lower.iloc[idx])
        bb_w = float(bb_width.iloc[idx])
        bb_q30 = float(bb_width_q30.iloc[idx])
        macd_n = float(macd.iloc[idx])
        macd_p = float(macd.iloc[idx - 1])
        macd_s = float(macd_sig.iloc[idx])
        r_low_3d = float(recent_low_3d.iloc[idx])

        if any(pd.isna(v) for v in (m5_n, m20_n, m25_n, m25_p, m75_n, m75_p, r_now, r_prev, bb_w, bb_q30)):
            continue

        is_rebound = (cl > op) or ((cl - lo) > (hi - cl))
        vol_today_ratio = float(vol_s.iloc[idx]) / v20
        vol_spike_3d = float(vol_max_3d.iloc[idx]) / v20
        vol_spike_5d = float(vol_max_5d.iloc[idx]) / v20
        slope_25 = ((m25_n - m25_p) / m25_p) * 100
        kairi_25 = ((cl - m25_n) / m25_n) * 100

        # 1. セリクラ・ディープセリクラ（本番完全一致）
        if (
            v20 >= CONFIG["MIN_VOL_SELLCLIMAX"]
            and bool(rev_po_daily.iloc[idx])
            and lo <= bb_l
            and vol_spike_3d >= 1.8
            and is_rebound
        ):
            if slope_25 <= -0.5 and kairi_25 <= -15.0:
                evaluate_trade(df, idx, all_stats["dsc"])
            elif kairi_25 <= -10.0:
                evaluate_trade(df, idx, all_stats["sc"])

        dtc = (curr_buy / v20) if curr_buy is not None else None
        if dtc is not None and dtc > CONFIG["MAX_DAYS_TO_COVER"]:
            continue

        # 2. BBスクイーズ＋MACD（本番完全一致）
        if (
            bb_w <= bb_q30
            and macd_n > macd_s
            and macd_n > macd_p
            and m25_n >= m25_p * 0.998
            and cl > m20_n
        ):
            evaluate_trade(df, idx, all_stats["bb"])

        # 3. 75MA上向き×RSI42以下反転（本番完全一致）
        if (
            m75_n > m75_p
            and m25_n > m75_n
            and r_prev <= 42.0
            and r_now > r_prev
            and cl > op
            and is_rebound
        ):
            evaluate_trade(df, idx, all_stats["rsi"])

        # 4. MA25厳密タッチ×RSI50以下（[反発済] と [タッチ中] を本番完全一致で分離）
        if (
            m25_n > m25_p
            and m25_n > m75_n
            and r_now <= 50.0
            and macd_n > macd_p
            and cl > op
        ):
            is_touched_3d = (r_low_3d <= m25_n * 1.005) and (r_low_3d >= m25_n * 0.97)
            is_touch_now = (lo <= m25_n * 1.005) and (cl >= m25_n * 0.985) and is_rebound
            if is_touched_3d and cl > m5_n:
                evaluate_trade(df, idx, all_stats["ma25_rebounded"])
            elif is_touch_now:
                evaluate_trade(df, idx, all_stats["ma25_touching"])

        # 5. 日・週・月足 フルPO初日（本番完全一致：週足・月足リサンプリング含む）
        if cl <= bb_u * 1.01 and bool(po_daily.iloc[idx]) and not bool(po_daily.iloc[idx - 1]):
            df_sub = df.iloc[: idx + 1]
            df_w = df_sub.resample("W-FRI").agg(agg_rules).dropna()
            df_m = df_sub.resample("ME").agg(agg_rules).dropna()
            if is_perfect_order(df_w) and is_perfect_order(df_m):
                evaluate_trade(df, idx, all_stats["po"])

        # 6. 新高値ブレイク（本番完全一致）
        start_52w = max(0, (len(df) + idx + 1) - 250)
        end_52w = len(df) + idx
        if end_52w > start_52w:
            high_52w = float(high_s.iloc[start_52w:end_52w].max())
            if (
                cl > high_52w
                and vol_today_ratio >= 1.5
                and cl > op
                and (hi - cl) <= (cl - op)
            ):
                evaluate_trade(df, idx, all_stats["nh"])

        # 7. 踏み上げ（本番完全一致）
        if margin_ratio is not None and cl > m25_n and vol_spike_5d >= 1.3:
            if (margin_ratio < 1.0 and (sell_up or buy_dn)) or (margin_ratio <= 4.0 and sell_up and buy_dn):
                evaluate_trade(df, idx, all_stats["sqz"])


def main() -> None:
    start = time.time()
    print("1. 銘柄一覧・信用残を取得中...", flush=True)
    tickers = get_prime_tickers()
    curr_m, prev_m = get_margin_data()
    codes = list(tickers.keys())
    print(f"   対象: {len(codes)}銘柄 ({time.time() - start:.1f}秒)", flush=True)

    def make_bucket() -> dict[str, list]:
        return {"ret_5d": [], "tp3_sl5": [], "limit_tp3": []}

    keys = ("bb", "rsi", "ma25_rebounded", "ma25_touching", "po", "nh", "dsc", "sc", "sqz")
    all_stats = {k: make_bucket() for k in keys}
    titles = {
        "bb": "【最有力・初動】BBスクイーズ＋MACD反転",
        "rsi": "【押し目】75MA上向き×RSI42以下反転",
        "ma25_rebounded": "【押し目】MA25厳密タッチ［反発済］",
        "ma25_touching": "【押し目】MA25厳密タッチ［タッチ中］",
        "po": "【順張り】日・週・月足 フルPO初日（厳密）",
        "nh": "【新高値】52週高値ブレイク",
        "dsc": "【ディープセリクラ】乖離-15%超",
        "sc": "【セリクラ】乖離-10%超",
        "sqz": "【踏み上げ】需給急良化",
    }

    chunk_size = CONFIG["CHUNK_SIZE"]
    total_days = CONFIG["LOOKBACK_START"] - CONFIG["LOOKBACK_END"] + 1

    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        t0 = time.time()
        print(f"2. 本番完全一致 過去2年間（480営業日）検証中 ({i+1}〜{min(i+chunk_size, len(codes))}件)...", end=" ", flush=True)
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
                test_strict_two_years(
                    df,
                    curr_m.get(code, (None, None)),
                    prev_m.get(code, (None, None)),
                    all_stats,
                )
            except Exception:
                continue
        print(f"完了 ({time.time() - t0:.1f}秒)", flush=True)

    print(
        f"\n■ 本番Discord通知 完全一致ver. 過去2年間（480営業日）厳密バックテスト結果（処理 {time.time() - start:.1f}秒）\n",
        flush=True,
    )

    for key, title in titles.items():
        st = all_stats[key]
        n = len(st["ret_5d"])
        print(f"=== {title}（総シグナル: {n}件 / 1日平均 {n/total_days:.2f}件） ===", flush=True)
        if n == 0:
            continue

        w_5d = sum(1 for r in st["ret_5d"] if r > 0)
        avg_5d = sum(st["ret_5d"]) / n
        w_tp = sum(1 for x in st["tp3_sl5"] if x)

        lim_arr = st["limit_tp3"]
        n_lim = len(lim_arr)
        w_lim = sum(1 for x in lim_arr if x)

        print(f"  ① 5日後終値決済 ：勝率 {w_5d}/{n} ({w_5d/n*100:.1f}%) / 平均騰落率 {avg_5d:+.2f}%", flush=True)
        print(f"  ② +3%利確(-5%損切)：勝率 {w_tp}/{n} ({w_tp/n*100:.1f}%)", flush=True)
        if n_lim > 0:
            print(f"  ③ 翌日-1.5%指値→+3%利確：約定 {n_lim}件 / 勝率 {w_lim}/{n_lim} ({w_lim/n_lim*100:.1f}%)", flush=True)
        print("", flush=True)
if __name__ == "__main__":
    main()
