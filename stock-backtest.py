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
    "HISTORY_PERIOD": "3y",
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
            and any(k in " ".join(r.astype(str)) for k in ("買残", "買い残", "買"))
        ),
        None,
    )
    if header_idx is None:
        return {}

    col_names = []
    for col_i in range(df.shape[1]):
        top_v = str(df.iloc[max(0, header_idx - 1), col_i]).strip()
        cur_v = str(df.iloc[header_idx, col_i]).strip()
        sub_v = str(df.iloc[min(len(df) - 1, header_idx + 1), col_i]).strip()
        col_names.append(f"{top_v}_{cur_v}_{sub_v}")

    df.columns = col_names
    df = df.iloc[header_idx + 1 :]

    code_col = next(c for c in df.columns if "コード" in c)
    buy_col = next(
        (c for c in df.columns if any(k in c for k in ("買残", "買い残")) and "前週" not in c),
        next((c for c in df.columns if "買" in c and "前週" not in c and "比率" not in c), None),
    )
    sell_col = next(
        (c for c in df.columns if any(k in c for k in ("売残", "売り残")) and "前週" not in c),
        next((c for c in df.columns if "売" in c and "前週" not in c and "比率" not in c), None),
    )

    if buy_col is None:
        return {}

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
def evaluate_trade(df: pd.DataFrame, idx: int, stats: dict[str, list]) -> None:
    cl = float(df["Close"].iloc[idx])
    future = df.iloc[idx + 1 : idx + 11]
    if len(future) < 10:
        return

    close_5d = float(df["Close"].iloc[idx + 5])
    stats["ret_5d"].append(((close_5d - cl) / cl) * 100)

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

def check_elliott_golden(
    df: pd.DataFrame, idx: int, cl: float, op: float, m5_n: float, m5_p: float, m25_n: float, m25_p: float, m75_n: float, macd_n: float, macd_p: float
) -> bool:
    prev_cl = float(df["Close"].iloc[idx - 1])
    # 点火初日限定（前日は5日線以下、今日初めて5日線を陽線で上抜け）
    if not (cl > op and cl > m5_n and prev_cl <= m5_p and cl > m75_n and m25_n > m25_p and macd_n > macd_p):
        return False

    win_start = len(df) + idx - 60
    win_end = len(df) + idx + 1
    if win_start < 0:
        return False

    low_s = df["Low"]
    high_s = df["High"]
    vol_s = df["Volume"]

    low_slice = low_s.iloc[win_start : win_end - 5]
    wave1_start_pos = int(low_slice.values.argmin()) + win_start
    wave1_low = float(low_s.iloc[wave1_start_pos])

    if wave1_start_pos >= win_end - 3:
        return False
    high_slice = high_s.iloc[wave1_start_pos + 1 : win_end - 1]
    if high_slice.empty:
        return False
    wave1_peak_pos = int(high_slice.values.argmax()) + wave1_start_pos + 1
    wave1_high = float(high_s.iloc[wave1_peak_pos])

    if (win_end - 1) - wave1_peak_pos < 3:
        return False

    wave1_gain_pct = ((wave1_high - wave1_low) / wave1_low) * 100
    if not (15.0 <= wave1_gain_pct <= 40.0):
        return False

    pullback_low = float(low_s.iloc[wave1_peak_pos + 1 : win_end].min())
    retracement = (wave1_high - pullback_low) / (wave1_high - wave1_low)
    if not (0.45 <= retracement <= 0.65):
        return False

    wave1_peak_vol = float(vol_s.iloc[max(wave1_start_pos, wave1_peak_pos - 2) : wave1_peak_pos + 2].max())
    wave2_avg_vol = float(vol_s.iloc[wave1_peak_pos + 1 : win_end - 1].mean())
    if wave1_peak_vol <= 0 or wave2_avg_vol > wave1_peak_vol * 0.60:
        return False

    return True

def test_final_two_years(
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

    bb_lower = ma20 - std20 * 2
    bb_width = (std20 * 4) / ma20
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
        m5_p = float(ma5.iloc[idx - 1])
        m20_n = float(ma20.iloc[idx])
        m25_n = float(ma25.iloc[idx])
        m25_p = float(ma25.iloc[idx - 1])
        m75_n = float(ma75.iloc[idx])
        m75_p = float(ma75.iloc[idx - 1])
        r_now = float(rsi.iloc[idx])
        r_prev = float(rsi.iloc[idx - 1])
        bb_l = float(bb_lower.iloc[idx])
        bb_w = float(bb_width.iloc[idx])
        bb_q30 = float(bb_width_q30.iloc[idx])
        macd_n = float(macd.iloc[idx])
        macd_p = float(macd.iloc[idx - 1])
        macd_s = float(macd_sig.iloc[idx])
        r_low_3d = float(recent_low_3d.iloc[idx])

        if any(pd.isna(v) for v in (m5_n, m5_p, m20_n, m25_n, m25_p, m75_n, m75_p, r_now, r_prev, bb_w, bb_q30)):
            continue

        is_rebound = (cl > op) or ((cl - lo) > (hi - cl))
        vol_today_ratio = float(vol_s.iloc[idx]) / v20
        vol_spike_3d = float(vol_max_3d.iloc[idx]) / v20
        vol_spike_5d = float(vol_max_5d.iloc[idx]) / v20
        slope_25 = ((m25_n - m25_p) / m25_p) * 100
        kairi_25 = ((cl - m25_n) / m25_n) * 100

        # 1. セリクラ系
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

        # 2. エリオット第3波初動（黄金条件）
        if check_elliott_golden(df, idx, cl, op, m5_n, m5_p, m25_n, m25_p, m75_n, macd_n, macd_p):
            evaluate_trade(df, idx, all_stats["elliott"])

        # 3. MA25厳密タッチ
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

        # 4. 新高値ブレイク
        start_52w = max(0, (len(df) + idx + 1) - 250)
        end_52w = len(df) + idx
        if end_52w > start_52w:
            high_52w = float(high_s.iloc[start_52w:end_52w].max())
            if cl > high_52w and vol_today_ratio >= 1.5 and cl > op and (hi - cl) <= (cl - op):
                evaluate_trade(df, idx, all_stats["nh"])

        # 5. 75MA上向き×RSI42以下
        if m75_n > m75_p and m25_n > m75_n and r_prev <= 42.0 and r_now > r_prev and cl > op and is_rebound:
            evaluate_trade(df, idx, all_stats["rsi"])

        # 6. BBスクイーズ＋MACD
        if bb_w <= bb_q30 and macd_n > macd_s and macd_n > macd_p and m25_n >= m25_p * 0.998 and cl > m20_n:
            evaluate_trade(df, idx, all_stats["bb"])

        # 7. 踏み上げ（修正版）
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

    keys = ("dsc", "sc", "elliott", "ma25_rebounded", "ma25_touching", "nh", "rsi", "bb", "sqz")
    all_stats = {k: make_bucket() for k in keys}
    titles = {
        "dsc": "【1位】ディープセリクラ（乖離-15%超）",
        "sc": "【2位】セリクラ（乖離-10%超）",
        "elliott": "【新枠】エリオット第3波初動（半値〜61.8%押し×点火初日）",
        "ma25_rebounded": "【押し目】MA25厳密タッチ［反発済］",
        "ma25_touching": "【押し目】MA25厳密タッチ［タッチ中］",
        "nh": "【新高値】52週高値ブレイク",
        "rsi": "【押し目】75MA上向き×RSI42以下反転",
        "bb": "【初動】BBスクイーズ＋MACD反転",
        "sqz": "【需給】踏み上げ候補（Excel列名修正版）",
    }

    chunk_size = CONFIG["CHUNK_SIZE"]
    total_days = CONFIG["LOOKBACK_START"] - CONFIG["LOOKBACK_END"] + 1

    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        t0 = time.time()
        print(f"2. 最終版ロジック 過去2年間検証中 ({i+1}〜{min(i+chunk_size, len(codes))}件)...", end=" ", flush=True)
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
                test_final_two_years(
                    df,
                    curr_m.get(code, (None, None)),
                    prev_m.get(code, (None, None)),
                    all_stats,
                )
            except Exception:
                continue
        print(f"完了 ({time.time() - t0:.1f}秒)", flush=True)

    print(f"\n■ 最終決定版ロジック 過去2年間（480営業日）バックテスト結果（処理 {time.time() - start:.1f}秒）\n", flush=True)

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
