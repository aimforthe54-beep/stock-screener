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
    "MAX_DAYS_TO_COVER": 3.0,
    "CHUNK_SIZE": 500,
    "HISTORY_PERIOD": "3y",  # 2年検証＋助走期間用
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

def parse_margin_excel(file_url: str) -> dict[str, float]:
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
                out[f"{code}.T"] = float(bv)
    return out

def get_margin_data() -> dict[str, float]:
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

def evaluate_elliott_trade(df: pd.DataFrame, idx: int, stats: dict[str, list]) -> None:
    cl = float(df["Close"].iloc[idx])
    future = df.iloc[idx + 1 : idx + 11]
    if len(future) < 10:
        return

    # 1. 5日後終値決済
    close_5d = float(df["Close"].iloc[idx + 5])
    stats["ret_5d"].append(((close_5d - cl) / cl) * 100)

    # 2. 10日後終値決済（第3波の伸び確認用）
    close_10d = float(df["Close"].iloc[idx + 10])
    stats["ret_10d"].append(((close_10d - cl) / cl) * 100)

    # 3. 10日以内 +3%利確 / -5%損切り
    tp3 = cl * 1.03
    sl5 = cl * 0.95
    won_tp3 = False
    for _, row in future.iterrows():
        if float(row["Low"]) <= sl5:
            won_tp3 = False
            break
        if float(row["High"]) >= tp3:
            won_tp3 = True
            break
    stats["tp3_sl5"].append(won_tp3)

    # 4. 10日以内 +5%利確（大波狙い） / -5%損切り
    tp5 = cl * 1.05
    won_tp5 = False
    for _, row in future.iterrows():
        if float(row["Low"]) <= sl5:
            won_tp5 = False
            break
        if float(row["High"]) >= tp5:
            won_tp5 = True
            break
    stats["tp5_sl5"].append(won_tp5)

    # 5. 翌日 -1.5% 指値約定 → +3%利確 / -5%損切り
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

def test_elliott_two_years(
    code: str,
    name: str,
    df: pd.DataFrame,
    curr_buy: float | None,
    stats: dict[str, list],
    recent_hits: list[dict],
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
    ma25 = close_s.rolling(25).mean()
    ma75 = close_s.rolling(75).mean()
    macd = close_s.ewm(span=12, adjust=False).mean() - close_s.ewm(span=26, adjust=False).mean()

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

        dtc = (curr_buy / v20) if curr_buy is not None else None
        if dtc is not None and dtc > CONFIG["MAX_DAYS_TO_COVER"]:
            continue

        m5_n = float(ma5.iloc[idx])
        m25_n = float(ma25.iloc[idx])
        m25_p = float(ma25.iloc[idx - 1])
        m75_n = float(ma75.iloc[idx])
        macd_n = float(macd.iloc[idx])
        macd_p = float(macd.iloc[idx - 1])

        if any(pd.isna(v) for v in (m5_n, m25_n, m25_p, m75_n, macd_n, macd_p)):
            continue

        # 【条件④：第3波スタート点火】陽線＋5日線超え＋25日線上向き＋MACD好転＋75日線より上
        if not (cl > op and cl > m5_n and cl > m75_n and m25_n > m25_p and macd_n > macd_p):
            continue

        # 過去60日間の安値（第1波の起点）と、その後に付けた直近20日間の高値（第1波の頂点）を探索
        win_start = len(df) + idx - 60
        win_end = len(df) + idx + 1
        if win_start < 0:
            continue

        low_slice = low_s.iloc[win_start : win_end - 5]
        wave1_start_pos = int(low_slice.values.argmin()) + win_start
        wave1_low = float(low_s.iloc[wave1_start_pos])

        # 起点より後ろ〜昨日までの最高値（第1波の頂点）
        if wave1_start_pos >= win_end - 3:
            continue
        high_slice = high_s.iloc[wave1_start_pos + 1 : win_end - 1]
        if high_slice.empty:
            continue
        wave1_peak_pos = int(high_slice.values.argmax()) + wave1_start_pos + 1
        wave1_high = float(high_s.iloc[wave1_peak_pos])

        # 頂点から今日まで最低3営業日以上の調整期間（第2波）があること
        if (win_end - 1) - wave1_peak_pos < 3:
            continue

        # 【条件①：第1波の上昇幅】底値から+15%〜+40%の上昇波が発生していること
        wave1_gain_pct = ((wave1_high - wave1_low) / wave1_low) * 100
        if not (15.0 <= wave1_gain_pct <= 40.0):
            continue

        # 【条件②：第2波の押し目深さ（フィボナッチ 38.2%〜61.8% 付近）】
        # 頂点から直近3日間の最安値までの押し幅が、第1波上昇幅の35%〜65%以内
        pullback_low = float(low_s.iloc[wave1_peak_pos + 1 : win_end].min())
        wave1_range = wave1_high - wave1_low
        retracement = (wave1_high - pullback_low) / wave1_range
        if not (0.35 <= retracement <= 0.65):
            continue

        # 【条件③：調整中の売り枯れ（出来高減少）】
        # 第2波調整期間の平均出来高が、第1波上昇ピーク付近の最大出来高の60%以下に減少していること
        wave1_peak_vol = float(vol_s.iloc[max(wave1_start_pos, wave1_peak_pos - 2) : wave1_peak_pos + 2].max())
        wave2_avg_vol = float(vol_s.iloc[wave1_peak_pos + 1 : win_end - 1].mean())
        if wave1_peak_vol <= 0 or wave2_avg_vol > wave1_peak_vol * 0.60:
            continue

        # 全条件クリア → 成績を記録
        evaluate_elliott_trade(df, idx, stats)

        if offset <= 30:  # 直近1ヶ月半の具体例を保存
            close_5d = float(df["Close"].iloc[idx + 5])
            recent_hits.append({
                "date": df.index[idx].strftime("%Y-%m-%d"),
                "code": short_code,
                "name": name,
                "close": cl,
                "w1_gain": wave1_gain_pct,
                "ret_pct": retracement * 100,
                "ret_5d": ((close_5d - cl) / cl) * 100,
            })

def main() -> None:
    start = time.time()
    print("1. 銘柄一覧・信用残を取得中...", flush=True)
    tickers = get_prime_tickers()
    curr_m = get_margin_data()
    codes = list(tickers.keys())
    print(f"   対象: {len(codes)}銘柄 ({time.time() - start:.1f}秒)", flush=True)

    stats: dict[str, list] = {"ret_5d": [], "ret_10d": [], "tp3_sl5": [], "tp5_sl5": [], "limit_tp3": []}
    recent_hits: list[dict] = []

    chunk_size = CONFIG["CHUNK_SIZE"]
    total_days = CONFIG["LOOKBACK_START"] - CONFIG["LOOKBACK_END"] + 1

    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        t0 = time.time()
        print(f"2. エリオット第3波初動 過去2年間検証中 ({i+1}〜{min(i+chunk_size, len(codes))}件)...", end=" ", flush=True)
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
                test_elliott_two_years(code, tickers[code], df, curr_m.get(code), stats, recent_hits)
            except Exception:
                continue
        print(f"完了 ({time.time() - t0:.1f}秒)", flush=True)

    n = len(stats["ret_5d"])
    print(f"\n■ エリオット波動「第3波初動（第2波半値押し）」過去2年間（480営業日）検証結果（処理 {time.time() - start:.1f}秒）\n", flush=True)
    print(f"総シグナル数: {n}件 / 1日平均 {n/total_days:.2f}件\n", flush=True)

    if n > 0:
        w5 = sum(1 for r in stats["ret_5d"] if r > 0)
        avg5 = sum(stats["ret_5d"]) / n
        w10 = sum(1 for r in stats["ret_10d"] if r > 0)
        avg10 = sum(stats["ret_10d"]) / n
        wtp3 = sum(1 for x in stats["tp3_sl5"] if x)
        wtp5 = sum(1 for x in stats["tp5_sl5"] if x)

        lim = stats["limit_tp3"]
        n_lim = len(lim)
        w_lim = sum(1 for x in lim if x)

        print(f"  ① 5日後終値決済      ：勝率 {w5}/{n} ({w5/n*100:.1f}%) / 平均騰落率 {avg5:+.2f}%", flush=True)
        print(f"  ② 10日後終値決済     ：勝率 {w10}/{n} ({w10/n*100:.1f}%) / 平均騰落率 {avg10:+.2f}%", flush=True)
        print(f"  ③ +3%利確(-5%損切り) ：勝率 {wtp3}/{n} ({wtp3/n*100:.1f}%)", flush=True)
        print(f"  ④ +5%利確(-5%損切り) ：勝率 {wtp5}/{n} ({wtp5/n*100:.1f}%)", flush=True)
        if n_lim > 0:
            print(f"  ⑤ 翌日-1.5%指値→+3%利確：約定 {n_lim}件 / 勝率 {w_lim}/{n_lim} ({w_lim/n_lim*100:.1f}%)", flush=True)

        if recent_hits:
            print("\n【直近の該当銘柄例（最新10件）】", flush=True)
            for h in sorted(recent_hits, key=lambda x: x["date"], reverse=True)[:10]:
                print(
                    f"  └ {h['date']} {h['name']}({h['code']}) {h['close']:,.0f}円 "
                    f"[1波:+{h['w1_gain']:.1f}% / 押し:{h['ret_pct']:.0f}%] → 5日後:{h['ret_5d']:+.2f}%",
                    flush=True,
                )

if __name__ == "__main__":
    main()

