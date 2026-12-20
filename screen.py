import os
import io
import requests
import pandas as pd
import yfinance as yf
from bs4 import BeautifulSoup

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL")
HEADERS = {"User-Agent": "Mozilla/5.0"}

def get_prime_tickers():
    url = "https://jpx.co.jp"
    try:
        res = requests.get(url, headers=HEADERS, timeout=20)
        df = pd.read_excel(io.BytesIO(res.content))
        tickers = {}
        for _, row in df.iterrows():
            row_vals = [str(v).strip() for v in row.values]
            if any("プライム" in v for v in row_vals):
                code = ""
                name = ""
                for idx, val in enumerate(row_vals):
                    if len(val) == 4 and val.isdigit():
                        code = val
                        if idx + 1 < len(row_vals):
                            name = row_vals[idx + 1]
                        break
                if code:
                    tickers[f"{code}.T"] = name
        print(f"取得銘柄数: {len(tickers)}件")
        return tickers
    except Exception as e:
        print(f"JPX銘柄リスト取得エラー: {e}")
        return {}

def get_margin_data_2weeks():
    try:
        index_url = "https://jpx.co.jp"
        res = requests.get(index_url, headers=HEADERS, timeout=20)
        res.encoding = res.apparent_encoding
        soup = BeautifulSoup(res.text, "html.parser")
        xls_links = []
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if href.endswith(".xls") or href.endswith(".xlsx"):
                full_url = href if href.startswith("http") else "https://jpx.co.jp" + href
                if full_url not in xls_links:
                    xls_links.append(full_url)
            if len(xls_links) >= 2:
                break

        def parse_margin_xls(file_url):
            r = requests.get(file_url, headers=HEADERS, timeout=20)
            df = pd.read_excel(io.BytesIO(r.content), header=None)
            header_idx = None
            for idx, row in df.iterrows():
                row_str = " ".join(row.astype(str).tolist())
                if "コード" in row_str and ("買残" in row_str or "買い残" in row_str):
                    header_idx = idx
                    break
            if header_idx is None:
                return {}
            df.columns = df.iloc[header_idx].astype(str).str.strip()
            df = df.iloc[header_idx + 1 :]
            code_col = [c for c in df.columns if "コード" in c][0]
            buy_cols = [c for c in df.columns if ("買残" in c or "買い残" in c) and "前週" not in c]
            buy_col = buy_cols[0]
            result = {}
            for _, row in df.iterrows():
                c = str(row[code_col]).strip()[:4]
                if len(c) == 4 and c.isdigit():
                    val = pd.to_numeric(str(row[buy_col]).replace(",", ""), errors="coerce")
                    if pd.notna(val):
                        result[f"{c}.T"] = float(val)
            return result

        curr_margin = parse_margin_xls(xls_links[0]) if len(xls_links) >= 1 else {}
        prev_margin = parse_margin_xls(xls_links[1]) if len(xls_links) >= 2 else {}
        return curr_margin, prev_margin
    except Exception as e:
        print(f"信用残データ取得スキップ: {e}")
        return {}, {}

def check_po(df):
    if len(df) < 76:
        return False
    close = df["Close"]
    ma5 = close.rolling(5).mean()
    ma25 = close.rolling(25).mean()
    ma75 = close.rolling(75).mean()

    c_now = close.iloc[-1]
    m5_now, m5_prev = ma5.iloc[-1], ma5.iloc[-2]
    m25_now, m25_prev = ma25.iloc[-1], ma25.iloc[-2]
    m75_now, m75_prev = ma75.iloc[-1], ma75.iloc[-2]

    is_order = (c_now > m5_now) and (m5_now > m25_now) and (m25_now > m75_now)
    is_up = (m5_now > m5_prev) and (m25_now > m25_prev) and (m75_now > m75_prev)
    return bool(is_order and is_up)

def send_discord(sections):
    full_msg = "\n\n".join(sections)
    print(full_msg)
    if not WEBHOOK_URL:
        return
    if len(full_msg) <= 1950:
        requests.post(WEBHOOK_URL, json={"content": full_msg})
    else:
        requests.post(WEBHOOK_URL, json={"content": "\n\n".join(sections[:3])})
        requests.post(WEBHOOK_URL, json={"content": "\n\n".join(sections[3:])})

def screen_all_stocks():
    tickers_dict = get_prime_tickers()
    curr_margin, prev_margin = get_margin_data_2weeks()
    all_codes = list(tickers_dict.keys())

    po_hits = []
    ma25_hits = []
    bb_squeeze_hits = []
    sell_climax_hits = []

    chunk_size = 200
    for i in range(0, len(all_codes), chunk_size):
        chunk = all_codes[i : i + chunk_size]
        data = yf.download(chunk, period="10y", group_by="ticker", threads=True, progress=False)

        for code in chunk:
            try:
                if code not in data.columns.levels[0]:
                    continue
                df_d = data[code].dropna()
                if len(df_d) < 80:
                    continue

                close = float(df_d["Close"].iloc[-1])
                low = float(df_d["Low"].iloc[-1])
                vol_series = df_d["Volume"]
                vol_20 = float(vol_series.rolling(20).mean().iloc[-1])

                if close * 100 > 1_000_000 or vol_20 < 300_000:
                    continue

                name = tickers_dict[code]
                short_code = code.replace(".T", "")

                margin_buy = curr_margin.get(code)
                prev_buy = prev_margin.get(code)
                days_to_cover = (margin_buy / vol_20) if margin_buy is not None else None
                margin_change_pct = None
                if margin_buy is not None and prev_buy and prev_buy > 0:
                    margin_change_pct = ((margin_buy - prev_buy) / prev_buy) * 100

                margin_tag = f" [消化{days_to_cover:.1f}日]" if days_to_cover is not None else ""

                c_series = df_d["Close"]
                ma5 = c_series.rolling(5).mean()
                ma20 = c_series.rolling(20).mean()
                ma25 = c_series.rolling(25).mean()
                std20 = c_series.rolling(20).std()

                bb_upper2 = ma20 + (std20 * 2)
                bb_lower2 = ma20 - (std20 * 2)
                bb_width = (bb_upper2 - bb_lower2) / ma20

                ema12 = c_series.ewm(span=12, adjust=False).mean()
                ema26 = c_series.ewm(span=26, adjust=False).mean()
                macd = ema12 - ema26
                signal = macd.ewm(span=9, adjust=False).mean()

                m5_now = float(ma5.iloc[-1])
                m25_now, m25_prev = float(ma25.iloc[-1]), float(ma25.iloc[-2])
                macd_now, macd_prev = float(macd.iloc[-1]), float(macd.iloc[-2])
                sig_now = float(signal.iloc[-1])

                is_high_liquidity = vol_20 >= 1_000_000
                is_margin_drop = (margin_change_pct is not None) and (margin_change_pct <= -10.0)
                ma25_kairi = ((close - m25_now) / m25_now) * 100
                is_sharp_fall = (ma25_kairi <= -10.0) or (low <= float(bb_lower2.iloc[-1]))
                recent_vol_spike = (float(vol_series.iloc[-5:].max()) / vol_20) >= 1.8

                if is_high_liquidity and is_margin_drop and is_sharp_fall and recent_vol_spike:
                    sell_climax_hits.append(
                        f"・**{name}** ({short_code})：{close:,.0f}円 (乖離{ma25_kairi:.1f}% / 買残{margin_change_pct:.1f}%)"
                    )

                if days_to_cover is not None and days_to_cover > 3.0:
                    continue

                df_w = df_d.resample("W-FRI").agg(
                    {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
                ).dropna()
                df_m = df_d.resample("ME").agg(
                    {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
                ).dropna()

                if check_po(df_d) and check_po(df_w) and check_po(df_m):
                    if close <= float(bb_upper2.iloc[-1]) * 1.01:
                        po_hits.append(f"・**{name}** ({short_code})：{close:,.0f}円{margin_tag}")

                is_gc_up = (m5_now > m25_now) and (m25_now > m25_prev)
                is_touch_ma25 = (low <= m25_now * 1.015) and (close >= m25_now * 0.985)
                is_macd_up = macd_now > macd_prev

                if is_gc_up and is_touch_ma25 and is_macd_up:
                    ma25_hits.append(
                        f"・**{name}** ({short_code})：{close:,.0f}円 (MA25:{m25_now:,.0f}){margin_tag}"
                    )

                is_squeeze = float(bb_width.iloc[-1]) <= float(bb_width.rolling(60).quantile(0.20).iloc[-1])
                is_macd_cross = (macd_now > sig_now) and (macd_now > macd_prev)
                is_ma25_flat_up = m25_now >= m25_prev * 0.998

                if is_squeeze and is_macd_cross and is_ma25_flat_up and (close > float(ma20.iloc[-1])):
                    bb_squeeze_hits.append(
                        f"・**{name}** ({short_code})：{close:,.0f}円{margin_tag}"
                    )

            except Exception:
                continue

    sections = [
        f"📊 **東証プライム全銘柄 朝イチ自動スクリーニング**（対象:{len(all_codes)}銘柄）\n※1単元100万以下 / A〜Cは買い残消化3.0日以内 / Dは平均出来高100万株超限定",
        f"🚀 **【順張り】日・週・月足 フルPO（{len(po_hits)}件）**\n" + ("\n".join(po_hits[:15]) if po_hits else "・該当なし"),
        f"🎯 **【押し目】GC＋MA25上向き＋MA25タッチ（{len(ma25_hits)}件）**\n" + ("\n".join(ma25_hits[:15]) if ma25_hits else "・該当なし"),
        f"⚡ **【初動】BBスクイーズ＋MACD反転（{len(bb_squeeze_hits)}件）**\n" + ("\n".join(bb_squeeze_hits[:15]) if bb_squeeze_hits else "・該当なし"),
        f"🩸 **【セリクラ】大出来高×買残急減(-10%超)×急落（{len(sell_climax_hits)}件）**\n" + ("\n".join(sell_climax_hits[:15]) if sell_climax_hits else "・該当なし"),
    ]
    send_discord(sections)

if __name__ == "__main__":
    screen_all_stocks()
