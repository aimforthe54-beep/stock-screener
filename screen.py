import os, io, sys, subprocess
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "openpyxl", "xlrd"])

import requests, pandas as pd, yfinance as yf
from bs4 import BeautifulSoup

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL")
HEADERS = {"User-Agent": "Mozilla/5.0"}
BASE = "https://" + "w" * 3 + ".jpx.co.jp"

def get_prime_tickers():
    try:
        res = requests.get(f"{BASE}/markets/statistics-equities/misc/01.html", headers=HEADERS, timeout=20)
        res.encoding = res.apparent_encoding
        soup = BeautifulSoup(res.text, "html.parser")
        xls_url = next((a["href"] if a["href"].startswith("http") else BASE + a["href"] for a in soup.find_all("a", href=True) if "data_j" in a["href"] and a["href"].endswith((".xls", ".xlsx"))), "")
        if not xls_url:
            xls_url = f"{BASE}/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xls"
        df = pd.read_excel(io.BytesIO(requests.get(xls_url, headers=HEADERS, timeout=20).content))
        tickers = {}
        for _, row in df.iterrows():
            vals = [str(v).strip() for v in row.values]
            if any("プライム" in v for v in vals):
                for i, v in enumerate(vals):
                    if len(v) == 4 and v.isdigit():
                        tickers[f"{v}.T"] = vals[i + 1] if i + 1 < len(vals) else ""
                        break
        return tickers
    except Exception:
        return {}

def get_margin_data():
    try:
        res = requests.get(f"{BASE}/markets/statistics-equities/margin/04.html", headers=HEADERS, timeout=20)
        res.encoding = res.apparent_encoding
        soup = BeautifulSoup(res.text, "html.parser")
        links = [a["href"] if a["href"].startswith("http") else BASE + a["href"] for a in soup.find_all("a", href=True) if a["href"].endswith((".xls", ".xlsx"))][:2]
        def parse(u):
            df = pd.read_excel(io.BytesIO(requests.get(u, headers=HEADERS, timeout=20).content), header=None)
            h = next((i for i, r in df.iterrows() if "コード" in " ".join(r.astype(str)) and ("買残" in " ".join(r.astype(str)) or "買い残" in " ".join(r.astype(str)))), None)
            if h is None: return {}
            df.columns = df.iloc[h].astype(str).str.strip()
            df = df.iloc[h + 1:]
            cc = [c for c in df.columns if "コード" in c][0]
            bc = [c for c in df.columns if ("買残" in c or "買い残" in c) and "前週" not in c][0]
            sc_list = [c for c in df.columns if ("売残" in c or "売り残" in c) and "前週" not in c]
            sc_col = sc_list[0] if sc_list else None
            out = {}
            for _, r in df.iterrows():
                c = str(r[cc]).strip()[:4]
                if len(c) == 4 and c.isdigit():
                    bv = pd.to_numeric(str(r[bc]).replace(",", ""), errors="coerce")
                    sv = pd.to_numeric(str(r[sc_col]).replace(",", ""), errors="coerce") if sc_col else None
                    if pd.notna(bv):
                        out[f"{c}.T"] = (float(bv), float(sv) if pd.notna(sv) else None)
            return out
        return (parse(links[0]) if len(links) >= 1 else {}), (parse(links[1]) if len(links) >= 2 else {})
    except Exception:
        return {}, {}

def check_po(df):
    if len(df) < 76: return False
    c = df["Close"]
    m5, m25, m75 = c.rolling(5).mean(), c.rolling(25).mean(), c.rolling(75).mean()
    return bool((c.iloc[-1] > m5.iloc[-1] > m25.iloc[-1] > m75.iloc[-1]) and (m5.iloc[-1] > m5.iloc[-2]) and (m25.iloc[-1] > m25.iloc[-2]) and (m75.iloc[-1] > m75.iloc[-2]))

def check_rev_po(df):
    if len(df) < 76: return False
    c = df["Close"]
    m5, m25, m75 = c.rolling(5).mean(), c.rolling(25).mean(), c.rolling(75).mean()
    return bool((c.iloc[-1] < m5.iloc[-1] < m25.iloc[-1] < m75.iloc[-1]) and (m5.iloc[-1] < m5.iloc[-2]) and (m25.iloc[-1] < m25.iloc[-2]) and (m75.iloc[-1] < m75.iloc[-2]))

def main():
    tickers = get_prime_tickers()
    curr_m, prev_m = get_margin_data()
    codes = list(tickers.keys())
    po, ma25_l, bb_l, sc_l, dsc_l, sqz_m_l = [], [], [], [], [], []
    for i in range(0, len(codes), 200):
        chunk = codes[i:i+200]
        data = yf.download(chunk, period="10y", group_by="ticker", threads=True, progress=False)
        for code in chunk:
            try:
                if code not in data.columns.levels[0]: continue
                df = data[code].dropna()
                if len(df) < 80: continue
                op, hi, cl, lo = float(df["Open"].iloc[-1]), float(df["High"].iloc[-1]), float(df["Close"].iloc[-1]), float(df["Low"].iloc[-1])
                vs = df["Volume"]
                v20 = float(vs.rolling(20).mean().iloc[-1])
                if cl * 100 > 1_000_000 or v20 < 300_000: continue
                name, sc = tickers[code], code.replace(".T", "")
                mb, ms = curr_m.get(code, (None, None))
                pb, ps = prev_m.get(code, (None, None))
                dtc = (mb / v20) if mb is not None else None
                mcp = ((mb - pb) / pb) * 100 if (mb is not None and pb and pb > 0) else None
                ratio = (mb / ms) if (mb is not None and ms and ms > 0) else None
                tag = f" [消化{dtc:.1f}日]" if dtc is not None else ""
                cs = df["Close"]
                m5, m20, m25, s20 = cs.rolling(5).mean(), cs.rolling(20).mean(), cs.rolling(25).mean(), cs.rolling(20).std()
                bbu, bbl = m20 + s20 * 2, m20 - s20 * 2
                bbw = (bbu - bbl) / m20
                macd = cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean()
                sig = macd.ewm(span=9, adjust=False).mean()
                m5n, m25n, m25p = float(m5.iloc[-1]), float(m25.iloc[-1]), float(m25.iloc[-2])
                mn, mp, sn = float(macd.iloc[-1]), float(macd.iloc[-2]), float(sig.iloc[-1])
                kairi = ((cl - m25n) / m25n) * 100
                m25_slope = ((m25n - m25p) / m25p) * 100
                v_spike3 = float(vs.iloc[-3:].max()) / v20
                v_spike5 = float(vs.iloc[-5:].max()) / v20
                is_rebound_bar = (cl > op) or ((cl - lo) > (hi - cl))
                if v20 >= 500_000 and check_rev_po(df) and (lo <= float(bbl.iloc[-1])) and v_spike3 >= 1.8 and is_rebound_bar:
                    m_info = f" / 買残{mcp:.1f}%" if mcp is not None else ""
                    if (m25_slope <= -0.5) and (kairi <= -15.0):
                        dsc_l.append(f"・{name} ({sc})：{cl:,.0f}円 (乖離{kairi:.1f}% / 25MA傾き{m25_slope:.2f}%{m_info})")
                    elif kairi <= -10.0:
                        sc_l.append(f"・{name} ({sc})：{cl:,.0f}円 (乖離{kairi:.1f}%{m_info})")
                if dtc is not None and dtc > 3.0: continue
                if ratio is not None and cl > m25n and v_spike5 >= 1.3:
                    sell_up = (ms is not None and ps is not None and ms > ps)
                    buy_dn = (mb is not None and pb is not None and mb < pb)
                    if (ratio < 1.0 and (sell_up or buy_dn)) or (ratio <= 4.0 and sell_up and buy_dn):
                        sqz_m_l.append(f"・{name} ({sc})：{cl:,.0f}円 [倍率{ratio:.2f}倍/消化{dtc:.1f}日]")
                df_w = df.resample("W-FRI").agg({"Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"}).dropna()
                df_m = df.resample("ME").agg({"Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"}).dropna()
                if check_po(df) and check_po(df_w) and check_po(df_m) and cl <= float(bbu.iloc[-1]) * 1.01:
                    po.append(f"・{name} ({sc})：{cl:,.0f}円{tag}")
                if (m5n > m25n) and (m25n > m25p) and (mn > mp):
                    recent_low3 = float(df["Low"].iloc[-3:].min())
                    is_touched_3d = (recent_low3 <= m25n * 1.02) and (recent_low3 >= m25n * 0.97)
                    is_touch_now = (lo <= m25n * 1.015) and (cl >= m25n * 0.985)
                    if is_touched_3d and (cl > m5n):
                        ma25_l.append(f"・[反発済]{name} ({sc})：{cl:,.0f}円 (MA25:{m25n:,.0f}){tag}")
                    elif is_touch_now:
                        ma25_l.append(f"・[タッチ中]{name} ({sc})：{cl:,.0f}円 (MA25:{m25n:,.0f}){tag}")
                if float(bbw.iloc[-1]) <= float(bbw.rolling(60).quantile(0.20).iloc[-1]) and (mn > sn) and (mn > mp) and (m25n >= m25p * 0.998) and (cl > float(m20.iloc[-1])):
                    bb_l.append(f"・{name} ({sc})：{cl:,.0f}円{tag}")
            except Exception:
                continue
    secs = [
        f"■ 東証プライム全銘柄 朝イチ自動スクリーニング（対象:{len(codes)}銘柄）\n※1単元100万以下 / A〜C・Fは買い残消化3.0日以内 / D・Eは平均出来高50万株超限定",
        f"【順張り】日・週・月足 フルPO（{len(po)}件）\n" + ("\n".join(po[:15]) if po else "・該当なし"),
        f"【押し目】MA25タッチ中＆反発済（{len(ma25_l)}件）\n" + ("\n".join(ma25_l[:20]) if ma25_l else "・該当なし"),
        f"【初動】BBスクイーズ＋MACD反転（{len(bb_l)}件）\n" + ("\n".join(bb_l[:15]) if bb_l else "・該当なし"),
        f"【セリクラ】逆PO×乖離-10%超×大出来高×底打ち（{len(sc_l)}件）\n" + ("\n".join(sc_l[:15]) if sc_l else "・該当なし"),
        f"【ディープセリクラ】25MA急落中×乖離-15%超×大底狙い（{len(dsc_l)}件）\n" + ("\n".join(dsc_l[:15]) if dsc_l else "・該当なし"),
        f"【踏み上げ】売り長or倍率4倍以下で需給急良化（{len(sqz_m_l)}件）\n" + ("\n".join(sqz_m_l[:15]) if sqz_m_l else "・該当なし"),
    ]
    if WEBHOOK_URL:
        requests.post(WEBHOOK_URL, json={"content": "\n\n".join(secs[:4])})
        requests.post(WEBHOOK_URL, json={"content": "\n\n".join(secs[4:])})

if __name__ == "__main__":
    main()
