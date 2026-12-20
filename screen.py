import os, io, sys, subprocess
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "openpyxl", "xlrd"])

import requests, pandas as pd, yfinance as yf
from bs4 import BeautifulSoup

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL")
HEADERS = {"User-Agent": "Mozilla/5.0"}
BASE = "https://www.jpx.co.jp"

def get_prime_tickers():
    err_msg = ""
    try:
        res = requests.get(f"{BASE}/markets/statistics-equities/misc/01.html", headers=HEADERS, timeout=20)
        res.encoding = res.apparent_encoding
        soup = BeautifulSoup(res.text, "html.parser")
        xls_url = ""
        for a in soup.find_all("a", href=True):
            if "data_j" in a["href"] and a["href"].endswith((".xls", ".xlsx")):
                xls_url = a["href"] if a["href"].startswith("http") else BASE + a["href"]
                break
        if not xls_url:
            xls_url = f"{BASE}/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xls"
        r = requests.get(xls_url, headers=HEADERS, timeout=20)
        df = pd.read_excel(io.BytesIO(r.content))
        tickers = {}
        for _, row in df.iterrows():
            vals = [str(v).strip() for v in row.values]
            if any("プライム" in v for v in vals):
                for i, v in enumerate(vals):
                    if len(v) == 4 and v.isdigit():
                        tickers[f"{v}.T"] = vals[i + 1] if i + 1 < len(vals) else ""
                        break
        return tickers, err_msg
    except Exception as e:
        return {}, str(e)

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
            out = {}
            for _, r in df.iterrows():
                c = str(r[cc]).strip()[:4]
                if len(c) == 4 and c.isdigit():
                    v = pd.to_numeric(str(r[bc]).replace(",", ""), errors="coerce")
                    if pd.notna(v): out[f"{c}.T"] = float(v)
            return out
        return (parse(links[0]) if len(links) >= 1 else {}), (parse(links[1]) if len(links) >= 2 else {})
    except Exception:
        return {}, {}

def check_po(df):
    if len(df) < 76: return False
    c = df["Close"]
    m5, m25, m75 = c.rolling(5).mean(), c.rolling(25).mean(), c.rolling(75).mean()
    return bool((c.iloc[-1] > m5.iloc[-1] > m25.iloc[-1] > m75.iloc[-1]) and (m5.iloc[-1] > m5.iloc[-2]) and (m25.iloc[-1] > m25.iloc[-2]) and (m75.iloc[-1] > m75.iloc[-2]))

def main():
    tickers, err_msg = get_prime_tickers()
    curr_m, prev_m = get_margin_data()
    codes = list(tickers.keys())
    po, ma25_l, bb_l, sc_l = [], [], [], []
    for i in range(0, len(codes), 200):
        chunk = codes[i:i+200]
        data = yf.download(chunk, period="10y", group_by="ticker", threads=True, progress=False)
        for code in chunk:
            try:
                if code not in data.columns.levels[0]: continue
                df = data[code].dropna()
                if len(df) < 80: continue
                cl, lo, vs = float(df["Close"].iloc[-1]), float(df["Low"].iloc[-1]), df["Volume"]
                v20 = float(vs.rolling(20).mean().iloc[-1])
                if cl * 100 > 1_000_000 or v20 < 300_000: continue
                name, sc = tickers[code], code.replace(".T", "")
                mb, pb = curr_m.get(code), prev_m.get(code)
                dtc = (mb / v20) if mb is not None else None
                mcp = ((mb - pb) / pb) * 100 if (mb is not None and pb and pb > 0) else None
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
                if v20 >= 1_000_000 and mcp is not None and mcp <= -10.0 and (kairi <= -10.0 or lo <= float(bbl.iloc[-1])) and (float(vs.iloc[-5:].max()) / v20) >= 1.8:
                    sc_l.append(f"・{name} ({sc})：{cl:,.0f}円 (乖離{kairi:.1f}% / 買残{mcp:.1f}%)")
                if dtc is not None and dtc > 3.0: continue
                df_w = df.resample("W-FRI").agg({"Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"}).dropna()
                df_m = df.resample("ME").agg({"Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"}).dropna()
                if check_po(df) and check_po(df_w) and check_po(df_m) and cl <= float(bbu.iloc[-1]) * 1.01:
                    po.append(f"・{name} ({sc})：{cl:,.0f}円{tag}")
                if (m5n > m25n) and (m25n > m25p) and (lo <= m25n * 1.015) and (cl >= m25n * 0.985) and (mn > mp):
                    ma25_l.append(f"・{name} ({sc})：{cl:,.0f}円 (MA25:{m25n:,.0f}){tag}")
                if float(bbw.iloc[-1]) <= float(bbw.rolling(60).quantile(0.20).iloc[-1]) and (mn > sn) and (mn > mp) and (m25n >= m25p * 0.998) and (cl > float(m20.iloc[-1])):
                    bb_l.append(f"・{name} ({sc})：{cl:,.0f}円{tag}")
            except Exception:
                continue
    header = f"■ 東証プライム全銘柄 朝イチ自動スクリーニング（対象:{len(codes)}銘柄）"
    if err_msg:
        header += f"\n※取得エラー詳細: {err_msg}"
    secs = [
        header + "\n※1単元100万以下 / A〜Cは買い残消化3.0日以内 / Dは平均出来高100万株超限定",
        f"【順張り】日・週・月足 フルPO（{len(po)}件）\n" + ("\n".join(po[:15]) if po else "・該当なし"),
        f"【押し目】GC＋MA25上向き＋MA25タッチ（{len(ma25_l)}件）\n" + ("\n".join(ma25_l[:15]) if ma25_l else "・該当なし"),
        f"【初動】BBスクイーズ＋MACD反転（{len(bb_l)}件）\n" + ("\n".join(bb_l[:15]) if bb_l else "・該当なし"),
        f"【セリクラ】大出来高×買残急減(-10%超)×急落（{len(sc_l)}件）\n" + ("\n".join(sc_l[:15]) if sc_l else "・該当なし"),
    ]
    msg = "\n\n".join(secs)
    print(msg)
    if WEBHOOK_URL:
        if len(msg) <= 1950:
            requests.post(WEBHOOK_URL, json={"content": msg})
        else:
            requests.post(WEBHOOK_URL, json={"content": "\n\n".join(secs[:3])})
            requests.post(WEBHOOK_URL, json={"content": "\n\n".join(secs[3:])})

if __name__ == "__main__":
    main()
