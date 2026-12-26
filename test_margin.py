import io
import requests
import pandas as pd
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"

def test_jpx_margin():
    # JPX「信用取引残高等」の目次ページから「銘柄別信用取引残高」のURLを自動取得
    index_url = f"{JPX_BASE}/markets/statistics-equities/margin/index.html"
    res = requests.get(index_url, headers=HEADERS, timeout=20)
    res.encoding = res.apparent_encoding
    soup = BeautifulSoup(res.text, "html.parser")

    target_page = None
    for a in soup.find_all("a", href=True):
        txt = a.get_text(strip=True)
        if "銘柄別信用取引残高" in txt:
            href = a["href"]
            target_page = href if href.startswith("http") else JPX_BASE + href
            print(f"発見したページ: {txt} -> {target_page}")
            break

    if not target_page:
        print("❌ リンクが見つかりませんでした")
        return

    res2 = requests.get(target_page, headers=HEADERS, timeout=20)
    soup2 = BeautifulSoup(res2.text, "html.parser")
    xls_links = []
    for a in soup2.find_all("a", href=True):
        href = a["href"]
        if href.endswith((".xls", ".xlsx")):
            full_url = href if href.startswith("http") else JPX_BASE + href
            if full_url not in xls_links:
                xls_links.append(full_url)

    print(f"Excelリンク数: {len(xls_links)}件")
    for u in xls_links[:2]:
        print("  URL:", u)

    if not xls_links:
        return

    res3 = requests.get(xls_links[0], headers=HEADERS, timeout=25)
    xl = pd.ExcelFile(io.BytesIO(res3.content))
    print("シート一覧:", xl.sheet_names)

    df = xl.parse(xl.sheet_names[0], header=None)
    print("\n--- Excel先頭8行 ---")
    for idx, row in df.head(8).iterrows():
        print(f"Row {idx}:", [str(v).strip() for v in row.values[:12]])

    print("\n--- サンプル銘柄検索 (3391 / 2212) ---")
    for _, row in df.iterrows():
        vals = [str(v).strip() for v in row.values]
        if any(v.startswith(("3391", "2212")) for v in vals):
            print(vals[:14])

if __name__ == "__main__":
    test_jpx_margin()

