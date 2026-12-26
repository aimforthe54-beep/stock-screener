import io
import requests
import pandas as pd
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "www." + "jpx.co.jp"

def test_jpx_margin():
    # ★個別銘柄別の信用取引残高ページ（margin/06.html）
    pages = [
        f"{JPX_BASE}/markets/statistics-equities/margin/06.html",
        f"{JPX_BASE}/markets/statistics-equities/margin/02.html",
    ]
    xls_links = []
    for p in pages:
        res = requests.get(p, headers=HEADERS, timeout=20)
        print(f"ページ確認: {p} -> HTTP {res.status_code}")
        if res.status_code != 200:
            continue
        soup = BeautifulSoup(res.text, "html.parser")
        print("ページタイトル:", soup.title.string.strip() if soup.title else "")
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if href.endswith((".xls", ".xlsx")):
                full_url = href if href.startswith("http") else JPX_BASE + href
                if full_url not in xls_links:
                    xls_links.append(full_url)
        if xls_links:
            break

    print(f"発見したExcelリンク数: {len(xls_links)}件")
    for u in xls_links[:3]:
        print("  URL:", u)

    if not xls_links:
        print("❌ Excelリンクが見つかりませんでした")
        return

    res = requests.get(xls_links[0], headers=HEADERS, timeout=25)
    xl = pd.ExcelFile(io.BytesIO(res.content))
    print("シート一覧:", xl.sheet_names)

    df = xl.parse(xl.sheet_names[0], header=None)
    print("\n--- Excel先頭8行 ---")
    for idx, row in df.head(8).iterrows():
        print(f"Row {idx}:", [str(v).strip() for v in row.values[:10]])

    print("\n--- サンプル銘柄検索 (3391 / 2212) ---")
    for _, row in df.iterrows():
        vals = [str(v).strip() for v in row.values]
        if any(v.startswith(("3391", "2212")) for v in vals):
            print(vals[:12])

if __name__ == "__main__":
    test_jpx_margin()
