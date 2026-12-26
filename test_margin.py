import re
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
}

def test_yahoo_margin(code: str):
    for path in (f"/quote/{code}/margin", f"/quote/{code}"):
        url = "https://" + "finance.yahoo.co.jp" + path
        res = requests.get(url, headers=HEADERS, timeout=15)
        print(f"確認: {url} -> HTTP {res.status_code}")
        if res.status_code != 200:
            continue
        soup = BeautifulSoup(res.text, "html.parser")
        text = soup.get_text(" ", strip=True)
        m = re.search(r"信用買残[^\d]{0,15}([\d,]+)\s*株", text)
        m_diff = re.search(r"前週比[^\d\-+]{0,15}([+\-▲△]?[\d,]+)\s*株", text)
        if m:
            print(f"  ✅ 発見({path}): 信用買残 = {m.group(1)}株 / 前週比 = {m_diff.group(1) if m_diff else 'なし'}")
            return
        idx = text.find("信用買残")
        if idx != -1:
            print("  周辺テキスト:", text[idx : idx + 120])

if __name__ == "__main__":
    for c in ("3391.T", "2212.T"):
        test_yahoo_margin(c)
