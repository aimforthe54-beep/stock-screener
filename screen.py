import io
import os
import subprocess
import sys
import time

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "openpyxl", "xlrd"]
)

import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

# ==========================================
# 設定（条件を変更したい場合はここを編集）
# ==========================================
CONFIG = {
    "MAX_BUDGET": 1_000_000,       # 1単元あたりの上限金額（円）
    "MIN_VOL_20D": 300_000,        # 共通：20日平均出来高の下限
    "MIN_VOL_SELLCLIMAX": 500_000, # セリクラ用：20日平均出来高の下限
    "MAX_DAYS_TO_COVER": 3.0,      # 買い残消化日数の上限
    "CHUNK_SIZE": 500,             # yfinance一括取得銘柄数
    "HISTORY_PERIOD": "7y",        # 取得期間（月足75MAに必要な7年分に最適化）
}

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL")
HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "w" * 3 + ".jpx.co.jp"


def get_prime_tickers() -> dict[str, str]:
    """東証プライム上場銘柄のコードと銘柄名の辞書を取得"""
    try:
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
    except Exception as e:
        print(f"[Error] 銘柄一覧取得失敗: {e}")
        return {}


def get_margin_data() -> tuple[dict, dict]:
    """JPXから直近2週分の信用残データを取得"""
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

        def parse_excel(file_url: str) -> dict[str, tuple[float, float | None]]:
            content = requests.get(file_url, headers=HEADERS, timeout=20).content
            df = pd.read_excel(io.BytesIO(content), header=None)

            header_idx = next(
                (
                    i for i, r in df.iterrows()
                    if "コード" in " ".join(r.astype(str))
                    and ("買残" in " ".join(r.astype(str)) or "買い残" in " ".join(r.astype(str)))
                ),
                None,
            )
            if header_idx is None:
                return {}

            df.columns = df.iloc[header_idx].astype(str).str.strip()
            df = df.iloc[header_idx + 1 :]

            code_col = [c for c in df.columns if "コード" in c][0]
            buy_col = [c for c in df.columns if ("買残" in c or "買い残" in c) and "前週" not in c][0]
            sell_cols = [c for c in df.columns if ("売残" in c or "売り残" in c) and "前週" not in c]
            sell_col = sell_cols[0] if sell_cols else None

            out = {}
            for _, r in df.iterrows():
                code = str(r[code_col]).strip()[:4]
                if len(code) == 4 and code.isdigit():
                    bv = pd.to_numeric(str(r[buy_col]).replace(",", ""), errors="coerce")
                    sv = pd.to_numeric(str(r[sell_col]).replace(",", ""), errors="coerce") if sell_col else None
                    if pd.notna(bv):
                        out[f"{code}.T"] = (float(bv), float(sv) if pd.notna(sv) else None)
            return out

        curr = parse_excel(links[0]) if len(links) >= 1 else {}
        prev = parse_excel(links[1]) if len(links) >= 2 else {}
        return curr, prev
    except Exception as e:
        print(f"[Error] 信用残取得失敗: {e}")
        return {}, {}


def is_perfect_order(df: pd.DataFrame, reverse: bool = False) -> bool:
    """パーフェクトオーダー判定（reverse=Trueで逆PO判定）"""
    if len(df) < 76:
        return False
    c = df["Close"]
    m5, m25, m75 = c.rolling(5).mean(), c.rolling(25).mean(), c.rolling(75).mean()

    if not reverse:
        return bool(
            (c.iloc[-1] > m5.iloc[-1] > m25.iloc[-1] > m75.iloc[-1])
            and (m5.iloc[-1] > m5.iloc[-2])
            and (m25.iloc[-1] > m25.iloc[-2])
            and (m75.iloc[-1] > m75.iloc[-2])
        )
    else:
        return bool(
            (c.iloc[-1] < m5.iloc[-1] < m25.iloc[-1] < m75.iloc[-1])
            and (m5.iloc[-1] < m5.iloc[-2])
            and (m25.iloc[-1] < m25.iloc[-2])
            and (m75.iloc[-1] < m75.iloc[-2])
        )
def analyze_stock(
    code: str,
    name: str,
    df: pd.DataFrame,
    curr_m: dict,
    prev_m: dict,
    results: dict[str, list[str]],
) -> None:
    """個別銘柄のテクニカル・需給分析と結果の振り分け"""
    if len(df) < 80:
        return

    op, hi, cl, lo = (
        float(df["Open"].iloc[-1]),
        float(df["High"].iloc[-1]),
        float(df["Close"].iloc[-1]),
        float(df["Low"].iloc[-1]),
    )
    vs = df["Volume"]
    v20 = float(vs.rolling(20).mean().iloc[-1])

    if cl * 100 > CONFIG["MAX_BUDGET"] or v20 < CONFIG["MIN_VOL_20D"]:
        return

    sc = code.replace(".T", "")
    mb, ms = curr_m.get(code, (None, None))
    pb, ps = prev_m.get(code, (None, None))

    dtc = (mb / v20) if mb is not None else None
    mcp = ((mb - pb) / pb) * 100 if (mb is not None and pb and pb > 0) else None
    ratio = (mb / ms) if (mb is not None and ms and ms > 0) else None
    tag = f" [消化{dtc:.1f}日]" if dtc is not None else ""

    cs = df["Close"]
    m5, m20, m25 = cs.rolling(5).mean(), cs.rolling(20).mean(), cs.rolling(25).mean()
    s20 = cs.rolling(20).std()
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

    # 1. セリクラ・ディープセリクラ判定
    if (
        v20 >= CONFIG["MIN_VOL_SELLCLIMAX"]
        and is_perfect_order(df, reverse=True)
        and (lo <= float(bbl.iloc[-1]))
        and v_spike3 >= 1.8
        and is_rebound_bar
    ):
        m_info = f" / 買残{mcp:.1f}%" if mcp is not None else ""
        if (m25_slope <= -0.5) and (kairi <= -15.0):
            results["dsc"].append(
                f"・{name} ({sc})：{cl:,.0f}円 (乖離{kairi:.1f}% / 25MA傾き{m25_slope:.2f}%{m_info})"
            )
        elif kairi <= -10.0:
            results["sc"].append(f"・{name} ({sc})：{cl:,.0f}円 (乖離{kairi:.1f}%{m_info})")

    # 以降の戦略は買い残消化日数フィルターを適用
    if dtc is not None and dtc > CONFIG["MAX_DAYS_TO_COVER"]:
        return

    # 2. 踏み上げ（需給良化）判定
    if ratio is not None and cl > m25n and v_spike5 >= 1.3:
        sell_up = ms is not None and ps is not None and ms > ps
        buy_dn = mb is not None and pb is not None and mb < pb
        if (ratio < 1.0 and (sell_up or buy_dn)) or (ratio <= 4.0 and sell_up and buy_dn):
            results["sqz"].append(f"・{name} ({sc})：{cl:,.0f}円 [倍率{ratio:.2f}倍/消化{dtc:.1f}日]")

    # 3. フルパーフェクトオーダー判定（日足POが成立した銘柄のみ週足・月足を計算）
    if cl <= float(bbu.iloc[-1]) * 1.01 and is_perfect_order(df):
        agg_rules = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        df_w = df.resample("W-FRI").agg(agg_rules).dropna()
        df_m = df.resample("ME").agg(agg_rules).dropna()
        if is_perfect_order(df_w) and is_perfect_order(df_m):
            results["po"].append(f"・{name} ({sc})：{cl:,.0f}円{tag}")

    # 4. 押し目（MA25タッチ・反発）判定
    if (m5n > m25n) and (m25n > m25p) and (mn > mp):
        recent_low3 = float(df["Low"].iloc[-3:].min())
        is_touched_3d = (recent_low3 <= m25n * 1.02) and (recent_low3 >= m25n * 0.97)
        is_touch_now = (lo <= m25n * 1.015) and (cl >= m25n * 0.985)

        if is_touched_3d and (cl > m5n):
            results["ma25"].append(f"・[反発済]{name} ({sc})：{cl:,.0f}円 (MA25:{m25n:,.0f}){tag}")
        elif is_touch_now:
            results["ma25"].append(f"・[タッチ中]{name} ({sc})：{cl:,.0f}円 (MA25:{m25n:,.0f}){tag}")

    # 5. 初動（BBスクイーズ＋MACD反転）判定
    if (
        float(bbw.iloc[-1]) <= float(bbw.rolling(60).quantile(0.20).iloc[-1])
        and (mn > sn)
        and (mn > mp)
        and (m25n >= m25p * 0.998)
        and (cl > float(m20.iloc[-1]))
    ):
        results["bb"].append(f"・{name} ({sc})：{cl:,.0f}円{tag}")


def send_discord(sections: list[str]) -> None:
    """Discordの2,000文字制限を超えないように自動分割して送信"""
    if not WEBHOOK_URL:
        print("\n\n".join(sections))
        return

    buffer = ""
    for sec in sections:
        if len(sec) > 1950:
            sec = sec[:1950] + "\n...(省略)"

        if len(buffer) + len(sec) + 2 > 1950:
            requests.post(WEBHOOK_URL, json={"content": buffer})
            time.sleep(0.5)
            buffer = sec
        else:
            buffer = f"{buffer}\n\n{sec}" if buffer else sec

    if buffer:
        requests.post(WEBHOOK_URL, json={"content": buffer})


def main() -> None:
    start_time = time.time()
    tickers = get_prime_tickers()
    if not tickers:
        print("銘柄リストが空のため終了します")
        return

    curr_m, prev_m = get_margin_data()
    codes = list(tickers.keys())

    results = {"po": [], "ma25": [], "bb": [], "sc": [], "dsc": [], "sqz": []}
    chunk_size = CONFIG["CHUNK_SIZE"]

    for i in range(0, len(codes), chunk_size):
        chunk = codes[i : i + chunk_size]
        data = yf.download(
            chunk,
            period=CONFIG["HISTORY_PERIOD"],
            group_by="ticker",
            threads=True,
            progress=False,
        )
        if data is None or data.empty:
            continue

        is_multi = isinstance(data.columns, pd.MultiIndex)
        for code in chunk:
            try:
                if is_multi:
                    if code not in data.columns.get_level_values(0):
                        continue
                    df = data[code].dropna()
                else:
                    df = data.dropna()

                analyze_stock(code, tickers[code], df, curr_m, prev_m, results)
            except Exception:
                continue

    sections = [
        f"■ 東証プライム全銘柄 朝イチ自動スクリーニング（対象:{len(codes)}銘柄 / 処理:{time.time()-start_time:.1f}秒）\n"
        f"※1単元{CONFIG['MAX_BUDGET']//10000}万以下 / 順張り系は買い残消化{CONFIG['MAX_DAYS_TO_COVER']}日以内 / セリクラ系は平均出来高{CONFIG['MIN_VOL_SELLCLIMAX']//10000}万株超",
        f"【順張り】日・週・月足 フルPO（{len(results['po'])}件）\n" + ("\n".join(results["po"][:15]) or "・該当なし"),
        f"【押し目】MA25タッチ中＆反発済（{len(results['ma25'])}件）\n" + ("\n".join(results["ma25"][:20]) or "・該当なし"),
        f"【初動】BBスクイーズ＋MACD反転（{len(results['bb'])}件）\n" + ("\n".join(results["bb"][:15]) or "・該当なし"),
        f"【セリクラ】逆PO×乖離-10%超×大出来高×底打ち（{len(results['sc'])}件）\n" + ("\n".join(results["sc"][:15]) or "・該当なし"),
        f"【ディープセリクラ】25MA急落中×乖離-15%超×大底狙い（{len(results['dsc'])}件）\n" + ("\n".join(results["dsc"][:15]) or "・該当なし"),
        f"【踏み上げ】売り長or倍率4倍以下で需給急良化（{len(results['sqz'])}件）\n" + ("\n".join(results["sqz"][:15]) or "・該当なし"),
    ]

    send_discord(sections)


if __name__ == "__main__":
    main()
