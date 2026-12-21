import io
import os
import subprocess
import sys
import time
from typing import Any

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
    "MIN_TURNOVER_20D": 500_000_000,  # 20日平均売買代金 5億円以上
    "MIN_VOL_SELLCLIMAX": 500_000,    # セリクラ系は出来高50万株以上を維持
    "MAX_DAYS_TO_COVER": 3.0,
    "CHUNK_SIZE": 500,
    "HISTORY_PERIOD": "7y",
    "DISCORD_MAX_LEN": 1950,
}

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL")
HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "w" * 3 + ".jpx.co.jp"

def get_nikkei_status() -> str:
    """日経平均の現在値と25日線乖離率から地合いステータスを取得"""
    try:
        nk = yf.download("^N225", period="3mo", progress=False)
        if nk is None or nk.empty or len(nk) < 25:
            return "地合いデータ取得不可"
        close = nk["Close"].squeeze()
        nk_now = float(close.iloc[-1])
        nk_ma25 = float(close.rolling(25).mean().iloc[-1])
        kairi = ((nk_now - nk_ma25) / nk_ma25) * 100
        regime = "上昇トレンド" if nk_now > nk_ma25 else "調整・弱気相場"
        return f"日経平均:{nk_now:,.0f}円 (25MA比:{kairi:+.2f}% / {regime})"
    except Exception:
        return "地合いデータ取得不可"

def get_prime_tickers() -> dict[str, str]:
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
    except Exception as e:
        print(f"[Error] 信用残取得失敗: {e}")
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

def calc_indicators(
    df: pd.DataFrame,
    curr_margin: tuple[float | None, float | None],
    prev_margin: tuple[float | None, float | None],
) -> dict[str, Any] | None:
    if len(df) < 80:
        return None

    open_p = float(df["Open"].iloc[-1])
    high_p = float(df["High"].iloc[-1])
    close_p = float(df["Close"].iloc[-1])
    low_p = float(df["Low"].iloc[-1])
    vol = df["Volume"]
    vol_20d = float(vol.rolling(20).mean().iloc[-1])
    turnover_20d = float((df["Close"] * vol).rolling(20).mean().iloc[-1])

    if close_p * 100 > CONFIG["MAX_BUDGET"] or turnover_20d < CONFIG["MIN_TURNOVER_20D"]:
        return None

    curr_buy, curr_sell = curr_margin
    prev_buy, prev_sell = prev_margin

    days_to_cover = (curr_buy / vol_20d) if (curr_buy is not None and vol_20d > 0) else None
    buy_change_pct = (
        ((curr_buy - prev_buy) / prev_buy) * 100
        if (curr_buy is not None and prev_buy and prev_buy > 0)
        else None
    )
    margin_ratio = (
        (curr_buy / curr_sell)
        if (curr_buy is not None and curr_sell and curr_sell > 0)
        else None
    )

    close_s = df["Close"]
    ma5 = close_s.rolling(5).mean()
    ma20 = close_s.rolling(20).mean()
    ma25 = close_s.rolling(25).mean()
    ma75 = close_s.rolling(75).mean()
    std20 = close_s.rolling(20).std()

    bb_upper = ma20 + std20 * 2
    bb_lower = ma20 - std20 * 2
    bb_width = (bb_upper - bb_lower) / ma20

    macd = close_s.ewm(span=12, adjust=False).mean() - close_s.ewm(span=26, adjust=False).mean()
    macd_sig = macd.ewm(span=9, adjust=False).mean()

    high_52w = (
        float(df["High"].iloc[-250:-1].max())
        if len(df) >= 250
        else float(df["High"].iloc[:-1].max())
    )

    delta = close_s.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))

    ma5_now = float(ma5.iloc[-1])
    ma25_now = float(ma25.iloc[-1])
    ma25_prev = float(ma25.iloc[-2])
    ma75_now = float(ma75.iloc[-1])
    ma75_prev = float(ma75.iloc[-2])

    # 実戦指値・利確目安（翌日-1.5%指値 / 指値から+3%利確）
    limit_buy = close_p * 0.985
    tp_from_limit = limit_buy * 1.03

    return {
        "open": open_p,
        "high": high_p,
        "close": close_p,
        "low": low_p,
        "limit_buy": limit_buy,
        "tp_from_limit": tp_from_limit,
        "vol_20d": vol_20d,
        "vol_today_ratio": float(vol.iloc[-1]) / vol_20d if vol_20d > 0 else 0.0,
        "vol_spike_3d": float(vol.iloc[-3:].max()) / vol_20d if vol_20d > 0 else 0.0,
        "vol_spike_5d": float(vol.iloc[-5:].max()) / vol_20d if vol_20d > 0 else 0.0,
        "curr_buy": curr_buy,
        "curr_sell": curr_sell,
        "prev_buy": prev_buy,
        "prev_sell": prev_sell,
        "days_to_cover": days_to_cover,
        "buy_change_pct": buy_change_pct,
        "margin_ratio": margin_ratio,
        "ma5_now": ma5_now,
        "ma20_now": float(ma20.iloc[-1]),
        "ma25_now": ma25_now,
        "ma25_prev": ma25_prev,
        "ma75_now": ma75_now,
        "ma75_prev": ma75_prev,
        "ma25_slope": ((ma25_now - ma25_prev) / ma25_prev) * 100,
        "kairi_25": ((close_p - ma25_now) / ma25_now) * 100,
        "bb_upper_now": float(bb_upper.iloc[-1]),
        "bb_lower_now": float(bb_lower.iloc[-1]),
        "bb_width_now": float(bb_width.iloc[-1]),
        "bb_width_q30": float(bb_width.rolling(60).quantile(0.30).iloc[-1]),
        "macd_now": float(macd.iloc[-1]),
        "macd_prev": float(macd.iloc[-2]),
        "macd_sig_now": float(macd_sig.iloc[-1]),
        "recent_low_3d": float(df["Low"].iloc[-3:].min()),
        "is_rebound_bar": (close_p > open_p) or ((close_p - low_p) > (high_p - close_p)),
        "high_52w": high_52w,
        "rsi_now": float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else 50.0,
        "rsi_prev": float(rsi.iloc[-2]) if pd.notna(rsi.iloc[-2]) else 50.0,
    }
def format_price_guide(ind: dict[str, Any]) -> str:
    return f" → 指値:{ind['limit_buy']:,.0f}円 / 利確:{ind['tp_from_limit']:,.0f}円"

def check_bb_squeeze_macd(
    ind: dict[str, Any], label: str, tag: str, results: dict[str, list[str]]
) -> None:
    if (
        ind["bb_width_now"] <= ind["bb_width_q30"]
        and ind["macd_now"] > ind["macd_sig_now"]
        and ind["macd_now"] > ind["macd_prev"]
        and ind["ma25_now"] >= ind["ma25_prev"] * 0.998
        and ind["close"] > ind["ma20_now"]
    ):
        cl = ind["close"]
        guide = format_price_guide(ind)
        results["bb"].append(f"・{label}：{cl:,.0f}円{tag}{guide}")

def check_rsi_pullback(
    ind: dict[str, Any], label: str, tag: str, results: dict[str, list[str]]
) -> None:
    cl = ind["close"]
    if (
        ind["ma75_now"] > ind["ma75_prev"]
        and ind["ma25_now"] > ind["ma75_now"]
        and ind["rsi_prev"] <= 42.0
        and ind["rsi_now"] > ind["rsi_prev"]
        and cl > ind["open"]
        and ind["is_rebound_bar"]
    ):
        r_prev = ind["rsi_prev"]
        r_now = ind["rsi_now"]
        tp_direct = cl * 1.03
        results["rsi"].append(
            f"・{label}：{cl:,.0f}円 (RSI:{r_prev:.1f}→{r_now:.1f}){tag} → +3%利確:{tp_direct:,.0f}円"
        )

def check_pullback_ma25(
    ind: dict[str, Any], label: str, tag: str, results: dict[str, list[str]]
) -> None:
    ma25 = ind["ma25_now"]
    if not (
        ma25 > ind["ma25_prev"]
        and ma25 > ind["ma75_now"]
        and ind["rsi_now"] <= 50.0
        and ind["macd_now"] > ind["macd_prev"]
        and ind["close"] > ind["open"]
    ):
        return

    is_touched_3d = (ind["recent_low_3d"] <= ma25 * 1.005) and (ind["recent_low_3d"] >= ma25 * 0.97)
    is_touch_now = (ind["low"] <= ma25 * 1.005) and (ind["close"] >= ma25 * 0.985) and ind["is_rebound_bar"]
    cl = ind["close"]
    guide = format_price_guide(ind)

    if is_touched_3d and cl > ind["ma5_now"]:
        results["ma25"].append(f"・[反発済]{label}：{cl:,.0f}円 (MA25:{ma25:,.0f}){tag}{guide}")
    elif is_touch_now:
        results["ma25"].append(f"・[タッチ中]{label}：{cl:,.0f}円 (MA25:{ma25:,.0f}){tag}{guide}")

def check_full_po(
    df: pd.DataFrame, ind: dict[str, Any], label: str, tag: str, results: dict[str, list[str]]
) -> None:
    if (
        ind["close"] > ind["bb_upper_now"] * 1.01
        or not is_perfect_order(df)
        or is_perfect_order(df.iloc[:-1])
    ):
        return

    agg_rules = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    df_w = df.resample("W-FRI").agg(agg_rules).dropna()
    df_m = df.resample("ME").agg(agg_rules).dropna()

    if is_perfect_order(df_w) and is_perfect_order(df_m):
        cl = ind["close"]
        guide = format_price_guide(ind)
        results["po"].append(f"・{label}：{cl:,.0f}円{tag}{guide}")

def check_new_high_breakout(
    ind: dict[str, Any], label: str, tag: str, results: dict[str, list[str]]
) -> None:
    cl = ind["close"]
    if (
        cl > ind["high_52w"]
        and ind["vol_today_ratio"] >= 1.5
        and cl > ind["open"]
        and (ind["high"] - cl) <= (cl - ind["open"])
    ):
        results["nh"].append(f"・{label}：{cl:,.0f}円{tag}")

def check_sell_climax(
    df: pd.DataFrame, ind: dict[str, Any], label: str, results: dict[str, list[str]]
) -> None:
    if not (
        ind["vol_20d"] >= CONFIG["MIN_VOL_SELLCLIMAX"]
        and is_perfect_order(df, reverse=True)
        and ind["low"] <= ind["bb_lower_now"]
        and ind["vol_spike_3d"] >= 1.8
        and ind["is_rebound_bar"]
    ):
        return

    b_chg = ind["buy_change_pct"]
    m_info = f" / 買残{b_chg:.1f}%" if b_chg is not None else ""
    cl = ind["close"]
    kairi = ind["kairi_25"]
    slope = ind["ma25_slope"]

    if slope <= -0.5 and kairi <= -15.0:
        results["dsc"].append(f"・{label}：{cl:,.0f}円 (乖離{kairi:.1f}% / 25MA傾き{slope:.2f}%{m_info})")
    elif kairi <= -10.0:
        results["sc"].append(f"・{label}：{cl:,.0f}円 (乖離{kairi:.1f}%{m_info})")

def check_squeeze(ind: dict[str, Any], label: str, results: dict[str, list[str]]) -> None:
    ratio = ind["margin_ratio"]
    if ratio is None or ind["close"] <= ind["ma25_now"] or ind["vol_spike_5d"] < 1.3:
        return

    sell_up = (
        ind["curr_sell"] is not None
        and ind["prev_sell"] is not None
        and ind["curr_sell"] > ind["prev_sell"]
    )
    buy_dn = (
        ind["curr_buy"] is not None
        and ind["prev_buy"] is not None
        and ind["curr_buy"] < ind["prev_buy"]
    )

    if (ratio < 1.0 and (sell_up or buy_dn)) or (ratio <= 4.0 and sell_up and buy_dn):
        dtc = ind["days_to_cover"]
        dtc_str = f"{dtc:.1f}" if dtc is not None else "-"
        cl = ind["close"]
        results["sqz"].append(f"・{label}：{cl:,.0f}円 [倍率{ratio:.2f}倍/消化{dtc_str}日]")

def analyze_stock(
    code: str,
    name: str,
    df: pd.DataFrame,
    curr_m: dict,
    prev_m: dict,
    results: dict[str, list[str]],
) -> None:
    ind = calc_indicators(df, curr_m.get(code, (None, None)), prev_m.get(code, (None, None)))
    if ind is None:
        return

    short_code = code.replace(".T", "")
    label = f"{name} ({short_code})"
    dtc = ind["days_to_cover"]
    tag = f" [消化{dtc:.1f}日]" if dtc is not None else ""

    check_sell_climax(df, ind, label, results)

    if dtc is not None and dtc > CONFIG["MAX_DAYS_TO_COVER"]:
        return

    check_bb_squeeze_macd(ind, label, tag, results)
    check_rsi_pullback(ind, label, tag, results)
    check_pullback_ma25(ind, label, tag, results)
    check_full_po(df, ind, label, tag, results)
    check_new_high_breakout(ind, label, tag, results)
    check_squeeze(ind, label, results)

def send_discord(sections: list[str]) -> None:
    if not WEBHOOK_URL:
        print("\n\n".join(sections))
        return

    max_len = CONFIG["DISCORD_MAX_LEN"]
    buffer = ""

    for sec in sections:
        if len(sec) > max_len:
            sec = sec[:max_len] + "\n...(省略)"

        if len(buffer) + len(sec) + 2 > max_len:
            requests.post(WEBHOOK_URL, json={"content": buffer}, timeout=15)
            time.sleep(0.5)
            buffer = sec
        else:
            buffer = f"{buffer}\n\n{sec}" if buffer else sec

    if buffer:
        requests.post(WEBHOOK_URL, json={"content": buffer}, timeout=15)

def main() -> None:
    start_time = time.time()
    nk_status = get_nikkei_status()
    tickers = get_prime_tickers()
    if not tickers:
        print("銘柄リストが空のため終了します")
        return

    curr_m, prev_m = get_margin_data()
    codes = list(tickers.keys())
    results: dict[str, list[str]] = {
        k: [] for k in ("bb", "rsi", "ma25", "po", "nh", "sc", "dsc", "sqz")
    }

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

    elapsed = time.time() - start_time
    budget_man = CONFIG["MAX_BUDGET"] // 10000
    turnover_oku = CONFIG["MIN_TURNOVER_20D"] // 100_000_000
    dtc_max = CONFIG["MAX_DAYS_TO_COVER"]

    sections = [
        f"■ 東証プライム全銘柄 朝イチ自動スクリーニング（対象:{len(codes)}銘柄 / 処理:{elapsed:.1f}秒）\n"
        f"【地合い】{nk_status}\n"
        f"※1単元{budget_man}万以下 / 平均売買代金{turnover_oku}億以上 / 買残消化{dtc_max}日以内 / 指値は翌日-1.5%目安",
        f"【最有力・初動】BBスクイーズ＋MACD反転（{len(results['bb'])}件）\n" + ("\n".join(results["bb"][:15]) or "・該当なし"),
        f"【押し目】75MA上向き×RSI42以下反転（{len(results['rsi'])}件）\n" + ("\n".join(results["rsi"][:15]) or "・該当なし"),
        f"【押し目】MA25厳密タッチ×RSI50以下（{len(results['ma25'])}件）\n" + ("\n".join(results["ma25"][:15]) or "・該当なし"),
        f"【順張り】日・週・月足 フルPO初日（{len(results['po'])}件）\n" + ("\n".join(results["po"][:15]) or "・該当なし"),
        f"【新高値】52週高値ブレイク×当日出来高急増（{len(results['nh'])}件）\n" + ("\n".join(results["nh"][:15]) or "・該当なし"),
        f"【ディープセリクラ】25MA急落中×乖離-15%超（{len(results['dsc'])}件）\n" + ("\n".join(results["dsc"][:15]) or "・該当なし"),
        f"【セリクラ】逆PO×乖離-10%超（{len(results['sc'])}件）\n" + ("\n".join(results["sc"][:15]) or "・該当なし"),
        f"【踏み上げ】売り長or倍率4倍以下で需給急良化（{len(results['sqz'])}件）\n" + ("\n".join(results["sqz"][:15]) or "・該当なし"),
    ]

    send_discord(sections)

if __name__ == "__main__":
    main()
