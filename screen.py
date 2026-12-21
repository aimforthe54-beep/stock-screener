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
    "MIN_TURNOVER_20D": 500_000_000,
    "MIN_VOL_SELLCLIMAX": 500_000,
    "MAX_DAYS_TO_COVER": 3.0,
    "PANIC_ALERT_COUNT": 8,  # 8銘柄以上同時発生で「総悲観アラート」発動
    "CHUNK_SIZE": 500,
    "HISTORY_PERIOD": "7y",
    "DISCORD_MAX_LEN": 1950,
}

WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL")
HEADERS = {"User-Agent": "Mozilla/5.0"}
JPX_BASE = "https://" + "w" * 3 + ".jpx.co.jp"

def get_nikkei_status() -> str:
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

def get_margin_data() -> tuple[dict[str, float], dict[str, float]]:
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
    curr_buy: float | None,
    prev_buy: float | None,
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

    days_to_cover = (curr_buy / vol_20d) if (curr_buy is not None and vol_20d > 0) else None
    buy_change_pct = (
        ((curr_buy - prev_buy) / prev_buy) * 100
        if (curr_buy is not None and prev_buy and prev_buy > 0)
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
    ma5_prev = float(ma5.iloc[-2])
    ma25_now = float(ma25.iloc[-1])
    ma25_prev = float(ma25.iloc[-2])
    ma75_now = float(ma75.iloc[-1])
    ma75_prev = float(ma75.iloc[-2])

    return {
        "open": open_p,
        "high": high_p,
        "close": close_p,
        "prev_close": float(close_s.iloc[-2]),
        "low": low_p,
        "limit_buy": close_p * 0.985,
        "tp_from_limit": close_p * 0.985 * 1.03,
        "tp_direct": close_p * 1.03,
        "tp_dsc": close_p * 1.07,
        "vol_20d": vol_20d,
        "vol_today_ratio": float(vol.iloc[-1]) / vol_20d if vol_20d > 0 else 0.0,
        "vol_spike_3d": float(vol.iloc[-3:].max()) / vol_20d if vol_20d > 0 else 0.0,
        "buy_change_pct": buy_change_pct,
        "days_to_cover": days_to_cover,
        "ma5_now": ma5_now,
        "ma5_prev": ma5_prev,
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

def guide_limit_priority(ind: dict[str, Any]) -> str:
    return f" → 指値(-1.5%):{ind['limit_buy']:,.0f}円 / 利確:{ind['tp_from_limit']:,.0f}円"

def guide_direct_priority(ind: dict[str, Any]) -> str:
    return f" → 成行目安 / +3%利確:{ind['tp_direct']:,.0f}円 (指値-1.5%:{ind['limit_buy']:,.0f}円)"

def check_sell_climax(
    df: pd.DataFrame, ind: dict[str, Any], label: str, results: dict[str, list[tuple[float, str]]]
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
        line = (
            f"・{label}：{cl:,.0f}円 (乖離{kairi:.1f}% / 25MA傾き{slope:.2f}%{m_info})"
            f" → 成行目安 / +7%利確:{ind['tp_dsc']:,.0f}円 (指値-1.5%:{ind['limit_buy']:,.0f}円)"
        )
        results["dsc"].append((kairi, line))
    elif kairi <= -10.0:
        line = f"・{label}：{cl:,.0f}円 (乖離{kairi:.1f}%{m_info}){guide_direct_priority(ind)}"
        results["sc"].append((kairi, line))

def check_elliott_wave3(
    df: pd.DataFrame, ind: dict[str, Any], label: str, tag: str, dtc_sort: float, results: dict[str, list[tuple[float, str]]]
) -> None:
    cl = ind["close"]
    if not (
        cl > ind["open"]
        and cl > ind["ma5_now"]
        and ind["prev_close"] <= ind["ma5_prev"]
        and cl > ind["ma75_now"]
        and ind["ma25_now"] > ind["ma25_prev"]
        and ind["macd_now"] > ind["macd_prev"]
    ):
        return

    win_start = len(df) - 60
    win_end = len(df)
    if win_start < 0:
        return

    low_s = df["Low"]
    high_s = df["High"]
    vol_s = df["Volume"]

    low_slice = low_s.iloc[win_start : win_end - 5]
    wave1_start_pos = int(low_slice.values.argmin()) + win_start
    wave1_low = float(low_s.iloc[wave1_start_pos])

    if wave1_start_pos >= win_end - 3:
        return
    high_slice = high_s.iloc[wave1_start_pos + 1 : win_end - 1]
    if high_slice.empty:
        return
    wave1_peak_pos = int(high_slice.values.argmax()) + wave1_start_pos + 1
    wave1_high = float(high_s.iloc[wave1_peak_pos])

    if (win_end - 1) - wave1_peak_pos < 3:
        return

    wave1_gain_pct = ((wave1_high - wave1_low) / wave1_low) * 100
    if not (15.0 <= wave1_gain_pct <= 40.0):
        return

    pullback_low = float(low_s.iloc[wave1_peak_pos + 1 : win_end].min())
    retracement = (wave1_high - pullback_low) / (wave1_high - wave1_low)
    if not (0.45 <= retracement <= 0.65):
        return

    wave1_peak_vol = float(vol_s.iloc[max(wave1_start_pos, wave1_peak_pos - 2) : wave1_peak_pos + 2].max())
    wave2_avg_vol = float(vol_s.iloc[wave1_peak_pos + 1 : win_end - 1].mean())
    if wave1_peak_vol <= 0 or wave2_avg_vol > wave1_peak_vol * 0.60:
        return

    line = (
        f"・{label}：{cl:,.0f}円 [1波:+{wave1_gain_pct:.0f}%/押し:{retracement*100:.0f}%]{tag}"
        f"{guide_limit_priority(ind)}"
    )
    results["elliott"].append((dtc_sort, line))
def check_pullback_ma25(
    ind: dict[str, Any], label: str, tag: str, dtc_sort: float, results: dict[str, list[tuple[float, str]]]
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

    if is_touched_3d and cl > ind["ma5_now"]:
        line = f"・[反発済]{label}：{cl:,.0f}円 (MA25:{ma25:,.0f}){tag}{guide_direct_priority(ind)}"
        results["ma25"].append((dtc_sort, line))
    elif is_touch_now:
        line = f"・[タッチ中]{label}：{cl:,.0f}円 (MA25:{ma25:,.0f}){tag}{guide_limit_priority(ind)}"
        results["ma25"].append((dtc_sort + 10.0, line))

def check_new_high_breakout(
    ind: dict[str, Any], label: str, tag: str, dtc_sort: float, results: dict[str, list[tuple[float, str]]]
) -> None:
    cl = ind["close"]
    if (
        cl > ind["high_52w"]
        and ind["vol_today_ratio"] >= 1.5
        and cl > ind["open"]
        and (ind["high"] - cl) <= (cl - ind["open"])
    ):
        line = f"・{label}：{cl:,.0f}円{tag}{guide_direct_priority(ind)}"
        results["nh"].append((dtc_sort, line))

def check_rsi_pullback(
    ind: dict[str, Any], label: str, tag: str, dtc_sort: float, results: dict[str, list[tuple[float, str]]]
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
        line = f"・{label}：{cl:,.0f}円 (RSI:{r_prev:.1f}→{r_now:.1f}){tag}{guide_direct_priority(ind)}"
        results["rsi"].append((dtc_sort, line))

def check_bb_squeeze_macd(
    ind: dict[str, Any], label: str, tag: str, dtc_sort: float, results: dict[str, list[tuple[float, str]]]
) -> None:
    if (
        ind["bb_width_now"] <= ind["bb_width_q30"]
        and ind["macd_now"] > ind["macd_sig_now"]
        and ind["macd_now"] > ind["macd_prev"]
        and ind["ma25_now"] >= ind["ma25_prev"] * 0.998
        and ind["close"] > ind["ma20_now"]
    ):
        cl = ind["close"]
        line = f"・{label}：{cl:,.0f}円{tag}{guide_limit_priority(ind)}"
        results["bb"].append((dtc_sort, line))

def check_full_po(
    df: pd.DataFrame, ind: dict[str, Any], label: str, tag: str, dtc_sort: float, results: dict[str, list[tuple[float, str]]]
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
        line = f"・{label}：{cl:,.0f}円{tag}{guide_direct_priority(ind)}"
        results["po"].append((dtc_sort, line))

def analyze_stock(
    code: str,
    name: str,
    df: pd.DataFrame,
    curr_m: dict[str, float],
    prev_m: dict[str, float],
    results: dict[str, list[tuple[float, str]]],
) -> None:
    ind = calc_indicators(df, curr_m.get(code), prev_m.get(code))
    if ind is None:
        return

    short_code = code.replace(".T", "")
    label = f"{name} ({short_code})"
    dtc = ind["days_to_cover"]
    tag = f" [消化{dtc:.1f}日]" if dtc is not None else ""
    dtc_sort = dtc if dtc is not None else 999.0

    check_sell_climax(df, ind, label, results)

    if dtc is not None and dtc > CONFIG["MAX_DAYS_TO_COVER"]:
        return

    check_elliott_wave3(df, ind, label, tag, dtc_sort, results)
    check_pullback_ma25(ind, label, tag, dtc_sort, results)
    check_new_high_breakout(ind, label, tag, dtc_sort, results)
    check_rsi_pullback(ind, label, tag, dtc_sort, results)
    check_bb_squeeze_macd(ind, label, tag, dtc_sort, results)
    check_full_po(df, ind, label, tag, dtc_sort, results)

def format_section(title: str, items: list[tuple[float, str]], limit: int = 15) -> str:
    sorted_lines = [line for _, line in sorted(items, key=lambda x: x[0])[:limit]]
    body = "\n".join(sorted_lines) if sorted_lines else "・該当なし"
    return f"{title}（{len(items)}件）\n{body}"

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
    results: dict[str, list[tuple[float, str]]] = {
        k: [] for k in ("dsc", "elliott", "sc", "ma25", "nh", "rsi", "bb", "po")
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

    dsc_count = len(results["dsc"])
    is_panic_alert = dsc_count >= CONFIG["PANIC_ALERT_COUNT"]

    if is_panic_alert:
        panic_banner = (
            f"\n🚨🚨【総悲観アラート発動！ディープセリクラ {dsc_count}銘柄同時発生】🚨🚨\n"
            f"▶ 過去2年データで勝率ほぼ100%・5日後平均+7〜12%の特大チャンス日！待機資金の集中投入を検討！"
        )
        dsc_title = "🚨【総悲観・特大チャンス】ディープセリクラ（乖離-15%超×底打ち）"
        dsc_limit = 25
    elif dsc_count > 0:
        panic_banner = ""
        dsc_title = "【1位・個別注意】ディープセリクラ（8件未満のため個別悪材料に注意）"
        dsc_limit = 15
    else:
        panic_banner = ""
        dsc_title = "【1位・勝率74.5%】ディープセリクラ（乖離-15%超×底打ち）"
        dsc_limit = 15

    sections = [
        f"■ 東証プライム全銘柄 朝イチ自動スクリーニング（対象:{len(codes)}銘柄 / 処理:{elapsed:.1f}秒）\n"
        f"【地合い】{nk_status}\n"
        f"※1単元{budget_man}万以下 / 売買代金{turnover_oku}億以上 / 買残消化{dtc_max}日以内（需給軽い順）"
        f"{panic_banner}",
        format_section(dsc_title, results["dsc"], dsc_limit),
        format_section("【2位・勝率64.0%】エリオット第3波初動（半値〜61.8%押し×点火初日）", results["elliott"], 15),
        format_section("【3位・勝率61.5%】セリクラ（逆PO×乖離-10%超×底打ち）", results["sc"], 15),
        format_section("【4位・主力押し目】MA25厳密タッチ（反発済・タッチ中）", results["ma25"], 20),
        format_section("【5位・平均+0.66%】52週新高値ブレイク×当日出来高急増", results["nh"], 15),
        format_section("【6位・勝率56.3%】75MA上向き×RSI42以下反転", results["rsi"], 15),
        format_section("【7位・勝率55.2%】BBスクイーズ＋MACD反転", results["bb"], 15),
        format_section("【8位・参考】日・週・月足 フルPO初日", results["po"], 15),
    ]

    send_discord(sections)

if __name__ == "__main__":
    main()
