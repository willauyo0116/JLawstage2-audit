import os
import json
import time
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import pandas as pd
import numpy as np
import yfinance as yf

PROXY = "https://polygon-1.pickalphas.com"
API_KEY = os.environ.get("POLYGON_PROXY_KEY", "").strip()
HEADERS = {"X-Proxy-Key": API_KEY}

MASSIVE_BASE = "https://api.massive.com"
MASSIVE_KEY = os.environ.get("MASSIVE_API_KEY", "").strip()

OUT_PATH = "data/audit_result.json"
DIAG_PATH = "data/diagnostics.json"
BREADTH_HISTORY_PATH = "data/breadth_history.json"

MIN_PRICE = 12.0
DIAG_MIN_PRICE = 5.0
MIN_VOL_SMA50 = 25_000
MIN_DOLLAR_VOL_SMA50 = 5_000_000
LOOKBACK_DAYS = 400
MAX_WORKERS = 6

EXCLUDED_TICKERS = {"SPY", "QQQ", "IWM", "DIA", "TQQQ", "SQQQ", "SOXL", "SOXS", "UVXY", "VXX"}

FX_ITEMS = [
    {"id": "GBPUSD", "ticker": "C:GBPUSD", "name": "英鎊兌美元 GBP/USD", "decimals": 5, "base": "英鎊", "quote": "美元", "show_inverse": True},
    {"id": "EURUSD", "ticker": "C:EURUSD", "name": "歐羅兌美元 EUR/USD", "decimals": 5, "base": "歐羅", "quote": "美元", "show_inverse": True},
    {"id": "GBPHKD", "ticker": "C:GBPHKD", "name": "英鎊兌港元 GBP/HKD", "decimals": 4, "base": "英鎊", "quote": "港元", "show_inverse": False},
    {"id": "EURHKD", "ticker": "C:EURHKD", "name": "歐羅兌港元 EUR/HKD", "decimals": 4, "base": "歐羅", "quote": "港元", "show_inverse": False},
    {"id": "USDJPY", "ticker": "C:USDJPY", "name": "美元兌日圓 USD/JPY", "decimals": 3, "base": "美元", "quote": "日圓", "show_inverse": False},
]

MAJOR_INDICES_CFG = [
    {"symbol": ".DJI",  "yf_ticker": "^DJI",  "name": "道瓊斯指數"},
    {"symbol": ".IXIC", "yf_ticker": "^IXIC", "name": "納斯達克綜合指數"},
    {"symbol": ".SPX",  "yf_ticker": "^GSPC", "name": "標普500指數"},
]


def _flatten_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Close"]).copy()


def fetch_major_indices_yf(errors: list) -> dict:
    items = []
    pass_count = 0
    latest_date = ""

    for cfg in MAJOR_INDICES_CFG:
        try:
            df = yf.download(cfg["yf_ticker"], period="14mo", interval="1d", progress=False, auto_adjust=False)
            df = _flatten_yf_df(df)
            if len(df) < 50:
                errors.append(f"yfinance 無法取得足夠 {cfg['symbol']} 數據。")
                items.append({"symbol": cfg["symbol"], "name": cfg["name"], "error": "數據不足"})
                continue

            closes = df["Close"].to_numpy(dtype=float)
            highs = df["High"].to_numpy(dtype=float)
            latest = float(closes[-1])
            ma50 = float(np.mean(closes[-50:]))
            ma200 = float(np.mean(closes[-200:])) if len(closes) >= 200 else None
            high_52w = float(np.max(highs[-252:])) if len(highs) >= 252 else float(np.max(highs))

            vs_ma50_pct = (latest / ma50 - 1.0) * 100.0 if ma50 > 0 else 0.0
            vs_ma200_pct = (latest / ma200 - 1.0) * 100.0 if (ma200 and ma200 > 0) else None
            ret_6m_pct = (latest / closes[-126] - 1.0) * 100.0 if len(closes) > 126 else None
            dist_52h_pct = (latest / high_52w - 1.0) * 100.0 if high_52w > 0 else None

            above_both = bool((latest > ma50) and (ma200 is not None and latest > ma200))
            if above_both:
                pass_count += 1

            d_str = pd.to_datetime(df.index[-1]).strftime("%Y-%m-%d")
            if d_str > latest_date:
                latest_date = d_str

            items.append({
                "symbol": cfg["symbol"],
                "name": cfg["name"],
                "price": round(latest, 2),
                "ma50": round(ma50, 2),
                "vs_ma50_pct": round(vs_ma50_pct, 2),
                "ma200": round(ma200, 2) if ma200 is not None else None,
                "vs_ma200_pct": round(vs_ma200_pct, 2) if vs_ma200_pct is not None else None,
                "ret_6m_pct": round(ret_6m_pct, 2) if ret_6m_pct is not None else None,
                "dist_52h_pct": round(dist_52h_pct, 2) if dist_52h_pct is not None else None,
                "above_both": above_both,
                "data_date": d_str,
                "source": f"Yahoo Finance {cfg['yf_ticker']}",
                "error": None,
            })
        except Exception as e:
            errors.append(f"抓取 {cfg['symbol']} 失敗：{e}")
            items.append({"symbol": cfg["symbol"], "name": cfg["name"], "error": str(e)})

    if pass_count == 3:
        status, label, summary = "BULL", "可做", "三大指數全部企穩 MA50 同 MA200 之上，環境利好。"
    elif pass_count == 0:
        status, label, summary = "BEAR", "縮手", "三大指數全部低過 MA50／MA200，防守縮手優先。"
    else:
        status, label, summary = "NEUTRAL", "中性", "三大指數未一致企穩 MA50／MA200 之上，唔好急，睇住先。"

    return {
        "status": status,
        "label": label,
        "pass_count": pass_count,
        "total": 3,
        "summary": summary,
        "data_date": latest_date,
        "indices": items,
    }


def fetch_dxy_yf() -> dict:
    dec = 3
    try:
        df = yf.download("DX-Y.NYB", period="6mo", interval="1d", progress=False, auto_adjust=False)
        df = _flatten_yf_df(df)
        if len(df) < 5:
            return {"id": "DXY", "ticker": "DX-Y.NYB", "name": "美元指數 DXY", "error": "Yahoo Finance 數據不足"}

        closes = df["Close"].to_numpy(dtype=float)
        latest = float(closes[-1])

        def pct_change(days_back: int):
            if len(closes) <= days_back or closes[-1 - days_back] <= 0:
                return None
            return round((latest / closes[-1 - days_back] - 1.0) * 100.0, 2)

        ma50 = float(np.mean(closes[-50:])) if len(closes) >= 50 else None
        vs_ma50_pct = round((latest / ma50 - 1.0) * 100.0, 2) if (ma50 and ma50 > 0) else None
        trend = (
            "短線偏強：現價高過 MA50" if (ma50 and latest >= ma50)
            else ("短線偏弱：現價低過 MA50" if ma50 else "數據不足")
        )
        data_date = pd.to_datetime(df.index[-1]).strftime("%Y-%m-%d")

        candles_60 = [
            {
                "d": pd.to_datetime(idx_dt).strftime("%Y-%m-%d"),
                "o": round(float(row["Open"]), dec),
                "h": round(float(row["High"]), dec),
                "l": round(float(row["Low"]), dec),
                "c": round(float(row["Close"]), dec),
            }
            for idx_dt, row in df.iloc[-60:].iterrows()
        ]

        return {
            "id": "DXY",
            "ticker": "DX-Y.NYB",
            "name": "美元指數 DXY",
            "decimals": dec,
            "price": round(latest, dec),
            "inverse": None,
            "base": None,
            "quote": None,
            "ret_1d_pct": pct_change(1),
            "ret_7d_pct": pct_change(5),
            "ret_30d_pct": pct_change(21),
            "ma50": round(ma50, dec) if ma50 else None,
            "vs_ma50_pct": vs_ma50_pct,
            "trend": trend,
            "data_date": data_date,
            "source": "Yahoo Finance DX-Y.NYB 日線",
            "candles_60": candles_60,
            "error": None,
        }
    except Exception as e:
        return {"id": "DXY", "ticker": "DX-Y.NYB", "name": "美元指數 DXY", "error": str(e)}


def fetch_grouped_day(date_str: str):
    url = f"{PROXY}/v2/aggs/grouped/locale/us/market/stocks/{date_str}"
    params = {"adjusted": "true", "include_otc": "false"}
    try:
        r = requests.get(url, headers=HEADERS, params=params, timeout=30)
        if r.status_code != 200:
            return date_str, None, f"HTTP {r.status_code}"
        return date_str, (r.json().get("results") or []), None
    except Exception as e:
        return date_str, None, str(e)


def is_common_ticker(sym: str) -> bool:
    if not sym or len(sym) > 5:
        return False
    if "." in sym or "-" in sym or "+" in sym or "^" in sym:
        return False
    return sym.isalpha()


def fetch_fx_rates(errors: list) -> list:
    out = []
    if not MASSIVE_KEY:
        errors.append("未設定 MASSIVE_API_KEY，略過 5 對外幣抓取。")
    else:
        end_d = datetime.now(timezone.utc).date()
        start_d = end_d - timedelta(days=130)
        start_str, end_str = start_d.strftime("%Y-%m-%d"), end_d.strftime("%Y-%m-%d")

        for idx, cfg in enumerate(FX_ITEMS):
            if idx > 0:
                time.sleep(13)
            ticker = cfg["ticker"]
            url = f"{MASSIVE_BASE}/v2/aggs/ticker/{ticker}/range/1/day/{start_str}/{end_str}"
            params = {"adjusted": "true", "sort": "asc", "limit": 200, "apiKey": MASSIVE_KEY}

            try:
                r = requests.get(url, params=params, timeout=30)
                if r.status_code != 200:
                    out.append({"id": cfg["id"], "ticker": ticker, "name": cfg["name"], "error": f"HTTP {r.status_code}"})
                    continue

                results = r.json().get("results") or []
                if len(results) < 5:
                    out.append({"id": cfg["id"], "ticker": ticker, "name": cfg["name"], "error": "數據不足"})
                    continue

                closes = np.array([float(x["c"]) for x in results], dtype=float)
                latest = float(closes[-1])
                dec = cfg["decimals"]

                def pct_change(days_back: int):
                    if len(closes) <= days_back or closes[-1 - days_back] <= 0:
                        return None
                    return round((latest / closes[-1 - days_back] - 1.0) * 100.0, 2)

                ma50 = float(np.mean(closes[-50:])) if len(closes) >= 50 else None
                vs_ma50_pct = round((latest / ma50 - 1.0) * 100.0, 2) if (ma50 and ma50 > 0) else None
                trend = (
                    "短線偏強：現價高過 MA50" if (ma50 and latest >= ma50)
                    else ("短線偏弱：現價低過 MA50" if ma50 else "數據不足")
                )
                latest_ts = results[-1].get("t")
                data_date = (
                    datetime.fromtimestamp(latest_ts / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
                    if latest_ts else end_str
                )
                candles_60 = [
                    {
                        "d": datetime.fromtimestamp(x["t"] / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d") if x.get("t") else "",
                        "o": round(float(x["o"]), dec),
                        "h": round(float(x["h"]), dec),
                        "l": round(float(x["l"]), dec),
                        "c": round(float(x["c"]), dec),
                    }
                    for x in results[-60:]
                ]
                out.append({
                    "id": cfg["id"],
                    "ticker": ticker,
                    "name": cfg["name"],
                    "decimals": dec,
                    "price": round(latest, dec),
                    "inverse": round(1.0 / latest, dec) if (cfg["show_inverse"] and latest > 0) else None,
                    "base": cfg["base"],
                    "quote": cfg["quote"],
                    "ret_1d_pct": pct_change(1),
                    "ret_7d_pct": pct_change(5),
                    "ret_30d_pct": pct_change(21),
                    "ma50": round(ma50, dec) if ma50 else None,
                    "vs_ma50_pct": vs_ma50_pct,
                    "trend": trend,
                    "data_date": data_date,
                    "source": f"Massive {ticker} 日線",
                    "candles_60": candles_60,
                    "error": None,
                })
            except Exception as e:
                out.append({"id": cfg["id"], "ticker": ticker, "name": cfg["name"], "error": str(e)})

    dxy_item = fetch_dxy_yf()
    if len(out) >= 4:
        out.insert(4, dxy_item)
    else:
        out.append(dxy_item)
    return out


def calc_market_breadth(df: pd.DataFrame) -> dict:
    """直接用已抓取嘅全美股收市數據計算市寬（A/D、新高新低、MA50/MA200 佔比）"""
    if df is None or df.empty:
        return {"error": "無美股數據"}

    df_b = df[~df["symbol"].isin(EXCLUDED_TICKERS)].copy()
    if df_b.empty:
        return {"error": "無足夠普通股數據"}

    latest_date = str(df_b["date"].max())
    adv = dec = unch = 0
    up_vol = total_vol = 0.0
    nh_52w = nl_52w = 0
    above_ma50 = total_ma50 = 0
    above_ma200 = total_ma200 = 0

    for sym, g in df_b.groupby("symbol", sort=False):
        if len(g) < 2:
            continue
        if str(g["date"].iloc[-1]) != latest_date:
            continue

        c = g["close"].to_numpy(dtype=float)
        h = g["high"].to_numpy(dtype=float)
        l = g["low"].to_numpy(dtype=float)
        v = g["volume"].to_numpy(dtype=float)

        c_now, c_prev, v_now = c[-1], c[-2], v[-1]
        total_vol += v_now
        if c_now > c_prev:
            adv += 1
            up_vol += v_now
        elif c_now < c_prev:
            dec += 1
        else:
            unch += 1

        if len(g) >= 200:
            total_ma200 += 1
            if c_now > float(np.mean(c[-200:])):
                above_ma200 += 1
        if len(g) >= 50:
            total_ma50 += 1
            if c_now > float(np.mean(c[-50:])):
                above_ma50 += 1

        if len(g) >= 252:
            high_252 = float(np.max(h[-252:]))
            low_252 = float(np.min(l[-252:]))
            if h[-1] >= high_252 and high_252 > low_252:
                nh_52w += 1
            if l[-1] <= low_252 and high_252 > low_252:
                nl_52w += 1

    ma200_pct = round((above_ma200 / total_ma200) * 100.0, 1) if total_ma200 > 0 else 0.0
    ma50_pct = round((above_ma50 / total_ma50) * 100.0, 1) if total_ma50 > 0 else 0.0
    up_vol_pct = round((up_vol / total_vol) * 100.0, 1) if total_vol > 0 else 0.0
    ad_ratio = round(adv / dec, 2) if dec > 0 else None
    net_hl = nh_52w - nl_52w

    if ma200_pct < 30.0:
        label = "弱"
    elif ma200_pct < 50.0:
        label = "中性偏弱"
    elif ma200_pct < 70.0:
        label = "健康"
    else:
        label = "強"

    if ad_ratio is None:
        ad_note = ""
    elif ad_ratio >= 2.0:
        ad_note = "普漲"
    elif ad_ratio >= 1.2:
        ad_note = "偏強"
    elif ad_ratio <= 0.5:
        ad_note = "普跌"
    elif ad_ratio <= 0.8:
        ad_note = "偏弱"
    else:
        ad_note = "拉鋸"

    hl_note = "新高多過新低" if net_hl > 0 else ("新低多過新高" if net_hl < 0 else "新高新低打平")

    return {
        "ma200_pct": ma200_pct,
        "above_ma200": above_ma200,
        "total_ma200": total_ma200,
        "label": label,
        "ma50_pct": ma50_pct,
        "above_ma50": above_ma50,
        "total_ma50": total_ma50,
        "new_high_52w": nh_52w,
        "new_low_52w": nl_52w,
        "net_hl": net_hl,
        "hl_note": hl_note,
        "adv": adv,
        "dec": dec,
        "unch": unch,
        "ad_ratio": ad_ratio,
        "ad_note": ad_note,
        "up_vol_pct": up_vol_pct,
        "data_date": latest_date,
        "source": "Polygon Proxy 全美股普通股日線計算",
        "error": None,
    }


def calc_market_breadth_history(df: pd.DataFrame, days: int = 35) -> list:
    """用已抓取嘅全美股歷史日線，一次過回算最近 N 個交易日嘅市寬紀錄"""
    if df is None or df.empty:
        return []

    df_b = df[~df["symbol"].isin(EXCLUDED_TICKERS)].copy()
    if df_b.empty:
        return []

    close_m = df_b.pivot_table(index="date", columns="symbol", values="close", aggfunc="last").sort_index()
    high_m = df_b.pivot_table(index="date", columns="symbol", values="high", aggfunc="last").sort_index()
    low_m = df_b.pivot_table(index="date", columns="symbol", values="low", aggfunc="last").sort_index()
    vol_m = df_b.pivot_table(index="date", columns="symbol", values="volume", aggfunc="last").sort_index()

    if len(close_m) < 2:
        return []

    prev_close = close_m.shift(1)
    valid_pair = close_m.notna() & prev_close.notna()

    adv_s = ((close_m > prev_close) & valid_pair).sum(axis=1)
    dec_s = ((close_m < prev_close) & valid_pair).sum(axis=1)
    unch_s = ((close_m == prev_close) & valid_pair).sum(axis=1)

    total_vol_s = vol_m.where(valid_pair).sum(axis=1)
    up_vol_s = vol_m.where((close_m > prev_close) & valid_pair).sum(axis=1)

    ma50_m = close_m.rolling(50, min_periods=50).mean()
    total_ma50_s = (close_m.notna() & ma50_m.notna()).sum(axis=1)
    above_ma50_s = (close_m > ma50_m).sum(axis=1)

    ma200_m = close_m.rolling(200, min_periods=200).mean()
    total_ma200_s = (close_m.notna() & ma200_m.notna()).sum(axis=1)
    above_ma200_s = (close_m > ma200_m).sum(axis=1)

    high_252_m = high_m.rolling(252, min_periods=252).max()
    low_252_m = low_m.rolling(252, min_periods=252).min()
    valid_hl = high_252_m.notna() & low_252_m.notna() & (high_252_m > low_252_m)
    nh_s = ((high_m >= high_252_m) & valid_hl).sum(axis=1)
    nl_s = ((low_m <= low_252_m) & valid_hl).sum(axis=1)

    target_dates = close_m.index[-days:] if len(close_m) > days else close_m.index
    rows = []
    for d in target_dates:
        adv = int(adv_s.loc[d])
        dec = int(dec_s.loc[d])
        unch = int(unch_s.loc[d])
        t_vol = float(total_vol_s.loc[d])
        u_vol = float(up_vol_s.loc[d])
        t50 = int(total_ma50_s.loc[d])
        a50 = int(above_ma50_s.loc[d])
        t200 = int(total_ma200_s.loc[d])
        a200 = int(above_ma200_s.loc[d])
        nh = int(nh_s.loc[d])
        nl = int(nl_s.loc[d])

        if (adv + dec + unch) == 0:
            continue

        rows.append({
            "date": str(d),
            "ma200_pct": round((a200 / t200) * 100.0, 1) if t200 > 0 else 0.0,
            "above_ma200": a200,
            "total_ma200": t200,
            "ma50_pct": round((a50 / t50) * 100.0, 1) if t50 > 0 else 0.0,
            "above_ma50": a50,
            "total_ma50": t50,
            "new_high_52w": nh,
            "new_low_52w": nl,
            "net_hl": nh - nl,
            "adv": adv,
            "dec": dec,
            "unch": unch,
            "ad_ratio": round(adv / dec, 2) if dec > 0 else None,
            "up_vol_pct": round((u_vol / t_vol) * 100.0, 1) if t_vol > 0 else 0.0,
        })
    return rows


def save_breadth_history(new_rows: list, out_path: str = BREADTH_HISTORY_PATH, keep_days: int = 90) -> int:
    """合併舊有 breadth_history.json（按 date 去重）並保留最近 N 個交易日"""
    merged = {}
    if os.path.exists(out_path):
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                old_data = json.load(f)
            if isinstance(old_data, list):
                for item in old_data:
                    d = item.get("date")
                    if d:
                        merged[str(d)] = item
        except Exception:
            pass

    for item in (new_rows or []):
        d = item.get("date")
        if d:
            merged[str(d)] = item

    history_list = [merged[k] for k in sorted(merged.keys())][-keep_days:]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(history_list, f, ensure_ascii=False, separators=(",", ":"))
    return len(history_list)


def calc_spy_market_regime(spy_df: pd.DataFrame) -> dict:
    if spy_df is None or len(spy_df) < 60:
        return {"dist_days_20d": 0, "status": "UNKNOWN", "message": "SPY 數據不足"}

    s = spy_df.sort_values("date").reset_index(drop=True)
    s["prev_close"] = s["close"].shift(1)
    s["prev_vol"] = s["volume"].shift(1)
    s["vol_sma50"] = s["volume"].rolling(50).mean()
    s["ret_pct"] = (s["close"] / s["prev_close"] - 1.0) * 100.0
    s["is_dist"] = (
        (s["ret_pct"] <= -0.2)
        & (s["volume"] > s["prev_vol"])
        & (s["volume"] > s["vol_sma50"])
    )
    dist_days = int(s.iloc[-20:]["is_dist"].sum())
    spy_close = float(s["close"].iloc[-1])
    spy_sma50 = float(s["close"].rolling(50).mean().iloc[-1])

    if dist_days >= 4:
        status = "ALERT"
        msg = f"[ALERT] 大市進入戒備狀態（近 20 日有 {dist_days} 個出貨日），建議減倉／收緊止蝕 ≤ 3%。"
    else:
        status = "NORMAL"
        msg = f"大市正常（近 20 日有 {dist_days} 個出貨日）。"

    return {
        "benchmark": "SPY",
        "spy_close": round(spy_close, 2),
        "spy_sma50": round(spy_sma50, 2),
        "above_sma50": bool(spy_close > spy_sma50),
        "dist_days_20d": dist_days,
        "status": status,
        "message": msg,
    }


def check_power_play(g: pd.DataFrame) -> dict | None:
    if len(g) < 60:
        return None
    c, h, l, v = (
        g["close"].to_numpy(dtype=float),
        g["high"].to_numpy(dtype=float),
        g["low"].to_numpy(dtype=float),
        g["volume"].to_numpy(dtype=float),
    )
    close_now = c[-1]
    vol_sma50 = float(np.mean(v[-50:]))
    dollar_vol_50 = float(np.mean(c[-50:] * v[-50:]))
    if close_now < MIN_PRICE or vol_sma50 < MIN_VOL_SMA50 or dollar_vol_50 < MIN_DOLLAR_VOL_SMA50:
        return None

    win = min(len(g), 43)
    h_win, l_win = h[-win:], l[-win:]
    peak_idx = int(np.argmax(h_win))
    days_since_peak = (win - 1) - peak_idx
    if not (10 <= days_since_peak <= 30):
        return None

    low_before_peak = float(np.min(l_win[: peak_idx + 1]))
    peak_high = float(h_win[peak_idx])
    if low_before_peak <= 0:
        return None

    run_up_pct = (peak_high - low_before_peak) / low_before_peak * 100.0
    if run_up_pct < 100.0:
        return None

    consol_low = float(np.min(l_win[peak_idx:]))
    max_pb_pct = (peak_high - consol_low) / peak_high * 100.0
    if max_pb_pct > 25.0:
        return None

    stop_price = consol_low * 0.995
    risk_pct = (close_now - stop_price) / close_now * 100.0
    if risk_pct <= 0 or risk_pct > 11.0:
        return None

    return {
        "symbol": g["symbol"].iloc[0],
        "list_type": "POWER_PLAY",
        "setup": "POWER_PLAY",
        "close": round(close_now, 2),
        "peak_high": round(peak_high, 2),
        "run_up_pct": round(run_up_pct, 1),
        "consol_days": int(days_since_peak),
        "max_pullback_pct": round(max_pb_pct, 1),
        "stop_loss": round(stop_price, 2),
        "stop_loss_type": "CONSOL_LOW",
        "risk_pct": round(risk_pct, 2),
        "avg_vol_50d": int(round(vol_sma50)),
        "note": "Power Play 特殊形態（風險上限 11%，建議縮細注碼）" if risk_pct > 8.0 else "Power Play 風險 ≤ 8%",
    }


def diagnose_stock(sym: str, g: pd.DataFrame, spy_close_series: pd.Series, rs_rank: float | None, in_list: str | None) -> dict:
    if len(g) < 50:
        return {
            "s": sym,
            "st": "UNKNOWN",
            "sl": "數據不足（上市未滿 50 日）",
            "in": in_list or "NOT_IN_LIST",
            "c": round(float(g["close"].iloc[-1]), 2),
            "r": ["歷史日線不足 50 日，無法計算均線。"],
            "ok": {},
        }

    g = g.set_index("date")
    c, h, l, v = g["close"], g["high"], g["low"], g["volume"]
    close_now = float(c.iloc[-1])

    vol_sma50 = v.rolling(50).mean()
    vol_sma50_now = float(vol_sma50.iloc[-1])
    dollar_vol_50 = float((c * v).rolling(50).mean().iloc[-1])

    ma50 = float(c.rolling(50).mean().iloc[-1])
    ma150 = float(c.rolling(150).mean().iloc[-1]) if len(g) >= 150 else None
    ma200_s = c.rolling(200).mean() if len(g) >= 200 else None
    ma200 = float(ma200_s.iloc[-1]) if ma200_s is not None else None
    ma200_up = bool(ma200_s is not None and len(g) >= 222 and float(ma200_s.iloc[-1]) > float(ma200_s.iloc[-22]))

    high_252 = float(h.iloc[-252:].max())
    low_252 = float(l.iloc[-252:].min())
    above_low_pct = ((close_now - low_252) / low_252 * 100.0) if low_252 > 0 else 0.0
    dist_52h_pct = ((close_now - high_252) / high_252 * 100.0) if high_252 > 0 else 0.0

    if ma200 is None or ma150 is None:
        stage, stage_label = "NEW", "次新股（不足 200 日）"
    elif close_now > ma50 > ma150 > ma200 and ma200_up:
        stage, stage_label = "Stage 2", "Stage 2（主升段）"
    elif close_now > ma150 and close_now > ma200 and ma200_up:
        stage, stage_label = "Stage 2", "Stage 2 初期（均線未完全順排）"
    elif close_now < ma150 and close_now < ma200 and not ma200_up:
        stage, stage_label = "Stage 4", "Stage 4（下跌段）"
    elif above_low_pct >= 25.0 and dist_52h_pct >= -35.0 and (close_now < ma50 or not ma200_up):
        stage, stage_label = "Stage 3", "Stage 3（高位震盪／派貨）"
    else:
        stage, stage_label = "Stage 1", "Stage 1（打底／橫行築底）"

    rs_line_up = False
    if not spy_close_series.empty:
        aligned_spy = spy_close_series.reindex(g.index).ffill()
        if not aligned_spy.isna().iloc[-1]:
            rs_line = c / aligned_spy
            if len(rs_line) >= 50:
                rs_line_up = bool(float(rs_line.iloc[-1]) > float(rs_line.rolling(50).mean().iloc[-1]))

    max_dd_126 = 0.0
    if len(g) >= 126:
        roll_max_126 = h.iloc[-126:].cummax()
        max_dd_126 = float(((roll_max_126 - l.iloc[-126:]) / roll_max_126).max()) * 100.0

    best_box = None
    if len(g) >= 12:
        for n in (3, 5, 7, 10):
            pivot = float(np.percentile(h.iloc[-n - 1 : -1], 90))
            box_low = float(l.iloc[-n - 1 : -1].min())
            if box_low <= 0:
                continue
            width = (pivot - box_low) / box_low
            if width <= 0.10 and (best_box is None or width < best_box["width"]):
                best_box = {"n": n, "pivot": pivot, "box_low": box_low, "width": width}

    ext_pct = ((close_now - best_box["pivot"]) / best_box["pivot"] * 100.0) if best_box else None
    risk_pct = ((close_now - best_box["box_low"] * 0.995) / close_now * 100.0) if best_box else None

    ok = {
        "price_12": bool(close_now >= MIN_PRICE),
        "vol_25k": bool(vol_sma50_now >= MIN_VOL_SMA50),
        "dvol_5m": bool(dollar_vol_50 >= MIN_DOLLAR_VOL_SMA50),
        "history_255": bool(len(g) >= 255),
        "ma_stack": bool(ma150 is not None and ma200 is not None and close_now > ma50 > ma150 > ma200),
        "ma200_up": bool(ma200_up),
        "above_52l_30": bool(above_low_pct >= 30.0),
        "near_52h_25": bool(dist_52h_pct >= -25.0),
        "rs_85": bool(rs_rank is not None and rs_rank >= 85.0),
        "rs_line_up": bool(rs_line_up),
        "dd_ok": bool(len(g) >= 126 and max_dd_126 <= 50.0),
        "tight_box": bool(best_box is not None),
        "ext_ok": bool(ext_pct is not None and -3.0 <= ext_pct <= 5.0),
        "risk_8": bool(risk_pct is not None and 0.0 < risk_pct <= 8.0),
    }

    reasons = []
    if not ok["price_12"]:
        reasons.append(f"股價 ${close_now:.2f} 低於 $12 門檻")
    if not ok["vol_25k"]:
        reasons.append(f"50日均量 {int(vol_sma50_now):,} 低於 25,000")
    if not ok["dvol_5m"]:
        reasons.append(f"50日均成交額 ${dollar_vol_50/1e6:.2f}M 低於 $5M")
    if not ok["history_255"]:
        reasons.append(f"歷史數據只有 {len(g)} 日（需 ≥ 255 日）")
    else:
        if not ok["ma_stack"]:
            reasons.append("均線未順排（未做到 Close > MA50 > MA150 > MA200）")
        if not ok["ma200_up"]:
            reasons.append("MA200 仍向下或走平（近 1 個月未升）")
        if not ok["above_52l_30"]:
            reasons.append(f"距 52 週低位只升 +{above_low_pct:.1f}%（需 ≥ +30%）")
        if not ok["near_52h_25"]:
            reasons.append(f"距 52 週高位 {dist_52h_pct:.1f}%（需喺 -25% 內）")
        if not ok["rs_85"]:
            rs_txt = f"{rs_rank:.1f}" if rs_rank is not None else "無"
            reasons.append(f"RS 排名 {rs_txt}（需 ≥ 85）")
        if not ok["rs_line_up"]:
            reasons.append("RS Line 低於 50 日均線（未跑贏 SPY）")
        if not ok["dd_ok"]:
            reasons.append(f"近半年最大回撤 {max_dd_126:.1f}%（需 ≤ 50%）")
        if not ok["tight_box"]:
            reasons.append("未搵到 3–10 日波幅 ≤ 10% 嘅 Tight Box 樞紐")
        else:
            if not ok["ext_ok"]:
                reasons.append(f"距樞紐位 {ext_pct:+.1f}%（超出 -3% 至 +5% 買賣區）")
            if not ok["risk_8"]:
                reasons.append(f"結構止蝕風險 {risk_pct:.1f}%（超出 8% 門規或跌穿箱底）")

    return {
        "s": sym,
        "st": stage,
        "sl": stage_label,
        "in": in_list or "NOT_IN_LIST",
        "c": round(close_now, 2),
        "ma50": round(ma50, 2),
        "ma150": round(ma150, 2) if ma150 is not None else None,
        "ma200": round(ma200, 2) if ma200 is not None else None,
        "rs": round(float(rs_rank), 1) if rs_rank is not None else None,
        "h52d": round(dist_52h_pct, 1),
        "l52u": round(above_low_pct, 1),
        "dd": round(max_dd_126, 1) if len(g) >= 126 else None,
        "pv": round(best_box["pivot"], 2) if best_box else None,
        "rk": round(risk_pct, 2) if risk_pct is not None else None,
        "ok": ok,
        "r": reasons if in_list is None else [],
    }


def evaluate_jlaw(sym: str, g: pd.DataFrame, spy_close_series: pd.Series, rs_rank: float):
    if len(g) < 255:
        return None

    g = g.set_index("date")
    c, h, l, v = g["close"], g["high"], g["low"], g["volume"]
    close_now = float(c.iloc[-1])

    vol_sma50 = v.rolling(50).mean()
    vol_sma50_now = float(vol_sma50.iloc[-1])
    dollar_vol_50 = float((c * v).rolling(50).mean().iloc[-1])
    if close_now < MIN_PRICE or vol_sma50_now < MIN_VOL_SMA50 or dollar_vol_50 < MIN_DOLLAR_VOL_SMA50:
        return None

    sma50, sma150, sma200 = c.rolling(50).mean(), c.rolling(150).mean(), c.rolling(200).mean()
    sma50_now, sma150_now, sma200_now = float(sma50.iloc[-1]), float(sma150.iloc[-1]), float(sma200.iloc[-1])
    high_252, low_252 = float(h.rolling(252).max().iloc[-1]), float(l.rolling(252).min().iloc[-1])
    if high_252 <= 0 or low_252 <= 0:
        return None

    if not (
        close_now > sma50_now > sma150_now > sma200_now
        and sma200_now > float(sma200.iloc[-22])
        and (close_now - low_252) / low_252 >= 0.30
        and (high_252 - close_now) / high_252 <= 0.25
        and rs_rank >= 85.0
    ):
        return None

    aligned_spy = spy_close_series.reindex(g.index).ffill()
    if aligned_spy.isna().iloc[-1]:
        return None
    rs_line = c / aligned_spy
    if float(rs_line.iloc[-1]) <= float(rs_line.rolling(50).mean().iloc[-1]):
        return None
    rs_line_near_high = float(rs_line.iloc[-1]) >= float(rs_line.iloc[-20:].max()) * 0.98

    roll_max_126 = h.iloc[-126:].cummax()
    if float(((roll_max_126 - l.iloc[-126:]) / roll_max_126).max()) > 0.50:
        return None

    low_60_10, low_10 = float(l.iloc[-60:-10].min()), float(l.iloc[-10:].min())
    range_60 = (float(h.iloc[-60:-10].max()) - low_60_10) / low_60_10 if low_60_10 > 0 else 999
    range_10 = (float(h.iloc[-10:].max()) - low_10) / low_10 if low_10 > 0 else 999
    vcp_contracting = bool(range_10 < range_60)

    best_box = None
    for n in (3, 5, 7, 10):
        pivot = float(np.percentile(h.iloc[-n - 1 : -1], 90))
        box_low = float(l.iloc[-n - 1 : -1].min())
        if box_low <= 0:
            continue
        width = (pivot - box_low) / box_low
        if width <= 0.10 and (best_box is None or width < best_box["width"]):
            best_box = {"n": n, "pivot": pivot, "box_low": box_low, "width": width}

    if best_box is None:
        return None

    pivot, box_low = best_box["pivot"], best_box["box_low"]
    ext_pct = (close_now - pivot) / pivot
    if ext_pct > 0.05 or ext_pct < -0.03:
        return None

    dryup_ratio = float(v.iloc[-6:-1].mean()) / vol_sma50_now
    recent = g.iloc[-11:-1]
    dist_in_box = int(((recent["close"] < recent["open"]) & (recent["volume"] > vol_sma50.iloc[-11:-1] * 1.5)).sum())

    vol_ratio_today = float(v.iloc[-1]) / vol_sma50_now
    vol_vs_prev = float(v.iloc[-1]) / max(float(v.iloc[-2]), 1.0)
    hvb = bool((vol_ratio_today >= 1.3) and (vol_vs_prev >= 1.2))

    stop_price = box_low * 0.995
    risk_pct = (close_now - stop_price) / close_now
    if risk_pct <= 0 or risk_pct > 0.08:
        return None

    prev_low = float(l.iloc[-2])
    dist_52h = (high_252 - close_now) / high_252
    setup_type = "PP" if dist_52h <= 0.15 else "PPP"

    if 0.0 <= ext_pct <= 0.03:
        status, list_type = "READY", "READY_BREAKOUT"
    elif ext_pct > 0.03:
        status, list_type = "CAUTION_EXT", "READY_BREAKOUT"
    else:
        status, list_type = "PRE_ALERT", "PRE_BREAKOUT_WATCH"

    score = (
        (25 if best_box["width"] <= 0.05 else 0)
        + (15 if dist_52h <= 0.10 else 0)
        + (10 if sma200_now > float(sma200.iloc[-85]) else 0)
        + (20 if dryup_ratio <= 0.70 else 0)
        + (15 if dist_in_box == 0 else 0)
        + (15 if (hvb and status == "READY") else 0)
        + (5 if vcp_contracting else 0)
        + (5 if rs_line_near_high else 0)
    )

    return {
        "symbol": sym,
        "status": status,
        "list_type": list_type,
        "setup": setup_type,
        "score": int(score),
        "close": round(close_now, 2),
        "ma50": round(sma50_now, 2),
        "ma150": round(sma150_now, 2),
        "ma200": round(sma200_now, 2),
        "pivot": round(pivot, 2),
        "buy_stop": round(pivot * 1.002, 2),
        "ext_pct": round(ext_pct * 100.0, 2),
        "box_days": int(best_box["n"]),
        "box_width_pct": round(best_box["width"] * 100.0, 2),
        "stop_loss": round(stop_price, 2),
        "stop_loss_type": "BOX_LOW_MINUS_0.5PCT",
        "risk_pct": round(risk_pct * 100.0, 2),
        "prev_low": round(prev_low, 2),
        "prev_low_risk_pct": round((close_now - prev_low) / close_now * 100.0, 2),
        "dryup_ratio": round(dryup_ratio, 2),
        "vol_ratio_today": round(vol_ratio_today, 2),
        "vol_confirm": "HVB" if hvb else "Pending/Normal",
        "hvb": hvb,
        "dist_in_box": dist_in_box,
        "vcp_contracting": vcp_contracting,
        "rs_rank": round(float(rs_rank), 1),
        "rs_line_near_high": rs_line_near_high,
        "dist_52h_pct": round(dist_52h * 100.0, 2),
        "avg_vol_50d": int(round(vol_sma50_now)),
    }


def main():
    errors = []
    major_indices = fetch_major_indices_yf(errors)
    fx_rates = fetch_fx_rates(errors)

    ready_breakout, pre_breakout_watch, power_play_scan = [], [], []
    diagnostics_map = {}
    market_regime = {"status": "UNKNOWN", "dist_days_20d": 0, "message": "無數據"}
    market_breadth = {"error": "無數據"}
    breadth_hist_count = 0

    if not API_KEY:
        errors.append("缺少 POLYGON_PROXY_KEY 環境變數。")
    else:
        today = datetime.now(timezone.utc).date()
        weekdays = [
            (today - timedelta(days=i)).strftime("%Y-%m-%d")
            for i in range(1, LOOKBACK_DAYS + 1)
            if (today - timedelta(days=i)).weekday() < 5
        ]
        if today.weekday() < 5:
            weekdays.insert(0, today.strftime("%Y-%m-%d"))

        daily_records = []
        failed_days = 0
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            for fut in as_completed([ex.submit(fetch_grouped_day, d) for d in weekdays]):
                date_str, rows, err = fut.result()
                if err:
                    failed_days += 1
                    continue
                for row in (rows or []):
                    sym = row.get("T", "")
                    if sym != "SPY" and not is_common_ticker(sym):
                        continue
                    o, c, h, l, v = row.get("o"), row.get("c"), row.get("h"), row.get("l"), row.get("v")
                    if None in (o, c, h, l, v):
                        continue
                    daily_records.append((sym, date_str, float(o), float(h), float(l), float(c), float(v)))

        if failed_days > 10:
            errors.append(f"警告：有 {failed_days} 個工作日抓取失敗。")

        if daily_records:
            df = pd.DataFrame(daily_records, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
            df = df.sort_values(["symbol", "date"])

            # 計算全美股市寬 (當日 + 回算近 35 個交易日歷史)
            market_breadth = calc_market_breadth(df)
            breadth_history_rows = calc_market_breadth_history(df, days=35)
            breadth_hist_count = save_breadth_history(breadth_history_rows)

            spy_df = df[df["symbol"] == "SPY"].copy()
            market_regime = calc_spy_market_regime(spy_df)
            spy_close_series = spy_df.set_index("date")["close"] if not spy_df.empty else pd.Series(dtype=float)

            latest_close = df.groupby("symbol")["close"].last()
            diag_syms = [s for s in latest_close[latest_close >= DIAG_MIN_PRICE].index if s not in EXCLUDED_TICKERS]
            df_diag = df[df["symbol"].isin(diag_syms)]

            rs_raw_map, groups = {}, {}
            for sym, g in df_diag.groupby("symbol", sort=False):
                groups[sym] = g
                if len(g) < 255:
                    continue
                closes = g["close"].to_numpy(dtype=float)
                c_now = closes[-1]
                if c_now <= 0:
                    continue
                if c_now >= MIN_PRICE:
                    rs_raw_map[sym] = (
                        0.4 * (c_now / closes[-64] - 1.0)
                        + 0.2 * (c_now / closes[-127] - 1.0)
                        + 0.2 * (c_now / closes[-190] - 1.0)
                        + 0.2 * (c_now / closes[-253] - 1.0)
                    )

            rs_rank_map = (pd.Series(rs_raw_map).rank(pct=True) * 98.0 + 1.0).to_dict() if rs_raw_map else {}

            in_list_map = {}
            for sym, g in groups.items():
                c_now = float(g["close"].iloc[-1])
                if c_now >= MIN_PRICE:
                    pp_item = check_power_play(g)
                    if pp_item is not None:
                        power_play_scan.append(pp_item)
                        in_list_map[sym] = "POWER_PLAY_SCAN"
                    rs_rank = rs_rank_map.get(sym)
                    if rs_rank is not None:
                        item = evaluate_jlaw(sym, g, spy_close_series, rs_rank)
                        if item is not None:
                            if item["list_type"] == "READY_BREAKOUT":
                                ready_breakout.append(item)
                                in_list_map[sym] = "READY_BREAKOUT"
                            else:
                                pre_breakout_watch.append(item)
                                in_list_map[sym] = "PRE_BREAKOUT_WATCH"

            for sym, g in groups.items():
                diagnostics_map[sym] = diagnose_stock(
                    sym, g, spy_close_series, rs_rank_map.get(sym), in_list_map.get(sym)
                )

            ready_breakout.sort(key=lambda x: (0 if x["status"] == "READY" else 1, 0 if x["hvb"] else 1, -x["score"], x["risk_pct"]))
            pre_breakout_watch.sort(key=lambda x: (-x["score"], x["box_width_pct"], x["dryup_ratio"]))
            power_play_scan.sort(key=lambda x: (-x["run_up_pct"], x["risk_pct"]))

    updated_at = datetime.now(timezone.utc).isoformat()
    os.makedirs("data", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "updated_at": updated_at,
            "source": "polygon_proxy_jlaw_v2",
            "major_indices": major_indices,
            "market_regime": market_regime,
            "market_breadth": market_breadth,
            "fx_rates": fx_rates,
            "ready_breakout": ready_breakout,
            "pre_breakout_watch": pre_breakout_watch,
            "power_play_scan": power_play_scan,
            "results": ready_breakout + pre_breakout_watch,
            "errors": errors,
        }, f, ensure_ascii=False, indent=2)

    with open(DIAG_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "updated_at": updated_at,
            "count": len(diagnostics_map),
            "stocks": diagnostics_map,
        }, f, ensure_ascii=False, separators=(",", ":"))

    print(
        f"Done. INDICES={major_indices['pass_count']}/3, BREADTH_MA200={market_breadth.get('ma200_pct')}%, "
        f"BREADTH_HIST={breadth_hist_count}, FX={len(fx_rates)}, READY={len(ready_breakout)}, "
        f"PRE_ALERT={len(pre_breakout_watch)}, POWER_PLAY={len(power_play_scan)}, DIAG={len(diagnostics_map)}"
    )


if __name__ == "__main__":
    main()
