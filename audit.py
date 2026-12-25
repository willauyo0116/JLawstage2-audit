import os
import json
import time
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import pandas as pd
import numpy as np

PROXY = "https://polygon-1.pickalphas.com"
API_KEY = os.environ.get("POLYGON_PROXY_KEY", "").strip()
HEADERS = {"X-Proxy-Key": API_KEY}

MASSIVE_BASE = "https://api.massive.com"
MASSIVE_KEY = os.environ.get("MASSIVE_API_KEY", "").strip()

OUT_PATH = "data/audit_result.json"

MIN_PRICE = 12.0
MIN_VOL_SMA50 = 25_000
MIN_DOLLAR_VOL_SMA50 = 5_000_000
LOOKBACK_DAYS = 400
MAX_WORKERS = 6

EXCLUDED_TICKERS = {"SPY", "QQQ", "IWM", "DIA", "TQQQ", "SQQQ", "SOXL", "SOXS", "UVXY", "VXX"}

# 淨係拉你指定嗰 6 樣
FX_ITEMS = [
    {"id": "GBPUSD", "ticker": "C:GBPUSD", "name": "英鎊兌美元 GBP/USD", "decimals": 5, "base": "英鎊", "quote": "美元", "show_inverse": True},
    {"id": "EURUSD", "ticker": "C:EURUSD", "name": "歐羅兌美元 EUR/USD", "decimals": 5, "base": "歐羅", "quote": "美元", "show_inverse": True},
    {"id": "GBPHKD", "ticker": "C:GBPHKD", "name": "英鎊兌港元 GBP/HKD", "decimals": 4, "base": "英鎊", "quote": "港元", "show_inverse": False},
    {"id": "EURHKD", "ticker": "C:EURHKD", "name": "歐羅兌港元 EUR/HKD", "decimals": 4, "base": "歐羅", "quote": "港元", "show_inverse": False},
    {"id": "DXY",    "ticker": "I:DXY",    "name": "美元指數 DXY",      "decimals": 3, "base": None,   "quote": None,   "show_inverse": False},
    {"id": "USDJPY", "ticker": "C:USDJPY", "name": "美元兌日圓 USD/JPY", "decimals": 3, "base": "美元", "quote": "日圓", "show_inverse": False},
]


def fetch_grouped_day(date_str: str):
    url = f"{PROXY}/v2/aggs/grouped/locale/us/market/stocks/{date_str}"
    params = {"adjusted": "true", "include_otc": "false"}
    try:
        r = requests.get(url, headers=HEADERS, params=params, timeout=30)
        if r.status_code != 200:
            return date_str, None, f"HTTP {r.status_code}"
        data = r.json()
        return date_str, (data.get("results") or []), None
    except Exception as e:
        return date_str, None, str(e)


def is_common_ticker(sym: str) -> bool:
    if not sym or len(sym) > 5:
        return False
    if "." in sym or "-" in sym or "+" in sym or "^" in sym:
        return False
    return sym.isalpha()


def fetch_fx_rates(errors: list) -> list:
    if not MASSIVE_KEY:
        errors.append("未設定 MASSIVE_API_KEY，略過外幣與 DXY 抓取。")
        return []

    end_d = datetime.now(timezone.utc).date()
    start_d = end_d - timedelta(days=130)  # 夠計 MA50 同 60 日陰陽燭
    start_str = start_d.strftime("%Y-%m-%d")
    end_str = end_d.strftime("%Y-%m-%d")

    out = []
    for idx, cfg in enumerate(FX_ITEMS):
        if idx > 0:
            time.sleep(13)  # 避開免費版 5 calls / minute 限速

        ticker = cfg["ticker"]
        url = f"{MASSIVE_BASE}/v2/aggs/ticker/{ticker}/range/1/day/{start_str}/{end_str}"
        params = {"adjusted": "true", "sort": "asc", "limit": 200, "apiKey": MASSIVE_KEY}

        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code in (401, 403):
                out.append({
                    "id": cfg["id"],
                    "ticker": ticker,
                    "name": cfg["name"],
                    "error": f"免費版無權限存取 {ticker}（HTTP {r.status_code}）",
                })
                continue
            if r.status_code != 200:
                out.append({
                    "id": cfg["id"],
                    "ticker": ticker,
                    "name": cfg["name"],
                    "error": f"HTTP {r.status_code}",
                })
                continue

            results = (r.json().get("results") or [])
            if len(results) < 5:
                out.append({
                    "id": cfg["id"],
                    "ticker": ticker,
                    "name": cfg["name"],
                    "error": "數據不足",
                })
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

            candles_60 = []
            for x in results[-60:]:
                ts = x.get("t")
                d_str = datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d") if ts else ""
                candles_60.append({
                    "d": d_str,
                    "o": round(float(x["o"]), dec),
                    "h": round(float(x["h"]), dec),
                    "l": round(float(x["l"]), dec),
                    "c": round(float(x["c"]), dec),
                })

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
                "ret_7d_pct": pct_change(5),   # 約 1 週（5 個交易日）
                "ret_30d_pct": pct_change(21), # 約 1 個月（21 個交易日）
                "ma50": round(ma50, dec) if ma50 else None,
                "vs_ma50_pct": vs_ma50_pct,
                "trend": trend,
                "data_date": data_date,
                "source": f"Massive {ticker} 日線",
                "candles_60": candles_60,
                "error": None,
            })
        except Exception as e:
            out.append({
                "id": cfg["id"],
                "ticker": ticker,
                "name": cfg["name"],
                "error": str(e),
            })

    return out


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
    c = g["close"].to_numpy(dtype=float)
    h = g["high"].to_numpy(dtype=float)
    l = g["low"].to_numpy(dtype=float)
    v = g["volume"].to_numpy(dtype=float)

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


def evaluate_jlaw(sym: str, g: pd.DataFrame, spy_close_series: pd.Series, rs_rank: float):
    if len(g) < 255:
        return None

    g = g.set_index("date")
    c, h, l, v, o = g["close"], g["high"], g["low"], g["volume"], g["open"]
    close_now = float(c.iloc[-1])

    vol_sma50 = v.rolling(50).mean()
    vol_sma50_now = float(vol_sma50.iloc[-1])
    dollar_vol_50 = float((c * v).rolling(50).mean().iloc[-1])
    if close_now < MIN_PRICE or vol_sma50_now < MIN_VOL_SMA50 or dollar_vol_50 < MIN_DOLLAR_VOL_SMA50:
        return None

    sma50 = c.rolling(50).mean()
    sma150 = c.rolling(150).mean()
    sma200 = c.rolling(200).mean()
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

    # 1. 拉取你指定嗰 6 樣外幣 / DXY
    fx_rates = fetch_fx_rates(errors)

    # 2. 拉取全美股收市數據
    ready_breakout, pre_breakout_watch, power_play_scan = [], [], []
    market_regime = {"status": "UNKNOWN", "dist_days_20d": 0, "message": "無數據"}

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
            df.sort_values(["symbol", "date"], inplace=True)

            spy_df = df[df["symbol"] == "SPY"].copy()
            market_regime = calc_spy_market_regime(spy_df)
            spy_close_series = spy_df.set_index("date")["close"] if not spy_df.empty else pd.Series(dtype=float)

            latest_close = df.groupby("symbol")["close"].last()
            valid_syms = [s for s in latest_close[latest_close >= MIN_PRICE].index if s not in EXCLUDED_TICKERS]
            df = df[df["symbol"].isin(valid_syms)]

            rs_raw_map, groups = {}, {}
            for sym, g in df.groupby("symbol", sort=False):
                groups[sym] = g
                if len(g) < 255:
                    continue
                closes = g["close"].to_numpy(dtype=float)
                c_now = closes[-1]
                if c_now <= 0:
                    continue
                rs_raw_map[sym] = (
                    0.4 * (c_now / closes[-64] - 1.0)
                    + 0.2 * (c_now / closes[-127] - 1.0)
                    + 0.2 * (c_now / closes[-190] - 1.0)
                    + 0.2 * (c_now / closes[-253] - 1.0)
                )

            rs_rank_map = (pd.Series(rs_raw_map).rank(pct=True) * 98.0 + 1.0).to_dict() if rs_raw_map else {}

            for sym, g in groups.items():
                pp_item = check_power_play(g)
                if pp_item is not None:
                    power_play_scan.append(pp_item)
                rs_rank = rs_rank_map.get(sym)
                if rs_rank is None:
                    continue
                item = evaluate_jlaw(sym, g, spy_close_series, rs_rank)
                if item is None:
                    continue
                if item["list_type"] == "READY_BREAKOUT":
                    ready_breakout.append(item)
                else:
                    pre_breakout_watch.append(item)

            ready_breakout.sort(key=lambda x: (0 if x["status"] == "READY" else 1, 0 if x["hvb"] else 1, -x["score"], x["risk_pct"]))
            pre_breakout_watch.sort(key=lambda x: (-x["score"], x["box_width_pct"], x["dryup_ratio"]))
            power_play_scan.sort(key=lambda x: (-x["run_up_pct"], x["risk_pct"]))

    os.makedirs("data", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "source": "polygon_proxy_jlaw_v2",
            "market_regime": market_regime,
            "fx_rates": fx_rates,
            "ready_breakout": ready_breakout,
            "pre_breakout_watch": pre_breakout_watch,
            "power_play_scan": power_play_scan,
            "results": ready_breakout + pre_breakout_watch,
            "errors": errors,
        }, f, ensure_ascii=False, indent=2)

    print(
        f"Done. FX={len(fx_rates)}, READY={len(ready_breakout)}, "
        f"PRE_ALERT={len(pre_breakout_watch)}, POWER_PLAY={len(power_play_scan)}"
    )


if __name__ == "__main__":
    main()
