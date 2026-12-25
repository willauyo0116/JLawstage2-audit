import os
import json
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import pandas as pd
import numpy as np

PROXY = "https://polygon-1.pickalphas.com"
API_KEY = os.environ.get("POLYGON_PROXY_KEY", "").strip()
HEADERS = {"X-Proxy-Key": API_KEY}
OUT_PATH = "data/audit_result.json"

MIN_PRICE = 12.0
MIN_AVG_VOL_50D = 250000
MAX_PULLBACK_RISK_PCT = 8.0
LOOKBACK_DAYS = 390  # 足夠覆蓋約 260 個交易日（MA200 + 52 週高低 + MA200 趨勢比較）
MAX_WORKERS = 6


def fetch_grouped_day(date_str: str):
    url = f"{PROXY}/v2/aggs/grouped/locale/us/market/stocks/{date_str}"
    params = {"adjusted": "true", "include_otc": "false"}
    try:
        r = requests.get(url, headers=HEADERS, params=params, timeout=30)
        if r.status_code != 200:
            return date_str, None, f"HTTP {r.status_code}"
        data = r.json()
        results = data.get("results") or []
        if not results:
            return date_str, None, None
        return date_str, results, None
    except Exception as e:
        return date_str, None, str(e)


def is_common_ticker(sym: str) -> bool:
    if not sym or len(sym) > 5:
        return False
    if "." in sym or "-" in sym or "+" in sym or "^" in sym:
        return False
    return sym.isalpha()


def main():
    errors = []
    if not API_KEY:
        errors.append("缺少 POLYGON_PROXY_KEY 環境變數，請檢查 GitHub Secrets 設定。")
        os.makedirs("data", exist_ok=True)
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump({
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "source": "polygon_proxy_grouped_eod",
                "results": [],
                "errors": errors,
            }, f, ensure_ascii=False, indent=2)
        return

    today = datetime.now(timezone.utc).date()
    weekdays = []
    for i in range(1, LOOKBACK_DAYS + 1):
        d = today - timedelta(days=i)
        if d.weekday() < 5:
            weekdays.append(d.strftime("%Y-%m-%d"))

    if today.weekday() < 5:
        weekdays.insert(0, today.strftime("%Y-%m-%d"))

    daily_records = []
    failed_days = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [ex.submit(fetch_grouped_day, d) for d in weekdays]
        for fut in as_completed(futures):
            date_str, rows, err = fut.result()
            if err:
                failed_days += 1
                continue
            if not rows:
                continue
            for row in rows:
                sym = row.get("T", "")
                if not is_common_ticker(sym):
                    continue
                c = row.get("c")
                h = row.get("h")
                l = row.get("l")
                v = row.get("v")
                if c is None or h is None or l is None or v is None:
                    continue
                daily_records.append((sym, date_str, float(c), float(h), float(l), float(v)))

    if not daily_records:
        errors.append(f"無法從 Polygon Proxy 取得任何收市數據（失敗天數：{failed_days}）。")
        os.makedirs("data", exist_ok=True)
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump({
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "source": "polygon_proxy_grouped_eod",
                "results": [],
                "errors": errors,
            }, f, ensure_ascii=False, indent=2)
        return

    df = pd.DataFrame(daily_records, columns=["symbol", "date", "close", "high", "low", "volume"])
    df.sort_values(["symbol", "date"], inplace=True)

    latest_close = df.groupby("symbol")["close"].last()
    valid_syms = latest_close[latest_close >= MIN_PRICE].index
    df = df[df["symbol"].isin(valid_syms)]

    results = []

    for sym, g in df.groupby("symbol", sort=False):
        if len(g) < 225:
            continue

        closes = g["close"].to_numpy(dtype=float)
        highs = g["high"].to_numpy(dtype=float)
        lows = g["low"].to_numpy(dtype=float)
        vols = g["volume"].to_numpy(dtype=float)

        close = closes[-1]
        avg_vol_50 = float(np.mean(vols[-50:]))
        if avg_vol_50 < MIN_AVG_VOL_50D:
            continue

        ma50 = float(np.mean(closes[-50:]))
        ma150 = float(np.mean(closes[-150:]))
        ma200 = float(np.mean(closes[-200:]))
        ma200_22d_ago = float(np.mean(closes[-222:-22]))

        high_52w = float(np.max(highs[-252:]))
        low_52w = float(np.min(lows[-252:]))
        if high_52w <= 0 or low_52w <= 0:
            continue

        # 選項 3 止蝕位：max(近 10 日最低價, MA50 × 0.98)
        low_10d = float(np.min(lows[-10:]))
        ma50_stop = ma50 * 0.98
        if low_10d >= ma50_stop:
            stop_loss = low_10d
            stop_loss_type = "10D_LOW"
        else:
            stop_loss = ma50_stop
            stop_loss_type = "MA50_MINUS_2PCT"

        risk_pct = (close - stop_loss) / close * 100.0
        dist_from_high_pct = (close / high_52w - 1.0) * 100.0
        above_low_pct = (close / low_52w - 1.0) * 100.0
        dist_from_ma50_pct = (close / ma50 - 1.0) * 100.0

        checks = {
            "price_gte_12": bool(close >= MIN_PRICE),
            "avg_vol_50d_gte_250k": bool(avg_vol_50 >= MIN_AVG_VOL_50D),
            "price_gt_ma150_ma200": bool(close > ma150 and close > ma200),
            "ma150_gt_ma200": bool(ma150 > ma200),
            "ma200_trending_up": bool(ma200 > ma200_22d_ago),
            "ma50_gt_ma150_ma200": bool(ma50 > ma150 and ma50 > ma200),
            "price_gt_ma50": bool(close > ma50),
            "above_52w_low_30pct": bool(above_low_pct >= 30.0),
            "within_52w_high_20pct": bool(dist_from_high_pct >= -20.0),
            "risk_within_8pct": bool(0.0 < risk_pct <= MAX_PULLBACK_RISK_PCT),
        }

        core_trend_ok = (
            checks["price_gte_12"]
            and checks["avg_vol_50d_gte_250k"]
            and checks["price_gt_ma150_ma200"]
            and checks["ma150_gt_ma200"]
            and checks["ma200_trending_up"]
            and checks["ma50_gt_ma150_ma200"]
            and checks["above_52w_low_30pct"]
        )

        status = None
        if core_trend_ok and checks["price_gt_ma50"] and checks["within_52w_high_20pct"]:
            status = "Pass"
        elif (
            core_trend_ok
            and (-5.0 <= dist_from_ma50_pct <= 4.0)
            and (-25.0 <= dist_from_high_pct <= -4.0)
            and checks["risk_within_8pct"]
        ):
            status = "Pullback"

        if status is None:
            continue

        results.append({
            "symbol": sym,
            "close": round(close, 2),
            "ma50": round(ma50, 2),
            "ma150": round(ma150, 2),
            "ma200": round(ma200, 2),
            "high_52w": round(high_52w, 2),
            "low_52w": round(low_52w, 2),
            "stop_loss": round(stop_loss, 2),
            "stop_loss_type": stop_loss_type,
            "risk_pct": round(risk_pct, 2),
            "dist_from_high_pct": round(dist_from_high_pct, 2),
            "above_low_pct": round(above_low_pct, 2),
            "dist_from_ma50_pct": round(dist_from_ma50_pct, 2),
            "avg_vol_50d": int(round(avg_vol_50)),
            "status": status,
            "checks": checks,
        })

    # 排序：Pullback 排前面（按風險 % 由低至高），其次 Pass（按最貼近 52 週高位）
    results.sort(
        key=lambda x: (
            0 if x["status"] == "Pullback" else 1,
            x["risk_pct"] if x["status"] == "Pullback" else -x["dist_from_high_pct"],
        )
    )

    if failed_days > 10:
        errors.append(f"警告：有 {failed_days} 個工作日抓取失敗（可能是假期或代理限流）。")

    os.makedirs("data", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "source": "polygon_proxy_grouped_eod",
            "results": results,
            "errors": errors,
        }, f, ensure_ascii=False, indent=2)

    print(
        f"Done. Found {len(results)} stocks "
        f"({sum(1 for x in results if x['status'] == 'Pass')} Pass, "
        f"{sum(1 for x in results if x['status'] == 'Pullback')} Pullback)."
    )


if __name__ == "__main__":
    main()
