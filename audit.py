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
MIN_VOL_SMA50 = 25_000
MIN_DOLLAR_VOL_SMA50 = 5_000_000
LOOKBACK_DAYS = 400  # 覆蓋超過 260 個交易日
MAX_WORKERS = 6

# 排除明顯 ETF / 基金等常見代號只作粗濾（Grouped EOD 唔含完整 industry/market_cap）
EXCLUDED_TICKERS = {"SPY", "QQQ", "IWM", "DIA", "TQQQ", "SQQQ", "SOXL", "SOXS", "UVXY", "VXX"}


def fetch_grouped_day(date_str: str):
    url = f"{PROXY}/v2/aggs/grouped/locale/us/market/stocks/{date_str}"
    params = {"adjusted": "true", "include_otc": "false"}
    try:
        r = requests.get(url, headers=HEADERS, params=params, timeout=30)
        if r.status_code != 200:
            return date_str, None, f"HTTP {r.status_code}"
        data = r.json()
        results = data.get("results") or []
        return date_str, results, None
    except Exception as e:
        return date_str, None, str(e)


def is_common_ticker(sym: str) -> bool:
    if not sym or len(sym) > 5:
        return False
    if "." in sym or "-" in sym or "+" in sym or "^" in sym:
        return False
    return sym.isalpha()


def calc_spy_market_regime(spy_df: pd.DataFrame) -> dict:
    """計算 SPY 過去 20 個交易日嘅 Distribution Days"""
    if spy_df is None or len(spy_df) < 60:
        return {"dist_days_20d": 0, "status": "UNKNOWN", "message": "SPY 數據不足"}

    s = spy_df.sort_values("date").reset_index(drop=True)
    s["prev_close"] = s["close"].shift(1)
    s["prev_vol"] = s["volume"].shift(1)
    s["vol_sma50"] = s["volume"].rolling(50).mean()
    s["ret_pct"] = (s["close"] / s["prev_close"] - 1.0) * 100.0

    # 出貨日：跌幅 >= 0.2%，而且成交量高過前一日及 50 日均量
    s["is_dist"] = (
        (s["ret_pct"] <= -0.2)
        & (s["volume"] > s["prev_vol"])
        & (s["volume"] > s["vol_sma50"])
    )
    last20 = s.iloc[-20:]
    dist_days = int(last20["is_dist"].sum())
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
    """獨立掃描 Power Play（標漲形態）：近 43 日曾升 >= 100%，之後整理 10-30 日、最大回調 <= 25%"""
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
    h_win = h[-win:]
    l_win = l[-win:]
    c_win = c[-win:]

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

    # 整理期內止蝕參考（整理區低位下方 0.5%）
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
    c = g["close"]
    h = g["high"]
    l = g["low"]
    v = g["volume"]
    o = g["open"]

    close_now = float(c.iloc[-1])

    # Layer 1: 流動性與股價
    vol_sma50 = v.rolling(50).mean()
    vol_sma50_now = float(vol_sma50.iloc[-1])
    dollar_vol_50 = float((c * v).rolling(50).mean().iloc[-1])
    if close_now < MIN_PRICE or vol_sma50_now < MIN_VOL_SMA50 or dollar_vol_50 < MIN_DOLLAR_VOL_SMA50:
        return None

    # Layer 2: Stage 2 趨勢模板 + 自建 RS Rating
    sma50 = c.rolling(50).mean()
    sma150 = c.rolling(150).mean()
    sma200 = c.rolling(200).mean()
    sma50_now = float(sma50.iloc[-1])
    sma150_now = float(sma150.iloc[-1])
    sma200_now = float(sma200.iloc[-1])

    high_252 = float(h.rolling(252).max().iloc[-1])
    low_252 = float(l.rolling(252).min().iloc[-1])
    if high_252 <= 0 or low_252 <= 0:
        return None

    stage2_ok = (
        close_now > sma50_now > sma150_now > sma200_now
        and sma200_now > float(sma200.iloc[-22])
        and (close_now - low_252) / low_252 >= 0.30
        and (high_252 - close_now) / high_252 <= 0.25
        and rs_rank >= 85.0
    )
    if not stage2_ok:
        return None

    # RS Line 趨勢向上（vs SPY）
    aligned_spy = spy_close_series.reindex(g.index).ffill()
    if aligned_spy.isna().iloc[-1]:
        return None
    rs_line = c / aligned_spy
    rs_line_sma50 = rs_line.rolling(50).mean()
    if float(rs_line.iloc[-1]) <= float(rs_line_sma50.iloc[-1]):
        return None
    rs_line_near_high = float(rs_line.iloc[-1]) >= float(rs_line.iloc[-20:].max()) * 0.98

    # Layer 3: C1 最大回撤 + VCP 波幅收斂 + 最佳 Tight Box 掃描（排除今日突破燭）
    roll_max_126 = h.iloc[-126:].cummax()
    max_dd_126 = float(((roll_max_126 - l.iloc[-126:]) / roll_max_126).max())
    if max_dd_126 > 0.50:
        return None

    low_60_10 = float(l.iloc[-60:-10].min())
    low_10 = float(l.iloc[-10:].min())
    range_60 = (float(h.iloc[-60:-10].max()) - low_60_10) / low_60_10 if low_60_10 > 0 else 999
    range_10 = (float(h.iloc[-10:].max()) - low_10) / low_10 if low_10 > 0 else 999
    vcp_contracting = bool(range_10 < range_60)

    best_box = None
    for n in (3, 5, 7, 10):
        box_h = h.iloc[-n - 1 : -1]
        box_l = l.iloc[-n - 1 : -1]
        pivot = float(np.percentile(box_h, 90))
        box_low = float(box_l.min())
        if box_low <= 0:
            continue
        width = (pivot - box_low) / box_low
        if width <= 0.10:
            if best_box is None or width < best_box["width"]:
                best_box = {"n": n, "pivot": pivot, "box_low": box_low, "width": width}

    if best_box is None:
        return None

    pivot = best_box["pivot"]
    box_low = best_box["box_low"]
    ext_pct = (close_now - pivot) / pivot
    if ext_pct > 0.05 or ext_pct < -0.03:
        return None

    # Layer 4: 成交量 3 階段
    vol_ma5_prev = float(v.iloc[-6:-1].mean())
    dryup_ratio = vol_ma5_prev / vol_sma50_now

    recent = g.iloc[-11:-1]
    recent_vsma = vol_sma50.iloc[-11:-1]
    dist_in_box = int(((recent["close"] < recent["open"]) & (recent["volume"] > recent_vsma * 1.5)).sum())

    vol_ratio_today = float(v.iloc[-1]) / vol_sma50_now
    vol_vs_prev = float(v.iloc[-1]) / max(float(v.iloc[-2]), 1.0)
    hvb = bool((vol_ratio_today >= 1.3) and (vol_vs_prev >= 1.2))
    vol_confirm = "HVB" if hvb else "Pending/Normal"

    # Layer 5: 結構止蝕與 8% 門規
    stop_price = box_low * 0.995
    risk_pct = (close_now - stop_price) / close_now
    if risk_pct <= 0 or risk_pct > 0.08:
        return None

    prev_low = float(l.iloc[-2])
    prev_low_risk_pct = (close_now - prev_low) / close_now * 100.0

    dist_52h = (high_252 - close_now) / high_252
    setup_type = "PP" if dist_52h <= 0.15 else "PPP"

    if 0.0 <= ext_pct <= 0.03:
        status = "READY"
        list_type = "READY_BREAKOUT"
    elif ext_pct > 0.03:
        status = "CAUTION_EXT"
        list_type = "READY_BREAKOUT"
    else:
        status = "PRE_ALERT"
        list_type = "PRE_BREAKOUT_WATCH"

    # 評分（越高分越優先睇圖）
    score = 0
    if best_box["width"] <= 0.05:
        score += 25
    if dist_52h <= 0.10:
        score += 15
    if sma200_now > float(sma200.iloc[-85]):
        score += 10
    if dryup_ratio <= 0.70:
        score += 20
    if dist_in_box == 0:
        score += 15
    if hvb and status == "READY":
        score += 15
    if vcp_contracting:
        score += 5
    if rs_line_near_high:
        score += 5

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
        "prev_low_risk_pct": round(prev_low_risk_pct, 2),
        "dryup_ratio": round(dryup_ratio, 2),
        "vol_ratio_today": round(vol_ratio_today, 2),
        "vol_confirm": vol_confirm,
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
    if not API_KEY:
        errors.append("缺少 POLYGON_PROXY_KEY 環境變數，請檢查 GitHub Secrets 設定。")
        os.makedirs("data", exist_ok=True)
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump({
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "source": "polygon_proxy_jlaw_v2",
                "market_regime": {"status": "UNKNOWN", "dist_days_20d": 0, "message": "無 API Key"},
                "ready_breakout": [],
                "pre_breakout_watch": [],
                "power_play_scan": [],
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
                if sym != "SPY" and not is_common_ticker(sym):
                    continue
                o, c, h, l, v = row.get("o"), row.get("c"), row.get("h"), row.get("l"), row.get("v")
                if None in (o, c, h, l, v):
                    continue
                daily_records.append((sym, date_str, float(o), float(h), float(l), float(c), float(v)))

    if not daily_records:
        errors.append(f"無法從 Polygon Proxy 取得數據（失敗天數：{failed_days}）。")
        os.makedirs("data", exist_ok=True)
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump({
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "source": "polygon_proxy_jlaw_v2",
                "market_regime": {"status": "UNKNOWN", "dist_days_20d": 0, "message": "無數據"},
                "ready_breakout": [],
                "pre_breakout_watch": [],
                "power_play_scan": [],
                "results": [],
                "errors": errors,
            }, f, ensure_ascii=False, indent=2)
        return

    df = pd.DataFrame(daily_records, columns=["symbol", "date", "open", "high", "low", "close", "volume"])
    df.sort_values(["symbol", "date"], inplace=True)

    # 抽 SPY 做 Market Regime 同 RS Line 基準
    spy_df = df[df["symbol"] == "SPY"].copy()
    market_regime = calc_spy_market_regime(spy_df)
    spy_close_series = spy_df.set_index("date")["close"] if not spy_df.empty else pd.Series(dtype=float)

    # Layer 1 粗篩（踢走最新價 < $12 及常見 ETF）
    latest_close = df.groupby("symbol")["close"].last()
    valid_syms = [s for s in latest_close[latest_close >= MIN_PRICE].index if s not in EXCLUDED_TICKERS]
    df = df[df["symbol"].isin(valid_syms)]

    # 預先計算全市場 RS_Raw，用嚟做 Percentile Rank (1–99)
    rs_raw_map = {}
    groups = {}
    for sym, g in df.groupby("symbol", sort=False):
        groups[sym] = g
        if len(g) < 255:
            continue
        closes = g["close"].to_numpy(dtype=float)
        c_now = closes[-1]
        if c_now <= 0:
            continue
        r63 = c_now / closes[-64] - 1.0
        r126 = c_now / closes[-127] - 1.0
        r189 = c_now / closes[-190] - 1.0
        r252 = c_now / closes[-253] - 1.0
        rs_raw_map[sym] = 0.4 * r63 + 0.2 * r126 + 0.2 * r189 + 0.2 * r252

    if rs_raw_map:
        rs_series = pd.Series(rs_raw_map)
        rs_rank_map = (rs_series.rank(pct=True) * 98.0 + 1.0).to_dict()
    else:
        rs_rank_map = {}

    ready_breakout = []
    pre_breakout_watch = []
    power_play_scan = []

    for sym, g in groups.items():
        # 獨立 Power Play 掃描（唔受 8% 止蝕 / VCP Box 誤殺）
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

    # 排序：READY 以 HVB 優先再睇分數；PRE_ALERT 以分數優先；POWER_PLAY 以升幅優先
    ready_breakout.sort(key=lambda x: (0 if x["status"] == "READY" else 1, 0 if x["hvb"] else 1, -x["score"], x["risk_pct"]))
    pre_breakout_watch.sort(key=lambda x: (-x["score"], x["box_width_pct"], x["dryup_ratio"]))
    power_play_scan.sort(key=lambda x: (-x["run_up_pct"], x["risk_pct"]))

    combined_results = ready_breakout + pre_breakout_watch

    if failed_days > 10:
        errors.append(f"警告：有 {failed_days} 個工作日抓取失敗（可能是假期或代理限流）。")

    os.makedirs("data", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "source": "polygon_proxy_jlaw_v2",
            "market_regime": market_regime,
            "ready_breakout": ready_breakout,
            "pre_breakout_watch": pre_breakout_watch,
            "power_play_scan": power_play_scan,
            "results": combined_results,
            "errors": errors,
        }, f, ensure_ascii=False, indent=2)

    print(
        f"Done. READY={len(ready_breakout)}, PRE_ALERT={len(pre_breakout_watch)}, "
        f"POWER_PLAY={len(power_play_scan)}, SPY_DIST={market_regime['dist_days_20d']}"
    )


if __name__ == "__main__":
    main()
