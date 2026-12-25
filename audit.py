from datetime import datetime, timezone
import json
import os
import yfinance as yf

WATCHLIST = ["NVDA", "AVGO", "CRWD", "PLTR", "LLY", "MSFT", "NEE", "INTC"]


def audit_stock(symbol: str) -> dict:
    df = yf.download(symbol, period="18mo", interval="1d", progress=False)
    if df is None or df.empty or len(df) < 200:
        raise RuntimeError(f"唔夠日線資料（rows={0 if df is None else len(df)}）")

    if hasattr(df.columns, "nlevels") and df.columns.nlevels > 1:
        df.columns = df.columns.get_level_values(0)

    close_s = df["Close"].dropna()
    high_s = df["High"].dropna()
    low_s = df["Low"].dropna()
    vol_s = df["Volume"].dropna()

    close = float(close_s.iloc[-1])
    vol_50 = float(vol_s.tail(50).mean())
    ma50 = float(close_s.tail(50).mean())
    ma150 = float(close_s.tail(150).mean())
    ma200 = float(close_s.tail(200).mean())
    ma200_22d_ago = (
        float(close_s.iloc[-222:-22].mean()) if len(close_s) >= 222 else ma200
    )

    high_52w = float(high_s.tail(252).max())
    low_52w = float(low_s.tail(252).min())
    dist_high_pct = ((close - high_52w) / high_52w) * 100
    above_low_pct = ((close - low_52w) / low_52w) * 100

    checks = {
        "price_gte_12": close >= 12,
        "avg_vol_50d_gte_25k": vol_50 >= 25000,
        "price_gt_ma150_ma200": close > ma150 and close > ma200,
        "ma150_gt_ma200": ma150 > ma200,
        "ma200_trending_up": ma200 > ma200_22d_ago,
        "ma50_gt_ma150_ma200": ma50 > ma150 and ma50 > ma200,
        "price_gt_ma50": close > ma50,
        "above_52w_low_30pct": above_low_pct >= 30,
        "within_52w_high_20pct": dist_high_pct >= -20,
    }

    return {
        "symbol": symbol,
        "close": round(close, 2),
        "ma50": round(ma50, 2),
        "ma150": round(ma150, 2),
        "ma200": round(ma200, 2),
        "high_52w": round(high_52w, 2),
        "low_52w": round(low_52w, 2),
        "dist_from_high_pct": round(dist_high_pct, 2),
        "above_low_pct": round(above_low_pct, 2),
        "status": "Pass" if all(checks.values()) else "Fail",
        "checks": checks,
    }


def main():
    results, errors = [], []
    for sym in WATCHLIST:
        try:
            results.append(audit_stock(sym))
        except Exception as exc:
            errors.append({"symbol": sym, "error": str(exc)})

    output = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "source": "yfinance_eod",
        "results": results,
        "errors": errors,
    }

    os.makedirs("data", exist_ok=True)
    with open("data/audit_result.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
