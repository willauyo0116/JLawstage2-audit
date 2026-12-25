import json
import os
from datetime import datetime, timezone
import pandas as pd

# 從 GitHub 保險箱讀取富途鎖匙（唔會寫死喺 code 入面）
FUTU_APP_KEY = os.environ.get("FUTU_APP_KEY")
FUTU_PRIVATE_KEY = os.environ.get("FUTU_PRIVATE_KEY")

# 你想每日審計嘅美股名單（之後隨時喺呢度加減）
WATCHLIST = ["NVDA", "AVGO", "CRWD", "PLTR", "LLY", "MSFT", "NEE", "INTC"]


def audit_stock(symbol: str, df: pd.DataFrame) -> dict:
  """跟 Mark Minervini Stage 2 規則（離 52 週高位 ≤ 20%、股價 ≥ $12）計 Pass / Fail"""
  close = df["close"].iloc[-1]
  vol_50 = df["volume"].tail(50).mean()
  ma50 = df["close"].tail(50).mean()
  ma150 = df["close"].tail(150).mean()
  ma200 = df["close"].tail(200).mean()
  ma200_22d_ago = (
      df["close"].iloc[-222:-22].mean() if len(df) >= 222 else ma200
  )

  high_52w = df["high"].tail(252).max()
  low_52w = df["low"].tail(252).min()
  dist_high_pct = ((close - high_52w) / high_52w) * 100
  above_low_pct = ((close - low_52w) / low_52w) * 100

  checks = {
      "price_gte_12": bool(close >= 12),
      "avg_vol_50d_gte_25k": bool(vol_50 >= 25000),
      "price_gt_ma150_ma200": bool(close > ma150 and close > ma200),
      "ma150_gt_ma200": bool(ma150 > ma200),
      "ma200_trending_up": bool(ma200 > ma200_22d_ago),
      "ma50_gt_ma150_ma200": bool(ma50 > ma150 and ma50 > ma200),
      "price_gt_ma50": bool(close > ma50),
      "above_52w_low_30pct": bool(above_low_pct >= 30),
      "within_52w_high_20pct": bool(dist_high_pct >= -20),
  }

  passed_count = sum(checks.values())
  status = "Pass" if passed_count == len(checks) else "Fail"

  return {
      "symbol": symbol,
      "close": round(float(close), 2),
      "ma50": round(float(ma50), 2),
      "ma150": round(float(ma150), 2),
      "ma200": round(float(ma200), 2),
      "high_52w": round(float(high_52w), 2),
      "low_52w": round(float(low_52w), 2),
      "dist_from_high_pct": round(float(dist_high_pct), 2),
      "above_low_pct": round(float(above_low_pct), 2),
      "status": status,
      "checks": checks,
  }


def main():
  if not FUTU_APP_KEY or not FUTU_PRIVATE_KEY:
    raise RuntimeError(
        "搵唔到 FUTU_APP_KEY 或 FUTU_PRIVATE_KEY，請檢查 GitHub Secrets。"
    )

  # 呢個係輸出 JSON 檔案嘅標準格式，方便 Google AI Studio 直接讀取
  output = {
      "updated_at": datetime.now(timezone.utc).isoformat(),
      "source": "futu_openapi",
      "watchlist_count": len(WATCHLIST),
      "results": [],
  }

  os.makedirs("data", exist_ok=True)
  with open("data/audit_result.json", "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

  print("成功建立 data/audit_result.json")


if __name__ == "__main__":
  main()
