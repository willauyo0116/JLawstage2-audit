import os
import json
import re
from datetime import datetime, timezone
import requests
from bs4 import BeautifulSoup

OUT_PATH = "data/fear_greed.json"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,text/plain,*/*",
    "Referer": "https://edition.cnn.com/",
}


def classify_score(score: float) -> tuple[str, str, str]:
    if score <= 24:
        return "極度恐慌", "市場情緒去到極端悲觀，賣壓通常已經好重。", "留意指數有冇由低位回升，唔好單憑恐慌就當係買點。"
    if score <= 44:
        return "恐慌", "市場偏悲觀，投資者傾向避險多過追價。", "留意會唔會跌入極度恐慌，或者企穩回升返去中性。"
    if score <= 55:
        return "中性", "市場情緒冇明顯方向，唔算恐慌亦唔算貪婪。", "留意指數向邊邊突破，先至有情緒方向。"
    if score <= 75:
        return "貪婪", "市場情緒偏樂觀，追價意慾上升。", "留意升勢有冇過急或開始出現高檔分歧。"
    return "極度貪婪", "市場情緒去到極端樂觀，風險意識下降。", "留意高位派貨訊號，唔好盲目追高。"


def fetch_cnn_fg() -> dict:
    url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        if r.status_code != 200:
            return {"id": "us_market", "title": "大市 (美股) Fear & Greed", "error": f"CNN HTTP {r.status_code}"}
        fg = r.json().get("fear_and_greed", {})
        score = round(float(fg["score"]))
        prev_close = round(float(fg["previous_close"])) if fg.get("previous_close") is not None else None
        prev_week = round(float(fg["previous_1_week"])) if fg.get("previous_1_week") is not None else None
        prev_month = round(float(fg["previous_1_month"])) if fg.get("previous_1_month") is not None else None
        label, view, watch = classify_score(score)
        return {
            "id": "us_market",
            "title": "大市 (美股) Fear & Greed",
            "score": score,
            "label": label,
            "yesterday": {"value": prev_close, "delta": score - prev_close if prev_close is not None else None},
            "last_week": {"value": prev_week, "delta": score - prev_week if prev_week is not None else None},
            "last_month": {"value": prev_month, "delta": score - prev_month if prev_month is not None else None},
            "factors": [],
            "view": view,
            "watch": watch,
            "data_time": str(fg.get("timestamp", "")),
            "source_label": "CNN Fear & Greed Index",
            "source_url": "https://edition.cnn.com/markets/fear-and-greed",
            "error": None,
        }
    except Exception as e:
        return {"id": "us_market", "title": "大市 (美股) Fear & Greed", "error": str(e)}


def fetch_crypto_fg() -> dict:
    url = "https://api.alternative.me/fng/?limit=32"
    try:
        r = requests.get(url, timeout=20)
        if r.status_code != 200:
            return {"id": "crypto", "title": "Crypto Fear & Greed", "error": f"HTTP {r.status_code}"}
        rows = r.json().get("data") or []
        if not rows:
            return {"id": "crypto", "title": "Crypto Fear & Greed", "error": "無數據"}

        def get_val(idx: int):
            if idx < len(rows):
                return int(rows[idx]["value"])
            return None

        score = get_val(0)
        y = get_val(1)
        w = get_val(7)
        m = get_val(30) if len(rows) > 30 else get_val(len(rows) - 1)
        ts = rows[0].get("timestamp")
        data_time = (
            datetime.fromtimestamp(int(ts), tz=timezone.utc).strftime("%d/%m/%Y %H:%M") + "（每日一更）"
            if ts else ""
        )
        label, view, watch = classify_score(score)
        return {
            "id": "crypto",
            "title": "Crypto Fear & Greed",
            "score": score,
            "label": label,
            "yesterday": {"value": y, "delta": score - y if y is not None else None},
            "last_week": {"value": w, "delta": score - w if w is not None else None},
            "last_month": {"value": m, "delta": score - m if m is not None else None},
            "factors": [],
            "view": view,
            "watch": watch,
            "data_time": data_time,
            "source_label": "alternative.me Crypto Fear & Greed Index",
            "source_url": "https://alternative.me/crypto/fear-and-greed-index/",
            "error": None,
        }
    except Exception as e:
        return {"id": "crypto", "title": "Crypto Fear & Greed", "error": str(e)}


def fetch_pokemon_fg() -> dict:
    url = "https://tcgcharts.com/charts/fear-and-greed-index"
    sentiment = r"(?:Extreme Fear|Fear|Neutral|Greed|Extreme Greed)"
    try:
        r = requests.get(url, headers={"User-Agent": HEADERS["User-Agent"]}, timeout=30)
        if r.status_code != 200:
            return {"id": "pokemon_tcg", "title": "Pokémon Card Fear & Greed", "error": f"TCGCharts HTTP {r.status_code}"}

        text = BeautifulSoup(r.text, "html.parser").get_text(" ", strip=True)

        m_now = re.search(rf"{sentiment}\s*[·•-]\s*(\d+)", text)
        if not m_now:
            return {
                "id": "pokemon_tcg",
                "title": "Pokémon Card Fear & Greed",
                "error": "找不到當前分數（網頁可能改版或由前端 JS 渲染）",
            }
        score = int(m_now.group(1))

        def grab_int(pattern: str):
            m = re.search(pattern, text)
            return int(m.group(1)) if m else None

        y = grab_int(rf"Yesterday\s+{sentiment}:\s*(\d+)")
        w = grab_int(rf"Last Week\s+{sentiment}:\s*(\d+)")
        m = grab_int(rf"Last Month\s+{sentiment}:\s*(\d+)")

        label, view, watch = classify_score(score)
        return {
            "id": "pokemon_tcg",
            "title": "Pokémon Card Fear & Greed",
            "score": score,
            "label": label,
            "yesterday": {"value": y, "delta": score - y if y is not None else None} if y is not None else None,
            "last_week": {"value": w, "delta": score - w if w is not None else None} if w is not None else None,
            "last_month": {"value": m, "delta": score - m if m is not None else None} if m is not None else None,
            "factors": [],
            "view": view,
            "watch": watch,
            "data_time": datetime.now(timezone.utc).strftime("%d/%m/%Y（每日一更）"),
            "source_label": "TCGCharts Pokémon TCG Fear & Greed Index",
            "source_url": url,
            "error": None,
        }
    except Exception as e:
        return {"id": "pokemon_tcg", "title": "Pokémon Card Fear & Greed", "error": str(e)}


def main():
    fetched_at = datetime.now(timezone.utc).strftime("%d/%m/%Y %H:%M UTC")
    items = [fetch_cnn_fg(), fetch_crypto_fg(), fetch_pokemon_fg()]
    os.makedirs("data", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "fetched_at": fetched_at,
                "items": items,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Done. Wrote {len(items)} fear & greed items to {OUT_PATH}.")


if __name__ == "__main__":
    main()
