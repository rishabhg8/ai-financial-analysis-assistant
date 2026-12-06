"""Free, zero-API-key multi-source market data service with TTL caching.

Combines:
1. Yahoo Finance v8 Chart API (fast live quote, 52W range, 1M/3M/1Y price returns)
2. yfinance (fundamentals, ratios, analyst consensus, top 3 news headlines)
3. Yahoo Finance v1 Search API (company name -> NSE/BSE/Global ticker resolver)
"""

from concurrent.futures import ThreadPoolExecutor
import json
import time
from typing import Any

import httpx
import yfinance as yf

CACHE_TTL_SECONDS = 300  # 5-minute TTL cache
_HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
_SNAPSHOT_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def _fmt_num(val: Any, suffix: str = "") -> str | None:
    if val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return str(val)
    abs_n = abs(num)
    if abs_n >= 1e12:
        return f"{num / 1e12:.2f}T{suffix}"
    if abs_n >= 1e9:
        return f"{num / 1e9:.2f}B{suffix}"
    if abs_n >= 1e6:
        return f"{num / 1e6:.2f}M{suffix}"
    return f"{num:.2f}{suffix}"


def _fmt_pct(val: Any) -> str | None:
    if val is None:
        return None
    try:
        return f"{float(val) * 100:.2f}%"
    except (TypeError, ValueError):
        return None


def _pct_change(current: float | None, past: float | None) -> str | None:
    if current is None or past is None or past == 0:
        return None
    return f"{((current - past) / past) * 100:+.2f}%"


def fetch_yahoo_chart(symbol: str) -> dict[str, Any]:
    """Fetch live price, 52W range, and 1M/3M/1Y returns via Yahoo Finance v8 Chart API."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    resp = httpx.get(url, params={"range": "1y", "interval": "1wk"}, headers=_HTTP_HEADERS, timeout=10.0)
    resp.raise_for_status()
    payload = resp.json()
    results = (payload.get("chart") or {}).get("result") or []
    if not results:
        return {}

    result = results[0]
    meta = result.get("meta") or {}
    closes = [
        c
        for c in (((result.get("indicators") or {}).get("quote") or [{}])[0].get("close") or [])
        if c is not None
    ]

    price = meta.get("regularMarketPrice")
    prev_close = meta.get("chartPreviousClose") or meta.get("previousClose")
    ret_1m = _pct_change(price, closes[-5]) if len(closes) >= 5 else None
    ret_3m = _pct_change(price, closes[-13]) if len(closes) >= 13 else None
    ret_1y = _pct_change(price, closes[0]) if len(closes) >= 2 else None

    return {
        "ticker": symbol,
        "name": meta.get("shortName") or meta.get("longName"),
        "currency": meta.get("currency"),
        "exchange": meta.get("fullExchangeName") or meta.get("exchangeName"),
        "price": round(float(price), 2) if price is not None else None,
        "day_high": round(float(meta["regularMarketDayHigh"]), 2) if meta.get("regularMarketDayHigh") else None,
        "day_low": round(float(meta["regularMarketDayLow"]), 2) if meta.get("regularMarketDayLow") else None,
        "52w_low": round(float(meta["fiftyTwoWeekLow"]), 2) if meta.get("fiftyTwoWeekLow") else None,
        "52w_high": round(float(meta["fiftyTwoWeekHigh"]), 2) if meta.get("fiftyTwoWeekHigh") else None,
        "volume": _fmt_num(meta.get("regularMarketVolume")),
        "return_1m": ret_1m,
        "return_3m": ret_3m,
        "return_1y": ret_1y,
        "prev_close": round(float(prev_close), 2) if prev_close is not None else None,
    }


def fetch_yfinance_fundamentals(symbol: str) -> dict[str, Any]:
    """Fetch valuation ratios, growth metrics, analyst targets, and top 3 news via yfinance."""
    t = yf.Ticker(symbol)
    info = t.info or {}
    if not info or (info.get("regularMarketPrice") is None and info.get("currentPrice") is None):
        return {}

    headlines: list[dict[str, str]] = []
    for item in (t.news or [])[:3]:
        content = item.get("content") if isinstance(item.get("content"), dict) else item
        title = (content.get("title") or "").strip()
        pub = ""
        if isinstance(content.get("provider"), dict):
            pub = content["provider"].get("displayName", "")
        elif isinstance(content.get("publisher"), str):
            pub = content["publisher"]
        if title:
            headlines.append({"title": title[:140], "source": pub[:40]})

    return {
        "ticker": symbol,
        "name": info.get("shortName") or info.get("longName"),
        "currency": info.get("currency"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "price": info.get("currentPrice") or info.get("regularMarketPrice"),
        "52w_low": info.get("fiftyTwoWeekLow"),
        "52w_high": info.get("fiftyTwoWeekHigh"),
        "market_cap": _fmt_num(info.get("marketCap")),
        "pe_trailing": _fmt_num(info.get("trailingPE")),
        "pe_forward": _fmt_num(info.get("forwardPE")),
        "eps_trailing": _fmt_num(info.get("trailingEps")),
        "price_to_book": _fmt_num(info.get("priceToBook")),
        "revenue_ttm": _fmt_num(info.get("totalRevenue")),
        "revenue_growth_yoy": _fmt_pct(info.get("revenueGrowth")),
        "earnings_growth_yoy": _fmt_pct(info.get("earningsGrowth")),
        "profit_margin": _fmt_pct(info.get("profitMargins")),
        "operating_margin": _fmt_pct(info.get("operatingMargins")),
        "roe": _fmt_pct(info.get("returnOnEquity")),
        "debt_to_equity": _fmt_num(info.get("debtToEquity")),
        "dividend_yield": _fmt_pct(info.get("dividendYield")),
        "analyst_rating": info.get("recommendationKey"),
        "analyst_count": info.get("numberOfAnalystOpinions"),
        "target_mean_price": info.get("targetMeanPrice"),
        "recent_news": headlines,
    }


def get_stock_snapshot_dict(ticker: str) -> dict[str, Any]:
    """Fetch a fused, cached market snapshot from Yahoo v8 Chart + yfinance."""
    symbol = (ticker or "").strip().upper()
    if not symbol:
        return {"error": "Empty ticker symbol"}

    now = time.monotonic()
    cached = _SNAPSHOT_CACHE.get(symbol)
    if cached and (now - cached[0]) < CACHE_TTL_SECONDS:
        return cached[1]

    sources: list[str] = []
    merged: dict[str, Any] = {"ticker": symbol}

    # Fetch chart (fast, resilient) and fundamentals (rich ratios) in parallel
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_chart = pool.submit(fetch_yahoo_chart, symbol)
        f_fund = pool.submit(fetch_yfinance_fundamentals, symbol)

        try:
            chart_data = f_chart.result()
            if chart_data and chart_data.get("price") is not None:
                merged.update({k: v for k, v in chart_data.items() if v is not None})
                sources.append("yahoo_v8_chart")
        except Exception:
            pass

        try:
            fund_data = f_fund.result()
            if fund_data:
                merged.update({k: v for k, v in fund_data.items() if v is not None and v != []})
                sources.append("yfinance")
        except Exception:
            pass

    if not sources or merged.get("price") is None:
        return {"ticker": symbol, "error": f"No market data found for ticker '{symbol}'."}

    merged["data_sources"] = sources
    _SNAPSHOT_CACHE[symbol] = (now, merged)
    return merged


def search_tickers_list(query: str, limit: int = 5) -> list[dict[str, str]]:
    """Resolve a company name or partial symbol into exchange tickers (NSE, BSE, US, Global)."""
    q = (query or "").strip()
    if not q:
        return []
    try:
        resp = httpx.get(
            "https://query2.finance.yahoo.com/v1/finance/search",
            params={"q": q, "quotesCount": max(1, min(limit, 10)), "newsCount": 0},
            headers=_HTTP_HEADERS,
            timeout=10.0,
        )
        resp.raise_for_status()
        quotes = resp.json().get("quotes") or []
        return [
            {
                "symbol": str(item.get("symbol", "")),
                "name": str(item.get("shortname") or item.get("longname") or ""),
                "exchange": str(item.get("exchDisp") or item.get("exchange") or ""),
                "type": str(item.get("quoteType") or ""),
            }
            for item in quotes
            if item.get("symbol")
        ]
    except Exception:
        return []


def compare_stocks_dict(tickers: list[str]) -> list[dict[str, Any]]:
    """Fetch up to 6 stock snapshots in parallel."""
    clean = [t.strip().upper() for t in tickers if t and t.strip()][:6]
    if not clean:
        return []
    with ThreadPoolExecutor(max_workers=min(5, len(clean))) as pool:
        return list(pool.map(get_stock_snapshot_dict, clean))


# ---------------- JSON String Tool Wrappers (for Agno & MCP) ----------------


def get_stock_snapshot(ticker: str) -> str:
    """Fetch compact live price, 1M/3M/1Y returns, fundamentals, analyst consensus, and top 3 news for a ticker."""
    return json.dumps(get_stock_snapshot_dict(ticker), ensure_ascii=False)


def search_ticker(query: str) -> str:
    """Resolve a company name (e.g. 'Reliance', 'Eternal', 'Infosys', 'Nvidia') into exact ticker symbols."""
    return json.dumps(search_tickers_list(query, limit=5), ensure_ascii=False)


def compare_stocks(tickers: list[str]) -> str:
    """Fetch compact side-by-side live snapshots for multiple stock tickers in parallel (up to 6 tickers)."""
    return json.dumps(compare_stocks_dict(tickers), ensure_ascii=False)
