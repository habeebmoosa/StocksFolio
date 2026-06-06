"""
Tiingo EOD price provider (free API key).

Tiingo's free tier gives reliable adjusted end-of-day daily prices for US
equities — the chosen free price source (Stooq is now behind a JS anti-bot
wall and Yahoo/yfinance is rate-limited). Set ``TIINGO_API_KEY`` to enable;
the service falls back to Alpha Vantage when it's absent.

Uses adjusted OHLC (split/dividend adjusted) for correct return/volatility math.
"""

from __future__ import annotations

import os
from typing import Optional

from .. import http
from ..types import PriceBar, PriceSeries

TIINGO_EOD = "https://api.tiingo.com/tiingo/daily/{symbol}/prices"


def api_key() -> Optional[str]:
    return os.getenv("TIINGO_API_KEY")


def available() -> bool:
    return bool(api_key())


def parse_prices(symbol: str, data: list[dict]) -> PriceSeries:
    """Pure: parse Tiingo EOD JSON rows into a PriceSeries (adjusted OHLC)."""
    bars: list[PriceBar] = []
    for row in data:
        close = row.get("adjClose", row.get("close"))
        if close is None:
            continue
        bars.append(PriceBar(
            date=str(row.get("date", ""))[:10],
            open=float(row.get("adjOpen") or row.get("open") or close),
            high=float(row.get("adjHigh") or row.get("high") or close),
            low=float(row.get("adjLow") or row.get("low") or close),
            close=float(close),
            volume=int(row.get("adjVolume") or row.get("volume") or 0),
        ))
    bars.sort(key=lambda b: b.date)
    return PriceSeries(symbol=symbol.upper(), bars=bars, source="tiingo")


def fetch_prices(symbol: str, start_date: str = "2023-01-01") -> PriceSeries:
    """Fetch adjusted EOD prices for a ticker (network). Requires TIINGO_API_KEY."""
    key = api_key()
    if not key:
        raise RuntimeError("TIINGO_API_KEY not set")
    data = http.get_json(
        TIINGO_EOD.format(symbol=symbol.lower()),
        params={"startDate": start_date, "token": key},
        headers={"Content-Type": "application/json"},
    )
    return parse_prices(symbol, data)


__all__ = ["api_key", "available", "parse_prices", "fetch_prices"]
