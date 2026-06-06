"""
Alpha Vantage price fallback.

Thin adapter over the existing ``tools.stock_api.get_historical_prices`` so the
service can fall back to Alpha Vantage when Tiingo is unavailable. AV's free
tier is heavily rate-limited (≈25 calls/day), so this is a last resort.
"""

from __future__ import annotations

from ..types import PriceBar, PriceSeries


def fetch_prices(symbol: str, period: str = "1year") -> PriceSeries:
    """Fetch daily prices via Alpha Vantage (network). Raises on API error."""
    from tools.stock_api import get_historical_prices

    data = get_historical_prices(symbol, period)
    if "error" in data:
        raise RuntimeError(data["error"])
    bars = [
        PriceBar(date=p["date"], open=p.get("open", 0.0), high=p.get("high", 0.0),
                 low=p.get("low", 0.0), close=p.get("close", 0.0),
                 volume=int(p.get("volume", 0) or 0))
        for p in data.get("all_prices", [])
    ]
    bars.sort(key=lambda b: b.date)
    return PriceSeries(symbol=symbol.upper(), bars=bars, source="alphavantage")


__all__ = ["fetch_prices"]
