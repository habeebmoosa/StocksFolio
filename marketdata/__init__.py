"""
StocksFolio — market data layer.

Real, reliable, *cached* market data under a free/local constraint. Replaces
the rate-limited Alpha Vantage path + 20-stock offline cache.

Sources (priority, free):
- Fundamentals: SEC EDGAR companyfacts (no key) — real audited financials.
- Macro: FRED via the no-key ``fredgraph.csv`` endpoint.
- Prices: Tiingo EOD (free key) → Alpha Vantage (fallback).

Everything is cached locally in DuckDB with TTL + provenance.

Public entry point:
    from marketdata import MarketData
    md = MarketData()
    md.get_macro_indicators(); md.get_fundamentals("AAPL"); md.get_prices("AAPL")
"""

from .types import FundamentalSnapshot, MacroIndicators, MacroSeries, PriceBar, PriceSeries

__all__ = [
    "MarketData",
    "PriceBar", "PriceSeries", "FundamentalSnapshot", "MacroSeries", "MacroIndicators",
]


def __getattr__(name):
    # Lazy import so submodules load during incremental build / without all providers.
    if name == "MarketData":
        from .service import MarketData
        return MarketData
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
