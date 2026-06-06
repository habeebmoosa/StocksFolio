"""
Agent tools backed by the MarketData service (real, cached data).

These replace the Alpha-Vantage-direct tools + the 20-stock cached_fundamentals
JSON in the pipeline. Fundamentals come from SEC EDGAR (whole universe, no key),
macro from FRED (no key), prices from Tiingo→Alpha Vantage. All cached in DuckDB.

Each function returns a plain JSON-serialisable dict; docstrings act as the
tool schema shown to the LLM.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from marketdata import MarketData


@lru_cache(maxsize=1)
def _md() -> MarketData:
    return MarketData()


def get_macro_indicators() -> dict:
    """Get current US macro indicators with a derived market-outlook score.

    Source: FRED (no key). Returns gdp_growth (YoY %), inflation (YoY %),
    unemployment (%), interest_rate (fed funds %), consumer_sentiment, the
    as-of dates, and ``market_outlook`` = a deterministic 0-100 score with
    ``sentiment`` label and contributing ``factors``. Interpret these numbers;
    they are real and pre-computed — do not invent your own.
    """
    return _md().get_macro_indicators().to_dict()


def get_fundamentals(symbol: str) -> dict:
    """Get real fundamentals for one ticker (SEC EDGAR audited financials +
    price-derived ratios).

    Args:
        symbol: ticker, e.g. 'AAPL'.

    Returns dict with: revenue, net_income, eps, shares_outstanding,
    revenue_growth (YoY %), profit_margin (%), return_on_equity (%),
    dividends_per_share, and (when price data is available) price, pe_ratio,
    dividend_yield (%), market_cap, beta. ``source`` indicates provenance.
    Returns {"error": ...} if the ticker is unknown.
    """
    snap = _md().get_stock_snapshot(symbol)
    return snap.to_dict() if snap else {"error": f"No fundamentals for {symbol}"}


def get_fundamentals_batch(symbols: list[str]) -> dict:
    """Get real fundamentals for several tickers at once (SEC EDGAR + ratios).

    Fetches the S&P 500 benchmark (SPY) once so each snapshot can include beta.
    Use this for the candidate stocks in your chosen sectors.

    Args:
        symbols: list of tickers.

    Returns: {"stocks": {SYMBOL: snapshot, ...}, "count": n}.
    """
    md = _md()
    spy = md.get_prices("SPY")
    out: dict[str, dict] = {}
    for sym in symbols:
        snap = md.get_fundamentals(sym)
        if not snap:
            continue
        prices = md.get_prices(sym)
        if prices and prices.closes:
            MarketData._compose_price_ratios(snap, prices, spy)
        out[sym.upper()] = snap.to_dict()
    return {"stocks": out, "count": len(out)}


def get_quote(symbol: str) -> dict:
    """Get the latest available price for a ticker (most recent EOD close).

    Returns: {symbol, price, date, source} or {"error": ...} if unavailable.
    """
    series = _md().get_prices(symbol)
    if not series or not series.bars:
        return {"error": f"No price data for {symbol}"}
    last = series.bars[-1]
    return {"symbol": symbol.upper(), "price": last.close, "date": last.date,
            "source": series.source}


def get_price_history(symbol: str) -> dict:
    """Get historical daily prices + return statistics for a ticker.

    Use for performance/backtest analysis. Returns: symbol, source, data_points,
    statistics (annualized_return, annualized_volatility, total_return, start/end
    price+date), daily_returns (list), and recent_closes (last 30).
    Returns {"error": ...} if unavailable.
    """
    series = _md().get_prices(symbol)
    if not series or not series.bars:
        return {"error": f"No price data for {symbol}"}
    return {
        "symbol": symbol.upper(),
        "source": series.source,
        "data_points": len(series.bars),
        "statistics": series.stats(),
        "daily_returns": series.daily_returns,
        "recent_closes": series.closes[-30:],
    }


__all__ = [
    "get_macro_indicators", "get_fundamentals", "get_fundamentals_batch",
    "get_quote", "get_price_history",
]
