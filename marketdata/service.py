"""
MarketData service — unified, cached, provider-chained entry point.

The pipeline talks only to this class. It tries providers in priority order,
caches results in DuckDB (TTL + provenance), composes price-derived ratios onto
EDGAR fundamentals, and degrades gracefully (stale cache → legacy 20-stock JSON)
so a run never hard-fails on a flaky/absent source.

  Macro:        FRED (no key)                          → cached
  Fundamentals: SEC EDGAR (no key) → legacy JSON cache  → cached
  Prices:       Tiingo (free key) → Alpha Vantage       → cached
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional

from .cache import MarketDataCache
from .providers import alphavantage, edgar, fred, tiingo
from .types import FundamentalSnapshot, MacroIndicators, PriceSeries

log = logging.getLogger("stocksfolio.marketdata")

_STALE = 10 ** 12  # effectively "any age" for last-resort stale reads


@lru_cache(maxsize=1)
def _sector_map() -> dict[str, str]:
    """symbol → sector from the curated universe (for tagging fundamentals)."""
    try:
        from tools.data_access import get_stock_universe
        uni = get_stock_universe().get("sectors", {})
        return {s["symbol"].upper(): sector
                for sector, blk in uni.items() for s in blk.get("stocks", [])}
    except Exception:  # noqa: BLE001
        return {}


class MarketData:
    def __init__(self, cache: MarketDataCache | None = None):
        self.cache = cache or MarketDataCache()

    # ── macro ────────────────────────────────────────────────────────────
    def get_macro_indicators(self, force: bool = False) -> MacroIndicators:
        series_map = {}
        for concept, sid in fred.SERIES.items():
            s = None if force else self.cache.get_macro(sid)
            if s is None:
                try:
                    s = fred.fetch_series(sid)
                    self.cache.put_macro(s)
                except Exception as e:  # noqa: BLE001
                    log.warning("FRED %s failed (%s); trying stale cache", sid, e)
                    s = self.cache.get_macro(sid, max_age=_STALE)
            if s:
                series_map[concept] = s
        return fred.build_indicators(series_map)

    # ── prices ───────────────────────────────────────────────────────────
    def get_prices(self, symbol: str, start_date: str = "2023-01-01",
                   force: bool = False) -> Optional[PriceSeries]:
        if not force:
            cached = self.cache.get_prices(symbol)
            if cached:
                return cached
        for label, fn in (
            ("tiingo", lambda: tiingo.fetch_prices(symbol, start_date) if tiingo.available() else None),
            ("alphavantage", lambda: alphavantage.fetch_prices(symbol)),
        ):
            try:
                s = fn()
                if s and s.bars:
                    self.cache.put_prices(s)
                    return s
            except Exception as e:  # noqa: BLE001
                log.warning("price provider %s failed for %s: %s", label, symbol, e)
        return self.cache.get_prices(symbol, max_age=_STALE)  # last-resort stale

    # ── fundamentals ──────────────────────────────────────────────────────
    def get_fundamentals(self, symbol: str, force: bool = False) -> Optional[FundamentalSnapshot]:
        snap = None if force else self.cache.get_fundamentals(symbol)
        if snap is None:
            try:
                snap = edgar.get_fundamentals(symbol)
            except Exception as e:  # noqa: BLE001
                log.warning("EDGAR failed for %s: %s", symbol, e)
                snap = None
            if snap is None:
                snap = self._from_legacy_cache(symbol)
            if snap:
                if not snap.sector:
                    snap.sector = _sector_map().get(symbol.upper(), "")
                self.cache.put_fundamentals(snap)
        return snap

    def get_stock_snapshot(self, symbol: str,
                          spy: PriceSeries | None = None) -> Optional[FundamentalSnapshot]:
        """Fundamentals enriched with price-derived ratios (P/E, yield, mkt cap, beta)."""
        snap = self.get_fundamentals(symbol)
        if not snap:
            return None
        prices = self.get_prices(symbol)
        if prices and prices.closes:
            self._compose_price_ratios(snap, prices, spy)
        return snap

    # ── helpers ───────────────────────────────────────────────────────────
    @staticmethod
    def _compose_price_ratios(snap: FundamentalSnapshot, prices: PriceSeries,
                              spy: PriceSeries | None) -> None:
        price = prices.closes[-1]
        snap.price = round(price, 2)
        if snap.eps:
            snap.pe_ratio = round(price / snap.eps, 2) if snap.eps else None
        if snap.dividends_per_share is not None and price:
            snap.dividend_yield = round(snap.dividends_per_share / price * 100, 2)
        if snap.shares_outstanding:
            snap.market_cap = round(price * snap.shares_outstanding, 0)
        if spy and spy.daily_returns and prices.daily_returns:
            try:
                from tools.calculations import calculate_beta
                b = calculate_beta(prices.daily_returns, spy.daily_returns)
                if "beta" in b:
                    snap.beta = b["beta"]
            except Exception:  # noqa: BLE001
                pass

    def _from_legacy_cache(self, symbol: str) -> Optional[FundamentalSnapshot]:
        """Fallback to the legacy 20-stock cached_fundamentals.json."""
        try:
            from tools.data_access import get_cached_fundamentals
            stocks = get_cached_fundamentals([symbol]).get("stocks", {})
            d = stocks.get(symbol) or stocks.get(symbol.upper())
            if not d:
                return None
            return FundamentalSnapshot(
                symbol=symbol.upper(), name=d.get("name", ""), sector=d.get("sector", ""),
                source="legacy_cache", revenue_growth=d.get("revenue_growth"),
                profit_margin=d.get("profit_margin"), return_on_equity=d.get("return_on_equity"),
                price=d.get("price"), pe_ratio=d.get("pe_ratio"),
                dividend_yield=d.get("dividend_yield"), beta=d.get("beta"),
            )
        except Exception:  # noqa: BLE001
            return None


__all__ = ["MarketData"]
