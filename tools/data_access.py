"""
Local data-access tools (JSON datasets under ``data/``).

These were previously defined inline inside the ADK ``sub_agents/*.py`` files.
They are extracted here so the new Pydantic AI pipeline can use them as plain
tools without importing the ADK agent layer. Each function returns a plain
JSON-serialisable dict; docstrings double as the tool schema shown to the LLM.
"""

from __future__ import annotations

import json
import os
from typing import Optional

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def _load(filename: str) -> dict:
    with open(os.path.join(DATA_DIR, filename), "r") as f:
        return json.load(f)


def get_sector_correlations() -> dict:
    """Get sector correlation and performance data keyed by economic condition.

    Returns:
        dict with:
            - economic_conditions: condition -> favored sectors + per-sector scores
            - sector_correlations: pairwise correlations between sectors
            - sector_characteristics: beta, dividend yield, cyclicality per sector
    """
    try:
        return _load("sector_correlations.json")
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def get_stock_universe() -> dict:
    """Get the curated investable universe organised by sector.

    Returns:
        dict with ``sectors`` mapping sector name -> {etf, stocks[]}, where each
        stock has symbol, name, market_cap, style. Also includes the benchmark.
    """
    try:
        return _load("stock_universe.json")
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def get_cached_fundamentals(symbols: Optional[list[str]] = None) -> dict:
    """Get cached fundamental data for stocks (offline, rate-limit-free).

    Use this as the PRIMARY fundamentals source. Only fall back to a live API
    if a needed symbol is absent here.

    Args:
        symbols: optional list of tickers to filter to. If omitted, returns all.

    Returns:
        dict with ``stocks`` (symbol -> metrics: pe_ratio, dividend_yield,
        profit_margin, revenue_growth, return_on_equity, beta, price,
        fifty_day_ma, analyst_target, style) and ``count``.
    """
    try:
        data = _load("cached_fundamentals.json")
        stocks = data.get("stocks", {})
        if symbols:
            stocks = {k: v for k, v in stocks.items() if k in symbols}
        return {"stocks": stocks, "count": len(stocks)}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e), "stocks": {}}


def get_risk_profile_config() -> dict:
    """Get risk-profile allocation rules for portfolio construction.

    Returns:
        dict with ``risk_profiles`` (1-10) giving, per level: allocation
        (stocks/bonds/cash), sector_constraints, max_individual_stock,
        min_positions, target_dividend_yield, max_beta; plus sector
        classification lists (defensive/growth/cyclical).
    """
    try:
        return _load("risk_profiles.json")
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


__all__ = [
    "get_sector_correlations",
    "get_stock_universe",
    "get_cached_fundamentals",
    "get_risk_profile_config",
]
