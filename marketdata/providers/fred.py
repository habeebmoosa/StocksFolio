"""
FRED macro provider (no API key).

Uses the public ``fredgraph.csv`` endpoint — no key required — for the core
macro series, then derives a 0-100 market-outlook score (reusing the existing
deterministic scorer in ``tools.macro_data``). Replaces the rate-limited
Alpha Vantage economic endpoints.
"""

from __future__ import annotations

from typing import Optional

from .. import http
from ..types import MacroIndicators, MacroSeries

FREDGRAPH_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"

# Macro concept -> FRED series id
SERIES = {
    "gdp": "GDPC1",              # Real GDP (quarterly, billions chained $)
    "inflation": "CPIAUCSL",    # CPI-U (monthly index)
    "unemployment": "UNRATE",   # Unemployment rate (monthly %)
    "interest_rate": "FEDFUNDS",  # Effective federal funds rate (monthly %)
    "consumer_sentiment": "UMCSENT",  # U. Michigan consumer sentiment (monthly)
}


def fetch_series(series_id: str) -> MacroSeries:
    """Fetch one FRED series as a MacroSeries (network)."""
    text = http.get_text(FREDGRAPH_CSV, params={"id": series_id})
    obs: list[tuple[str, float]] = []
    for line in text.splitlines()[1:]:  # skip header
        parts = line.split(",")
        if len(parts) < 2:
            continue
        date, raw = parts[0].strip(), parts[1].strip()
        if raw in ("", "."):  # FRED uses '.' for missing
            continue
        try:
            obs.append((date, float(raw)))
        except ValueError:
            continue
    return MacroSeries(series_id=series_id, observations=obs, source="FRED")


def _pct_change(series: Optional[MacroSeries], periods_back: int) -> Optional[float]:
    if not series or len(series.observations) <= periods_back:
        return None
    cur = series.observations[-1][1]
    prev = series.observations[-1 - periods_back][1]
    return round((cur - prev) / prev * 100, 2) if prev else None


def build_indicators(series_map: dict[str, MacroSeries]) -> MacroIndicators:
    """Pure: derive the indicator bundle + outlook score from fetched series."""
    gdp = series_map.get("gdp")
    inflation = series_map.get("inflation")
    unemployment = series_map.get("unemployment")
    rate = series_map.get("interest_rate")
    sentiment = series_map.get("consumer_sentiment")

    gdp_growth = _pct_change(gdp, 4)        # YoY for quarterly series
    inflation_yoy = _pct_change(inflation, 12)  # YoY for monthly CPI

    ind = MacroIndicators(
        gdp_growth=gdp_growth,
        inflation=inflation_yoy,
        unemployment=unemployment.latest if unemployment else None,
        interest_rate=rate.latest if rate else None,
        consumer_sentiment=sentiment.latest if sentiment else None,
        as_of={k: v.latest_date for k, v in series_map.items() if v},
        source="FRED",
    )

    # Reuse the deterministic 0-100 outlook scorer (shape it expects).
    try:
        from tools.macro_data import calculate_market_outlook_score
        shaped = {}
        if ind.gdp_growth is not None:
            shaped["gdp"] = {"growth_rate": ind.gdp_growth}
        if ind.inflation is not None:
            shaped["inflation"] = {"rate": ind.inflation}
        if ind.unemployment is not None:
            shaped["unemployment"] = {"rate": ind.unemployment}
        if ind.interest_rate is not None:
            shaped["interest_rate"] = {"rate": ind.interest_rate, "trend": "stable"}
        if ind.consumer_sentiment is not None:
            shaped["consumer_sentiment"] = {"value": ind.consumer_sentiment}
        ind.market_outlook = calculate_market_outlook_score(shaped)
    except Exception:  # noqa: BLE001
        ind.market_outlook = {}

    return ind


def get_indicators() -> MacroIndicators:
    """Convenience: fetch all series and build the bundle (network, no cache)."""
    series_map = {concept: fetch_series(sid) for concept, sid in SERIES.items()}
    return build_indicators(series_map)


__all__ = ["fetch_series", "build_indicators", "get_indicators", "SERIES"]
