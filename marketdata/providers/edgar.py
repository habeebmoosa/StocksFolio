"""
SEC EDGAR fundamentals provider (no API key).

Real, audited financials for the *entire* universe — the credibility win over
the old 20-stock cached_fundamentals.json. Resolves ticker→CIK via SEC's
company_tickers.json, then parses the XBRL ``companyfacts`` API to extract the
latest annual financials (10-K / FY) and derive margins, YoY revenue growth,
and ROE. Requires a descriptive User-Agent (SEC fair-access policy).

EDGAR does NOT provide market data (price, beta, market cap, P/E, dividend
yield) — those are composed by the service from a price series.
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from typing import Optional

from .. import http
from ..types import FundamentalSnapshot

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"

# Candidate XBRL concepts (EDGAR naming varies across filers/years).
_REVENUE = ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"]
_NET_INCOME = ["NetIncomeLoss"]
_GROSS_PROFIT = ["GrossProfit"]
_EQUITY = ["StockholdersEquity",
           "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]
_EPS = ["EarningsPerShareDiluted", "EarningsPerShareBasic"]
_DPS = ["CommonStockDividendsPerShareDeclared", "CommonStockDividendsPerShareCashPaid"]


@lru_cache(maxsize=1)
def _ticker_map() -> dict[str, str]:
    """Map upper-case ticker → zero-padded 10-digit CIK (cached in-process)."""
    data = http.get_json(TICKERS_URL)
    out: dict[str, str] = {}
    for row in data.values():
        out[str(row["ticker"]).upper()] = f"{int(row['cik_str']):010d}"
    return out


def ticker_to_cik(symbol: str) -> Optional[str]:
    return _ticker_map().get(symbol.upper())


def _concept_entries(facts: dict, name: str, unit: str | None = None) -> list[dict]:
    """Return the unit's entry list for a us-gaap/dei concept (first matching)."""
    for taxonomy in ("us-gaap", "dei"):
        concept = facts.get("facts", {}).get(taxonomy, {}).get(name)
        if not concept:
            continue
        units = concept.get("units", {})
        if unit and unit in units:
            return units[unit]
        if not unit and units:
            return next(iter(units.values()))
    return []


def _annual_values(entries: list[dict], duration: bool) -> list[tuple[str, float]]:
    """Latest-first (fiscal-year-end, value) for annual 10-K/FY periods."""
    out: list[tuple[str, float]] = []
    seen: set[str] = set()
    for e in entries:
        if not str(e.get("form", "")).startswith("10-K"):
            continue
        if e.get("fp") not in (None, "FY"):
            continue
        end, val = e.get("end"), e.get("val")
        if end is None or val is None:
            continue
        if duration:
            start = e.get("start")
            if not start:
                continue
            try:
                days = (date.fromisoformat(end) - date.fromisoformat(start)).days
            except ValueError:
                continue
            if not (330 <= days <= 400):  # full fiscal year only
                continue
        fy = end[:4]
        if fy in seen:
            continue
        seen.add(fy)
        try:
            out.append((end, float(val)))
        except (TypeError, ValueError):
            continue
    out.sort(key=lambda x: x[0], reverse=True)
    return out


def _first(facts: dict, names: list[str], *, duration: bool, unit: str | None = None):
    for n in names:
        vals = _annual_values(_concept_entries(facts, n, unit), duration)
        if vals:
            return vals
    return []


def parse_companyfacts(facts: dict, symbol: str) -> FundamentalSnapshot:
    """Pure: build a FundamentalSnapshot from a companyfacts payload."""
    revenue = _first(facts, _REVENUE, duration=True)
    net_income = _first(facts, _NET_INCOME, duration=True)
    gross = _first(facts, _GROSS_PROFIT, duration=True)
    equity = _first(facts, _EQUITY, duration=False)
    eps = _first(facts, _EPS, duration=True, unit="USD/shares")
    dps = _first(facts, _DPS, duration=True, unit="USD/shares")

    rev = revenue[0][1] if revenue else None
    ni = net_income[0][1] if net_income else None
    eq = equity[0][1] if equity else None

    revenue_growth = None
    if len(revenue) >= 2 and revenue[1][1]:
        revenue_growth = round((revenue[0][1] - revenue[1][1]) / revenue[1][1] * 100, 2)
    profit_margin = round(ni / rev * 100, 2) if (ni is not None and rev) else None
    roe = round(ni / eq * 100, 2) if (ni is not None and eq) else None

    return FundamentalSnapshot(
        symbol=symbol.upper(),
        name=facts.get("entityName", ""),
        source="edgar",
        as_of=revenue[0][0] if revenue else (net_income[0][0] if net_income else ""),
        revenue=rev,
        net_income=ni,
        gross_profit=gross[0][1] if gross else None,
        stockholders_equity=eq,
        eps=eps[0][1] if eps else None,
        dividends_per_share=dps[0][1] if dps else None,
        revenue_growth=revenue_growth,
        profit_margin=profit_margin,
        return_on_equity=roe,
    )


def get_fundamentals(symbol: str) -> Optional[FundamentalSnapshot]:
    """Fetch + parse fundamentals for a ticker (network). None if unknown ticker."""
    cik = ticker_to_cik(symbol)
    if not cik:
        return None
    facts = http.get_json(COMPANYFACTS_URL.format(cik10=cik))
    return parse_companyfacts(facts, symbol)


__all__ = ["ticker_to_cik", "parse_companyfacts", "get_fundamentals"]
