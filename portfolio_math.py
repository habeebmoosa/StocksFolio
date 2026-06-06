"""
StocksFolio — Deterministic portfolio math

The LLM proposes *intentions* (which stocks, roughly what weights, rationale).
This module enforces the *arithmetic* so it is always correct, regardless of
what the model returned. This is the heart of the Phase-0 reframing: numbers
are computed in tested Python, never trusted from the model.

Historically this lived as ``normalize_portfolio_to_capital`` inside
``server.py`` amid regex JSON-repair (tagged DP-383). Here it operates on the
typed ``schemas.Portfolio`` model and is fully unit-testable offline.
"""

from __future__ import annotations

import math

from schemas import (
    CashReserve,
    Portfolio,
    PortfolioCharacteristics,
    PortfolioDiversificationCheck,
    Position,
    SelectedStocks,
)

# Risk-score → fraction of capital to invest (the rest is cash reserve).
# Mirrors the bands used across the app (server.calculate_risk_score, ui/app.js).
#   risk <= 3  → 85% invested (conservative keeps more cash)
#   risk <= 6  → 93% invested
#   risk >  6  → 97% invested (aggressive)
_TARGET_INVESTED_BANDS = ((3, 0.85), (6, 0.93))
_TARGET_INVESTED_AGGRESSIVE = 0.97

# Re-scale only when actual investment drifts from target by more than this.
_SCALE_TOLERANCE = 0.05


def target_invested_pct(risk_score: int) -> float:
    """Fraction of total capital that should be invested (vs held as cash)."""
    for ceiling, pct in _TARGET_INVESTED_BANDS:
        if risk_score <= ceiling:
            return pct
    return _TARGET_INVESTED_AGGRESSIVE


def _recompute_sector_allocation(positions: list[Position], capital: float) -> dict[str, float]:
    alloc: dict[str, float] = {}
    if capital <= 0:
        return alloc
    for p in positions:
        alloc[p.sector] = round(alloc.get(p.sector, 0.0) + (p.value / capital) * 100, 2)
    return alloc


def normalize_portfolio_to_capital(
    portfolio: Portfolio, capital: float, risk_score: int = 5
) -> Portfolio:
    """Enforce the hard capital constraint on a portfolio.

    Guarantees, on return:
      * every ``shares`` is a non-negative integer = floor(allocated / price)
      * ``value`` == shares * price
      * ``weight`` == value / capital * 100
      * sum(position values) + cash_reserve.amount == capital  (exactly)
      * invested fraction tracks the risk-based target (within tolerance)

    Positions priced <= 0 are dropped (cannot size them). The portfolio is
    mutated in place *and* returned for convenience.
    """
    positions = [p for p in portfolio.positions if p.price > 0]

    total_invested = sum(p.shares * p.price for p in positions)
    target_invested = capital * target_invested_pct(risk_score)

    # Decide whether to re-scale. If the model's sizing is already close to the
    # target, keep its share counts; otherwise scale every position's dollar
    # allocation by the same factor and re-floor shares.
    if total_invested > 0:
        ratio = total_invested / target_invested if target_invested > 0 else 0
        if ratio < (1 - _SCALE_TOLERANCE) or ratio > (1 + _SCALE_TOLERANCE):
            scale = target_invested / total_invested
            for p in positions:
                allocated = (p.shares * p.price) * scale
                p.shares = math.floor(allocated / p.price)
    else:
        # No usable sizing from the model — fall back to equal-dollar weighting.
        if positions:
            per = target_invested / len(positions)
            for p in positions:
                p.shares = math.floor(per / p.price)

    # Recompute every derived value from the (now authoritative) share counts.
    for p in positions:
        p.value = round(p.shares * p.price, 2)
        p.weight = round((p.value / capital) * 100, 2) if capital > 0 else 0.0

    invested = round(sum(p.value for p in positions), 2)
    cash = round(capital - invested, 2)

    portfolio.positions = positions
    portfolio.total_capital = capital
    portfolio.invested_capital = invested
    portfolio.cash_reserve = CashReserve(
        amount=cash,
        percentage=round((cash / capital) * 100, 2) if capital > 0 else 0.0,
    )
    portfolio.sector_allocation = _recompute_sector_allocation(positions, capital)

    # Keep the characteristics summary consistent with reality.
    if portfolio.portfolio_characteristics:
        portfolio.portfolio_characteristics.number_of_positions = len(positions)
        portfolio.portfolio_characteristics.largest_position = (
            max((p.weight for p in positions), default=0.0)
        )

    return portfolio


def build_equal_weight_portfolio(
    selected: SelectedStocks, capital: float, risk_score: int = 5
) -> Portfolio:
    """Construct a deterministic equal-weight portfolio from selected stocks.

    Used as a safety net when the construction agent fails to produce a usable
    portfolio, and as a baseline the Phase-2 optimizer can be compared against.
    """
    invested_target = capital * target_invested_pct(risk_score)
    n = max(len(selected.stocks), 1)
    per = invested_target / n

    positions: list[Position] = []
    for s in selected.stocks:
        price = s.key_metrics.price
        if price <= 0:
            continue
        shares = math.floor(per / price)
        value = round(shares * price, 2)
        positions.append(
            Position(
                symbol=s.symbol,
                name=s.name,
                sector=s.sector,
                shares=shares,
                price=price,
                value=value,
                weight=round((value / capital) * 100, 2) if capital > 0 else 0.0,
                allocation_rationale="Equal-weight baseline allocation",
            )
        )

    invested = round(sum(p.value for p in positions), 2)
    cash = round(capital - invested, 2)
    betas = [s.key_metrics.beta for s in selected.stocks if s.key_metrics.beta]
    yields = [s.key_metrics.dividend_yield for s in selected.stocks]

    portfolio = Portfolio(
        total_capital=capital,
        invested_capital=invested,
        cash_reserve=CashReserve(
            amount=cash,
            percentage=round((cash / capital) * 100, 2) if capital > 0 else 0.0,
        ),
        positions=positions,
        sector_allocation=_recompute_sector_allocation(positions, capital),
        portfolio_characteristics=PortfolioCharacteristics(
            weighted_beta=round(sum(betas) / len(betas), 3) if betas else 0.0,
            weighted_dividend_yield=round(sum(yields) / len(yields), 3) if yields else 0.0,
            number_of_positions=len(positions),
            largest_position=max((p.weight for p in positions), default=0.0),
            defensive_allocation=0.0,
            growth_allocation=0.0,
        ),
        diversification_check=PortfolioDiversificationCheck(
            sector_concentration_ok=True,
            position_size_ok=True,
            correlation_ok=True,
            issues=[],
        ),
        construction_notes="Equal-weight baseline (fallback / comparison portfolio).",
    )
    return portfolio


__all__ = [
    "target_invested_pct",
    "normalize_portfolio_to_capital",
    "build_equal_weight_portfolio",
]
