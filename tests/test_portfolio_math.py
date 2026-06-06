"""Offline unit tests for the deterministic portfolio math (DP-383)."""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from portfolio_math import (  # noqa: E402
    build_equal_weight_portfolio,
    normalize_portfolio_to_capital,
    target_invested_pct,
)
from schemas import (  # noqa: E402
    CashReserve,
    Portfolio,
    PortfolioCharacteristics,
    PortfolioDiversificationCheck,
    Position,
    SelectedStock,
    SelectedStocks,
    StockDiversificationCheck,
    StockKeyMetrics,
    StyleMix,
)


def _position(symbol, price, shares, sector="Technology"):
    return Position(
        symbol=symbol, name=symbol, sector=sector, shares=shares, price=price,
        value=round(shares * price, 2),
        weight=0.0, allocation_rationale="x",
    )


def _portfolio(positions, capital):
    return Portfolio(
        total_capital=capital,
        invested_capital=sum(p.value for p in positions),
        cash_reserve=CashReserve(amount=0, percentage=0),
        positions=positions,
        portfolio_characteristics=PortfolioCharacteristics(
            weighted_beta=1.0, weighted_dividend_yield=1.0,
            number_of_positions=len(positions), largest_position=0,
            defensive_allocation=0, growth_allocation=0,
        ),
        diversification_check=PortfolioDiversificationCheck(
            sector_concentration_ok=True, position_size_ok=True,
            correlation_ok=True, issues=[],
        ),
    )


class TestTargetInvestedPct:
    @pytest.mark.parametrize("risk,expected", [(1, 0.85), (3, 0.85), (4, 0.93),
                                               (6, 0.93), (7, 0.97), (10, 0.97)])
    def test_bands(self, risk, expected):
        assert target_invested_pct(risk) == expected


class TestNormalize:
    def test_invariant_positions_plus_cash_equals_capital(self):
        # Deliberately over-allocated portfolio (values exceed capital)
        positions = [_position("AAPL", 150, 40), _position("MSFT", 300, 30)]
        capital = 10_000
        p = normalize_portfolio_to_capital(_portfolio(positions, capital), capital, risk_score=5)
        invested = sum(pos.value for pos in p.positions)
        assert invested + p.cash_reserve.amount == pytest.approx(capital, abs=0.01)

    def test_scales_down_when_overallocated(self):
        positions = [_position("AAPL", 100, 200)]  # $20k on $10k capital
        capital = 10_000
        p = normalize_portfolio_to_capital(_portfolio(positions, capital), capital, risk_score=5)
        # target invested = 93% of 10k = 9300; 9300/100 = 93 shares
        assert p.positions[0].shares == 93
        assert p.invested_capital == pytest.approx(9300, abs=0.01)

    def test_scales_up_when_underallocated(self):
        positions = [_position("AAPL", 100, 5)]  # only $500 invested
        capital = 10_000
        p = normalize_portfolio_to_capital(_portfolio(positions, capital), capital, risk_score=10)
        # aggressive target 97% → 9700 → 97 shares
        assert p.positions[0].shares == 97

    def test_shares_are_floored_integers(self):
        positions = [_position("X", 333, 10)]
        capital = 10_000
        p = normalize_portfolio_to_capital(_portfolio(positions, capital), capital, risk_score=5)
        for pos in p.positions:
            assert isinstance(pos.shares, int)
            assert pos.value == pytest.approx(pos.shares * pos.price, abs=0.01)

    def test_weights_sum_to_invested_pct(self):
        positions = [_position("A", 50, 40), _position("B", 80, 30), _position("C", 120, 20)]
        capital = 10_000
        p = normalize_portfolio_to_capital(_portfolio(positions, capital), capital, risk_score=5)
        total_weight = sum(pos.weight for pos in p.positions)
        invested_pct = p.invested_capital / capital * 100
        assert total_weight == pytest.approx(invested_pct, abs=0.5)

    def test_drops_zero_price_positions(self):
        positions = [_position("GOOD", 100, 10), _position("BAD", 1, 10)]
        # schema forbids price<=0 at construction; mutate to simulate bad data
        positions[1].price = 0
        capital = 10_000
        p = normalize_portfolio_to_capital(_portfolio(positions, capital), capital, risk_score=5)
        assert all(pos.price > 0 for pos in p.positions)
        assert "BAD" not in {pos.symbol for pos in p.positions}

    def test_keeps_sizing_when_already_on_target(self):
        # 93 shares @ $100 = $9300 = exactly the moderate target; no rescale
        positions = [_position("AAPL", 100, 93)]
        capital = 10_000
        p = normalize_portfolio_to_capital(_portfolio(positions, capital), capital, risk_score=5)
        assert p.positions[0].shares == 93


class TestEqualWeightBuilder:
    def _selected(self):
        def stock(sym, price, sector, beta=1.0, dy=1.0):
            return SelectedStock(
                symbol=sym, name=sym, sector=sector, composite_score=80,
                fundamental_score=40, technical_score=25, quality_score=15,
                key_metrics=StockKeyMetrics(price=price, beta=beta, dividend_yield=dy),
                investment_thesis="x", risks=[],
            )
        return SelectedStocks(
            stocks=[stock("AAPL", 150, "Technology"), stock("JNJ", 160, "Healthcare"),
                    stock("JPM", 200, "Financials"), stock("KO", 60, "Consumer Staples")],
            total_candidates_analyzed=10, selection_summary="x",
            diversification_check=StockDiversificationCheck(
                sector_spread=4, style_mix=StyleMix(growth=2, value=2), average_beta=1.0),
        )

    def test_builds_balanced_portfolio_within_capital(self):
        capital = 10_000
        p = build_equal_weight_portfolio(self._selected(), capital, risk_score=5)
        assert len(p.positions) == 4
        invested = sum(pos.value for pos in p.positions)
        assert invested <= capital
        assert invested + p.cash_reserve.amount == pytest.approx(capital, abs=0.01)
        # each gets ~ 9300/4 = 2325 target
        assert p.positions[0].shares == math.floor((capital * 0.93 / 4) / 150)
