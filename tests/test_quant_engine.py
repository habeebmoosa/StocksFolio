"""Integration tests for the quant engine ↔ schema bridge (synthetic prices)."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from marketdata.types import PriceBar, PriceSeries  # noqa: E402
from quant import engine  # noqa: E402
from schemas import (  # noqa: E402
    InvestorProfile, SelectedStock, SelectedStocks, StockDiversificationCheck,
    StockKeyMetrics, StyleMix,
)


class FakeMDWithPrices:
    """Returns deterministic synthetic price history for any symbol (incl. SPY)."""
    def __init__(self, n_days=252):
        self.n_days = n_days
        self._dates = pd.bdate_range("2024-01-01", periods=n_days).strftime("%Y-%m-%d")

    def get_prices(self, symbol, *a, **k):
        seed = abs(hash(symbol.upper())) % (2**32)
        rng = np.random.default_rng(seed)
        drift = 0.0003 + (seed % 5) * 0.0001
        vol = 0.008 + (seed % 3) * 0.003
        closes = 100 * np.cumprod(1 + rng.normal(drift, vol, self.n_days))
        bars = [PriceBar(d, c, c, c, c, 1000) for d, c in zip(self._dates, closes)]
        return PriceSeries(symbol.upper(), bars, source="synthetic")


def _selected():
    def s(sym, price, sector, beta, dy):
        return SelectedStock(
            symbol=sym, name=sym, sector=sector, composite_score=80,
            fundamental_score=40, technical_score=25, quality_score=15,
            key_metrics=StockKeyMetrics(price=price, beta=beta, dividend_yield=dy),
            investment_thesis="x", risks=[])
    return SelectedStocks(
        stocks=[s("AAA", 150, "Technology", 1.2, 0.5), s("BBB", 90, "Healthcare", 0.8, 2.0),
                s("CCC", 200, "Financials", 1.1, 2.5), s("DDD", 60, "Utilities", 0.5, 3.5)],
        total_candidates_analyzed=20, selection_summary="x",
        diversification_check=StockDiversificationCheck(
            sector_spread=4, style_mix=StyleMix(growth=2, value=2), average_beta=0.9))


def _profile(risk=5):
    return InvestorProfile(
        capital=10000, investment_goal="balanced_growth", time_horizon="5_10_years",
        time_horizon_years=7, risk_tolerance=15, max_loss_percent=15,
        investment_experience="intermediate", income_stability="stable",
        risk_score=risk, risk_category="Balanced")


@pytest.fixture()
def md():
    return FakeMDWithPrices()


class TestBuildPortfolio:
    def test_uses_optimizer_and_enforces_capital(self, md):
        pf = engine.build_portfolio(_selected(), _profile(), md)
        assert pf.positions
        assert "optimizer" in (pf.construction_notes or "").lower()
        invested = sum(p.value for p in pf.positions)
        assert invested + pf.cash_reserve.amount == pytest.approx(10000, abs=0.01)
        assert all(isinstance(p.shares, int) and p.price > 0 for p in pf.positions)
        # weighted characteristics populated from selected metrics
        assert pf.portfolio_characteristics.weighted_beta > 0

    def test_method_override(self, md):
        pf = engine.build_portfolio(_selected(), _profile(), md, method="hrp")
        assert "hrp" in (pf.construction_notes or "").lower()


class TestComputePerformance:
    def test_real_metrics_present(self, md):
        pf = engine.build_portfolio(_selected(), _profile(), md)
        perf = engine.compute_performance(pf, _profile(), md)
        assert perf.summary.portfolio_volatility > 0
        assert perf.summary.sharpe_ratio != 0
        assert perf.risk_metrics.var_95.dollar_amount <= 0  # a loss figure
        assert perf.risk_metrics.volatility_assessment in {"low", "moderate", "high"}
        assert any("Deflated" in s or "deflated" in s for s in perf.key_insights)


class TestBacktest:
    def test_real_backtest(self, md):
        pf = engine.build_portfolio(_selected(), _profile(), md)
        bt = engine.run_portfolio_backtest(pf, md)
        assert bt.backtest_period.trading_days > 0
        assert bt.individual_stock_returns
        assert bt.benchmark_comparison.benchmark == "S&P 500 (SPY)"
        assert bt.validation_summary.model_validation in {"passes", "marginal", "fails"}
        assert len(bt.validation_summary.caveats) >= 1  # honest caveats
