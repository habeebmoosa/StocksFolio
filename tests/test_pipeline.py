"""
Offline orchestrator tests (Pydantic AI TestModel + injected MarketData).

Validates pipeline wiring: LLM stages produce typed outputs (TestModel), and the
deterministic engine stages (portfolio/performance/backtest) run with an injected
MarketData. With no price data the engine falls back to equal-weight, but every
stage is still populated and the capital invariant holds.
"""

import os
import sys
from contextlib import ExitStack

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pydantic_ai.models.test import TestModel  # noqa: E402

from agentic.agents import get_agents  # noqa: E402
from agentic.pipeline import run_pipeline_sync  # noqa: E402
from schemas import InvestorProfile, PipelineResult  # noqa: E402

_AGENT_NAMES = ["macro", "sector", "stock_selection", "report"]


class _FakeMDNoPrices:
    """MarketData stand-in with no price history → engine equal-weight fallback."""
    def get_prices(self, *a, **k):
        return None


def _profile(risk=5):
    return InvestorProfile(
        capital=10000, investment_goal="balanced_growth", time_horizon="3_5_years",
        time_horizon_years=4, risk_tolerance=15, max_loss_percent=15,
        investment_experience="intermediate", income_stability="stable",
        risk_score=risk, risk_category="Balanced",
    )


def _override_all(stack, model):
    agents = get_agents()
    for name in _AGENT_NAMES:
        stack.enter_context(getattr(agents, name).override(model=model))


def test_pipeline_happy_path_offline():
    with ExitStack() as stack:
        _override_all(stack, TestModel(call_tools=[]))
        result = run_pipeline_sync(_profile(), market_data=_FakeMDNoPrices())

    assert isinstance(result, PipelineResult)
    assert result.macro_outlook is not None
    assert result.top_sectors is not None
    assert result.selected_stocks is not None
    assert result.portfolio is not None            # equal-weight fallback
    assert result.performance_report is not None    # minimal (no prices)
    assert result.backtest_results is not None
    assert result.final_report is not None


def test_pipeline_enforces_capital_invariant():
    with ExitStack() as stack:
        _override_all(stack, TestModel(call_tools=[]))
        result = run_pipeline_sync(_profile(), market_data=_FakeMDNoPrices())

    pf = result.portfolio
    invested = sum(p.value for p in pf.positions)
    assert invested + pf.cash_reserve.amount == pytest.approx(10000, abs=0.01)
    for p in pf.positions:
        assert isinstance(p.shares, int)
        assert p.value == pytest.approx(p.shares * p.price, abs=0.01)
