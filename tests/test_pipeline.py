"""
Offline orchestrator tests using Pydantic AI's TestModel.

These validate the *wiring* of the pipeline (sequencing, typed hand-off,
deterministic capital-constraint enforcement, fallback) without any network
or LLM calls — TestModel auto-generates schema-valid outputs and we disable
tool calls so nothing hits external APIs.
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

_AGENT_NAMES = ["macro", "sector", "stock_selection", "portfolio",
                "performance", "backtest", "report"]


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
        result = run_pipeline_sync(_profile())

    assert isinstance(result, PipelineResult)
    # every stage populated
    assert result.macro_outlook is not None
    assert result.top_sectors is not None
    assert result.selected_stocks is not None
    assert result.portfolio is not None
    assert result.performance_report is not None
    assert result.backtest_results is not None
    assert result.final_report is not None


def test_pipeline_enforces_capital_invariant():
    with ExitStack() as stack:
        _override_all(stack, TestModel(call_tools=[]))
        result = run_pipeline_sync(_profile())

    pf = result.portfolio
    invested = sum(p.value for p in pf.positions)
    # deterministic normalization guarantees invested + cash == capital exactly
    assert invested + pf.cash_reserve.amount == pytest.approx(10000, abs=0.01)
    assert pf.total_capital == 10000
    # shares are floored integers, values consistent
    for p in pf.positions:
        assert isinstance(p.shares, int)
        assert p.value == pytest.approx(p.shares * p.price, abs=0.01)


def test_pipeline_falls_back_to_equal_weight_when_portfolio_agent_fails():
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from pydantic_ai.messages import ModelMessage

    def _boom(messages: list[ModelMessage], info: AgentInfo):  # noqa: ARG001
        raise RuntimeError("simulated portfolio agent failure")

    agents = get_agents()
    with ExitStack() as stack:
        # all good except the portfolio agent, which errors → fallback path
        for name in _AGENT_NAMES:
            model = FunctionModel(_boom) if name == "portfolio" else TestModel(call_tools=[])
            stack.enter_context(getattr(agents, name).override(model=model))
        result = run_pipeline_sync(_profile())

    assert result.portfolio is not None, "fallback equal-weight portfolio expected"
    assert "fallback" in (result.portfolio.construction_notes or "").lower()
    invested = sum(p.value for p in result.portfolio.positions)
    assert invested + result.portfolio.cash_reserve.amount == pytest.approx(10000, abs=0.01)
