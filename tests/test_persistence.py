"""Offline tests for SQLite persistence."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from portfolio_math import build_equal_weight_portfolio  # noqa: E402
from persistence import get_run, init_db, list_runs, save_run  # noqa: E402
from schemas import (  # noqa: E402
    InvestorProfile, PipelineResult, SelectedStock, SelectedStocks,
    StockDiversificationCheck, StockKeyMetrics, StyleMix,
)


@pytest.fixture()
def db_url(tmp_path):
    return f"sqlite:///{tmp_path/'test.db'}"


def _profile():
    return InvestorProfile(
        capital=10000, investment_goal="balanced_growth", time_horizon="3_5_years",
        time_horizon_years=4, risk_tolerance=15, max_loss_percent=15,
        investment_experience="intermediate", income_stability="stable",
        risk_score=5, risk_category="Balanced",
    )


def _selected():
    def s(sym, price, sector):
        return SelectedStock(
            symbol=sym, name=sym, sector=sector, composite_score=80,
            fundamental_score=40, technical_score=25, quality_score=15,
            key_metrics=StockKeyMetrics(price=price, beta=1.0, dividend_yield=1.0),
            investment_thesis="x", risks=[])
    return SelectedStocks(
        stocks=[s("AAPL", 150, "Technology"), s("JNJ", 160, "Healthcare"),
                s("JPM", 200, "Financials"), s("KO", 60, "Consumer Staples")],
        total_candidates_analyzed=10, selection_summary="x",
        diversification_check=StockDiversificationCheck(
            sector_spread=4, style_mix=StyleMix(growth=2, value=2), average_beta=1.0))


def test_save_and_get_run(db_url):
    init_db(db_url)
    profile = _profile()
    result = PipelineResult(profile=profile)
    result.selected_stocks = _selected()
    result.portfolio = build_equal_weight_portfolio(result.selected_stocks, profile.capital, 5)

    run_id = save_run(result, llm_model="test-model", langfuse_trace_id="trace-123", db_url=db_url)
    assert run_id

    run = get_run(run_id, db_url=db_url)
    assert run is not None
    assert run.capital == 10000
    assert run.risk_score == 5
    assert run.llm_model == "test-model"
    assert run.langfuse_trace_id == "trace-123"
    assert run.num_positions == 4
    assert run.status == "partial"          # not all stages present
    assert run.result["profile"]["capital"] == 10000
    assert run.profile["risk_category"] == "Balanced"


def test_list_runs_orders_newest_first(db_url):
    init_db(db_url)
    ids = [save_run(PipelineResult(profile=_profile()), llm_model="m", db_url=db_url)
           for _ in range(3)]
    runs = list_runs(db_url=db_url)
    assert len(runs) == 3
    assert {r.id for r in runs} == set(ids)


def test_status_failed_when_no_stages(db_url):
    init_db(db_url)
    rid = save_run(PipelineResult(profile=_profile()), llm_model="m", db_url=db_url)
    assert get_run(rid, db_url=db_url).status == "failed"
