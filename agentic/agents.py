"""
The 7 pipeline agents, rebuilt on Pydantic AI.

Each agent pairs a role/method system prompt with a typed ``output_type`` (from
``schemas``) and its existing plain-function tools. The model is resolved lazily
via a cached factory so importing this module never requires an API key.

Compared to the old ADK agents: no "emit exact JSON" prompting, no output_key
string passing, no regex repair — Pydantic AI validates the output against the
schema and re-prompts on failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from pydantic_ai import Agent

from schemas import (
    BacktestResults,
    FinalReport,
    MacroOutlook,
    PerformanceReport,
    Portfolio,
    SelectedStocks,
    TopSectors,
)

from . import config, prompts

# Tools (plain functions; docstrings act as the tool schema) ──────────────────
from tools.macro_data import get_economic_indicators, get_recession_indicators
from tools.data_access import (
    get_cached_fundamentals,
    get_risk_profile_config,
    get_sector_correlations,
    get_stock_universe,
)
from tools.stock_api import (
    get_company_fundamentals,
    get_historical_prices,
    get_stock_quote,
    search_stocks,
)
from tools.calculations import (
    calculate_beta,
    calculate_correlation_matrix,
    calculate_max_drawdown,
    calculate_portfolio_return,
    calculate_portfolio_volatility,
    calculate_sharpe_ratio,
    calculate_var,
)


@lru_cache(maxsize=1)
def _model():
    return config.build_model()


def _agent(system_prompt: str, output_type, tools: list, name: str) -> Agent:
    return Agent(
        _model(),
        output_type=output_type,
        system_prompt=system_prompt,
        tools=tools,
        retries=config.AGENT_RETRIES,
        model_settings={"temperature": config.TEMPERATURE},
        name=name,
    )


@dataclass(frozen=True)
class PipelineAgents:
    macro: Agent
    sector: Agent
    stock_selection: Agent
    portfolio: Agent
    performance: Agent
    backtest: Agent
    report: Agent


@lru_cache(maxsize=1)
def get_agents() -> PipelineAgents:
    """Build (once) and return the 7 configured pipeline agents."""
    return PipelineAgents(
        macro=_agent(
            prompts.MACRO, MacroOutlook,
            [get_economic_indicators, get_recession_indicators], "macro_agent",
        ),
        sector=_agent(
            prompts.SECTOR, TopSectors,
            [get_sector_correlations], "sector_agent",
        ),
        stock_selection=_agent(
            prompts.STOCK_SELECTION, SelectedStocks,
            [get_stock_universe, get_cached_fundamentals,
             get_company_fundamentals, get_stock_quote, search_stocks],
            "stock_selection_agent",
        ),
        portfolio=_agent(
            prompts.PORTFOLIO, Portfolio,
            [get_risk_profile_config, get_historical_prices,
             calculate_correlation_matrix, calculate_portfolio_volatility,
             calculate_portfolio_return],
            "portfolio_construction_agent",
        ),
        performance=_agent(
            prompts.PERFORMANCE, PerformanceReport,
            [get_historical_prices, calculate_sharpe_ratio,
             calculate_portfolio_volatility, calculate_max_drawdown,
             calculate_beta, calculate_var],
            "performance_agent",
        ),
        backtest=_agent(
            prompts.BACKTEST, BacktestResults,
            [get_historical_prices, calculate_sharpe_ratio,
             calculate_max_drawdown, calculate_portfolio_return],
            "backtest_agent",
        ),
        report=_agent(prompts.REPORT, FinalReport, [], "report_synthesizer_agent"),
    )


__all__ = ["PipelineAgents", "get_agents"]
