"""
The LLM agents in the pipeline (Pydantic AI).

After the Phase-2 quant engine, the LLM does the *judgment + explanation*
stages — macro read, sector selection, stock selection, and the final report —
while portfolio construction, performance, and backtesting are computed
deterministically by ``quant.engine`` (no LLM). So only four agents remain.

Each agent pairs a role/method system prompt with a typed ``output_type`` and
its tools. The model resolves lazily via a cached factory so importing this
module never requires an API key.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from pydantic_ai import Agent

from schemas import FinalReport, MacroOutlook, SelectedStocks, TopSectors

from . import config, prompts

# Tools (plain functions; docstrings act as the tool schema). Real data via the
# MarketData service (FRED macro, SEC EDGAR fundamentals, Tiingo→AV prices).
from tools.market_tools import (
    get_fundamentals,
    get_fundamentals_batch,
    get_macro_indicators,
    get_quote,
)
from tools.data_access import get_sector_correlations, get_stock_universe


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
    report: Agent


@lru_cache(maxsize=1)
def get_agents() -> PipelineAgents:
    """Build (once) and return the LLM pipeline agents."""
    return PipelineAgents(
        macro=_agent(prompts.MACRO, MacroOutlook, [get_macro_indicators], "macro_agent"),
        sector=_agent(prompts.SECTOR, TopSectors, [get_sector_correlations], "sector_agent"),
        stock_selection=_agent(
            prompts.STOCK_SELECTION, SelectedStocks,
            [get_stock_universe, get_fundamentals_batch, get_fundamentals, get_quote],
            "stock_selection_agent",
        ),
        report=_agent(prompts.REPORT, FinalReport, [], "report_synthesizer_agent"),
    )


__all__ = ["PipelineAgents", "get_agents"]
