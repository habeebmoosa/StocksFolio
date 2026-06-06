"""
Sequential pipeline orchestrator (Pydantic AI + deterministic quant engine).

LLM stages (judgment + explanation):
  1. macro          → MacroOutlook
  2. sectors        → TopSectors
  3. stock select   → SelectedStocks
  7. report         → FinalReport (explains the computed numbers)

Deterministic engine stages (no LLM — numbers are computed, not guessed):
  4. portfolio      → quant.engine.build_portfolio (optimizer + capital constraint)
  5. performance    → quant.engine.compute_performance (real metrics)
  6. backtest       → quant.engine.run_portfolio_backtest (real, vs SPY)

Kept sequential on purpose (API rate limits) — see CLAUDE.md.
"""

from __future__ import annotations

import asyncio
import json
import logging

from schemas import InvestorProfile, PipelineResult

from .agents import get_agents

log = logging.getLogger("stocksfolio.pipeline")


def _json(obj) -> str:
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump(by_alias=True)
    return json.dumps(obj, indent=2, default=str)


def _prompt(directive: str, **context) -> str:
    parts = []
    for label, val in context.items():
        if val is None:
            continue
        parts.append(f"## {label.replace('_', ' ').title()}\n{_json(val)}")
    parts.append(f"## Task\n{directive}")
    return "\n\n".join(parts)


async def _stage(name: str, agent, prompt: str):
    try:
        res = await agent.run(prompt)
        return res.output
    except Exception as e:  # noqa: BLE001
        log.exception("LLM stage %s failed: %s", name, e)
        return None


def _engine_stage(name: str, fn, *args):
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001
        log.exception("engine stage %s failed: %s", name, e)
        return None


async def run_pipeline(profile: InvestorProfile, market_data=None) -> PipelineResult:
    """Run the full pipeline. ``market_data`` is injectable for tests."""
    from quant import engine  # lazy (pulls pandas/pypfopt)

    a = get_agents()
    if market_data is None:
        from marketdata import MarketData
        market_data = MarketData()
    md = market_data
    r = PipelineResult(profile=profile)

    # 1 — Macro (LLM)
    r.macro_outlook = await _stage(
        "macro", a.macro,
        _prompt("Assess current macroeconomic conditions and produce the outlook.",
                investor_profile=profile))

    # 2 — Sectors (LLM)
    r.top_sectors = await _stage(
        "sector", a.sector,
        _prompt("Select 3-5 optimal sectors for this regime and investor.",
                investor_profile=profile, macro_outlook=r.macro_outlook))

    # 3 — Stock selection (LLM)
    r.selected_stocks = await _stage(
        "stock_selection", a.stock_selection,
        _prompt("Select at least 4 quality stocks from the top sectors. Each needs a price > 0.",
                investor_profile=profile, top_sectors=r.top_sectors))

    # 4-6 — Deterministic quant engine (numbers computed, not guessed)
    if r.selected_stocks:
        r.portfolio = _engine_stage("portfolio", engine.build_portfolio,
                                    r.selected_stocks, profile, md)
        if r.portfolio:
            r.performance_report = _engine_stage("performance", engine.compute_performance,
                                                 r.portfolio, profile, md)
            r.backtest_results = _engine_stage("backtest", engine.run_portfolio_backtest,
                                               r.portfolio, md)

    # 7 — Report (LLM explains the computed numbers)
    r.final_report = await _stage(
        "report", a.report,
        _prompt("Synthesize all results into the final client markdown report. "
                "The portfolio/performance/backtest numbers were computed by a deterministic "
                "quant engine — use them exactly, do not alter or invent figures.",
                investor_profile=profile, macro_outlook=r.macro_outlook,
                top_sectors=r.top_sectors, selected_stocks=r.selected_stocks,
                portfolio=r.portfolio, performance_report=r.performance_report,
                backtest_results=r.backtest_results))

    return r


def run_pipeline_sync(profile: InvestorProfile, market_data=None) -> PipelineResult:
    """Blocking wrapper for CLI/tests (do not call from an async context)."""
    return asyncio.run(run_pipeline(profile, market_data=market_data))


__all__ = ["run_pipeline", "run_pipeline_sync"]
