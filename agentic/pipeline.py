"""
Sequential pipeline orchestrator (Pydantic AI).

Replaces the ADK ``SequentialAgent`` + the trigger-prompt hack in
``run_autonomous_agent``. Each stage produces a *typed* output that is passed
forward as JSON context to the next stage — no conversation-history scraping,
no regex extraction. After portfolio construction the hard capital constraint
is enforced deterministically (``portfolio_math``), and an equal-weight
fallback covers the case where the construction agent fails.

Kept sequential on purpose (Alpha Vantage rate limits) — see CLAUDE.md.
"""

from __future__ import annotations

import asyncio
import json
import logging

from portfolio_math import build_equal_weight_portfolio, normalize_portfolio_to_capital
from schemas import InvestorProfile, PipelineResult

from .agents import get_agents

log = logging.getLogger("stocksfolio.pipeline")


def _json(obj) -> str:
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump(by_alias=True)
    return json.dumps(obj, indent=2, default=str)


def _prompt(directive: str, **context) -> str:
    """Build a stage user-prompt: prior typed outputs as JSON + a directive."""
    parts = []
    for label, val in context.items():
        if val is None:
            continue
        parts.append(f"## {label.replace('_', ' ').title()}\n{_json(val)}")
    parts.append(f"## Task\n{directive}")
    return "\n\n".join(parts)


async def _stage(name: str, agent, prompt: str):
    """Run one agent stage, returning its typed output or None on failure."""
    try:
        res = await agent.run(prompt)
        try:
            usage = res.usage
            log.info("stage %s ok (tokens: %s)", name, getattr(usage, "total_tokens", "?"))
        except Exception:  # noqa: BLE001
            pass
        return res.output
    except Exception as e:  # noqa: BLE001
        log.exception("stage %s failed: %s", name, e)
        return None


async def run_pipeline(profile: InvestorProfile) -> PipelineResult:
    """Run the full 7-stage analysis pipeline for an investor profile."""
    a = get_agents()
    r = PipelineResult(profile=profile)

    # 1 — Macro
    r.macro_outlook = await _stage(
        "macro", a.macro,
        _prompt("Assess current macroeconomic conditions and produce the outlook.",
                investor_profile=profile),
    )

    # 2 — Sectors
    r.top_sectors = await _stage(
        "sector", a.sector,
        _prompt("Select 3-5 optimal sectors for this regime and investor.",
                investor_profile=profile, macro_outlook=r.macro_outlook),
    )

    # 3 — Stock selection
    r.selected_stocks = await _stage(
        "stock_selection", a.stock_selection,
        _prompt("Select at least 4 quality stocks from the top sectors. Each needs a price > 0.",
                investor_profile=profile, top_sectors=r.top_sectors),
    )

    # 4 — Portfolio construction (then enforce capital constraint deterministically)
    if r.selected_stocks:
        portfolio = await _stage(
            "portfolio", a.portfolio,
            _prompt("Allocate capital across the selected stocks per the risk profile.",
                    investor_profile=profile, top_sectors=r.top_sectors,
                    selected_stocks=r.selected_stocks),
        )
        if portfolio is not None:
            r.portfolio = normalize_portfolio_to_capital(
                portfolio, profile.capital, profile.risk_score
            )
        else:
            log.warning("portfolio agent produced nothing — using equal-weight fallback")
            r.portfolio = build_equal_weight_portfolio(
                r.selected_stocks, profile.capital, profile.risk_score
            )

    # 5 — Performance
    if r.portfolio:
        r.performance_report = await _stage(
            "performance", a.performance,
            _prompt("Compute the portfolio's expected risk/return metrics.",
                    investor_profile=profile, portfolio=r.portfolio),
        )

    # 6 — Backtest
    if r.portfolio:
        r.backtest_results = await _stage(
            "backtest", a.backtest,
            _prompt("Run a ~12-month hypothetical backtest vs SPY with honest caveats.",
                    investor_profile=profile, portfolio=r.portfolio),
        )

    # 7 — Report
    r.final_report = await _stage(
        "report", a.report,
        _prompt("Synthesize all results into the final client markdown report. "
                "Use only the numbers provided.",
                investor_profile=profile, macro_outlook=r.macro_outlook,
                top_sectors=r.top_sectors, selected_stocks=r.selected_stocks,
                portfolio=r.portfolio, performance_report=r.performance_report,
                backtest_results=r.backtest_results),
    )

    return r


def run_pipeline_sync(profile: InvestorProfile) -> PipelineResult:
    """Blocking wrapper for CLI/tests (do not call from an async context)."""
    return asyncio.run(run_pipeline(profile))


__all__ = ["run_pipeline", "run_pipeline_sync"]
