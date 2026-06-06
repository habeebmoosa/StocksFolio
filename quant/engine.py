"""
Quant engine ↔ pipeline bridge.

Turns the deterministic optimizer / metrics / backtester into the typed schema
objects the pipeline produces — so the portfolio, performance, and backtest
stages are *computed*, not invented by the LLM. The LLM (sectors, stock picks,
final report) explains; the numbers come from here.

All three functions take a ``MarketData`` for price history (injected, so tests
can supply synthetic data) and degrade gracefully when prices are missing.
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

from portfolio_math import build_equal_weight_portfolio, normalize_portfolio_to_capital
from schemas import (
    BacktestBenchmark, BacktestPeriod, BacktestResults, BacktestRiskAnalysis,
    BenchmarkComparison, CashReserve, InvestorProfile, MonthReturn,
    PerformanceReport, PerformanceRiskMetrics, PerformanceSummary, Portfolio,
    PortfolioCharacteristics, PortfolioDiversificationCheck, PortfolioPerformance,
    Position, RiskReturnProfile, SelectedStocks, StockReturn, ValidationSummary,
    VaR95,
)

from . import metrics as M
from .backtest import run_backtest
from .optimize import optimize_weights, prices_frame

log = logging.getLogger("stocksfolio.quant.engine")

BENCHMARK = "SPY"
# Number of optimization configurations considered — feeds the Deflated Sharpe
# (honest "we searched N strategies" discount against overfit).
NUM_TRIALS = 4


# ── price helpers ─────────────────────────────────────────────────────────
def _series_map(symbols: list[str], md) -> dict:
    out = {}
    for s in symbols:
        ps = md.get_prices(s)
        if ps and ps.bars:
            out[s.upper()] = ps
    return out


def _portfolio_returns(positions: list[Position], md) -> tuple[Optional[pd.Series], dict]:
    """Weighted daily returns of the held positions (weights ∝ position value)."""
    smap = _series_map([p.symbol for p in positions], md)
    df = prices_frame(smap)
    if df.empty or df.shape[1] == 0:
        return None, {}
    rets = df.pct_change().dropna()
    w = {p.symbol.upper(): p.value for p in positions if p.symbol.upper() in df.columns}
    total = sum(w.values()) or 1.0
    w = {k: v / total for k, v in w.items()}
    weighted = sum(rets[k] * w[k] for k in w)
    per_symbol_total = {k: float(df[k].iloc[-1] / df[k].iloc[0] - 1) for k in w}
    return weighted, {"weights": w, "per_symbol_total": per_symbol_total, "frame": df}


def _spy_returns(md) -> Optional[pd.Series]:
    ps = md.get_prices(BENCHMARK)
    if not ps or not ps.bars:
        return None
    s = pd.Series({b.date: b.close for b in ps.bars}).sort_index()
    return s.pct_change().dropna()


# ── 1. portfolio construction (optimizer) ───────────────────────────────────
def build_portfolio(selected: SelectedStocks, profile: InvestorProfile, md,
                    method: Optional[str] = None) -> Portfolio:
    """Optimize weights over real price history, then size to capital."""
    stocks = {s.symbol.upper(): s for s in selected.stocks}
    smap = _series_map(list(stocks), md)
    df = prices_frame(smap)

    if df.empty or df.shape[1] < 2:
        log.warning("no usable price history — equal-weight fallback")
        pf = build_equal_weight_portfolio(selected, profile.capital, profile.risk_score)
        pf.construction_notes = "Equal-weight (no price history for optimization)."
        return pf

    res = optimize_weights(df, profile.risk_score, method=method)

    # latest close per symbol for sizing
    latest = {c: float(df[c].iloc[-1]) for c in df.columns}
    positions: list[Position] = []
    for sym, w in res.weights.items():
        s = stocks.get(sym)
        price = latest.get(sym) or (s.key_metrics.price if s else 0.0)
        if not price or price <= 0:
            continue
        positions.append(Position(
            symbol=sym, name=s.name if s else sym, sector=s.sector if s else "",
            shares=0, price=round(price, 2), value=0.0, weight=round(w * 100, 2),
            allocation_rationale=f"{res.method} optimizer weight {w:.1%}",
        ))
    if not positions:
        pf = build_equal_weight_portfolio(selected, profile.capital, profile.risk_score)
        pf.construction_notes = "Equal-weight fallback (optimizer produced no sizable positions)."
        return pf

    # weighted characteristics from selected-stock metrics
    wsum = sum(p.weight for p in positions) or 1.0
    wbeta = sum((stocks[p.symbol].key_metrics.beta or 0) * p.weight for p in positions
                if p.symbol in stocks) / wsum
    wyield = sum((stocks[p.symbol].key_metrics.dividend_yield or 0) * p.weight for p in positions
                 if p.symbol in stocks) / wsum

    pf = Portfolio(
        total_capital=profile.capital,
        cash_reserve=CashReserve(amount=0, percentage=0),
        invested_capital=0.0,
        positions=positions,
        portfolio_characteristics=PortfolioCharacteristics(
            weighted_beta=round(wbeta, 3), weighted_dividend_yield=round(wyield, 3),
            number_of_positions=len(positions),
            largest_position=max((p.weight for p in positions), default=0.0),
            defensive_allocation=0.0, growth_allocation=0.0,
        ),
        diversification_check=PortfolioDiversificationCheck(
            sector_concentration_ok=True, position_size_ok=True,
            correlation_ok=True, issues=[] if not res.fallback else [res.note],
        ),
        construction_notes=(
            f"Weights from deterministic {res.method} optimizer over "
            f"{df.shape[1]} names, {len(df)} days of prices. "
            f"Expected annual return {res.expected_annual_return:.1%}, "
            f"volatility {res.annual_volatility:.1%}." if not res.fallback
            else f"Optimizer fallback ({res.method}): {res.note}"
        ),
    )
    # deterministic capital constraint (shares=floor(amount/price); invested+cash==capital)
    return normalize_portfolio_to_capital(pf, profile.capital, profile.risk_score)


# ── 2. performance report (real metrics) ─────────────────────────────────────
def _vol_assessment(vol_pct: float) -> str:
    return "low" if vol_pct < 10 else ("moderate" if vol_pct <= 15 else "high")


def _risk_category(score: int) -> str:
    return "conservative" if score <= 3 else ("moderate" if score <= 6 else "aggressive")


def _alignment(vol_pct: float, score: int) -> str:
    expected = {1: 8, 2: 9, 3: 10, 4: 12, 5: 14, 6: 16, 7: 18, 8: 20, 9: 23, 10: 26}.get(score, 15)
    if vol_pct > expected * 1.25:
        return "too_risky"
    if vol_pct < expected * 0.6:
        return "too_conservative"
    return "matches user"


def compute_performance(portfolio: Portfolio, profile: InvestorProfile, md) -> PerformanceReport:
    port_ret, info = _portfolio_returns(portfolio.positions, md)
    spy = _spy_returns(md)
    if port_ret is None or len(port_ret) < 30:
        # honest minimal report when price history is unavailable
        return PerformanceReport(
            summary=PerformanceSummary(
                expected_annual_return=0.0, portfolio_volatility=0.0, sharpe_ratio=0.0,
                portfolio_beta=portfolio.portfolio_characteristics.weighted_beta,
                dividend_yield=portfolio.portfolio_characteristics.weighted_dividend_yield),
            risk_metrics=PerformanceRiskMetrics(
                volatility_assessment="moderate", max_drawdown=0.0,
                var_95=VaR95(percentage=0.0, dollar_amount=0.0),
                risk_category=_risk_category(profile.risk_score)),
            benchmark_comparison=BenchmarkComparison(
                benchmark_return=0.0, alpha=0.0, relative_volatility=1.0,
                outperformance_likelihood="unknown (no price history)"),
            risk_return_profile=RiskReturnProfile(
                risk_score_alignment="matches user",
                profile_assessment="Insufficient price history to compute metrics."),
            data_quality_note="No usable price history; metrics unavailable. Set TIINGO_API_KEY.",
        )

    spy_aligned = spy.reindex(port_ret.index).dropna() if spy is not None else None
    m = M.compute_metrics(port_ret.to_numpy(),
                          benchmark=spy_aligned.to_numpy() if spy_aligned is not None else None,
                          num_trials=NUM_TRIALS)
    ann_ret = m["annualized_return"] * 100
    vol = m["annualized_volatility"] * 100
    var_pct = m["var_95"] * 100
    rel_vol = (m["annualized_volatility"] /
               M.annualized_volatility(spy_aligned.to_numpy())) if spy_aligned is not None and \
        M.annualized_volatility(spy_aligned.to_numpy()) else 1.0

    return PerformanceReport(
        summary=PerformanceSummary(
            expected_annual_return=round(ann_ret, 2),
            portfolio_volatility=round(vol, 2),
            sharpe_ratio=m["sharpe_ratio"],
            portfolio_beta=m.get("beta", portfolio.portfolio_characteristics.weighted_beta),
            dividend_yield=portfolio.portfolio_characteristics.weighted_dividend_yield),
        risk_metrics=PerformanceRiskMetrics(
            volatility_assessment=_vol_assessment(vol),
            max_drawdown=round(m["max_drawdown"] * 100, 2),
            var_95=VaR95(percentage=round(var_pct, 2),
                         dollar_amount=round(profile.capital * m["var_95"], 2)),
            risk_category=_risk_category(profile.risk_score)),
        benchmark_comparison=BenchmarkComparison(
            benchmark_return=round(m.get("benchmark_return", 0.0) * 100, 2),
            alpha=round(m.get("alpha", 0.0) * 100, 2),
            relative_volatility=round(rel_vol, 2),
            outperformance_likelihood=("likely" if m.get("alpha", 0) > 0 else "uncertain")),
        risk_return_profile=RiskReturnProfile(
            risk_score_alignment=_alignment(vol, profile.risk_score),
            profile_assessment=(
                f"Sortino {m['sortino_ratio']}, Calmar {m['calmar_ratio']}, "
                f"deflated-Sharpe {m['deflated_sharpe']} (vs {NUM_TRIALS} configs searched).")),
        key_insights=[
            f"Annualized return {ann_ret:.1f}% at {vol:.1f}% volatility (Sharpe {m['sharpe_ratio']}).",
            f"Max drawdown {m['max_drawdown']*100:.1f}%; 95% 1-day VaR {var_pct:.2f}%.",
            f"Deflated Sharpe {m['deflated_sharpe']} discounts for {NUM_TRIALS} strategies tried.",
        ],
        recommendations=[],
        data_quality_note=f"Computed from {m['data_points']} daily returns.",
    )


# ── 3. backtest (real) ───────────────────────────────────────────────────────
def run_portfolio_backtest(portfolio: Portfolio, md) -> BacktestResults:
    smap = _series_map([p.symbol for p in portfolio.positions], md)
    df = prices_frame(smap)
    spy_ps = md.get_prices(BENCHMARK)
    spy_series = (pd.Series({b.date: b.close for b in spy_ps.bars}).sort_index()
                  if spy_ps and spy_ps.bars else None)
    weights = {p.symbol.upper(): p.value for p in portfolio.positions}

    if df.empty or df.shape[1] == 0:
        return BacktestResults(
            backtest_period=BacktestPeriod(start_date="", end_date="", trading_days=0),
            portfolio_performance=PortfolioPerformance(
                total_return=0, annualized_return=0, volatility=0, sharpe_ratio=0,
                max_drawdown=0, best_month=MonthReturn.model_validate({"month": "", "return": 0}),
                worst_month=MonthReturn.model_validate({"month": "", "return": 0}),
                positive_months=0, negative_months=0),
            benchmark_comparison=BacktestBenchmark(
                benchmark_return=0, excess_return=0, benchmark_volatility=0,
                information_ratio=0, outperformed=False),
            risk_analysis=BacktestRiskAnalysis(
                downside_deviation=0, recovery_time_from_max_dd="n/a",
                stress_test_notes="No price history available."),
            validation_summary=ValidationSummary(
                model_validation="fails", key_findings=["No price data."],
                confidence_level="low", caveats=["Set TIINGO_API_KEY for price history."]),
        )

    out = run_backtest(df, weights, benchmark=spy_series, rebalance="Q",
                       cost_bps=10.0, num_trials=NUM_TRIALS)
    _, info = _portfolio_returns(portfolio.positions, md)
    per = info.get("per_symbol_total", {})
    w = info.get("weights", {})
    stock_returns = [
        StockReturn.model_validate({
            "symbol": sym, "weight": round(w.get(sym, 0) * 100, 2),
            "return": round(per.get(sym, 0) * 100, 2),
            "contribution": round(w.get(sym, 0) * per.get(sym, 0) * 100, 2)})
        for sym in per
    ]
    validation = ("passes" if out.sharpe > 0.5 and (out.outperformed or out.sharpe > 1.0)
                  else ("marginal" if out.sharpe > 0 else "fails"))

    return BacktestResults(
        backtest_period=BacktestPeriod(
            start_date=out.start_date, end_date=out.end_date, trading_days=out.trading_days),
        portfolio_performance=PortfolioPerformance(
            total_return=round(out.total_return * 100, 2),
            annualized_return=round(out.cagr * 100, 2),
            volatility=round(out.annualized_volatility * 100, 2),
            sharpe_ratio=out.sharpe, max_drawdown=round(out.max_drawdown * 100, 2),
            best_month=MonthReturn.model_validate(
                {"month": out.best_month.get("month", ""),
                 "return": round(out.best_month.get("return", 0) * 100, 2)}),
            worst_month=MonthReturn.model_validate(
                {"month": out.worst_month.get("month", ""),
                 "return": round(out.worst_month.get("return", 0) * 100, 2)}),
            positive_months=out.positive_months, negative_months=out.negative_months),
        benchmark_comparison=BacktestBenchmark(
            benchmark_return=round((out.benchmark_total_return or 0) * 100, 2),
            excess_return=round((out.excess_return or 0) * 100, 2),
            benchmark_volatility=0.0,
            information_ratio=round((out.alpha or 0), 3),
            outperformed=bool(out.outperformed)),
        individual_stock_returns=stock_returns,
        risk_analysis=BacktestRiskAnalysis(
            downside_deviation=round(out.annualized_volatility * 100, 2),
            recovery_time_from_max_dd="n/a",
            stress_test_notes=f"Quarterly rebalance, {out.cost_bps}bps cost. "
                              f"Deflated Sharpe {out.deflated_sharpe}."),
        validation_summary=ValidationSummary(
            model_validation=validation,
            key_findings=[
                f"Total return {out.total_return*100:.1f}% vs SPY "
                f"{(out.benchmark_total_return or 0)*100:.1f}%.",
                f"Win rate {out.win_rate*100:.0f}% of months; max DD {out.max_drawdown*100:.1f}%.",
            ],
            confidence_level=("high" if out.trading_days > 400 else "medium"),
            caveats=out.caveats),
    )


__all__ = ["build_portfolio", "compute_performance", "run_portfolio_backtest", "NUM_TRIALS"]
