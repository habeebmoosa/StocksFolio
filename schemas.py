"""
StocksFolio — Typed Schemas (single source of truth)

Every agent in the pipeline emits one of these Pydantic models as its
``output_type``. Pydantic AI forces the LLM's response to conform to the
schema (with automatic validation + retry), which replaces the old approach
of asking the model for "exact JSON" and then repairing malformed output with
regex in ``server.py``.

Design notes:
- Field descriptions are not just documentation — Pydantic AI sends the JSON
  schema (including descriptions) to the model, so they double as prompting.
  Keep them accurate and instructive.
- ``Literal`` types are used for genuinely constrained fields (sentiment,
  sector type, …). On a validation miss Pydantic AI re-prompts the model, so
  these tighten quality without the brittleness of hand-rolled parsing.
- Numeric ranges use light ``ge``/``le`` bounds. The LLM should *reason*; the
  deterministic math (position sizing, metrics) lives in tools/quant code, so
  these models describe results rather than compute them.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

# ──────────────────────────────────────────────────────────────────────────
# Shared / leaf types
# ──────────────────────────────────────────────────────────────────────────

MarketSentiment = Literal[
    "very_bullish", "bullish", "neutral", "bearish", "very_bearish"
]

EconomicCondition = Literal[
    "high_growth_low_inflation",
    "moderate_growth",
    "low_growth_high_inflation",
    "recession",
    "recovery",
    "rising_rates",
    "falling_rates",
]

SectorType = Literal["defensive", "cyclical", "growth", "income"]

Currency = Literal["USD"]


# ──────────────────────────────────────────────────────────────────────────
# Investor profile (input to the pipeline)
# ──────────────────────────────────────────────────────────────────────────

class InvestorProfile(BaseModel):
    """The investor's risk profile. Computed server-side (deterministic risk
    score), then provided to every downstream agent as read-only context."""

    capital: float = Field(..., ge=100, description="Total investable capital")
    currency: Currency = "USD"
    investment_goal: str = Field(
        ..., description="preserve_capital | income | balanced_growth | aggressive_growth"
    )
    time_horizon: str = Field(..., description="e.g. 3_5_years")
    time_horizon_years: float = Field(..., ge=0, description="Horizon in years")
    risk_tolerance: int = Field(..., description="Max acceptable loss %, as entered")
    max_loss_percent: int = Field(..., ge=0, le=100)
    investment_experience: str = Field(
        ..., description="none | beginner | intermediate | advanced | expert"
    )
    income_stability: str = Field(
        ..., description="very_unstable | unstable | stable | very_stable"
    )
    risk_score: int = Field(..., ge=1, le=10, description="Composite 1-10 risk score")
    risk_category: str = Field(..., description="Human-readable risk band")
    profile_summary: Optional[str] = Field(
        default=None, description="Brief natural-language recap of the profile"
    )


# ──────────────────────────────────────────────────────────────────────────
# 1. Macro outlook
# ──────────────────────────────────────────────────────────────────────────

class EconomicSummary(BaseModel):
    gdp_assessment: Literal["strong", "moderate", "weak", "contracting"]
    inflation_assessment: Literal["low", "target", "elevated", "high"]
    employment_assessment: Literal["full", "healthy", "moderate", "weak"]
    rate_environment: Literal["accommodative", "neutral", "restrictive"]


class SectorImplications(BaseModel):
    favored: list[str] = Field(default_factory=list)
    avoid: list[str] = Field(default_factory=list)


class MacroOutlook(BaseModel):
    """Output of the macro agent. Cites the economic data it was given."""

    market_sentiment: MarketSentiment
    confidence_score: int = Field(..., ge=0, le=100)
    economic_summary: EconomicSummary
    economic_condition: EconomicCondition = Field(
        ..., description="Single best-matching macro regime; drives sector selection"
    )
    key_factors: list[str] = Field(..., min_length=1)
    sector_implications: SectorImplications
    risk_factors: list[str] = Field(default_factory=list)
    recommendation: str


# ──────────────────────────────────────────────────────────────────────────
# 2. Sector selection
# ──────────────────────────────────────────────────────────────────────────

class SectorPick(BaseModel):
    rank: int = Field(..., ge=1)
    name: str
    score: float = Field(..., ge=0, le=100)
    rationale: str
    sector_type: SectorType
    expected_allocation: float = Field(
        ..., ge=0, le=100, description="Suggested % of equity sleeve for this sector"
    )


class TopSectors(BaseModel):
    sectors: list[SectorPick] = Field(..., min_length=3, max_length=5)
    economic_condition: EconomicCondition
    diversification_score: float = Field(..., ge=0, le=100)
    sector_count: int = Field(..., ge=3, le=5)
    defensive_allocation: float = Field(..., ge=0, le=100)
    growth_allocation: float = Field(..., ge=0, le=100)
    selection_rationale: str


# ──────────────────────────────────────────────────────────────────────────
# 3. Stock selection
# ──────────────────────────────────────────────────────────────────────────

class StockKeyMetrics(BaseModel):
    pe_ratio: float = 0.0
    profit_margin: float = 0.0
    beta: float = 0.0
    dividend_yield: float = 0.0
    price: float = Field(..., gt=0, description="Current share price — REQUIRED, > 0")
    analyst_target: float = 0.0


class SelectedStock(BaseModel):
    symbol: str
    name: str
    sector: str
    composite_score: float = Field(..., ge=0, le=100)
    fundamental_score: float = Field(..., ge=0, le=50)
    technical_score: float = Field(..., ge=0, le=30)
    quality_score: float = Field(..., ge=0, le=20)
    key_metrics: StockKeyMetrics
    investment_thesis: str
    risks: list[str] = Field(default_factory=list)


class StyleMix(BaseModel):
    growth: int = 0
    value: int = 0


class StockDiversificationCheck(BaseModel):
    sector_spread: int = Field(..., ge=1, description="Number of distinct sectors")
    style_mix: StyleMix
    average_beta: float


class SelectedStocks(BaseModel):
    stocks: list[SelectedStock] = Field(..., min_length=4)
    total_candidates_analyzed: int = Field(..., ge=0)
    selection_summary: str
    diversification_check: StockDiversificationCheck


# ──────────────────────────────────────────────────────────────────────────
# 4. Portfolio construction
# ──────────────────────────────────────────────────────────────────────────

class CashReserve(BaseModel):
    amount: float = Field(..., ge=0)
    percentage: float = Field(..., ge=0, le=100)


class Position(BaseModel):
    symbol: str
    name: str
    sector: str
    shares: int = Field(..., ge=0, description="floor(allocated_amount / price)")
    price: float = Field(..., gt=0)
    value: float = Field(..., ge=0, description="shares * price")
    weight: float = Field(..., ge=0, le=100, description="value / total_capital * 100")
    allocation_rationale: Optional[str] = None


class PortfolioCharacteristics(BaseModel):
    weighted_beta: float
    weighted_dividend_yield: float
    number_of_positions: int = Field(..., ge=0)
    largest_position: float = Field(..., ge=0, le=100)
    defensive_allocation: float = Field(..., ge=0, le=100)
    growth_allocation: float = Field(..., ge=0, le=100)


class PortfolioDiversificationCheck(BaseModel):
    sector_concentration_ok: bool
    position_size_ok: bool
    correlation_ok: bool
    issues: list[str] = Field(default_factory=list)


class Portfolio(BaseModel):
    """Final capital allocation. NOTE: the LLM proposes weights/rationale, but
    the hard capital constraint (shares = floor(amount/price), invested + cash
    == total_capital) is *enforced deterministically* server-side after the
    agent runs — see ``portfolio_math.normalize_portfolio_to_capital``."""

    total_capital: float = Field(..., gt=0)
    currency: Currency = "USD"
    cash_reserve: CashReserve
    invested_capital: float = Field(..., ge=0)
    positions: list[Position] = Field(..., min_length=1)
    sector_allocation: dict[str, float] = Field(default_factory=dict)
    portfolio_characteristics: PortfolioCharacteristics
    diversification_check: PortfolioDiversificationCheck
    construction_notes: Optional[str] = None


# ──────────────────────────────────────────────────────────────────────────
# 5. Performance report
# ──────────────────────────────────────────────────────────────────────────

class PerformanceSummary(BaseModel):
    expected_annual_return: float = Field(..., description="Percentage")
    portfolio_volatility: float = Field(..., description="Annualised, percentage")
    sharpe_ratio: float
    portfolio_beta: float
    dividend_yield: float = Field(..., description="Weighted average, percentage")


class VaR95(BaseModel):
    percentage: float
    dollar_amount: float


class PerformanceRiskMetrics(BaseModel):
    volatility_assessment: Literal["low", "moderate", "high"]
    max_drawdown: float = Field(..., description="Percentage (negative)")
    var_95: VaR95
    risk_category: Literal["conservative", "moderate", "aggressive"]


class BenchmarkComparison(BaseModel):
    benchmark: str = "S&P 500 (SPY)"
    benchmark_return: float
    alpha: float
    relative_volatility: float
    outperformance_likelihood: str


class RiskReturnProfile(BaseModel):
    risk_score_alignment: Literal["matches user", "too_risky", "too_conservative"]
    profile_assessment: str


class PerformanceReport(BaseModel):
    summary: PerformanceSummary
    risk_metrics: PerformanceRiskMetrics
    benchmark_comparison: BenchmarkComparison
    risk_return_profile: RiskReturnProfile
    key_insights: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    data_quality_note: Optional[str] = None


# ──────────────────────────────────────────────────────────────────────────
# 6. Backtest results
# ──────────────────────────────────────────────────────────────────────────

class BacktestPeriod(BaseModel):
    start_date: str
    end_date: str
    trading_days: int = Field(..., ge=0)


class MonthReturn(BaseModel):
    month: str
    return_pct: float = Field(..., alias="return", description="Percentage")

    model_config = {"populate_by_name": True}


class PortfolioPerformance(BaseModel):
    total_return: float
    annualized_return: float
    volatility: float
    sharpe_ratio: float
    max_drawdown: float
    best_month: MonthReturn
    worst_month: MonthReturn
    positive_months: int = Field(..., ge=0)
    negative_months: int = Field(..., ge=0)


class BacktestBenchmark(BaseModel):
    benchmark: str = "S&P 500 (SPY)"
    benchmark_return: float
    excess_return: float
    benchmark_volatility: float
    information_ratio: float
    outperformed: bool


class StockReturn(BaseModel):
    symbol: str
    weight: float
    return_pct: float = Field(..., alias="return")
    contribution: float

    model_config = {"populate_by_name": True}


class BacktestRiskAnalysis(BaseModel):
    downside_deviation: float
    recovery_time_from_max_dd: str
    stress_test_notes: str


class ValidationSummary(BaseModel):
    model_validation: Literal["passes", "marginal", "fails"]
    key_findings: list[str] = Field(default_factory=list)
    confidence_level: Literal["high", "medium", "low"]
    caveats: list[str] = Field(default_factory=list)


class BacktestResults(BaseModel):
    backtest_period: BacktestPeriod
    portfolio_performance: PortfolioPerformance
    benchmark_comparison: BacktestBenchmark
    individual_stock_returns: list[StockReturn] = Field(default_factory=list)
    risk_analysis: BacktestRiskAnalysis
    validation_summary: ValidationSummary


# ──────────────────────────────────────────────────────────────────────────
# 7. Final report + bundled pipeline result
# ──────────────────────────────────────────────────────────────────────────

class FinalReport(BaseModel):
    """The report agent returns markdown. Wrapped in a model so the whole
    pipeline is uniformly typed/serializable and persistable."""

    markdown: str = Field(..., min_length=100, description="Client-ready markdown report")


class PipelineResult(BaseModel):
    """Everything the pipeline produces, fully typed. Persisted to SQLite and
    returned to the API/UI. Stages are Optional so a partial run is still
    representable (e.g. if a late stage fails)."""

    profile: InvestorProfile
    macro_outlook: Optional[MacroOutlook] = None
    top_sectors: Optional[TopSectors] = None
    selected_stocks: Optional[SelectedStocks] = None
    portfolio: Optional[Portfolio] = None
    performance_report: Optional[PerformanceReport] = None
    backtest_results: Optional[BacktestResults] = None
    final_report: Optional[FinalReport] = None


__all__ = [
    # leaf / shared
    "MarketSentiment", "EconomicCondition", "SectorType", "Currency",
    "InvestorProfile",
    # macro
    "EconomicSummary", "SectorImplications", "MacroOutlook",
    # sectors
    "SectorPick", "TopSectors",
    # stocks
    "StockKeyMetrics", "SelectedStock", "StyleMix",
    "StockDiversificationCheck", "SelectedStocks",
    # portfolio
    "CashReserve", "Position", "PortfolioCharacteristics",
    "PortfolioDiversificationCheck", "Portfolio",
    # performance
    "PerformanceSummary", "VaR95", "PerformanceRiskMetrics",
    "BenchmarkComparison", "RiskReturnProfile", "PerformanceReport",
    # backtest
    "BacktestPeriod", "MonthReturn", "PortfolioPerformance",
    "BacktestBenchmark", "StockReturn", "BacktestRiskAnalysis",
    "ValidationSummary", "BacktestResults",
    # final / bundle
    "FinalReport", "PipelineResult",
]
