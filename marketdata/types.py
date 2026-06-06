"""Typed market-data records (provider-agnostic)."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PriceBar:
    date: str  # ISO YYYY-MM-DD
    open: float
    high: float
    low: float
    close: float
    volume: int = 0


@dataclass
class PriceSeries:
    symbol: str
    bars: list[PriceBar]  # chronological, oldest first
    source: str = ""

    @property
    def closes(self) -> list[float]:
        return [b.close for b in self.bars]

    @property
    def daily_returns(self) -> list[float]:
        c = self.closes
        return [(c[i] - c[i - 1]) / c[i - 1] for i in range(1, len(c)) if c[i - 1]]

    def stats(self) -> dict:
        """Annualised return/volatility + total return over the series."""
        rets = self.daily_returns
        if not rets:
            return {"data_points": len(self.bars)}
        mean = statistics.mean(rets)
        vol = statistics.stdev(rets) if len(rets) > 1 else 0.0
        closes = self.closes
        total = (closes[-1] - closes[0]) / closes[0] if closes and closes[0] else 0.0
        return {
            "data_points": len(self.bars),
            "start_date": self.bars[0].date,
            "end_date": self.bars[-1].date,
            "start_price": round(closes[0], 4),
            "end_price": round(closes[-1], 4),
            "mean_daily_return": round(mean, 6),
            "daily_volatility": round(vol, 6),
            "annualized_return": round(mean * 252, 4),
            "annualized_volatility": round(vol * (252 ** 0.5), 4),
            "total_return": round(total, 4),
        }


@dataclass
class FundamentalSnapshot:
    """Company fundamentals. EDGAR supplies the audited financials; price-derived
    ratios (P/E, dividend yield, market cap, beta) are filled by the service when
    a price series is available."""

    symbol: str
    name: str = ""
    sector: str = ""
    source: str = ""
    as_of: str = ""  # latest fiscal period end (YYYY-MM-DD)

    # EDGAR-derived (audited financials)
    revenue: Optional[float] = None
    net_income: Optional[float] = None
    gross_profit: Optional[float] = None
    stockholders_equity: Optional[float] = None
    eps: Optional[float] = None
    shares_outstanding: Optional[float] = None
    dividends_per_share: Optional[float] = None
    revenue_growth: Optional[float] = None       # YoY %
    profit_margin: Optional[float] = None         # %
    return_on_equity: Optional[float] = None      # %

    # price-derived (composed by the service)
    price: Optional[float] = None
    pe_ratio: Optional[float] = None
    dividend_yield: Optional[float] = None         # %
    market_cap: Optional[float] = None
    beta: Optional[float] = None

    def to_dict(self) -> dict:
        from dataclasses import asdict
        return asdict(self)


@dataclass
class MacroSeries:
    series_id: str
    observations: list[tuple[str, float]]  # (date, value), chronological
    source: str = "FRED"

    @property
    def latest(self) -> Optional[float]:
        return self.observations[-1][1] if self.observations else None

    @property
    def latest_date(self) -> Optional[str]:
        return self.observations[-1][0] if self.observations else None

    def yoy_change(self) -> Optional[float]:
        """Approx year-over-year % change using ~12 monthly obs back."""
        obs = self.observations
        if len(obs) < 13:
            return None
        cur, prev = obs[-1][1], obs[-13][1]
        return round((cur - prev) / prev * 100, 2) if prev else None


@dataclass
class MacroIndicators:
    """Bundle of macro readings + a derived market-outlook score (0-100)."""

    gdp_growth: Optional[float] = None
    inflation: Optional[float] = None
    unemployment: Optional[float] = None
    interest_rate: Optional[float] = None
    consumer_sentiment: Optional[float] = None
    as_of: dict = field(default_factory=dict)   # series_id -> date
    source: str = "FRED"
    market_outlook: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        from dataclasses import asdict
        return asdict(self)


__all__ = ["PriceBar", "PriceSeries", "FundamentalSnapshot", "MacroSeries", "MacroIndicators"]
