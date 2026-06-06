"""
Deterministic portfolio optimization (PyPortfolioOpt).

The LLM proposes *which* method/constraints fit the investor; this module
computes the actual weights. Methods: max-Sharpe, min-volatility, HRP
(hierarchical risk parity), min-CVaR. Method + weight cap default from the
risk score. Defensive: falls back to HRP → equal-weight on any solver failure
(singular covariance, no asset above the risk-free rate, too few points).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Protocol

import numpy as np
import pandas as pd

log = logging.getLogger("stocksfolio.quant.optimize")


class PriceSeriesLike(Protocol):
    """Anything with a ``bars`` list of objects exposing ``.date`` and ``.close``
    (e.g. ``marketdata.types.PriceSeries``)."""
    bars: list

RISK_FREE = 0.04

# risk_score → (default method, max single-name weight)
def _profile_for(risk_score: int) -> tuple[str, float]:
    if risk_score <= 3:
        return "min_volatility", 0.10
    if risk_score <= 6:
        return "max_sharpe", 0.20
    return "max_sharpe", 0.35


@dataclass
class OptimizationResult:
    weights: dict[str, float]
    method: str
    expected_annual_return: float
    annual_volatility: float
    sharpe: float
    note: str = ""
    fallback: bool = False
    extras: dict = field(default_factory=dict)


def prices_frame(series_map: dict[str, PriceSeriesLike]) -> pd.DataFrame:
    """Build a dates×symbols adjusted-close DataFrame from PriceSeries-likes,
    aligned on common dates (inner join), dropping rows with any NaN."""
    cols = {}
    for sym, s in series_map.items():
        bars = getattr(s, "bars", None) or []
        if not bars:
            continue
        cols[sym.upper()] = pd.Series(
            {b.date: b.close for b in bars}, dtype=float
        )
    if not cols:
        return pd.DataFrame()
    df = pd.DataFrame(cols).sort_index()
    return df.dropna(how="any")


def _equal_weight(symbols: list[str]) -> dict[str, float]:
    n = len(symbols) or 1
    return {s: round(1.0 / n, 4) for s in symbols}


def optimize_weights(
    prices: pd.DataFrame,
    risk_score: int = 5,
    method: Optional[str] = None,
    max_weight: Optional[float] = None,
    rf: float = RISK_FREE,
) -> OptimizationResult:
    """Optimize long-only weights over the price history in ``prices``."""
    symbols = [str(c) for c in prices.columns]
    default_method, default_cap = _profile_for(risk_score)
    method = method or default_method
    cap = max_weight or default_cap
    # ensure the cap can't make the problem infeasible (n * cap >= 1)
    if cap * len(symbols) < 1.0:
        cap = min(1.0, round(1.0 / len(symbols) + 0.05, 4)) if symbols else 1.0

    if prices.empty or len(symbols) < 2 or len(prices) < 30:
        return OptimizationResult(
            _equal_weight(symbols), "equal_weight", 0.0, 0.0, 0.0,
            note="insufficient price history for optimization", fallback=True,
        )

    try:
        from pypfopt import expected_returns, risk_models
        from pypfopt.efficient_frontier import EfficientFrontier

        mu = expected_returns.mean_historical_return(prices)
        S = risk_models.CovarianceShrinkage(prices).ledoit_wolf()
        returns = prices.pct_change().dropna()

        if method == "hrp":
            from pypfopt.hierarchical_portfolio import HRPOpt
            hrp = HRPOpt(returns)
            raw = hrp.optimize()
            perf = hrp.portfolio_performance(risk_free_rate=rf)
            weights = raw
        elif method == "min_cvar":
            from pypfopt.efficient_frontier import EfficientCVaR
            ec = EfficientCVaR(mu, returns, weight_bounds=(0, cap))
            ec.min_cvar()
            weights = ec.clean_weights()
            r = float(np.dot(list(weights.values()), mu.reindex(weights.keys()).values))
            perf = (r, 0.0, 0.0)
        else:
            ef = EfficientFrontier(mu, S, weight_bounds=(0, cap))
            if method == "min_volatility":
                ef.min_volatility()
            else:
                method = "max_sharpe"
                ef.max_sharpe(risk_free_rate=rf)
            weights = ef.clean_weights()
            perf = ef.portfolio_performance(risk_free_rate=rf)

        nonzero = {s: round(float(w), 4) for s, w in weights.items() if w and w > 1e-4}
        if not nonzero:
            raise ValueError("optimizer returned all-zero weights")
        # renormalize after dropping tiny weights
        total = sum(nonzero.values())
        nonzero = {s: round(w / total, 4) for s, w in nonzero.items()}
        return OptimizationResult(
            nonzero, method,
            round(float(perf[0]), 4), round(float(perf[1]), 4), round(float(perf[2]), 3),
        )
    except Exception as e:  # noqa: BLE001
        log.warning("optimization (%s) failed: %s — falling back", method, e)
        # try HRP once, else equal weight
        try:
            from pypfopt.hierarchical_portfolio import HRPOpt
            returns = prices.pct_change().dropna()
            raw = HRPOpt(returns).optimize()
            nz = {s: round(float(w), 4) for s, w in raw.items() if w and w > 1e-4}
            total = sum(nz.values()) or 1.0
            nz = {s: round(w / total, 4) for s, w in nz.items()}
            return OptimizationResult(nz, "hrp", 0.0, 0.0, 0.0,
                                      note=f"fallback from {method}: {e}", fallback=True)
        except Exception as e2:  # noqa: BLE001
            return OptimizationResult(_equal_weight(symbols), "equal_weight", 0.0, 0.0, 0.0,
                                      note=f"fallback: {e2}", fallback=True)


__all__ = ["optimize_weights", "prices_frame", "OptimizationResult", "RISK_FREE"]
