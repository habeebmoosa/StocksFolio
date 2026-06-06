"""
Performance & risk metrics (deterministic, tested).

Operates on a series of *periodic* returns (daily by default). Includes the
standard risk-adjusted ratios plus the Probabilistic and Deflated Sharpe Ratio
(Bailey & López de Prado, 2014) — the latter discounts a Sharpe ratio for
the number of strategy configurations tried, guarding against backtest overfit.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
from scipy import stats

TRADING_DAYS = 252
_EULER_MASCHERONI = 0.5772156649015329


def _clean(returns: Sequence[float]) -> np.ndarray:
    return np.asarray([r for r in returns if r is not None], dtype=float)


def annualized_return(returns: Sequence[float], periods: int = TRADING_DAYS) -> float:
    r = _clean(returns)
    return float(r.mean() * periods) if r.size else 0.0


def annualized_volatility(returns: Sequence[float], periods: int = TRADING_DAYS) -> float:
    r = _clean(returns)
    return float(r.std(ddof=1) * math.sqrt(periods)) if r.size > 1 else 0.0


def equity_curve(returns: Sequence[float], start: float = 1.0) -> np.ndarray:
    r = _clean(returns)
    return start * np.cumprod(1.0 + r)


def cagr(returns: Sequence[float], periods: int = TRADING_DAYS) -> float:
    r = _clean(returns)
    if r.size == 0:
        return 0.0
    growth = float(np.prod(1.0 + r))
    if growth <= 0:
        return -1.0
    return growth ** (periods / r.size) - 1.0


def max_drawdown(returns: Sequence[float]) -> float:
    """Largest peak-to-trough decline of the equity curve (negative fraction)."""
    eq = equity_curve(returns)
    if eq.size == 0:
        return 0.0
    peak = np.maximum.accumulate(eq)
    return float((eq / peak - 1.0).min())


def downside_deviation(returns: Sequence[float], mar: float = 0.0,
                       periods: int = TRADING_DAYS) -> float:
    r = _clean(returns)
    if r.size == 0:
        return 0.0
    downside = np.minimum(r - mar, 0.0)
    return float(math.sqrt((downside ** 2).mean()) * math.sqrt(periods))


def sharpe_ratio(returns: Sequence[float], rf: float = 0.04,
                 periods: int = TRADING_DAYS) -> float:
    vol = annualized_volatility(returns, periods)
    return (annualized_return(returns, periods) - rf) / vol if vol else 0.0


def sortino_ratio(returns: Sequence[float], rf: float = 0.04,
                  periods: int = TRADING_DAYS) -> float:
    dd = downside_deviation(returns, periods=periods)
    return (annualized_return(returns, periods) - rf) / dd if dd else 0.0


def calmar_ratio(returns: Sequence[float], periods: int = TRADING_DAYS) -> float:
    mdd = abs(max_drawdown(returns))
    return cagr(returns, periods) / mdd if mdd else 0.0


def value_at_risk(returns: Sequence[float], level: float = 0.95) -> float:
    r = _clean(returns)
    if r.size == 0:
        return 0.0
    return float(np.percentile(r, (1 - level) * 100))


def conditional_var(returns: Sequence[float], level: float = 0.95) -> float:
    r = _clean(returns)
    if r.size == 0:
        return 0.0
    var = value_at_risk(r, level)
    tail = r[r <= var]
    return float(tail.mean()) if tail.size else var


def beta_alpha(returns: Sequence[float], benchmark: Sequence[float],
               rf: float = 0.04, periods: int = TRADING_DAYS) -> tuple[float, float]:
    r = _clean(returns)
    b = _clean(benchmark)
    n = min(r.size, b.size)
    if n < 3:
        return 1.0, 0.0
    r, b = r[-n:], b[-n:]
    var_b = b.var(ddof=1)
    beta = float(np.cov(r, b, ddof=1)[0, 1] / var_b) if var_b else 1.0
    alpha = annualized_return(r, periods) - (rf + beta * (annualized_return(b, periods) - rf))
    return round(beta, 4), round(alpha, 4)


# ── Probabilistic / Deflated Sharpe Ratio ────────────────────────────────────
def _per_period_sharpe(r: np.ndarray) -> float:
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if sd else 0.0


def probabilistic_sharpe_ratio(returns: Sequence[float], sr_benchmark: float = 0.0) -> float:
    """P(true Sharpe > sr_benchmark), accounting for skew & kurtosis of returns.

    ``sr_benchmark`` is a *per-period* Sharpe (0 = "better than random").
    Returns a probability in [0, 1].
    """
    r = _clean(returns)
    n = r.size
    if n < 3:
        return 0.0
    sr = _per_period_sharpe(r)
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))  # normal => 3
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    return float(stats.norm.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / denom))


def deflated_sharpe_ratio(returns: Sequence[float], num_trials: int = 1) -> float:
    """Deflated Sharpe Ratio: PSR against the Sharpe expected from the *best* of
    ``num_trials`` configurations under the null. Higher num_trials ⇒ a higher
    bar, so an over-searched strategy is penalised. Returns a probability.

    The deflation benchmark SR0 uses the asymptotic SE of the Sharpe estimator
    as the cross-trial spread (a standard, documented approximation when the
    full trial set isn't retained).
    """
    r = _clean(returns)
    n = r.size
    if n < 3 or num_trials < 1:
        return 0.0
    sr = _per_period_sharpe(r)
    var_sr = (1 + 0.5 * sr ** 2) / n  # asymptotic variance of the SR estimator
    sigma_sr = math.sqrt(max(var_sr, 1e-12))
    if num_trials == 1:
        sr0 = 0.0
    else:
        z1 = stats.norm.ppf(1 - 1.0 / num_trials)
        z2 = stats.norm.ppf(1 - 1.0 / (num_trials * math.e))
        sr0 = sigma_sr * ((1 - _EULER_MASCHERONI) * z1 + _EULER_MASCHERONI * z2)
    return probabilistic_sharpe_ratio(r, sr_benchmark=sr0)


def compute_metrics(returns: Sequence[float], benchmark: Optional[Sequence[float]] = None,
                    rf: float = 0.04, periods: int = TRADING_DAYS,
                    num_trials: int = 1) -> dict:
    """Bundle of metrics for a return series, vs an optional benchmark."""
    r = _clean(returns)
    out = {
        "data_points": int(r.size),
        "annualized_return": round(annualized_return(r, periods), 4),
        "annualized_volatility": round(annualized_volatility(r, periods), 4),
        "cagr": round(cagr(r, periods), 4),
        "sharpe_ratio": round(sharpe_ratio(r, rf, periods), 3),
        "sortino_ratio": round(sortino_ratio(r, rf, periods), 3),
        "calmar_ratio": round(calmar_ratio(r, periods), 3),
        "max_drawdown": round(max_drawdown(r), 4),
        "var_95": round(value_at_risk(r, 0.95), 4),
        "cvar_95": round(conditional_var(r, 0.95), 4),
        "probabilistic_sharpe": round(probabilistic_sharpe_ratio(r), 4),
        "deflated_sharpe": round(deflated_sharpe_ratio(r, num_trials), 4),
        "num_trials": num_trials,
    }
    if benchmark is not None:
        beta, alpha = beta_alpha(r, benchmark, rf, periods)
        out["beta"] = beta
        out["alpha"] = alpha
        out["benchmark_return"] = round(annualized_return(benchmark, periods), 4)
    return out


__all__ = [
    "annualized_return", "annualized_volatility", "equity_curve", "cagr",
    "max_drawdown", "downside_deviation", "sharpe_ratio", "sortino_ratio",
    "calmar_ratio", "value_at_risk", "conditional_var", "beta_alpha",
    "probabilistic_sharpe_ratio", "deflated_sharpe_ratio", "compute_metrics",
    "TRADING_DAYS",
]
