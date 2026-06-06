"""
Deterministic backtester (transaction-cost aware, benchmark-relative).

Applies target weights to real historical prices, optionally rebalancing on a
schedule (charging turnover cost), builds an equity curve, and computes the
full metrics bundle vs a benchmark (SPY). Honest about its limits: this is a
hindsight backtest (today's weights on past prices); pair it with the
point-in-time universe to reduce survivorship/look-ahead bias.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from . import metrics as M


@dataclass
class BacktestOutcome:
    start_date: str
    end_date: str
    trading_days: int
    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float
    probabilistic_sharpe: float
    deflated_sharpe: float
    benchmark_total_return: Optional[float] = None
    excess_return: Optional[float] = None
    beta: Optional[float] = None
    alpha: Optional[float] = None
    outperformed: Optional[bool] = None
    best_month: dict = field(default_factory=dict)
    worst_month: dict = field(default_factory=dict)
    positive_months: int = 0
    negative_months: int = 0
    win_rate: float = 0.0
    rebalance: str = "none"
    cost_bps: float = 0.0
    equity_curve: list = field(default_factory=list)
    caveats: list = field(default_factory=list)

    def to_dict(self) -> dict:
        from dataclasses import asdict
        return asdict(self)


def _rebalance_flags(dates: pd.DatetimeIndex, freq: str) -> np.ndarray:
    """True on the last trading day of each month ('M') or quarter ('Q')."""
    if freq not in ("M", "Q"):
        return np.zeros(len(dates), dtype=bool)
    key = dates.to_period("M" if freq == "M" else "Q")
    # last row of each period (next period differs or end of series)
    flags = np.zeros(len(dates), dtype=bool)
    for i in range(len(dates)):
        if i == len(dates) - 1 or key[i] != key[i + 1]:
            flags[i] = True
    return flags


def run_backtest(prices: pd.DataFrame, weights: dict[str, float],
                 benchmark: Optional[pd.Series] = None, rebalance: str = "none",
                 cost_bps: float = 10.0, rf: float = 0.04,
                 num_trials: int = 1) -> BacktestOutcome:
    """Backtest target ``weights`` over ``prices`` (dates×symbols), optionally
    rebalancing ('none'|'M'|'Q') with ``cost_bps`` turnover cost."""
    syms = [s for s in weights if s in prices.columns]
    px = prices[syms].dropna(how="any")
    if px.empty or len(px) < 2 or not syms:
        return BacktestOutcome("", "", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                               caveats=["insufficient price data for backtest"])

    dates = pd.to_datetime(px.index)
    asset_ret = px.pct_change().fillna(0.0).to_numpy()
    w = np.array([weights[s] for s in syms], dtype=float)
    w = w / w.sum()
    cost_rate = cost_bps / 10000.0
    reb = _rebalance_flags(dates, rebalance)

    holdings = w.copy()          # dollar value per asset, total starts at 1.0
    equity = np.empty(len(px))
    for t in range(len(px)):
        if t > 0:
            holdings = holdings * (1.0 + asset_ret[t])
        if reb[t] and t > 0:
            total = holdings.sum()
            target = total * w
            turnover = np.abs(target - holdings).sum() / total if total else 0.0
            total_after = total * (1.0 - turnover * cost_rate)
            holdings = total_after * w
        equity[t] = holdings.sum()

    eq = pd.Series(equity, index=dates)
    port_ret = eq.pct_change().fillna(0.0).to_numpy()[1:]

    bench_ret = None
    bench_total = beta = alpha = excess = None
    outperformed = None
    if benchmark is not None and len(benchmark) > 1:
        b = pd.Series(benchmark.values, index=pd.to_datetime(benchmark.index)).reindex(dates).ffill()
        bser = b.pct_change().dropna()
        bench_ret = bser.to_numpy()
        bench_total = float(b.iloc[-1] / b.iloc[0] - 1) if b.iloc[0] else None
        beta, alpha = M.beta_alpha(port_ret, bench_ret, rf)

    total_return = float(eq.iloc[-1] / eq.iloc[0] - 1)
    if bench_total is not None:
        excess = round(total_return - bench_total, 4)
        outperformed = total_return > bench_total

    # monthly stats
    monthly = eq.resample("ME").last().pct_change().dropna()
    best = worst = {}
    pos = neg = 0
    if not monthly.empty:
        pos = int((monthly > 0).sum())
        neg = int((monthly <= 0).sum())
        best = {"month": monthly.idxmax().strftime("%Y-%m"), "return": round(float(monthly.max()), 4)}
        worst = {"month": monthly.idxmin().strftime("%Y-%m"), "return": round(float(monthly.min()), 4)}

    curve = [{"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 4)}
             for d, v in eq.resample("ME").last().dropna().items()]

    return BacktestOutcome(
        start_date=dates[0].strftime("%Y-%m-%d"),
        end_date=dates[-1].strftime("%Y-%m-%d"),
        trading_days=len(px),
        total_return=round(total_return, 4),
        cagr=round(M.cagr(port_ret), 4),
        annualized_volatility=round(M.annualized_volatility(port_ret), 4),
        sharpe=round(M.sharpe_ratio(port_ret, rf), 3),
        sortino=round(M.sortino_ratio(port_ret, rf), 3),
        calmar=round(M.calmar_ratio(port_ret), 3),
        max_drawdown=round(M.max_drawdown(port_ret), 4),
        probabilistic_sharpe=round(M.probabilistic_sharpe_ratio(port_ret), 4),
        deflated_sharpe=round(M.deflated_sharpe_ratio(port_ret, num_trials), 4),
        benchmark_total_return=round(bench_total, 4) if bench_total is not None else None,
        excess_return=excess, beta=beta, alpha=alpha, outperformed=outperformed,
        best_month=best, worst_month=worst, positive_months=pos, negative_months=neg,
        win_rate=round(pos / (pos + neg), 3) if (pos + neg) else 0.0,
        rebalance=rebalance, cost_bps=cost_bps,
        equity_curve=curve,
        caveats=[
            "Hindsight backtest: current target weights applied to past prices.",
            "Excludes slippage, taxes, and intra-period drift beyond modeled turnover cost.",
            "Survivorship/look-ahead bias possible unless a point-in-time universe is used.",
        ],
    )


__all__ = ["run_backtest", "BacktestOutcome"]
