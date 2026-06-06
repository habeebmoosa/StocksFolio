"""Offline tests for the deterministic backtester (synthetic prices)."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant.backtest import run_backtest  # noqa: E402


def _prices(seed=1, n_days=400, drifts=(0.0008, 0.0004)):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days).strftime("%Y-%m-%d")
    cols = {}
    for i, d in enumerate(drifts):
        cols[f"S{i}"] = 100 * np.cumprod(1 + rng.normal(d, 0.01, n_days))
    return pd.DataFrame(cols, index=dates)


class TestBacktest:
    def test_basic_outcome_fields(self):
        px = _prices()
        out = run_backtest(px, {"S0": 0.5, "S1": 0.5})
        assert out.trading_days == len(px)
        assert out.start_date and out.end_date
        assert -1.0 <= out.max_drawdown <= 0.0
        assert 0.0 <= out.probabilistic_sharpe <= 1.0
        assert out.equity_curve and "value" in out.equity_curve[0]
        assert len(out.caveats) >= 3  # honest about limitations

    def test_benchmark_comparison(self):
        px = _prices()
        spy = px["S1"]  # use the lower-drift asset as benchmark
        out = run_backtest(px, {"S0": 1.0}, benchmark=spy)  # all-in the higher-drift asset
        assert out.benchmark_total_return is not None
        assert out.beta is not None and out.alpha is not None
        # S0 has higher drift than the S1 benchmark → should outperform on this seed
        assert out.outperformed is True
        assert out.excess_return == pytest.approx(out.total_return - out.benchmark_total_return, abs=1e-6)

    def test_transaction_costs_reduce_return(self):
        px = _prices()
        w = {"S0": 0.5, "S1": 0.5}
        no_cost = run_backtest(px, w, rebalance="M", cost_bps=0.0)
        with_cost = run_backtest(px, w, rebalance="M", cost_bps=50.0)
        assert with_cost.total_return < no_cost.total_return  # turnover cost drags

    def test_monthly_stats_consistent(self):
        out = run_backtest(_prices(), {"S0": 0.5, "S1": 0.5})
        assert out.positive_months + out.negative_months > 0
        assert 0.0 <= out.win_rate <= 1.0
        assert out.best_month["return"] >= out.worst_month["return"]

    def test_insufficient_data_guarded(self):
        px = _prices(n_days=1)
        out = run_backtest(px, {"S0": 1.0})
        assert out.trading_days == 0 and out.caveats
