"""Offline tests for quant metrics (known-value + property checks)."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quant import metrics as M  # noqa: E402


class TestBasic:
    def test_annualized_return_and_vol(self):
        r = [0.001] * 252
        assert M.annualized_return(r) == pytest.approx(0.252, abs=1e-9)
        assert M.annualized_volatility(r) == pytest.approx(0.0, abs=1e-9)  # constant → 0 vol

    def test_max_drawdown_known_path(self):
        # equity: 1.1 → 0.55 → 0.605; peak 1.1; trough 0.55 → -50%
        r = [0.10, -0.50, 0.10]
        assert M.max_drawdown(r) == pytest.approx(-0.5, abs=1e-9)

    def test_cagr_doubles(self):
        # +100% over 252 days → CAGR ~ +100%
        r = [0.0] * 251 + [1.0]
        assert M.cagr(r) == pytest.approx(1.0, abs=1e-6)

    def test_sharpe_positive_for_positive_drift(self):
        rng = np.random.default_rng(0)
        r = rng.normal(0.0008, 0.01, 500)
        assert M.sharpe_ratio(r, rf=0.0) > 0

    def test_var_cvar_ordering(self):
        rng = np.random.default_rng(1)
        r = rng.normal(0, 0.02, 1000)
        var = M.value_at_risk(r, 0.95)
        cvar = M.conditional_var(r, 0.95)
        assert cvar <= var <= 0  # tail mean is at least as bad as the VaR threshold

    def test_beta_alpha_scaled_benchmark(self):
        rng = np.random.default_rng(2)
        bench = rng.normal(0.0004, 0.01, 400)
        r = 2.0 * bench
        beta, _ = M.beta_alpha(r, bench, rf=0.0)
        assert beta == pytest.approx(2.0, abs=0.05)


class TestSharpeProbabilities:
    def _good(self):
        rng = np.random.default_rng(7)
        return rng.normal(0.0009, 0.004, 1000)  # strong, reliable positive Sharpe

    def test_psr_in_unit_interval_and_high_for_good(self):
        psr = M.probabilistic_sharpe_ratio(self._good())
        assert 0.0 <= psr <= 1.0
        assert psr > 0.9  # clearly better than random

    def test_deflation_lowers_probability_with_more_trials(self):
        r = self._good()
        dsr_1 = M.deflated_sharpe_ratio(r, num_trials=1)
        dsr_50 = M.deflated_sharpe_ratio(r, num_trials=50)
        dsr_500 = M.deflated_sharpe_ratio(r, num_trials=500)
        assert dsr_1 >= dsr_50 >= dsr_500           # more search ⇒ higher bar
        assert dsr_1 == pytest.approx(M.probabilistic_sharpe_ratio(r), abs=1e-9)

    def test_compute_metrics_bundle(self):
        rng = np.random.default_rng(3)
        r = rng.normal(0.0006, 0.01, 504)
        bench = rng.normal(0.0004, 0.009, 504)
        m = M.compute_metrics(r, benchmark=bench, num_trials=20)
        for k in ["annualized_return", "sharpe_ratio", "sortino_ratio", "calmar_ratio",
                  "max_drawdown", "deflated_sharpe", "beta", "alpha"]:
            assert k in m
        assert 0.0 <= m["deflated_sharpe"] <= 1.0
