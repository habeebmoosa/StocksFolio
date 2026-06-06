"""Offline tests for the PyPortfolioOpt-backed optimizer (synthetic prices)."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from marketdata.types import PriceBar, PriceSeries  # noqa: E402
from quant.optimize import OptimizationResult, optimize_weights, prices_frame  # noqa: E402


def _synthetic_prices(n_assets=8, n_days=300, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days).strftime("%Y-%m-%d")
    cols = {}
    for i in range(n_assets):
        drift = 0.0002 + i * 0.00005
        vol = 0.008 + (i % 3) * 0.004
        rets = rng.normal(drift, vol, n_days)
        cols[f"S{i}"] = 100 * np.cumprod(1 + rets)
    return pd.DataFrame(cols, index=dates)


class TestOptimize:
    @pytest.mark.parametrize("method", ["max_sharpe", "min_volatility", "hrp", "min_cvar"])
    def test_methods_run_and_weights_valid(self, method):
        prices = _synthetic_prices()
        res = optimize_weights(prices, risk_score=5, method=method)
        assert isinstance(res, OptimizationResult)
        assert not res.fallback, res.note
        assert res.method == method
        assert res.weights and abs(sum(res.weights.values()) - 1.0) < 0.01
        assert all(w > 0 for w in res.weights.values())

    def test_weight_cap_respected(self):
        prices = _synthetic_prices(n_assets=8)
        res = optimize_weights(prices, risk_score=5, method="min_volatility")  # cap 0.20
        assert max(res.weights.values()) <= 0.20 + 0.02  # cap + tiny renorm tolerance

    def test_risk_profile_selects_method(self):
        prices = _synthetic_prices()
        assert optimize_weights(prices, risk_score=2).method == "min_volatility"
        assert optimize_weights(prices, risk_score=5).method == "max_sharpe"
        assert optimize_weights(prices, risk_score=9).method == "max_sharpe"

    def test_fallback_on_too_few_assets(self):
        prices = _synthetic_prices(n_assets=1)
        res = optimize_weights(prices, risk_score=5)
        assert res.fallback and res.method == "equal_weight"

    def test_fallback_on_too_few_points(self):
        prices = _synthetic_prices(n_assets=5, n_days=10)
        res = optimize_weights(prices, risk_score=5)
        assert res.fallback


class TestPricesFrame:
    def test_builds_aligned_frame(self):
        a = PriceSeries("A", [PriceBar("2026-01-02", 0, 0, 0, 10, 0),
                              PriceBar("2026-01-03", 0, 0, 0, 11, 0)], "t")
        b = PriceSeries("B", [PriceBar("2026-01-02", 0, 0, 0, 20, 0),
                              PriceBar("2026-01-03", 0, 0, 0, 19, 0)], "t")
        df = prices_frame({"A": a, "B": b})
        assert list(df.columns) == ["A", "B"]
        assert df.shape == (2, 2)
        assert df.loc["2026-01-03", "A"] == 11

    def test_inner_join_drops_unaligned(self):
        a = PriceSeries("A", [PriceBar("2026-01-02", 0, 0, 0, 10, 0),
                              PriceBar("2026-01-03", 0, 0, 0, 11, 0)], "t")
        b = PriceSeries("B", [PriceBar("2026-01-03", 0, 0, 0, 20, 0)], "t")  # missing 01-02
        df = prices_frame({"A": a, "B": b})
        assert df.shape == (1, 2)  # only the common date survives
