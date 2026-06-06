"""Tests for the risk-score model + profile builder (autonomous path)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from risk import build_investor_profile, calculate_risk_score  # noqa: E402


class TestRiskScore:
    def test_moderate_default(self):
        r = calculate_risk_score("balanced_growth", 15, "intermediate", "3_5_years", "stable")
        # (5+5+5+6+6)/5 = 5.4 → 5
        assert r["risk_score"] == 5
        assert r["risk_category"] == "Moderate"

    def test_very_conservative(self):
        r = calculate_risk_score("preserve_capital", 5, "none", "less_than_1_year", "very_unstable")
        # (1+1+3+2+2)/5 = 1.8 → 2
        assert r["risk_score"] == 2
        assert r["risk_category"] == "Very Conservative"

    def test_very_aggressive(self):
        r = calculate_risk_score("aggressive_growth", 30, "expert", "10_plus_years", "very_stable")
        # (8+9+10+10+8)/5 = 9
        assert r["risk_score"] == 9
        assert r["risk_category"] == "Very Aggressive"

    @pytest.mark.parametrize("loss,score", [(4, 1), (5, 3), (10, 5), (20, 7), (30, 10), (50, 10)])
    def test_loss_breakpoints(self, loss, score):
        # isolate loss factor by holding others at mid values
        r = calculate_risk_score("balanced_growth", loss, "intermediate", "3_5_years", "stable")
        assert r["loss_score"] == score

    def test_score_clamped_1_to_10(self):
        r = calculate_risk_score("preserve_capital", 4, "none", "less_than_1_year", "very_unstable")
        assert 1 <= r["risk_score"] <= 10


class TestProfileBuilder:
    def test_builds_typed_profile(self):
        p = build_investor_profile(
            capital=25000, goal="aggressive_growth", horizon="10_plus_years",
            max_loss=30, experience="advanced", income_stability="very_stable",
        )
        assert p.capital == 25000
        assert p.time_horizon_years == 15
        assert p.risk_score >= 7
        assert p.profile_summary and "capital" in p.profile_summary
