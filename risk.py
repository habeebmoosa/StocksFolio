"""
Risk scoring + investor-profile construction (autonomous / web path).

This is the authoritative server-side risk model (one of the three places the
formula must agree — see CLAUDE.md). Extracted from ``server.py`` so it is
reusable and unit-testable, and so it produces a typed ``InvestorProfile``.
"""

from __future__ import annotations

from schemas import InvestorProfile

_GOAL_SCORES = {
    "preserve_capital": 1, "income": 3, "balanced_growth": 5, "aggressive_growth": 8,
}
_HORIZON_SCORES = {
    "less_than_1_year": 1, "1_3_years": 3, "3_5_years": 5, "5_10_years": 7, "10_plus_years": 9,
}
_EXP_SCORES = {"none": 2, "beginner": 4, "intermediate": 6, "advanced": 8, "expert": 10}
_INCOME_SCORES = {
    "very_unstable": 2, "unstable": 4, "somewhat_unstable": 4, "stable": 6, "very_stable": 8,
}
_HORIZON_YEARS = {
    "less_than_1_year": 0.5, "1_3_years": 2, "3_5_years": 4, "5_10_years": 7, "10_plus_years": 15,
}
_CATEGORIES = [
    "Ultra Conservative", "Very Conservative", "Conservative",
    "Moderately Conservative", "Moderate", "Moderately Aggressive",
    "Growth", "Aggressive", "Very Aggressive", "Maximum Risk",
]


def _loss_score(max_loss: int) -> int:
    if max_loss >= 30:
        return 10
    if max_loss >= 20:
        return 7
    if max_loss >= 10:
        return 5
    if max_loss >= 5:
        return 3
    return 1


def calculate_risk_score(
    goal: str, max_loss: int, experience: str, horizon: str, income_stability: str = "stable"
) -> dict:
    """Average of 5 factors (goal, horizon, loss tolerance, experience, income),
    each on a 1-10 scale, rounded and clamped to 1-10."""
    goal_score = _GOAL_SCORES.get(goal, 5)
    horizon_score = _HORIZON_SCORES.get(horizon, 5)
    exp_score = _EXP_SCORES.get(experience, 6)
    income_score = _INCOME_SCORES.get(income_stability, 6)
    loss_score = _loss_score(max_loss)

    avg = (goal_score + horizon_score + loss_score + exp_score + income_score) / 5
    risk_score = max(1, min(10, round(avg)))
    return {
        "risk_score": risk_score,
        "risk_category": _CATEGORIES[risk_score - 1],
        "goal_score": goal_score,
        "horizon_score": horizon_score,
        "loss_score": loss_score,
        "experience_score": exp_score,
        "income_score": income_score,
    }


def build_investor_profile(
    *, capital: float, goal: str, horizon: str, max_loss: int,
    experience: str, income_stability: str,
) -> InvestorProfile:
    """Build a typed InvestorProfile from raw web-form inputs."""
    risk = calculate_risk_score(goal, max_loss, experience, horizon, income_stability)
    return InvestorProfile(
        capital=capital,
        investment_goal=goal,
        time_horizon=horizon,
        time_horizon_years=_HORIZON_YEARS.get(horizon, 5),
        risk_tolerance=max_loss,
        max_loss_percent=max_loss,
        investment_experience=experience,
        income_stability=income_stability,
        risk_score=risk["risk_score"],
        risk_category=risk["risk_category"],
        profile_summary=(
            f"{risk['risk_category']} investor, ${capital:,.0f} capital, "
            f"{goal.replace('_', ' ')} goal, {horizon.replace('_', ' ')} horizon."
        ),
    )


__all__ = ["calculate_risk_score", "build_investor_profile"]
