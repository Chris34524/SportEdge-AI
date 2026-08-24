from __future__ import annotations

import polars as pl
from test_poisson_model import _league_context, _strength

from football_prediction.features.poisson_model import (
    build_poisson_expected_goals_features,
)


def test_poisson_ignores_current_results_odds_and_market_columns() -> None:
    strength = _strength().with_columns()
    with_leakage = strength.with_columns()
    with_leakage = with_leakage.with_columns(
        home_goals=99,
        away_goals=88,
        goals_for=77,
        goals_against=66,
        result=pl.lit("H"),
        odds_home=1.01,
        odds_draw=99.0,
        odds_away=99.0,
        market_prob_home=0.99,
        market_margin=0.42,
    )

    expected = build_poisson_expected_goals_features(
        strength,
        _league_context(),
    )
    actual = build_poisson_expected_goals_features(
        with_leakage,
        _league_context(),
    )

    assert actual.equals(expected)


def test_poisson_uses_only_prior_certified_feature_columns() -> None:
    result = build_poisson_expected_goals_features(
        _strength(),
        _league_context(),
    )

    assert "home_goals" not in result.columns
    assert "away_goals" not in result.columns
    assert "goals_for" not in result.columns
    assert "goals_against" not in result.columns
    assert "odds_home" not in result.columns
    assert "market_prob_home" not in result.columns
