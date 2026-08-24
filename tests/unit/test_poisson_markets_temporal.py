from __future__ import annotations

import polars as pl
from test_poisson_markets import _input

from football_prediction.features.poisson_markets import (
    build_poisson_markets_features,
)


def test_poisson_markets_ignore_outcomes_odds_and_market_columns() -> None:
    base = _input()
    leakage = base.with_columns(
        home_goals=pl.lit(99),
        away_goals=pl.lit(88),
        goals_for=pl.lit(77),
        goals_against=pl.lit(66),
        result=pl.lit("H"),
        odds_home=pl.lit(1.01),
        odds_draw=pl.lit(99.0),
        odds_away=pl.lit(99.0),
        market_prob_home=pl.lit(0.99),
        market_prob_draw=pl.lit(0.005),
        market_prob_away=pl.lit(0.005),
        market_margin=pl.lit(0.42),
    )

    expected = build_poisson_markets_features(base)
    actual = build_poisson_markets_features(leakage)

    assert actual.equals(expected)


def test_poisson_markets_output_contains_no_leakage_columns() -> None:
    result = build_poisson_markets_features(_input())

    forbidden = {
        "result",
        "home_goals",
        "away_goals",
        "goals_for",
        "goals_against",
        "odds_home",
        "odds_draw",
        "odds_away",
        "market_prob_home",
        "market_prob_draw",
        "market_prob_away",
        "market_margin",
    }

    assert forbidden.isdisjoint(result.columns)
