from __future__ import annotations

import math
from datetime import UTC, date, datetime

import polars as pl
import pytest
from scipy.stats import poisson

from football_prediction.features.poisson_markets import (
    POISSON_MARKET_COLUMNS,
    POISSON_MARKETS_OUTPUT_COLUMNS,
    build_poisson_markets_features,
    poisson_1x2_probabilities,
    poisson_btts_probabilities,
    poisson_market_probabilities,
    poisson_over_under_probabilities,
)


def _fixture(
    *,
    match_key: str = "m1",
    available: bool = True,
    lambda_home: float | None = 1.5,
    lambda_away: float | None = 1.0,
) -> dict[str, object]:
    return {
        "match_key": match_key,
        "source": "test",
        "source_snapshot_id": "snapshot",
        "source_fixture_id": match_key,
        "season_code": "2526",
        "league_code": "MX1",
        "league_name": "Liga MX",
        "match_date": date(2025, 7, 20),
        "event_time": datetime(2025, 7, 20, 20, tzinfo=UTC),
        "kickoff_time": "20:00",
        "home_team": "Alpha",
        "away_team": "Beta",
        "poisson_available": available,
        "lambda_home": lambda_home,
        "lambda_away": lambda_away,
    }


def _input() -> pl.DataFrame:
    return pl.DataFrame([
        _fixture(),
        _fixture(
            match_key="m2",
            available=False,
            lambda_home=None,
            lambda_away=None,
        ),
    ])


def _independent_1x2(
    lambda_home: float,
    lambda_away: float,
    max_goals: int = 40,
) -> dict[str, float]:
    home = [float(poisson.pmf(goal, lambda_home)) for goal in range(max_goals + 1)]
    away = [float(poisson.pmf(goal, lambda_away)) for goal in range(max_goals + 1)]
    home_win = 0.0
    draw = 0.0
    away_win = 0.0
    for home_goals, home_probability in enumerate(home):
        for away_goals, away_probability in enumerate(away):
            probability = home_probability * away_probability
            if home_goals > away_goals:
                home_win += probability
            elif home_goals == away_goals:
                draw += probability
            else:
                away_win += probability
    return {
        "home_win": home_win,
        "draw": draw,
        "away_win": away_win,
    }


def test_known_1x2_matches_independent_poisson_matrix() -> None:
    result = poisson_1x2_probabilities(1.5, 1.0)
    expected = _independent_1x2(1.5, 1.0)

    assert result["home_win"] == pytest.approx(expected["home_win"], abs=1e-12)
    assert result["draw"] == pytest.approx(expected["draw"], abs=1e-12)
    assert result["away_win"] == pytest.approx(expected["away_win"], abs=1e-12)


def test_1x2_sum_is_one_without_normalization() -> None:
    result = poisson_1x2_probabilities(1.5, 1.0)

    assert sum(result.values()) == pytest.approx(1.0, abs=1e-12)


def test_equal_lambdas_make_home_and_away_equal() -> None:
    result = poisson_1x2_probabilities(1.3, 1.3)

    assert result["home_win"] == pytest.approx(result["away_win"])


def test_swapping_lambdas_swaps_home_and_away_only() -> None:
    original = poisson_1x2_probabilities(1.7, 0.9)
    swapped = poisson_1x2_probabilities(0.9, 1.7)

    assert original["home_win"] == pytest.approx(swapped["away_win"])
    assert original["away_win"] == pytest.approx(swapped["home_win"])
    assert original["draw"] == pytest.approx(swapped["draw"])


def test_1x2_zero_zero_is_degenerate_draw() -> None:
    assert poisson_1x2_probabilities(0.0, 0.0) == {
        "home_win": 0.0,
        "draw": 1.0,
        "away_win": 0.0,
    }


def test_1x2_home_positive_away_zero_edge_case() -> None:
    result = poisson_1x2_probabilities(1.2, 0.0)
    draw = math.exp(-1.2)

    assert result["home_win"] == pytest.approx(1.0 - draw)
    assert result["draw"] == pytest.approx(draw)
    assert result["away_win"] == 0.0


def test_1x2_home_zero_away_positive_edge_case() -> None:
    result = poisson_1x2_probabilities(0.0, 1.2)
    draw = math.exp(-1.2)

    assert result["home_win"] == 0.0
    assert result["draw"] == pytest.approx(draw)
    assert result["away_win"] == pytest.approx(1.0 - draw)


@pytest.mark.parametrize("bad_lambda", [-0.1, math.nan, math.inf, -math.inf])
def test_invalid_1x2_lambda_fails(bad_lambda: float) -> None:
    with pytest.raises(ValueError, match="lambda_home"):
        poisson_1x2_probabilities(bad_lambda, 1.0)

    with pytest.raises(ValueError, match="lambda_away"):
        poisson_1x2_probabilities(1.0, bad_lambda)


def test_1x2_probabilities_are_finite_and_in_range() -> None:
    result = poisson_1x2_probabilities(1.5, 1.0)

    assert all(math.isfinite(value) for value in result.values())
    assert all(0 <= value <= 1 for value in result.values())


def test_over_under_2_5_matches_scipy_total_poisson() -> None:
    result = poisson_over_under_probabilities(1.5, 1.0, line=2.5)
    total = 2.5

    assert result["under"] == pytest.approx(float(poisson.cdf(2, total)))
    assert result["over"] == pytest.approx(float(poisson.sf(2, total)))


def test_over_under_sum_is_one() -> None:
    result = poisson_over_under_probabilities(1.5, 1.0, line=2.5)

    assert result["over"] + result["under"] == pytest.approx(1.0, abs=1e-12)


def test_over_under_zero_zero_is_all_under() -> None:
    result = poisson_over_under_probabilities(0.0, 0.0, line=2.5)

    assert result["under"] == 1.0
    assert result["over"] == 0.0


def test_over_under_invariant_to_lambda_swap() -> None:
    original = poisson_over_under_probabilities(1.8, 0.7, line=2.5)
    swapped = poisson_over_under_probabilities(0.7, 1.8, line=2.5)

    assert original == pytest.approx(swapped)


@pytest.mark.parametrize("line", [0.5, 1.5, 2.5, 3.5])
def test_half_goal_lines_are_valid(line: float) -> None:
    result = poisson_over_under_probabilities(1.0, 1.0, line=line)

    assert result["over"] + result["under"] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("line", [2.0, 3.0, -0.5, math.nan, math.inf])
def test_invalid_over_under_line_fails(line: float) -> None:
    with pytest.raises(ValueError):
        poisson_over_under_probabilities(1.0, 1.0, line=line)


def test_btts_formula_matches_inclusion_exclusion() -> None:
    result = poisson_btts_probabilities(1.5, 1.0)
    home_zero = math.exp(-1.5)
    away_zero = math.exp(-1.0)

    assert result["yes"] == pytest.approx((1 - home_zero) * (1 - away_zero))
    assert result["no"] == pytest.approx(home_zero + away_zero - home_zero * away_zero)


def test_btts_sum_is_one() -> None:
    result = poisson_btts_probabilities(1.5, 1.0)

    assert result["yes"] + result["no"] == pytest.approx(1.0, abs=1e-12)


def test_btts_zero_lambda_edges() -> None:
    assert poisson_btts_probabilities(0.0, 1.0)["yes"] == 0.0
    assert poisson_btts_probabilities(1.0, 0.0)["yes"] == 0.0
    assert poisson_btts_probabilities(0.0, 0.0) == {"yes": 0.0, "no": 1.0}


def test_btts_invariant_to_lambda_swap_and_in_range() -> None:
    original = poisson_btts_probabilities(1.8, 0.7)
    swapped = poisson_btts_probabilities(0.7, 1.8)

    assert original == pytest.approx(swapped)
    assert all(math.isfinite(value) for value in original.values())
    assert all(0 <= value <= 1 for value in original.values())


def test_combined_market_probability_keys() -> None:
    result = poisson_market_probabilities(1.5, 1.0)

    assert set(result) == set(POISSON_MARKET_COLUMNS) - {"poisson_markets_available"}


def test_dataset_builder_preserves_rows_and_match_key_uniqueness() -> None:
    result = build_poisson_markets_features(_input())

    assert result.height == 2
    assert result["match_key"].n_unique() == 2


def test_dataset_output_columns_and_metadata_are_safe() -> None:
    result = build_poisson_markets_features(_input())

    assert tuple(result.columns) == POISSON_MARKETS_OUTPUT_COLUMNS
    assert "lambda_home" not in result.columns
    assert "lambda_away" not in result.columns


def test_dataset_availability_and_null_policy() -> None:
    result = build_poisson_markets_features(_input()).sort("match_key")
    available = result.row(0, named=True)
    unavailable = result.row(1, named=True)

    assert available["poisson_markets_available"] is True
    for column in POISSON_MARKET_COLUMNS:
        if column != "poisson_markets_available":
            assert available[column] is not None

    assert unavailable["poisson_markets_available"] is False
    for column in POISSON_MARKET_COLUMNS:
        if column != "poisson_markets_available":
            assert unavailable[column] is None


def test_dataset_does_not_impute_missing_unavailable_lambdas() -> None:
    unavailable = pl.DataFrame([
        _fixture(available=False, lambda_home=None, lambda_away=None)
    ])

    row = build_poisson_markets_features(unavailable).row(0, named=True)

    assert row["poisson_markets_available"] is False
    assert row["poisson_prob_home_win"] is None


def test_shuffled_input_produces_deterministic_output() -> None:
    expected = build_poisson_markets_features(_input())
    actual = build_poisson_markets_features(_input().reverse())

    assert actual.equals(expected)


def test_duplicate_match_key_fails_fast() -> None:
    duplicated = pl.DataFrame([_fixture(), _fixture()])

    with pytest.raises(ValueError, match="one row per match_key"):
        build_poisson_markets_features(duplicated)


def test_available_row_with_null_lambda_fails_fast() -> None:
    invalid = pl.DataFrame([_fixture(lambda_home=None)])

    with pytest.raises(ValueError, match="both lambdas"):
        build_poisson_markets_features(invalid)


@pytest.mark.parametrize("bad_lambda", [-0.1, math.nan, math.inf])
def test_invalid_dataset_lambda_fails_fast(bad_lambda: float) -> None:
    invalid = pl.DataFrame([_fixture(lambda_home=bad_lambda)])

    with pytest.raises(ValueError, match="finite and >= 0"):
        build_poisson_markets_features(invalid)
