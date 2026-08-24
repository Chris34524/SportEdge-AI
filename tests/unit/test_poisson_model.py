from __future__ import annotations

import math
from datetime import UTC, date, datetime

import polars as pl
import pytest
from scipy.stats import poisson

from football_prediction.features.poisson_model import (
    POISSON_OUTPUT_COLUMNS,
    build_poisson_expected_goals_features,
    poisson_goal_probabilities,
    poisson_score_matrix,
)


def _metadata(
    *,
    match_key: str,
    team: str,
    opponent: str,
    venue: str,
) -> dict[str, object]:
    return {
        "match_key": match_key,
        "source": "test",
        "source_fixture_id": match_key,
        "source_snapshot_id": "snapshot",
        "season_code": "2526",
        "league_code": "MX1",
        "league_name": "Liga MX",
        "match_date": date(2025, 7, 20),
        "event_time": datetime(2025, 7, 20, 20, tzinfo=UTC),
        "kickoff_time": "20:00",
        "team": team,
        "opponent": opponent,
        "team_source_name": team,
        "opponent_source_name": opponent,
        "venue": venue,
        "is_home": venue == "HOME",
        "previous_match_date": date(2025, 7, 13),
        "matches_played_before": 20,
    }


def _strength() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                **_metadata(
                    match_key="m1",
                    team="Alpha",
                    opponent="Beta",
                    venue="HOME",
                ),
                "attack_strength_last_5": 1.2,
                "defense_concession_ratio_last_5": 0.8,
            },
            {
                **_metadata(
                    match_key="m1",
                    team="Beta",
                    opponent="Alpha",
                    venue="AWAY",
                ),
                "attack_strength_last_5": 1.1,
                "defense_concession_ratio_last_5": 1.4,
            },
        ]
    )


def _league_context() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                **_metadata(
                    match_key="m1",
                    team="Alpha",
                    opponent="Beta",
                    venue="HOME",
                ),
                "league_home_goals_avg_before": 1.5,
                "league_away_goals_avg_before": 1.0,
            },
            {
                **_metadata(
                    match_key="m1",
                    team="Beta",
                    opponent="Alpha",
                    venue="AWAY",
                ),
                "league_home_goals_avg_before": 1.5,
                "league_away_goals_avg_before": 1.0,
            },
        ]
    )


def _row() -> dict[str, object]:
    return build_poisson_expected_goals_features(
        _strength(),
        _league_context(),
    ).row(0, named=True)


def test_lambda_home_matches_manual_formula() -> None:
    assert _row()["lambda_home"] == pytest.approx(1.5 * 1.2 * 1.4)


def test_lambda_away_matches_manual_formula() -> None:
    assert _row()["lambda_away"] == pytest.approx(1.0 * 1.1 * 0.8)


def test_home_and_away_team_roles_are_preserved() -> None:
    row = _row()

    assert row["home_team"] == "Alpha"
    assert row["away_team"] == "Beta"


def test_lambda_home_uses_away_defense_not_home_defense() -> None:
    changed = _strength().with_columns(
        pl.when(pl.col("venue") == "AWAY")
        .then(pl.lit(2.0))
        .otherwise(pl.col("defense_concession_ratio_last_5"))
        .alias("defense_concession_ratio_last_5")
    )

    row = build_poisson_expected_goals_features(
        changed,
        _league_context(),
    ).row(0, named=True)

    assert row["lambda_home"] == pytest.approx(1.5 * 1.2 * 2.0)
    assert row["lambda_away"] == pytest.approx(1.0 * 1.1 * 0.8)


def test_lambda_away_uses_home_defense_not_away_defense() -> None:
    changed = _strength().with_columns(
        pl.when(pl.col("venue") == "HOME")
        .then(pl.lit(0.5))
        .otherwise(pl.col("defense_concession_ratio_last_5"))
        .alias("defense_concession_ratio_last_5")
    )

    row = build_poisson_expected_goals_features(
        changed,
        _league_context(),
    ).row(0, named=True)

    assert row["lambda_home"] == pytest.approx(1.5 * 1.2 * 1.4)
    assert row["lambda_away"] == pytest.approx(1.0 * 1.1 * 0.5)


def test_home_and_away_baselines_are_not_swapped() -> None:
    row = _row()

    assert row["lambda_home"] == pytest.approx(1.5 * 1.2 * 1.4)
    assert row["lambda_away"] == pytest.approx(1.0 * 1.1 * 0.8)


def test_lambda_zero_is_allowed() -> None:
    zero_attack = _strength().with_columns(
        pl.when(pl.col("venue") == "HOME")
        .then(pl.lit(0.0))
        .otherwise(pl.col("attack_strength_last_5"))
        .alias("attack_strength_last_5")
    )

    row = build_poisson_expected_goals_features(
        zero_attack,
        _league_context(),
    ).row(0, named=True)

    assert row["poisson_available"] is True
    assert row["lambda_home"] == 0.0
    assert row["lambda_away"] == pytest.approx(0.88)


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [
        ("attack_strength_last_5", -0.1),
        ("attack_strength_last_5", math.nan),
        ("attack_strength_last_5", math.inf),
    ],
)
def test_invalid_strength_inputs_fail(
    column: str,
    bad_value: float,
) -> None:
    bad = _strength().with_columns(
        pl.when(pl.col("venue") == "HOME")
        .then(pl.lit(bad_value))
        .otherwise(pl.col(column))
        .alias(column)
    )

    with pytest.raises(ValueError, match="finite and >= 0"):
        build_poisson_expected_goals_features(
            bad,
            _league_context(),
        )


@pytest.mark.parametrize(
    "column",
    [
        "attack_strength_last_5",
        "defense_concession_ratio_last_5",
    ],
)
def test_null_strength_input_makes_fixture_unavailable(column: str) -> None:
    missing = _strength().with_columns(
        pl.when(pl.col("venue") == "HOME")
        .then(None)
        .otherwise(pl.col(column))
        .alias(column)
    )

    row = build_poisson_expected_goals_features(
        missing,
        _league_context(),
    ).row(0, named=True)

    assert row["poisson_available"] is False
    assert row["lambda_home"] is None
    assert row["lambda_away"] is None


def test_null_league_baseline_makes_fixture_unavailable() -> None:
    missing = _league_context().with_columns(
        pl.when(pl.col("venue") == "HOME")
        .then(None)
        .otherwise(pl.col("league_home_goals_avg_before"))
        .alias("league_home_goals_avg_before")
    )

    row = build_poisson_expected_goals_features(
        _strength(),
        missing,
    ).row(0, named=True)

    assert row["poisson_available"] is False
    assert row["lambda_home"] is None
    assert row["lambda_away"] is None


def test_no_imputation_from_missing_inputs() -> None:
    missing = _strength().with_columns(
        pl.when(pl.col("venue") == "AWAY")
        .then(None)
        .otherwise(pl.col("attack_strength_last_5"))
        .alias("attack_strength_last_5")
    )

    row = build_poisson_expected_goals_features(
        missing,
        _league_context(),
    ).row(0, named=True)

    assert row["poisson_available"] is False
    assert row["lambda_home"] is None
    assert row["lambda_away"] is None


def test_deterministic_after_shuffle() -> None:
    expected = build_poisson_expected_goals_features(
        _strength(),
        _league_context(),
    )

    shuffled = build_poisson_expected_goals_features(
        _strength().reverse(),
        _league_context().reverse(),
    )

    assert shuffled.equals(expected)


def test_fixture_level_one_row_and_unique_match_key() -> None:
    result = build_poisson_expected_goals_features(
        _strength(),
        _league_context(),
    )

    assert result.height == 1
    assert result["match_key"].n_unique() == result.height


def test_invalid_home_away_structure_fails() -> None:
    invalid = _strength().with_columns(pl.lit("HOME").alias("venue"))

    with pytest.raises(ValueError, match="one HOME"):
        build_poisson_expected_goals_features(
            invalid,
            _league_context().with_columns(pl.lit("HOME").alias("venue")),
        )


def test_non_reciprocal_opponent_fails() -> None:
    invalid = _strength().with_columns(
        pl.when(pl.col("venue") == "AWAY")
        .then(pl.lit("Other"))
        .otherwise(pl.col("opponent"))
        .alias("opponent")
    )
    invalid_context = _league_context().with_columns(
        pl.when(pl.col("venue") == "AWAY")
        .then(pl.lit("Other"))
        .otherwise(pl.col("opponent"))
        .alias("opponent")
    )

    with pytest.raises(ValueError, match="reciprocal"):
        build_poisson_expected_goals_features(
            invalid,
            invalid_context,
        )


def test_output_metadata_is_safe_only() -> None:
    strength = _strength().with_columns(
        pl.lit(9).alias("home_goals"),
        pl.lit(2.0).alias("odds_home"),
        pl.lit(0.5).alias("market_prob_home"),
    )

    result = build_poisson_expected_goals_features(
        strength,
        _league_context(),
    )

    assert tuple(result.columns) == POISSON_OUTPUT_COLUMNS
    forbidden_fragments = ("goal", "odds", "market", "result")
    assert all(
        not any(fragment in column for fragment in forbidden_fragments)
        or column in {"lambda_home", "lambda_away"}
        for column in result.columns
    )


def test_pmf_matches_scipy() -> None:
    probabilities = poisson_goal_probabilities(1.7, max_goals=5)

    assert probabilities == pytest.approx(
        [float(poisson.pmf(goal, 1.7)) for goal in range(6)]
    )


def test_lambda_zero_distribution_is_degenerate_at_zero() -> None:
    probabilities = poisson_goal_probabilities(0.0, max_goals=4)

    assert probabilities == [1.0, 0.0, 0.0, 0.0, 0.0]


def test_distribution_probabilities_are_finite_non_negative_and_truncated() -> None:
    probabilities = poisson_goal_probabilities(2.4, max_goals=10)

    assert all(math.isfinite(probability) for probability in probabilities)
    assert all(probability >= 0 for probability in probabilities)
    assert sum(probabilities) <= 1.0


def test_truncated_mass_is_monotonic_with_max_goals() -> None:
    small = sum(poisson_goal_probabilities(2.4, max_goals=3))
    large = sum(poisson_goal_probabilities(2.4, max_goals=8))

    assert large >= small


def test_score_matrix_shape_and_outer_product() -> None:
    matrix = poisson_score_matrix(1.2, 0.8, max_goals=3)
    home = poisson_goal_probabilities(1.2, max_goals=3)
    away = poisson_goal_probabilities(0.8, max_goals=3)

    assert len(matrix) == 4
    assert all(len(row) == 4 for row in matrix)
    for actual_row, expected_row in zip(
        matrix,
        [[h * a for a in away] for h in home],
        strict=True,
    ):
        assert actual_row == pytest.approx(expected_row)


def test_score_matrix_values_and_mass() -> None:
    matrix = poisson_score_matrix(1.2, 0.8, max_goals=5)
    flat = [value for row in matrix for value in row]
    home_mass = sum(poisson_goal_probabilities(1.2, max_goals=5))
    away_mass = sum(poisson_goal_probabilities(0.8, max_goals=5))

    assert all(math.isfinite(value) for value in flat)
    assert all(value >= 0 for value in flat)
    assert sum(flat) == pytest.approx(home_mass * away_mass)


@pytest.mark.parametrize("max_goals", [-1, 1.5, True])
def test_invalid_max_goals_fails(max_goals: object) -> None:
    with pytest.raises(ValueError, match="max_goals"):
        poisson_goal_probabilities(1.0, max_goals=max_goals)  # type: ignore[arg-type]


@pytest.mark.parametrize("lambda_value", [-0.1, math.nan, math.inf])
def test_invalid_distribution_lambda_fails(lambda_value: float) -> None:
    with pytest.raises(ValueError, match="expected_goals"):
        poisson_goal_probabilities(lambda_value)

    with pytest.raises(ValueError, match="expected_goals"):
        poisson_score_matrix(lambda_value, 1.0)
