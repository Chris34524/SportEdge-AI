"""Pre-match Poisson expected goals and reusable goal distributions."""

from __future__ import annotations

import math
from typing import Final

import polars as pl
from scipy.stats import poisson  # type: ignore[import-untyped]

from football_prediction.features.rolling_form import METADATA_COLUMNS

IDENTITY_COLUMNS: Final = (
    "match_key",
    "team",
    "venue",
)

SAFE_FIXTURE_METADATA_COLUMNS: Final = (
    "match_key",
    "source",
    "source_snapshot_id",
    "source_fixture_id",
    "season_code",
    "league_code",
    "league_name",
    "match_date",
    "event_time",
    "kickoff_time",
)

STRENGTH_INPUT_COLUMNS: Final = (
    "attack_strength_last_5",
    "defense_concession_ratio_last_5",
)

LEAGUE_BASELINE_COLUMNS: Final = (
    "league_home_goals_avg_before",
    "league_away_goals_avg_before",
)

REQUIRED_STRENGTH_COLUMNS: Final = set(METADATA_COLUMNS) | set(
    STRENGTH_INPUT_COLUMNS
)

REQUIRED_LEAGUE_CONTEXT_COLUMNS: Final = set(METADATA_COLUMNS) | set(
    LEAGUE_BASELINE_COLUMNS
)

POISSON_OUTPUT_COLUMNS: Final = (
    *SAFE_FIXTURE_METADATA_COLUMNS,
    "home_team",
    "away_team",
    "poisson_available",
    "lambda_home",
    "lambda_away",
)

OUTPUT_SORT_COLUMNS: Final = (
    "league_code",
    "match_date",
    "match_key",
)


def _require_columns(
    frame: pl.DataFrame,
    required: set[str],
    *,
    label: str,
) -> None:
    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"{label} is missing columns: "
            f"{sorted(missing)}"
        )


def _validate_unique_identity(
    frame: pl.DataFrame,
    *,
    label: str,
) -> None:
    duplicates = (
        frame.group_by(list(IDENTITY_COLUMNS))
        .len()
        .filter(pl.col("len") != 1)
    )

    if duplicates.height:
        raise ValueError(
            f"{label} must contain exactly one row "
            "per match_key + team + venue"
        )


def _validate_numeric_domain(
    frame: pl.DataFrame,
    columns: tuple[str, ...],
    *,
    label: str,
) -> None:
    invalid_expression = pl.any_horizontal(
        [
            pl.col(column).is_not_null()
            & (
                ~pl.col(column).is_finite()
                | (pl.col(column) < 0)
            )
            for column in columns
        ]
    )

    invalid = frame.filter(invalid_expression)

    if invalid.height:
        raise ValueError(
            f"{label} inputs must be finite and >= 0 "
            "when present"
        )


def _validate_metadata_alignment(
    strength: pl.DataFrame,
    league_context: pl.DataFrame,
) -> None:
    left = strength.select(list(METADATA_COLUMNS)).sort(
        list(IDENTITY_COLUMNS)
    )
    right = league_context.select(list(METADATA_COLUMNS)).sort(
        list(IDENTITY_COLUMNS)
    )

    if not left.equals(right):
        raise ValueError(
            "attack-defense strength and league context "
            "metadata are not aligned"
        )


def _validate_match_structure(
    frame: pl.DataFrame,
) -> None:
    structure = frame.group_by("match_key").agg(
        pl.len().alias("row_count"),
        (
            (pl.col("venue") == "HOME")
            .fill_null(False)
            .cast(pl.Int64)
            .sum()
        ).alias("home_count"),
        (
            (pl.col("venue") == "AWAY")
            .fill_null(False)
            .cast(pl.Int64)
            .sum()
        ).alias("away_count"),
        pl.col("team").n_unique().alias("team_count"),
        pl.col("league_code").n_unique().alias("league_count"),
        pl.col("match_date").n_unique().alias("match_date_count"),
        pl.col("source").n_unique().alias("source_count"),
        pl.col("source_snapshot_id").n_unique().alias("snapshot_count"),
        pl.col("season_code").n_unique().alias("season_count"),
        pl.col("league_name").n_unique().alias("league_name_count"),
        pl.col("league_code").null_count().alias("league_nulls"),
        pl.col("match_date").null_count().alias("match_date_nulls"),
    )

    invalid = structure.filter(
        (pl.col("row_count") != 2)
        | (pl.col("home_count") != 1)
        | (pl.col("away_count") != 1)
        | (pl.col("team_count") != 2)
        | (pl.col("league_count") != 1)
        | (pl.col("match_date_count") != 1)
        | (pl.col("source_count") != 1)
        | (pl.col("snapshot_count") != 1)
        | (pl.col("season_count") != 1)
        | (pl.col("league_name_count") != 1)
        | (pl.col("league_nulls") != 0)
        | (pl.col("match_date_nulls") != 0)
    )

    if invalid.height:
        raise ValueError(
            "each match_key must contain exactly one HOME "
            "and one AWAY row with aligned fixture metadata"
        )


def _validate_fixture_pairs(
    fixtures: pl.DataFrame,
) -> None:
    invalid = fixtures.filter(
        (pl.col("home_team") != pl.col("away_opponent"))
        | (pl.col("away_team") != pl.col("home_opponent"))
    )

    if invalid.height:
        raise ValueError(
            "HOME/AWAY rows must contain reciprocal opponents"
        )


def build_poisson_expected_goals_features(
    strength: pl.DataFrame,
    league_context: pl.DataFrame,
) -> pl.DataFrame:
    """Build fixture-level pre-match Poisson expected goals."""
    _require_columns(
        strength,
        REQUIRED_STRENGTH_COLUMNS,
        label="attack-defense strength",
    )
    _require_columns(
        league_context,
        REQUIRED_LEAGUE_CONTEXT_COLUMNS,
        label="league context",
    )
    _validate_unique_identity(
        strength,
        label="attack-defense strength",
    )
    _validate_unique_identity(
        league_context,
        label="league context",
    )
    _validate_metadata_alignment(
        strength,
        league_context,
    )
    _validate_match_structure(
        strength
    )
    _validate_numeric_domain(
        strength,
        STRENGTH_INPUT_COLUMNS,
        label="Poisson strength",
    )
    _validate_numeric_domain(
        league_context,
        LEAGUE_BASELINE_COLUMNS,
        label="Poisson league baseline",
    )

    joined = strength.select(
        [
            *METADATA_COLUMNS,
            *STRENGTH_INPUT_COLUMNS,
        ]
    ).join(
        league_context.select(
            [
                *IDENTITY_COLUMNS,
                *LEAGUE_BASELINE_COLUMNS,
            ]
        ),
        on=list(IDENTITY_COLUMNS),
        how="inner",
        validate="1:1",
    )

    if (
        joined.height != strength.height
        or joined.height != league_context.height
    ):
        raise ValueError(
            "attack-defense strength and league context "
            "identity sets are not aligned"
        )

    home = joined.filter(pl.col("venue") == "HOME").select(
        [
            *SAFE_FIXTURE_METADATA_COLUMNS,
            pl.col("team").alias("home_team"),
            pl.col("opponent").alias("home_opponent"),
            pl.col("attack_strength_last_5").alias("home_attack"),
            pl.col("defense_concession_ratio_last_5").alias(
                "home_defense"
            ),
            "league_home_goals_avg_before",
            "league_away_goals_avg_before",
        ]
    )

    away = joined.filter(pl.col("venue") == "AWAY").select(
        [
            "match_key",
            pl.col("team").alias("away_team"),
            pl.col("opponent").alias("away_opponent"),
            pl.col("attack_strength_last_5").alias("away_attack"),
            pl.col("defense_concession_ratio_last_5").alias(
                "away_defense"
            ),
            pl.col("league_home_goals_avg_before").alias(
                "away_league_home_goals_avg_before"
            ),
            pl.col("league_away_goals_avg_before").alias(
                "away_league_away_goals_avg_before"
            ),
        ]
    )

    fixtures = home.join(
        away,
        on="match_key",
        how="inner",
        validate="1:1",
    )

    if fixtures.height != joined["match_key"].n_unique():
        raise ValueError(
            "fixture-level HOME/AWAY pairing is incomplete"
        )

    _validate_fixture_pairs(
        fixtures
    )

    baseline_mismatch = fixtures.filter(
        (
            pl.col("league_home_goals_avg_before")
            != pl.col("away_league_home_goals_avg_before")
        )
        | (
            pl.col("league_away_goals_avg_before")
            != pl.col("away_league_away_goals_avg_before")
        )
    )

    if baseline_mismatch.height:
        raise ValueError(
            "HOME/AWAY league baselines must match inside fixture"
        )

    required_inputs = (
        "league_home_goals_avg_before",
        "league_away_goals_avg_before",
        "home_attack",
        "home_defense",
        "away_attack",
        "away_defense",
    )

    available = pl.all_horizontal(
        [
            pl.col(column).is_not_null()
            for column in required_inputs
        ]
    )

    features = fixtures.with_columns(
        available.alias("poisson_available")
    ).with_columns(
        pl.when(pl.col("poisson_available"))
        .then(
            pl.col("league_home_goals_avg_before")
            * pl.col("home_attack")
            * pl.col("away_defense")
        )
        .otherwise(None)
        .alias("lambda_home"),
        pl.when(pl.col("poisson_available"))
        .then(
            pl.col("league_away_goals_avg_before")
            * pl.col("away_attack")
            * pl.col("home_defense")
        )
        .otherwise(None)
        .alias("lambda_away"),
    )

    _validate_numeric_domain(
        features,
        ("lambda_home", "lambda_away"),
        label="Poisson lambda",
    )

    return features.select(list(POISSON_OUTPUT_COLUMNS)).sort(
        list(OUTPUT_SORT_COLUMNS)
    )


def _validate_expected_goals(
    expected_goals: float,
) -> None:
    if (
        not math.isfinite(expected_goals)
        or expected_goals < 0
    ):
        raise ValueError(
            "expected_goals must be finite and >= 0"
        )


def _validate_max_goals(
    max_goals: int,
) -> None:
    if (
        isinstance(max_goals, bool)
        or not isinstance(max_goals, int)
        or max_goals < 0
    ):
        raise ValueError(
            "max_goals must be an integer >= 0"
        )


def poisson_goal_probabilities(
    expected_goals: float,
    max_goals: int = 10,
) -> list[float]:
    """Return the unrenormalized Poisson PMF for goals 0..max_goals.

    The returned probabilities intentionally keep their truncated mass;
    callers can compute tail mass as 1 - sum(probabilities).
    """
    _validate_expected_goals(
        expected_goals
    )
    _validate_max_goals(
        max_goals
    )

    probabilities = [
        float(
            poisson.pmf(
                goals,
                expected_goals,
            )
        )
        for goals in range(max_goals + 1)
    ]

    if any(
        (
            not math.isfinite(probability)
            or probability < 0
        )
        for probability in probabilities
    ):
        raise ValueError(
            "Poisson probabilities must be finite and >= 0"
        )

    return probabilities


def poisson_score_matrix(
    lambda_home: float,
    lambda_away: float,
    max_goals: int = 10,
) -> list[list[float]]:
    """Return independent HOME/AWAY score probabilities for 0..max_goals."""
    home_probabilities = poisson_goal_probabilities(
        lambda_home,
        max_goals=max_goals,
    )
    away_probabilities = poisson_goal_probabilities(
        lambda_away,
        max_goals=max_goals,
    )

    return [
        [
            home_probability * away_probability
            for away_probability in away_probabilities
        ]
        for home_probability in home_probabilities
    ]
