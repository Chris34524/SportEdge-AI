"""Build venue-specific pre-match form using only prior matches at that venue."""

from __future__ import annotations

from typing import Final

import polars as pl

from football_prediction.features.rolling_form import (
    METADATA_COLUMNS,
    OPTIONAL_STAT_PAIRS,
)

ROLLING_GROUP_COLUMNS: Final = [
    "league_code",
    "team",
    "venue",
]

TEMPORAL_IDENTITY_COLUMNS: Final = [
    "league_code",
    "team",
    "match_date",
]
REQUIRED_COLUMNS = set(METADATA_COLUMNS) | {
    "goals_for", "goals_against", "points", "win", "draw", "loss",
}


def _validate(history: pl.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(history.columns)
    if missing:
        raise ValueError(f"team history is missing columns: {sorted(missing)}")
    duplicates = (
        history.group_by(TEMPORAL_IDENTITY_COLUMNS)
        .len()
        .filter(pl.col("len") > 1)
    )
    if duplicates.height:
        raise ValueError("ambiguous same-day team chronology")


def _previous_sum(expression: pl.Expr, window_size: int) -> pl.Expr:
    return expression.shift(1).rolling_sum(window_size, min_samples=window_size).over(ROLLING_GROUP_COLUMNS)


def build_home_away_form_features(history: pl.DataFrame, window_size: int = 5) -> pl.DataFrame:
    """Return venue-specific pre-match features; current outcomes never enter a row."""
    if window_size < 1:
        raise ValueError("window_size must be at least 1")
    _validate(history)
    ordered = history.sort([*ROLLING_GROUP_COLUMNS, "match_date"])
    suffix = f"last_{window_size}"
    points = _previous_sum(pl.col("points"), window_size)
    wins = _previous_sum(pl.col("win").cast(pl.Int64), window_size)
    draws = _previous_sum(pl.col("draw").cast(pl.Int64), window_size)
    losses = _previous_sum(pl.col("loss").cast(pl.Int64), window_size)
    goals_for = _previous_sum(pl.col("goals_for"), window_size)
    goals_against = _previous_sum(pl.col("goals_against"), window_size)
    difference = _previous_sum(pl.col("goals_for") - pl.col("goals_against"), window_size)
    expressions: list[pl.Expr] = [
        ((pl.col("match_date").cum_count().over(ROLLING_GROUP_COLUMNS) - 1).clip(upper_bound=window_size)).alias(
            f"venue_matches_available_{suffix}"
        ),
        points.alias(f"venue_points_sum_{suffix}"),
        (points / window_size).alias(f"venue_ppg_{suffix}"),
        wins.alias(f"venue_wins_{suffix}"),
        draws.alias(f"venue_draws_{suffix}"),
        losses.alias(f"venue_losses_{suffix}"),
        goals_for.alias(f"venue_goals_for_sum_{suffix}"),
        goals_against.alias(f"venue_goals_against_sum_{suffix}"),
        (goals_for / window_size).alias(f"venue_goals_for_avg_{suffix}"),
        (goals_against / window_size).alias(f"venue_goals_against_avg_{suffix}"),
        (difference / window_size).alias(f"venue_goal_difference_avg_{suffix}"),
    ]
    for family, columns in OPTIONAL_STAT_PAIRS.items():
        available = [column for column in columns if column in ordered.columns]
        if not available:
            continue
        expressions.append(
            pl.all_horizontal([pl.col(column).is_not_null() for column in available])
            .cast(pl.Int64).shift(1).fill_null(0).rolling_sum(window_size, min_samples=1)
            .over(ROLLING_GROUP_COLUMNS).alias(f"venue_{family}_observations_{suffix}")
        )
        for column in available:
            direction = column.removeprefix(f"{family}_")
            expressions.append(
                pl.col(column).shift(1).rolling_mean(window_size, min_samples=window_size)
                .over(ROLLING_GROUP_COLUMNS).alias(f"venue_{family}_{direction}_avg_{suffix}")
            )
    features = ordered.with_columns(expressions)
    return features.select([
        *METADATA_COLUMNS,
        *[column for column in features.columns if column.startswith("venue_") and column.endswith(suffix)],
    ])