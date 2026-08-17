"""Build pre-match rolling form features using only prior observations.

For observation N, every feature follows ``value -> shift(1) -> rolling``.
Current-match outcomes are never included in that row's feature values.
"""

from __future__ import annotations

from typing import Final

import polars as pl

GROUP_COLUMNS: Final = ["league_code", "team"]
METADATA_COLUMNS: Final = (
    "match_key",
    "source",
    "source_fixture_id",
    "source_snapshot_id",
    "season_code",
    "league_code",
    "league_name",
    "match_date",
    "event_time",
    "kickoff_time",
    "team",
    "opponent",
    "team_source_name",
    "opponent_source_name",
    "venue",
    "is_home",
    "previous_match_date",
    "matches_played_before",
)
REQUIRED_COLUMNS: Final = set(METADATA_COLUMNS) | {
    "goals_for",
    "goals_against",
    "points",
    "win",
    "draw",
    "loss",
}
OPTIONAL_STAT_PAIRS: Final = {
    "shots": ("shots_for", "shots_against"),
    "shots_on_target": ("shots_on_target_for", "shots_on_target_against"),
    "corners": ("corners_for", "corners_against"),
}


def _require_columns(history: pl.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(history.columns)
    if missing:
        raise ValueError(f"team history is missing columns: {sorted(missing)}")


def _validate_same_day(history: pl.DataFrame) -> None:
    duplicates = (
        history.group_by([*GROUP_COLUMNS, "match_date"])
        .len()
        .filter(pl.col("len") > 1)
    )
    if duplicates.height:
        raise ValueError("ambiguous same-day team chronology")


def _previous_window(expression: pl.Expr, window_size: int) -> pl.Expr:
    return expression.shift(1).rolling_sum(window_size, min_samples=window_size).over(
        GROUP_COLUMNS
    )


def _availability_expression(window_size: int) -> pl.Expr:
    return (
        (pl.col("match_date").cum_count().over(GROUP_COLUMNS) - 1)
        .clip(upper_bound=window_size)
        .alias(f"matches_available_last_{window_size}")
    )


def _result_feature_expressions(window_size: int) -> list[pl.Expr]:
    points_sum = _previous_window(pl.col("points"), window_size)
    wins_sum = _previous_window(pl.col("win").cast(pl.Int64), window_size)
    draws_sum = _previous_window(pl.col("draw").cast(pl.Int64), window_size)
    losses_sum = _previous_window(pl.col("loss").cast(pl.Int64), window_size)
    goals_for_sum = _previous_window(pl.col("goals_for"), window_size)
    goals_against_sum = _previous_window(pl.col("goals_against"), window_size)
    difference_sum = _previous_window(
        pl.col("goals_for") - pl.col("goals_against"),
        window_size,
    )
    suffix = f"last_{window_size}"
    return [
        _availability_expression(window_size),
        points_sum.alias(f"points_sum_{suffix}"),
        (points_sum / window_size).alias(f"ppg_{suffix}"),
        wins_sum.alias(f"wins_{suffix}"),
        draws_sum.alias(f"draws_{suffix}"),
        losses_sum.alias(f"losses_{suffix}"),
        goals_for_sum.alias(f"goals_for_sum_{suffix}"),
        goals_against_sum.alias(f"goals_against_sum_{suffix}"),
        (goals_for_sum / window_size).alias(f"goals_for_avg_{suffix}"),
        (goals_against_sum / window_size).alias(f"goals_against_avg_{suffix}"),
        difference_sum.alias(f"goal_difference_sum_{suffix}"),
        (difference_sum / window_size).alias(f"goal_difference_avg_{suffix}"),
    ]


def _optional_stat_expressions(history: pl.DataFrame, window_size: int) -> list[pl.Expr]:
    expressions: list[pl.Expr] = []
    suffix = f"last_{window_size}"
    for family, columns in OPTIONAL_STAT_PAIRS.items():
        available = [column for column in columns if column in history.columns]
        if not available:
            continue
        support = (
            pl.all_horizontal([pl.col(column).is_not_null() for column in available])
            .cast(pl.Int64)
            .shift(1)
            .fill_null(0)
            .rolling_sum(window_size, min_samples=1)
            .over(GROUP_COLUMNS)
            .alias(f"{family}_observations_{suffix}")
        )
        expressions.append(support)
        for column in available:
            direction = column.removeprefix(f"{family}_")
            expressions.append(
                pl.col(column)
                .shift(1)
                .rolling_mean(window_size, min_samples=window_size)
                .over(GROUP_COLUMNS)
                .alias(f"{family}_{direction}_avg_{suffix}")
            )
    return expressions


def build_rolling_form_features(
    history: pl.DataFrame,
    window_size: int = 5,
) -> pl.DataFrame:
    """Return deterministic pre-match form features for each team-match row."""
    if window_size < 1:
        raise ValueError("window_size must be at least 1")
    _require_columns(history)
    _validate_same_day(history)
    ordered = history.sort([*GROUP_COLUMNS, "match_date"])
    features = ordered.with_columns(
        [
            *_result_feature_expressions(window_size),
            *_optional_stat_expressions(ordered, window_size),
        ]
    )
    return features.select(
        [
            *METADATA_COLUMNS,
            *[column for column in features.columns if column.endswith(f"last_{window_size}")],
        ]
    )