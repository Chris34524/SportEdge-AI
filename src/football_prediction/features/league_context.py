"""Build date-safe, prior-only league context features."""

from __future__ import annotations

from typing import Final

import polars as pl

from football_prediction.features.rolling_form import METADATA_COLUMNS

LEAGUE_FEATURES: Final = (
    "league_matches_before",
    "league_home_goals_avg_before",
    "league_away_goals_avg_before",
    "league_total_goals_avg_before",
    "league_home_win_rate_before",
    "league_draw_rate_before",
    "league_away_win_rate_before",
    "league_btts_rate_before",
    "league_over_2_5_rate_before",
)

REQUIRED_COLUMNS: Final = set(METADATA_COLUMNS) | {
    "goals_for",
    "goals_against",
}

OUTPUT_SORT_COLUMNS: Final = [
    "league_code",
    "match_date",
    "match_key",
    "venue",
    "team",
]


def _require_columns(history: pl.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(history.columns)

    if missing:
        raise ValueError(
            "team history is missing columns: "
            f"{sorted(missing)}"
        )


def _validate_match_structure(history: pl.DataFrame) -> None:
    structure = history.group_by("match_key").agg(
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
        pl.col("league_code").n_unique().alias("league_count"),
        pl.col("match_date").n_unique().alias("match_date_count"),
        pl.col("league_code").null_count().alias("league_nulls"),
        pl.col("match_date").null_count().alias("match_date_nulls"),
    )

    invalid = structure.filter(
        (pl.col("row_count") != 2)
        | (pl.col("home_count") != 1)
        | (pl.col("away_count") != 1)
        | (pl.col("league_count") != 1)
        | (pl.col("match_date_count") != 1)
        | (pl.col("league_nulls") != 0)
        | (pl.col("match_date_nulls") != 0)
    )

    if invalid.height:
        raise ValueError(
            "each match_key must contain exactly "
            "one HOME and one AWAY row with one "
            "league_code and one match_date"
        )


def _match_rows(history: pl.DataFrame) -> pl.DataFrame:
    _require_columns(history)
    _validate_match_structure(history)

    home = history.filter(pl.col("venue") == "HOME").select(
        "match_key",
        "league_code",
        "match_date",
        pl.col("goals_for").alias("home_goals"),
        pl.col("goals_against").alias("home_goals_against"),
    )

    away = history.filter(pl.col("venue") == "AWAY").select(
        "match_key",
        pl.col("goals_for").alias("away_goals"),
        pl.col("goals_against").alias("away_goals_against"),
    )

    matches = home.join(
        away,
        on="match_key",
        validate="1:1",
    )

    inconsistent = matches.filter(
        pl.any_horizontal(
            [
                pl.col("home_goals").is_null(),
                pl.col("home_goals_against").is_null(),
                pl.col("away_goals").is_null(),
                pl.col("away_goals_against").is_null(),
                pl.col("home_goals") != pl.col("away_goals_against"),
                pl.col("home_goals_against") != pl.col("away_goals"),
            ]
        )
    )

    if inconsistent.height:
        raise ValueError(
            "inconsistent HOME/AWAY goals inside match_key"
        )

    return matches.select(
        "match_key",
        "league_code",
        "match_date",
        "home_goals",
        "away_goals",
    )


def _build_prior_context(matches: pl.DataFrame) -> pl.DataFrame:
    match_level = matches.with_columns(
        (
            pl.col("home_goals") + pl.col("away_goals")
        ).alias("total_goals"),
        (pl.col("home_goals") > pl.col("away_goals"))
        .cast(pl.Int64)
        .alias("home_win"),
        (pl.col("home_goals") == pl.col("away_goals"))
        .cast(pl.Int64)
        .alias("draw"),
        (pl.col("home_goals") < pl.col("away_goals"))
        .cast(pl.Int64)
        .alias("away_win"),
        (
            (pl.col("home_goals") > 0)
            & (pl.col("away_goals") > 0)
        )
        .cast(pl.Int64)
        .alias("btts"),
    ).with_columns(
        (pl.col("total_goals") >= 3)
        .cast(pl.Int64)
        .alias("over_2_5")
    )

    daily = (
        match_level.group_by(
            ["league_code", "match_date"]
        )
        .agg(
            pl.len().alias("matches"),
            pl.col("home_goals").sum(),
            pl.col("away_goals").sum(),
            pl.col("total_goals").sum(),
            pl.col("home_win").sum(),
            pl.col("draw").sum(),
            pl.col("away_win").sum(),
            pl.col("btts").sum(),
            pl.col("over_2_5").sum(),
        )
        .sort(["league_code", "match_date"])
    )

    cumulative_columns = (
        "home_goals",
        "away_goals",
        "total_goals",
        "home_win",
        "draw",
        "away_win",
        "btts",
        "over_2_5",
    )

    prior = (
        daily.with_columns(
            pl.col("matches")
            .cum_sum()
            .shift(1)
            .over("league_code")
            .fill_null(0)
            .alias("league_matches_before"),
            *[
                pl.col(column)
                .cum_sum()
                .shift(1)
                .over("league_code")
                .fill_null(0)
                .alias(f"prior_{column}")
                for column in cumulative_columns
            ],
        )
        .with_columns(
            *[
                pl.when(
                    pl.col("league_matches_before") > 0
                )
                .then(
                    pl.col(f"prior_{column}")
                    / pl.col("league_matches_before")
                )
                .otherwise(None)
                .alias(feature)
                for column, feature in (
                    ("home_goals", "league_home_goals_avg_before"),
                    ("away_goals", "league_away_goals_avg_before"),
                    ("total_goals", "league_total_goals_avg_before"),
                    ("home_win", "league_home_win_rate_before"),
                    ("draw", "league_draw_rate_before"),
                    ("away_win", "league_away_win_rate_before"),
                    ("btts", "league_btts_rate_before"),
                    ("over_2_5", "league_over_2_5_rate_before"),
                )
            ]
        )
        .select(
            "league_code",
            "match_date",
            *LEAGUE_FEATURES,
        )
    )

    duplicates = (
        prior.group_by(["league_code", "match_date"])
        .len()
        .filter(pl.col("len") != 1)
    )

    if duplicates.height:
        raise RuntimeError(
            "league context must contain exactly "
            "one baseline per league_code + match_date"
        )

    return prior


def build_league_context_features(
    history: pl.DataFrame,
) -> pl.DataFrame:
    """Return prior-date league context on each team-match row."""
    matches = _match_rows(history)
    prior = _build_prior_context(matches)

    metadata = history.select(
        list(METADATA_COLUMNS)
    )

    features = metadata.join(
        prior,
        on=["league_code", "match_date"],
        validate="m:1",
    )

    if features.height != history.height:
        raise RuntimeError(
            "league context changed team-history row count"
        )

    return features.sort(OUTPUT_SORT_COLUMNS)
