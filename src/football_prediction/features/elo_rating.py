"""Point-in-time Elo ratings for football teams."""

from __future__ import annotations

import math
from typing import Final

import polars as pl

from football_prediction.features.rolling_form import (
    METADATA_COLUMNS,
)

INITIAL_RATING_DEFAULT: Final = 1500.0
K_FACTOR_DEFAULT: Final = 20.0
ELO_SCALE: Final = 400.0

IDENTITY_COLUMNS: Final = (
    "match_key",
    "team",
    "venue",
)

TEMPORAL_IDENTITY_COLUMNS: Final = (
    "league_code",
    "team",
    "match_date",
)

ELO_FEATURES: Final = (
    "elo_rating_pre",
    "elo_matches_before",
)

OUTPUT_SORT_COLUMNS: Final = (
    "league_code",
    "match_date",
    "match_key",
    "venue",
    "team",
)

REQUIRED_COLUMNS: Final = (
    set(METADATA_COLUMNS)
    | {
        "goals_for",
        "goals_against",
    }
)


def expected_elo_score(
    rating: float,
    opponent_rating: float,
) -> float:
    """Return the standard Elo expected score."""
    return 1.0 / (
        1.0
        + 10.0
        ** (
            (
                opponent_rating
                - rating
            )
            / ELO_SCALE
        )
    )


def _require_columns(
    history: pl.DataFrame,
) -> None:
    missing = REQUIRED_COLUMNS - set(
        history.columns
    )

    if missing:
        raise ValueError(
            "team history is missing columns: "
            f"{sorted(missing)}"
        )


def _validate_parameters(
    *,
    initial_rating: float,
    k_factor: float,
) -> None:
    if (
        not math.isfinite(initial_rating)
        or initial_rating <= 0
    ):
        raise ValueError(
            "initial_rating must be finite and > 0"
        )

    if (
        not math.isfinite(k_factor)
        or k_factor <= 0
    ):
        raise ValueError(
            "k_factor must be finite and > 0"
        )


def _validate_same_day_team_identity(
    history: pl.DataFrame,
) -> None:
    ambiguous = (
        history
        .group_by(
            list(
                TEMPORAL_IDENTITY_COLUMNS
            )
        )
        .len()
        .filter(
            pl.col("len") > 1
        )
    )

    if ambiguous.height:
        raise ValueError(
            "same team appears more than once "
            "inside league_code + match_date"
        )


def _match_rows(
    history: pl.DataFrame,
) -> pl.DataFrame:
    structure = (
        history
        .group_by("match_key")
        .agg(
            pl.len().alias(
                "row_count"
            ),
            (
                (pl.col("venue") == "HOME")
                .cast(pl.Int64)
                .sum()
            ).alias(
                "home_count"
            ),
            (
                (pl.col("venue") == "AWAY")
                .cast(pl.Int64)
                .sum()
            ).alias(
                "away_count"
            ),
            pl.col(
                "league_code"
            )
            .n_unique()
            .alias(
                "league_count"
            ),
            pl.col(
                "match_date"
            )
            .n_unique()
            .alias(
                "date_count"
            ),
        )
    )

    malformed = structure.filter(
        (pl.col("row_count") != 2)
        | (pl.col("home_count") != 1)
        | (pl.col("away_count") != 1)
        | (pl.col("league_count") != 1)
        | (pl.col("date_count") != 1)
    )

    if malformed.height:
        raise ValueError(
            "each match_key must contain "
            "exactly one HOME and one AWAY row"
        )

    home = (
        history
        .filter(
            pl.col("venue") == "HOME"
        )
        .select(
            "match_key",
            "league_code",
            "match_date",
            pl.col("team").alias(
                "home_team"
            ),
            pl.col("goals_for").alias(
                "home_goals"
            ),
            pl.col(
                "goals_against"
            ).alias(
                "home_goals_against"
            ),
        )
    )

    away = (
        history
        .filter(
            pl.col("venue") == "AWAY"
        )
        .select(
            "match_key",
            pl.col(
                "league_code"
            ).alias(
                "away_league_code"
            ),
            pl.col(
                "match_date"
            ).alias(
                "away_match_date"
            ),
            pl.col("team").alias(
                "away_team"
            ),
            pl.col("goals_for").alias(
                "away_goals"
            ),
            pl.col(
                "goals_against"
            ).alias(
                "away_goals_against"
            ),
        )
    )

    matches = home.join(
        away,
        on="match_key",
        how="inner",
        validate="1:1",
    )

    invalid = matches.filter(
        (
            pl.col("league_code")
            != pl.col(
                "away_league_code"
            )
        )
        | (
            pl.col("match_date")
            != pl.col(
                "away_match_date"
            )
        )
        | pl.col(
            "home_goals"
        ).is_null()
        | pl.col(
            "away_goals"
        ).is_null()
        | (
            pl.col("home_goals")
            != pl.col(
                "away_goals_against"
            )
        )
        | (
            pl.col("away_goals")
            != pl.col(
                "home_goals_against"
            )
        )
    )

    if invalid.height:
        raise ValueError(
            "inconsistent HOME/AWAY match data"
        )

    return (
        matches
        .select(
            "match_key",
            "league_code",
            "match_date",
            "home_team",
            "away_team",
            "home_goals",
            "away_goals",
        )
        .sort(
            [
                "league_code",
                "match_date",
                "match_key",
            ]
        )
    )


def build_elo_rating_features(
    history: pl.DataFrame,
    *,
    initial_rating: float = (
        INITIAL_RATING_DEFAULT
    ),
    k_factor: float = (
        K_FACTOR_DEFAULT
    ),
) -> pl.DataFrame:
    """Build pre-match Elo ratings using only previous results."""
    _require_columns(
        history
    )

    _validate_parameters(
        initial_rating=initial_rating,
        k_factor=k_factor,
    )

    _validate_same_day_team_identity(
        history
    )

    matches = _match_rows(
        history
    )

    ratings: dict[
        tuple[str, str],
        float,
    ] = {}

    appearances: dict[
        tuple[str, str],
        int,
    ] = {}

    records: list[
        dict[str, object]
    ] = []

    for match in matches.iter_rows(
        named=True
    ):
        league = str(
            match["league_code"]
        )

        match_key = str(
            match["match_key"]
        )

        home_team = str(
            match["home_team"]
        )

        away_team = str(
            match["away_team"]
        )

        home_key = (
            league,
            home_team,
        )

        away_key = (
            league,
            away_team,
        )

        home_pre = ratings.get(
            home_key,
            initial_rating,
        )

        away_pre = ratings.get(
            away_key,
            initial_rating,
        )

        home_matches_before = (
            appearances.get(
                home_key,
                0,
            )
        )

        away_matches_before = (
            appearances.get(
                away_key,
                0,
            )
        )

        records.extend(
            [
                {
                    "match_key":
                        match_key,
                    "team":
                        home_team,
                    "venue":
                        "HOME",
                    "elo_rating_pre":
                        home_pre,
                    "elo_matches_before":
                        home_matches_before,
                },
                {
                    "match_key":
                        match_key,
                    "team":
                        away_team,
                    "venue":
                        "AWAY",
                    "elo_rating_pre":
                        away_pre,
                    "elo_matches_before":
                        away_matches_before,
                },
            ]
        )

        home_goals = int(
            match["home_goals"]
        )

        away_goals = int(
            match["away_goals"]
        )

        if home_goals > away_goals:
            actual_home = 1.0
        elif home_goals < away_goals:
            actual_home = 0.0
        else:
            actual_home = 0.5

        expected_home = (
            expected_elo_score(
                home_pre,
                away_pre,
            )
        )

        delta = (
            k_factor
            * (
                actual_home
                - expected_home
            )
        )

        ratings[home_key] = (
            home_pre
            + delta
        )

        ratings[away_key] = (
            away_pre
            - delta
        )

        appearances[home_key] = (
            home_matches_before
            + 1
        )

        appearances[away_key] = (
            away_matches_before
            + 1
        )

    elo = pl.DataFrame(
        records
    )

    metadata = history.select(
        list(
            METADATA_COLUMNS
        )
    )

    result = (
        metadata
        .join(
            elo,
            on=list(
                IDENTITY_COLUMNS
            ),
            how="inner",
            validate="1:1",
        )
        .select(
            [
                *METADATA_COLUMNS,
                *ELO_FEATURES,
            ]
        )
        .sort(
            list(
                OUTPUT_SORT_COLUMNS
            )
        )
    )

    if result.height != history.height:
        raise RuntimeError(
            "Elo calculation changed "
            "team-history row count"
        )

    return result
