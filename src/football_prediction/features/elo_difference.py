"""Pre-match Elo difference features."""

from __future__ import annotations

import math
from typing import Final

import polars as pl

from football_prediction.features.rolling_form import (
    METADATA_COLUMNS,
)

HOME_ADVANTAGE_DEFAULT: Final = 0.0

IDENTITY_COLUMNS: Final = (
    "match_key",
    "team",
    "venue",
)

ELO_INPUT_COLUMNS: Final = (
    "elo_rating_pre",
    "elo_matches_before",
)

ELO_DIFF_FEATURES: Final = (
    "elo_diff",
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
    | set(ELO_INPUT_COLUMNS)
)


def _require_columns(
    elo: pl.DataFrame,
) -> None:
    missing = (
        REQUIRED_COLUMNS
        - set(elo.columns)
    )

    if missing:
        raise ValueError(
            "Elo input is missing columns: "
            f"{sorted(missing)}"
        )


def _validate_home_advantage(
    home_advantage: float,
) -> None:
    if (
        not math.isfinite(
            home_advantage
        )
        or home_advantage < 0
    ):
        raise ValueError(
            "home_advantage must be "
            "finite and >= 0"
        )


def _validate_unique_identity(
    elo: pl.DataFrame,
) -> None:
    duplicates = (
        elo
        .group_by(
            list(
                IDENTITY_COLUMNS
            )
        )
        .len()
        .filter(
            pl.col("len") != 1
        )
    )

    if duplicates.height:
        raise ValueError(
            "Elo input contains "
            "duplicate identities"
        )


def _validate_rating_domain(
    elo: pl.DataFrame,
) -> None:
    invalid_rating = (
        elo
        .filter(
            pl.col(
                "elo_rating_pre"
            ).is_null()
            | ~pl.col(
                "elo_rating_pre"
            ).is_finite()
        )
    )

    if invalid_rating.height:
        raise ValueError(
            "elo_rating_pre must be "
            "finite and non-null"
        )

    invalid_matches = (
        elo
        .filter(
            pl.col(
                "elo_matches_before"
            ).is_null()
            | (
                pl.col(
                    "elo_matches_before"
                )
                < 0
            )
        )
    )

    if invalid_matches.height:
        raise ValueError(
            "elo_matches_before must be "
            "non-null and >= 0"
        )


def _build_match_pairs(
    elo: pl.DataFrame,
) -> pl.DataFrame:
    structure = (
        elo
        .group_by(
            "match_key"
        )
        .agg(
            pl.len().alias(
                "row_count"
            ),
            (
                (
                    pl.col("venue")
                    == "HOME"
                )
                .cast(pl.Int64)
                .sum()
            ).alias(
                "home_count"
            ),
            (
                (
                    pl.col("venue")
                    == "AWAY"
                )
                .cast(pl.Int64)
                .sum()
            ).alias(
                "away_count"
            ),
            pl.col(
                "team"
            )
            .n_unique()
            .alias(
                "team_count"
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

    malformed = (
        structure
        .filter(
            (
                pl.col(
                    "row_count"
                )
                != 2
            )
            | (
                pl.col(
                    "home_count"
                )
                != 1
            )
            | (
                pl.col(
                    "away_count"
                )
                != 1
            )
            | (
                pl.col(
                    "team_count"
                )
                != 2
            )
            | (
                pl.col(
                    "league_count"
                )
                != 1
            )
            | (
                pl.col(
                    "date_count"
                )
                != 1
            )
        )
    )

    if malformed.height:
        raise ValueError(
            "each match_key must contain "
            "exactly one HOME and one AWAY team"
        )

    home = (
        elo
        .filter(
            pl.col("venue")
            == "HOME"
        )
        .select(
            "match_key",
            "league_code",
            "match_date",
            pl.col(
                "team"
            ).alias(
                "home_team"
            ),
            pl.col(
                "opponent"
            ).alias(
                "home_opponent"
            ),
            pl.col(
                "elo_rating_pre"
            ).alias(
                "home_elo"
            ),
        )
    )

    away = (
        elo
        .filter(
            pl.col("venue")
            == "AWAY"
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
            pl.col(
                "team"
            ).alias(
                "away_team"
            ),
            pl.col(
                "opponent"
            ).alias(
                "away_opponent"
            ),
            pl.col(
                "elo_rating_pre"
            ).alias(
                "away_elo"
            ),
        )
    )

    pairs = home.join(
        away,
        on="match_key",
        how="inner",
        validate="1:1",
    )

    inconsistent = (
        pairs
        .filter(
            (
                pl.col(
                    "league_code"
                )
                != pl.col(
                    "away_league_code"
                )
            )
            | (
                pl.col(
                    "match_date"
                )
                != pl.col(
                    "away_match_date"
                )
            )
            | (
                pl.col(
                    "home_opponent"
                )
                != pl.col(
                    "away_team"
                )
            )
            | (
                pl.col(
                    "away_opponent"
                )
                != pl.col(
                    "home_team"
                )
            )
        )
    )

    if inconsistent.height:
        raise ValueError(
            "inconsistent HOME/AWAY "
            "Elo match metadata"
        )

    return pairs.select(
        "match_key",
        "league_code",
        "match_date",
        "home_team",
        "away_team",
        "home_elo",
        "away_elo",
    )


def build_elo_difference_features(
    elo: pl.DataFrame,
    *,
    home_advantage: float = (
        HOME_ADVANTAGE_DEFAULT
    ),
) -> pl.DataFrame:
    """Build row-relative pre-match Elo differences."""
    _require_columns(
        elo
    )

    _validate_home_advantage(
        home_advantage
    )

    _validate_unique_identity(
        elo
    )

    _validate_rating_domain(
        elo
    )

    pairs = _build_match_pairs(
        elo
    )

    pairs = (
        pairs
        .with_columns(
            (
                pl.col(
                    "home_elo"
                )
                + pl.lit(
                    home_advantage
                )
                - pl.col(
                    "away_elo"
                )
            ).alias(
                "_home_elo_diff"
            )
        )
    )

    home_features = (
        pairs
        .select(
            "match_key",
            pl.col(
                "home_team"
            ).alias(
                "team"
            ),
            pl.lit(
                "HOME"
            ).alias(
                "venue"
            ),
            pl.col(
                "_home_elo_diff"
            ).alias(
                "elo_diff"
            ),
        )
    )

    away_features = (
        pairs
        .select(
            "match_key",
            pl.col(
                "away_team"
            ).alias(
                "team"
            ),
            pl.lit(
                "AWAY"
            ).alias(
                "venue"
            ),
            (
                -pl.col(
                    "_home_elo_diff"
                )
            ).alias(
                "elo_diff"
            ),
        )
    )

    features = pl.concat(
        [
            home_features,
            away_features,
        ],
        how="vertical",
    )

    metadata = elo.select(
        list(
            METADATA_COLUMNS
        )
    )

    result = (
        metadata
        .join(
            features,
            on=list(
                IDENTITY_COLUMNS
            ),
            how="inner",
            validate="1:1",
        )
        .select(
            [
                *METADATA_COLUMNS,
                *ELO_DIFF_FEATURES,
            ]
        )
        .sort(
            list(
                OUTPUT_SORT_COLUMNS
            )
        )
    )

    if result.height != elo.height:
        raise RuntimeError(
            "Elo difference calculation "
            "changed row count"
        )

    return result
