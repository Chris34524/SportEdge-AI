"""Build venue-aware attack and defensive concession strength features."""

from __future__ import annotations

from typing import Final

import polars as pl

from football_prediction.features.rolling_form import (
    METADATA_COLUMNS,
)

IDENTITY_COLUMNS: Final = (
    "match_key",
    "team",
    "venue",
)

HOME_AWAY_INPUT_COLUMNS: Final = (
    "venue_matches_available_last_5",
    "venue_goals_for_avg_last_5",
    "venue_goals_against_avg_last_5",
)

LEAGUE_INPUT_COLUMNS: Final = (
    "league_matches_before",
    "league_home_goals_avg_before",
    "league_away_goals_avg_before",
)

STRENGTH_FEATURES: Final = (
    "attack_strength_last_5",
    "defense_concession_ratio_last_5",
)

OUTPUT_SORT_COLUMNS: Final = (
    "league_code",
    "match_date",
    "match_key",
    "venue",
    "team",
)

REQUIRED_HOME_AWAY_COLUMNS: Final = (
    set(METADATA_COLUMNS)
    | set(HOME_AWAY_INPUT_COLUMNS)
)

REQUIRED_LEAGUE_COLUMNS: Final = (
    set(METADATA_COLUMNS)
    | set(LEAGUE_INPUT_COLUMNS)
)


def _require_columns(
    frame: pl.DataFrame,
    required: set[str],
    *,
    label: str,
) -> None:
    missing = required - set(
        frame.columns
    )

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
        frame.group_by(
            list(IDENTITY_COLUMNS)
        )
        .len()
        .filter(
            pl.col("len") != 1
        )
    )

    if duplicates.height:
        raise ValueError(
            f"{label} must contain exactly "
            "one row per match_key + team + venue"
        )


def _validate_venues(
    frame: pl.DataFrame,
) -> None:
    valid_venue = (
        pl.col("venue")
        .is_in(
            [
                "HOME",
                "AWAY",
            ]
        )
        .fill_null(False)
    )

    invalid = frame.filter(
        ~valid_venue
    )

    if invalid.height:
        raise ValueError(
            "venue must be HOME or AWAY"
        )


def _validate_metadata_alignment(
    home_away: pl.DataFrame,
    league_context: pl.DataFrame,
) -> None:
    left = (
        home_away.select(
            list(METADATA_COLUMNS)
        )
        .sort(
            list(IDENTITY_COLUMNS)
        )
    )

    right = (
        league_context.select(
            list(METADATA_COLUMNS)
        )
        .sort(
            list(IDENTITY_COLUMNS)
        )
    )

    if not left.equals(right):
        raise ValueError(
            "W01-09 and W01-11 metadata "
            "are not aligned"
        )


def build_attack_defense_strength_features(
    home_away: pl.DataFrame,
    league_context: pl.DataFrame,
) -> pl.DataFrame:
    """Normalize venue scoring rates against prior league baselines."""
    _require_columns(
        home_away,
        REQUIRED_HOME_AWAY_COLUMNS,
        label="home-away features",
    )

    _require_columns(
        league_context,
        REQUIRED_LEAGUE_COLUMNS,
        label="league context",
    )

    _validate_unique_identity(
        home_away,
        label="home-away features",
    )

    _validate_unique_identity(
        league_context,
        label="league context",
    )

    _validate_venues(
        home_away
    )

    _validate_metadata_alignment(
        home_away,
        league_context,
    )

    venue = home_away.select(
        [
            *METADATA_COLUMNS,
            *HOME_AWAY_INPUT_COLUMNS,
        ]
    )

    league = league_context.select(
        [
            *IDENTITY_COLUMNS,
            *LEAGUE_INPUT_COLUMNS,
        ]
    )

    joined = venue.join(
        league,
        on=list(IDENTITY_COLUMNS),
        how="inner",
        validate="1:1",
    )

    if (
        joined.height
        != home_away.height
        or joined.height
        != league_context.height
    ):
        raise ValueError(
            "W01-09 and W01-11 identity sets "
            "are not aligned"
        )

    joined = joined.with_columns(
        pl.when(
            pl.col("venue") == "HOME"
        )
        .then(
            pl.col(
                "league_home_goals_avg_before"
            )
        )
        .otherwise(
            pl.col(
                "league_away_goals_avg_before"
            )
        )
        .alias("_attack_baseline"),
        pl.when(
            pl.col("venue") == "HOME"
        )
        .then(
            pl.col(
                "league_away_goals_avg_before"
            )
        )
        .otherwise(
            pl.col(
                "league_home_goals_avg_before"
            )
        )
        .alias(
            "_defense_concession_baseline"
        ),
    )

    venue_ready = (
        pl.col(
            "venue_matches_available_last_5"
        )
        == 5
    )

    league_ready = (
        pl.col(
            "league_matches_before"
        )
        > 0
    )

    attack_ready = (
        venue_ready
        & league_ready
        & pl.col(
            "venue_goals_for_avg_last_5"
        ).is_not_null()
        & pl.col(
            "_attack_baseline"
        ).is_not_null()
        & (
            pl.col(
                "_attack_baseline"
            )
            > 0
        )
    )

    defense_ready = (
        venue_ready
        & league_ready
        & pl.col(
            "venue_goals_against_avg_last_5"
        ).is_not_null()
        & pl.col(
            "_defense_concession_baseline"
        ).is_not_null()
        & (
            pl.col(
                "_defense_concession_baseline"
            )
            > 0
        )
    )

    features = joined.with_columns(
        pl.when(
            attack_ready
        )
        .then(
            pl.col(
                "venue_goals_for_avg_last_5"
            )
            / pl.col(
                "_attack_baseline"
            )
        )
        .otherwise(None)
        .alias(
            "attack_strength_last_5"
        ),
        pl.when(
            defense_ready
        )
        .then(
            pl.col(
                "venue_goals_against_avg_last_5"
            )
            / pl.col(
                "_defense_concession_baseline"
            )
        )
        .otherwise(None)
        .alias(
            "defense_concession_ratio_last_5"
        ),
    )

    result = features.select(
        [
            *METADATA_COLUMNS,
            *STRENGTH_FEATURES,
        ]
    ).sort(
        list(OUTPUT_SORT_COLUMNS)
    )

    if result.height != home_away.height:
        raise RuntimeError(
            "strength calculation changed "
            "feature row count"
        )

    return result
