"""Market-implied probabilities for the football 1X2 market."""

from __future__ import annotations

from typing import Final

import polars as pl

ODDS_COLUMNS: Final = (
    "odds_home",
    "odds_draw",
    "odds_away",
)

MARKET_FEATURE_COLUMNS: Final = (
    "market_available",
    "market_implied_home_raw",
    "market_implied_draw_raw",
    "market_implied_away_raw",
    "market_overround",
    "market_margin",
    "market_prob_home",
    "market_prob_draw",
    "market_prob_away",
)

OUTPUT_COLUMNS: Final = (
    *ODDS_COLUMNS,
    *MARKET_FEATURE_COLUMNS,
)


def _require_columns(
    matches: pl.DataFrame,
) -> None:
    missing = (
        set(ODDS_COLUMNS)
        - set(matches.columns)
    )

    if missing:
        raise ValueError(
            "market input is missing columns: "
            f"{sorted(missing)}"
        )


def _coerce_odds(
    matches: pl.DataFrame,
) -> pl.DataFrame:
    try:
        return matches.select(
            [
                pl.col(column)
                .cast(
                    pl.Float64,
                    strict=True,
                )
                .alias(column)
                for column in ODDS_COLUMNS
            ]
        )

    except (
        pl.exceptions.ComputeError,
        pl.exceptions.InvalidOperationError,
    ) as exc:
        raise ValueError(
            "1X2 odds must be numeric"
        ) from exc


def _validate_odds_domain(
    odds: pl.DataFrame,
) -> None:
    invalid = odds.filter(
        (
            pl.col("odds_home").is_not_null()
            & (
                ~pl.col("odds_home").is_finite()
                | (
                    pl.col("odds_home")
                    <= 1.0
                )
            )
        )
        | (
            pl.col("odds_draw").is_not_null()
            & (
                ~pl.col("odds_draw").is_finite()
                | (
                    pl.col("odds_draw")
                    <= 1.0
                )
            )
        )
        | (
            pl.col("odds_away").is_not_null()
            & (
                ~pl.col("odds_away").is_finite()
                | (
                    pl.col("odds_away")
                    <= 1.0
                )
            )
        )
    )

    if invalid.height:
        raise ValueError(
            "decimal 1X2 odds must be "
            "finite and > 1.0"
        )


def build_market_baseline_features(
    matches: pl.DataFrame,
) -> pl.DataFrame:
    """Build raw and margin-free 1X2 market probabilities."""
    _require_columns(
        matches
    )

    odds = _coerce_odds(
        matches
    )

    _validate_odds_domain(
        odds
    )

    complete = (
        pl.col("odds_home").is_not_null()
        & pl.col("odds_draw").is_not_null()
        & pl.col("odds_away").is_not_null()
    )

    result = odds.with_columns(
        complete.alias(
            "market_available"
        ),
        pl.when(complete)
        .then(
            1.0
            / pl.col("odds_home")
        )
        .otherwise(
            pl.lit(
                None,
                dtype=pl.Float64,
            )
        )
        .alias(
            "market_implied_home_raw"
        ),
        pl.when(complete)
        .then(
            1.0
            / pl.col("odds_draw")
        )
        .otherwise(
            pl.lit(
                None,
                dtype=pl.Float64,
            )
        )
        .alias(
            "market_implied_draw_raw"
        ),
        pl.when(complete)
        .then(
            1.0
            / pl.col("odds_away")
        )
        .otherwise(
            pl.lit(
                None,
                dtype=pl.Float64,
            )
        )
        .alias(
            "market_implied_away_raw"
        ),
    )

    result = result.with_columns(
        (
            pl.col(
                "market_implied_home_raw"
            )
            + pl.col(
                "market_implied_draw_raw"
            )
            + pl.col(
                "market_implied_away_raw"
            )
        ).alias(
            "market_overround"
        )
    )

    result = result.with_columns(
        (
            pl.col(
                "market_overround"
            )
            - 1.0
        ).alias(
            "market_margin"
        ),
        (
            pl.col(
                "market_implied_home_raw"
            )
            / pl.col(
                "market_overround"
            )
        ).alias(
            "market_prob_home"
        ),
        (
            pl.col(
                "market_implied_draw_raw"
            )
            / pl.col(
                "market_overround"
            )
        ).alias(
            "market_prob_draw"
        ),
        (
            pl.col(
                "market_implied_away_raw"
            )
            / pl.col(
                "market_overround"
            )
        ).alias(
            "market_prob_away"
        ),
    )

    return result.select(
        list(
            OUTPUT_COLUMNS
        )
    )
