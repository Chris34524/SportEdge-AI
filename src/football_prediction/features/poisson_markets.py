"""Poisson-derived pre-match market probabilities."""

from __future__ import annotations

import math
from typing import Final, cast

import polars as pl
from scipy.stats import poisson, skellam  # type: ignore[import-untyped]

SAFE_INPUT_COLUMNS: Final = (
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
    "home_team",
    "away_team",
    "poisson_available",
    "lambda_home",
    "lambda_away",
)

SAFE_METADATA_COLUMNS: Final = SAFE_INPUT_COLUMNS[:12]

POISSON_MARKET_COLUMNS: Final = (
    "poisson_markets_available",
    "poisson_prob_home_win",
    "poisson_prob_draw",
    "poisson_prob_away_win",
    "poisson_prob_over_2_5",
    "poisson_prob_under_2_5",
    "poisson_prob_btts_yes",
    "poisson_prob_btts_no",
)

POISSON_MARKETS_OUTPUT_COLUMNS: Final = (
    *SAFE_METADATA_COLUMNS,
    *POISSON_MARKET_COLUMNS,
)

OUTPUT_SORT_COLUMNS: Final = (
    "league_code",
    "match_date",
    "match_key",
)


def _validate_lambda(
    value: float,
    *,
    name: str,
) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"{name} must be finite and >= 0"
        )


def _validate_probability(
    value: float,
    *,
    name: str,
) -> None:
    if (
        not math.isfinite(value)
        or value < 0
        or value > 1
    ):
        raise ValueError(
            f"{name} must be finite and within [0, 1]"
        )


def _validate_market_probabilities(
    probabilities: dict[str, float],
) -> None:
    for name, value in probabilities.items():
        _validate_probability(
            value,
            name=name,
        )


def poisson_1x2_probabilities(
    lambda_home: float,
    lambda_away: float,
) -> dict[str, float]:
    """Return HOME/DRAW/AWAY probabilities from independent Poisson goals."""
    _validate_lambda(
        lambda_home,
        name="lambda_home",
    )
    _validate_lambda(
        lambda_away,
        name="lambda_away",
    )

    if lambda_home == 0 and lambda_away == 0:
        probabilities = {
            "home_win": 0.0,
            "draw": 1.0,
            "away_win": 0.0,
        }
    elif lambda_away == 0:
        draw = math.exp(-lambda_home)
        probabilities = {
            "home_win": 1.0 - draw,
            "draw": draw,
            "away_win": 0.0,
        }
    elif lambda_home == 0:
        draw = math.exp(-lambda_away)
        probabilities = {
            "home_win": 0.0,
            "draw": draw,
            "away_win": 1.0 - draw,
        }
    else:
        probabilities = {
            "home_win": float(skellam.sf(0, lambda_home, lambda_away)),
            "draw": float(skellam.pmf(0, lambda_home, lambda_away)),
            "away_win": float(skellam.cdf(-1, lambda_home, lambda_away)),
        }

    _validate_market_probabilities(
        probabilities
    )
    return probabilities


def _validate_half_goal_line(
    line: float,
) -> int:
    if not math.isfinite(line) or line < 0:
        raise ValueError(
            "line must be finite and >= 0"
        )

    floor = math.floor(line)
    if not math.isclose(
        line - floor,
        0.5,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "only half-goal lines are supported"
        )

    return floor


def poisson_over_under_probabilities(
    lambda_home: float,
    lambda_away: float,
    line: float = 2.5,
) -> dict[str, float]:
    """Return unpushed Over/Under probabilities for half-goal lines."""
    _validate_lambda(
        lambda_home,
        name="lambda_home",
    )
    _validate_lambda(
        lambda_away,
        name="lambda_away",
    )
    floor = _validate_half_goal_line(
        line
    )

    total_lambda = lambda_home + lambda_away
    under = float(
        poisson.cdf(
            floor,
            total_lambda,
        )
    )
    over = float(
        poisson.sf(
            floor,
            total_lambda,
        )
    )
    probabilities = {
        "over": over,
        "under": under,
    }
    _validate_market_probabilities(
        probabilities
    )
    return probabilities


def poisson_btts_probabilities(
    lambda_home: float,
    lambda_away: float,
) -> dict[str, float]:
    """Return both-teams-to-score YES/NO probabilities."""
    _validate_lambda(
        lambda_home,
        name="lambda_home",
    )
    _validate_lambda(
        lambda_away,
        name="lambda_away",
    )

    home_zero = math.exp(-lambda_home)
    away_zero = math.exp(-lambda_away)
    yes = (1.0 - home_zero) * (1.0 - away_zero)
    probabilities = {
        "yes": yes,
        "no": 1.0 - yes,
    }
    _validate_market_probabilities(
        probabilities
    )
    return probabilities


def poisson_market_probabilities(
    lambda_home: float,
    lambda_away: float,
) -> dict[str, float]:
    """Return W01-16 1X2, O/U 2.5, and BTTS probabilities."""
    one_x_two = poisson_1x2_probabilities(
        lambda_home,
        lambda_away,
    )
    over_under = poisson_over_under_probabilities(
        lambda_home,
        lambda_away,
        line=2.5,
    )
    btts = poisson_btts_probabilities(
        lambda_home,
        lambda_away,
    )

    return {
        "poisson_prob_home_win": one_x_two["home_win"],
        "poisson_prob_draw": one_x_two["draw"],
        "poisson_prob_away_win": one_x_two["away_win"],
        "poisson_prob_over_2_5": over_under["over"],
        "poisson_prob_under_2_5": over_under["under"],
        "poisson_prob_btts_yes": btts["yes"],
        "poisson_prob_btts_no": btts["no"],
    }


def _require_columns(
    frame: pl.DataFrame,
) -> None:
    missing = set(SAFE_INPUT_COLUMNS) - set(frame.columns)

    if missing:
        raise ValueError(
            "poisson expected goals input is missing columns: "
            f"{sorted(missing)}"
        )


def _validate_input_structure(
    frame: pl.DataFrame,
) -> None:
    duplicates = (
        frame.group_by("match_key")
        .len()
        .filter(pl.col("len") != 1)
    )

    if duplicates.height:
        raise ValueError(
            "poisson expected goals input must contain "
            "exactly one row per match_key"
        )

    if frame["poisson_available"].null_count() > 0:
        raise ValueError(
            "poisson_available must not contain nulls"
        )

    available_with_missing_lambda = frame.filter(
        pl.col("poisson_available")
        & (
            pl.col("lambda_home").is_null()
            | pl.col("lambda_away").is_null()
        )
    )

    if available_with_missing_lambda.height:
        raise ValueError(
            "available Poisson rows must contain both lambdas"
        )

    invalid_lambda = frame.filter(
        pl.any_horizontal(
            [
                pl.col(column).is_not_null()
                & (
                    ~pl.col(column).is_finite()
                    | (pl.col(column) < 0)
                )
                for column in ("lambda_home", "lambda_away")
            ]
        )
    )

    if invalid_lambda.height:
        raise ValueError(
            "lambda_home and lambda_away must be finite and >= 0 when present"
        )


def _market_row(
    row: dict[str, object],
) -> dict[str, object]:
    available = bool(row["poisson_available"])
    output = {
        column: row[column]
        for column in SAFE_METADATA_COLUMNS
    }
    output["poisson_markets_available"] = available

    if not available:
        output.update(
            {
                column: None
                for column in POISSON_MARKET_COLUMNS
                if column != "poisson_markets_available"
            }
        )
        return output

    lambda_home = float(cast(float, row["lambda_home"]))
    lambda_away = float(cast(float, row["lambda_away"]))
    output.update(
        poisson_market_probabilities(
            lambda_home,
            lambda_away,
        )
    )
    return output


def build_poisson_markets_features(
    expected_goals: pl.DataFrame,
) -> pl.DataFrame:
    """Build fixture-level Poisson-derived market probabilities."""
    _require_columns(
        expected_goals
    )
    _validate_input_structure(
        expected_goals
    )

    rows = [
        _market_row(row)
        for row in expected_goals.select(list(SAFE_INPUT_COLUMNS)).iter_rows(
            named=True
        )
    ]

    return pl.DataFrame(rows, infer_schema_length=None).select(
        list(POISSON_MARKETS_OUTPUT_COLUMNS)
    ).sort(list(OUTPUT_SORT_COLUMNS))
