from __future__ import annotations

import argparse
from pathlib import Path
from typing import Final

import polars as pl

from football_prediction.features.market_baseline import (
    MARKET_FEATURE_COLUMNS,
    ODDS_COLUMNS,
    build_market_baseline_features,
)

DEFAULT_MATCHES_INPUT = Path(
    "data/silver/historical_matches.parquet"
)

DEFAULT_HISTORY_INPUT = Path(
    "data/gold/team_match_history.parquet"
)

DEFAULT_OUTPUT = Path(
    "data/gold/market_baseline.parquet"
)


NATURAL_IDENTITY_COLUMNS: Final = (
    "source",
    "league_code",
    "season_code",
    "match_date",
    "home_team",
    "away_team",
)

MARKET_METADATA_COLUMNS: Final = (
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
)

OUTPUT_SORT_COLUMNS: Final = (
    "league_code",
    "match_date",
    "match_key",
)

OUTPUT_COLUMNS: Final = (
    *MARKET_METADATA_COLUMNS,
    *ODDS_COLUMNS,
    *MARKET_FEATURE_COLUMNS,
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


def _validate_unique_natural_identity(
    frame: pl.DataFrame,
    *,
    label: str,
) -> None:
    duplicates = (
        frame
        .group_by(
            list(
                NATURAL_IDENTITY_COLUMNS
            )
        )
        .len()
        .filter(
            pl.col("len") != 1
        )
    )

    if duplicates.height:
        raise ValueError(
            f"{label} contains duplicate "
            "natural fixture identities"
        )


def _build_gold_fixture_map(
    history: pl.DataFrame,
) -> pl.DataFrame:
    required = {
        "match_key",
        "source",
        "league_code",
        "season_code",
        "match_date",
        "venue",
        "team_source_name",
        "opponent_source_name",
    }

    _require_columns(
        history,
        required,
        label="team history",
    )

    home = (
        history
        .filter(
            pl.col("venue")
            == "HOME"
        )
        .select(
            "match_key",
            "source",
            "league_code",
            "season_code",
            "match_date",
            pl.col(
                "team_source_name"
            ).alias(
                "home_team"
            ),
            pl.col(
                "opponent_source_name"
            ).alias(
                "away_team"
            ),
        )
    )

    if (
        home[
            "match_key"
        ].null_count()
    ):
        raise ValueError(
            "Gold fixture map contains "
            "null match_key values"
        )

    duplicate_match_keys = (
        home
        .group_by(
            "match_key"
        )
        .len()
        .filter(
            pl.col("len") != 1
        )
    )

    if duplicate_match_keys.height:
        raise ValueError(
            "Gold fixture map contains "
            "duplicate match_key values"
        )

    _validate_unique_natural_identity(
        home,
        label="Gold fixture map",
    )

    return home


def build_market_baseline_dataset(
    matches: pl.DataFrame,
    history: pl.DataFrame,
) -> pl.DataFrame:
    """Build fixture-level market baseline with certified match_key."""
    required_matches = (
        set(
            NATURAL_IDENTITY_COLUMNS
        )
        | set(
            MARKET_METADATA_COLUMNS
        )
        - {"match_key"}
        | set(
            ODDS_COLUMNS
        )
    )

    _require_columns(
        matches,
        required_matches,
        label="historical matches",
    )

    _validate_unique_natural_identity(
        matches,
        label="historical matches",
    )

    fixture_map = (
        _build_gold_fixture_map(
            history
        )
    )

    joined = matches.join(
        fixture_map,
        on=list(
            NATURAL_IDENTITY_COLUMNS
        ),
        how="left",
        validate="1:1",
    )

    if (
        joined[
            "match_key"
        ].null_count()
    ):
        raise ValueError(
            "historical fixture could not "
            "be mapped to Gold match_key"
        )

    duplicate_match_keys = (
        joined
        .group_by(
            "match_key"
        )
        .len()
        .filter(
            pl.col("len") != 1
        )
    )

    if duplicate_match_keys.height:
        raise ValueError(
            "market dataset contains "
            "duplicate match_key values"
        )

    market_features = (
        build_market_baseline_features(
            joined
        )
    )

    result = (
        joined
        .select(
            list(
                MARKET_METADATA_COLUMNS
            )
            + list(
                ODDS_COLUMNS
            )
        )
        .hstack(
            market_features.select(
                list(
                    MARKET_FEATURE_COLUMNS
                )
            )
        )
        .select(
            list(
                OUTPUT_COLUMNS
            )
        )
        .sort(
            list(
                OUTPUT_SORT_COLUMNS
            )
        )
    )

    if result.height != matches.height:
        raise RuntimeError(
            "market baseline changed "
            "fixture row count"
        )

    return result


def parse_args(
    arguments: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build fixture-level margin-free "
            "1X2 market baseline"
        )
    )

    parser.add_argument(
        "--matches-input",
        type=Path,
        default=DEFAULT_MATCHES_INPUT,
    )

    parser.add_argument(
        "--history-input",
        type=Path,
        default=DEFAULT_HISTORY_INPUT,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    return parser.parse_args(
        arguments
    )


def main(
    arguments: list[str] | None = None,
) -> None:
    options = parse_args(
        arguments
    )

    matches = pl.read_parquet(
        options.matches_input
    )

    history = pl.read_parquet(
        options.history_input
    )

    result = (
        build_market_baseline_dataset(
            matches,
            history,
        )
    )

    options.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.write_parquet(
        options.output,
        compression="zstd",
    )


if __name__ == "__main__":
    main()
