from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from football_prediction.features.elo_rating import (
    INITIAL_RATING_DEFAULT,
    K_FACTOR_DEFAULT,
    build_elo_rating_features,
)

DEFAULT_INPUT = Path(
    "data/gold/team_match_history.parquet"
)

DEFAULT_OUTPUT = Path(
    "data/gold/elo_rating.parquet"
)


def parse_args(
    arguments: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build point-in-time pre-match Elo ratings"
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--initial-rating",
        type=float,
        default=INITIAL_RATING_DEFAULT,
    )

    parser.add_argument(
        "--k-factor",
        type=float,
        default=K_FACTOR_DEFAULT,
    )

    return parser.parse_args(arguments)


def main(
    arguments: list[str] | None = None,
) -> None:
    options = parse_args(arguments)

    history = pl.read_parquet(
        options.input
    )

    features = build_elo_rating_features(
        history,
        initial_rating=options.initial_rating,
        k_factor=options.k_factor,
    )

    options.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    features.write_parquet(
        options.output,
        compression="zstd",
    )


if __name__ == "__main__":
    main()
