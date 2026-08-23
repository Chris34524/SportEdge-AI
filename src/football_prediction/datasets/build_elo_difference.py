from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from football_prediction.features.elo_difference import (
    HOME_ADVANTAGE_DEFAULT,
    build_elo_difference_features,
)

DEFAULT_INPUT = Path(
    "data/gold/elo_rating.parquet"
)

DEFAULT_OUTPUT = Path(
    "data/gold/elo_difference.parquet"
)


def parse_args(
    arguments: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build row-relative pre-match "
            "Elo difference features"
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
        "--home-advantage",
        type=float,
        default=HOME_ADVANTAGE_DEFAULT,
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

    elo = pl.read_parquet(
        options.input
    )

    features = (
        build_elo_difference_features(
            elo,
            home_advantage=(
                options.home_advantage
            ),
        )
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
