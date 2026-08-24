from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from football_prediction.features.poisson_markets import (
    build_poisson_markets_features,
)

DEFAULT_INPUT = Path(
    "data/gold/poisson_expected_goals.parquet"
)

DEFAULT_OUTPUT = Path(
    "data/gold/poisson_markets.parquet"
)


def parse_args(
    arguments: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build Poisson-derived 1X2, Over/Under, "
            "and BTTS market probabilities"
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

    return parser.parse_args(arguments)


def main(
    arguments: list[str] | None = None,
) -> None:
    options = parse_args(arguments)

    expected_goals = pl.read_parquet(
        options.input
    )

    features = build_poisson_markets_features(
        expected_goals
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
