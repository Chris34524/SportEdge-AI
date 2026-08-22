from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from football_prediction.features.league_context import (
    build_league_context_features,
)

DEFAULT_INPUT = Path(
    "data/gold/team_match_history.parquet"
)

DEFAULT_OUTPUT = Path(
    "data/gold/league_context.parquet"
)


def parse_args(
    arguments: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build prior-only temporal "
            "league context features"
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

    history = pl.read_parquet(
        options.input
    )

    features = (
        build_league_context_features(
            history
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
