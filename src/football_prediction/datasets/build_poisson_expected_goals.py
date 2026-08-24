from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from football_prediction.features.poisson_model import (
    build_poisson_expected_goals_features,
)

DEFAULT_STRENGTH_INPUT = Path(
    "data/gold/attack_defense_strength.parquet"
)

DEFAULT_LEAGUE_CONTEXT_INPUT = Path(
    "data/gold/league_context.parquet"
)

DEFAULT_OUTPUT = Path(
    "data/gold/poisson_expected_goals.parquet"
)


def parse_args(
    arguments: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build fixture-level Poisson expected goals "
            "from pre-match strength and league context"
        )
    )

    parser.add_argument(
        "--strength-input",
        type=Path,
        default=DEFAULT_STRENGTH_INPUT,
    )

    parser.add_argument(
        "--league-context-input",
        type=Path,
        default=DEFAULT_LEAGUE_CONTEXT_INPUT,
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

    strength = pl.read_parquet(
        options.strength_input
    )
    league_context = pl.read_parquet(
        options.league_context_input
    )

    features = build_poisson_expected_goals_features(
        strength,
        league_context,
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
