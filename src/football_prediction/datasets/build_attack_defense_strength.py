from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from football_prediction.features.attack_defense_strength import (
    build_attack_defense_strength_features,
)

DEFAULT_HOME_AWAY_INPUT = Path(
    "data/gold/team_home_away_features_last_5.parquet"
)

DEFAULT_LEAGUE_CONTEXT_INPUT = Path(
    "data/gold/league_context.parquet"
)

DEFAULT_OUTPUT = Path(
    "data/gold/attack_defense_strength.parquet"
)


def parse_args(
    arguments: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build venue-aware attack and defensive "
            "concession strength features"
        )
    )

    parser.add_argument(
        "--home-away-input",
        type=Path,
        default=DEFAULT_HOME_AWAY_INPUT,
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

    home_away = pl.read_parquet(
        options.home_away_input
    )

    league_context = pl.read_parquet(
        options.league_context_input
    )

    features = (
        build_attack_defense_strength_features(
            home_away,
            league_context,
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
