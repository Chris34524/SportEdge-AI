from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from football_prediction.features.team_history import build_team_match_history


def parse_args(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build chronological team match history")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/silver/historical_matches.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/gold/team_match_history.parquet"),
    )
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> None:
    options = parse_args(arguments)
    matches = pl.read_parquet(options.input)
    history = build_team_match_history(matches)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    history.write_parquet(options.output, compression="zstd")


if __name__ == "__main__":
    main()