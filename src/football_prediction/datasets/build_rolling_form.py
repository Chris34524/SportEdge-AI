from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from football_prediction.features.rolling_form import build_rolling_form_features


def parse_args(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build pre-match rolling form features")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/gold/team_match_history.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument("--window", type=int, default=5)
    options = parser.parse_args(arguments)
    if options.window < 1:
        parser.error("--window must be at least 1")
    if options.output is None:
        options.output = Path(f"data/gold/team_features_last_{options.window}.parquet")
    return options


def main(arguments: list[str] | None = None) -> None:
    options = parse_args(arguments)
    history = pl.read_parquet(options.input)
    features = build_rolling_form_features(history, window_size=options.window)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    features.write_parquet(options.output, compression="zstd")


if __name__ == "__main__":
    main()