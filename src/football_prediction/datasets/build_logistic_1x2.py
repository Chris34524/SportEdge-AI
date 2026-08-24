from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import polars as pl

from football_prediction.features.logistic_1x2 import (
    assemble_logistic_1x2_dataset,
    build_logistic_1x2_oof_predictions,
    train_final_logistic_1x2_model,
    write_model_artifacts,
)

DEFAULT_HISTORY_INPUT = Path("data/gold/team_match_history.parquet")
DEFAULT_ROLLING5_INPUT = Path("data/gold/team_features_last_5.parquet")
DEFAULT_ROLLING10_INPUT = Path("data/gold/team_features_last_10.parquet")
DEFAULT_HOME_AWAY5_INPUT = Path("data/gold/team_home_away_features_last_5.parquet")
DEFAULT_ATTACK_DEFENSE_INPUT = Path("data/gold/attack_defense_strength.parquet")
DEFAULT_LEAGUE_CONTEXT_INPUT = Path("data/gold/league_context.parquet")
DEFAULT_ELO_DIFFERENCE_INPUT = Path("data/gold/elo_difference.parquet")
DEFAULT_OUTPUT = Path("data/gold/logistic_1x2_oof.parquet")
DEFAULT_MODEL_OUTPUT = Path("data/models/logistic_1x2.joblib")
DEFAULT_METADATA_OUTPUT = Path("data/models/logistic_1x2_metadata.json")


def parse_args(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build temporal Logistic Regression 1X2 OOF predictions")
    parser.add_argument("--history-input", type=Path, default=DEFAULT_HISTORY_INPUT)
    parser.add_argument("--rolling5-input", type=Path, default=DEFAULT_ROLLING5_INPUT)
    parser.add_argument("--rolling10-input", type=Path, default=DEFAULT_ROLLING10_INPUT)
    parser.add_argument("--home-away5-input", type=Path, default=DEFAULT_HOME_AWAY5_INPUT)
    parser.add_argument("--attack-defense-input", type=Path, default=DEFAULT_ATTACK_DEFENSE_INPUT)
    parser.add_argument("--league-context-input", type=Path, default=DEFAULT_LEAGUE_CONTEXT_INPUT)
    parser.add_argument("--elo-difference-input", type=Path, default=DEFAULT_ELO_DIFFERENCE_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-output", type=Path, default=DEFAULT_MODEL_OUTPUT)
    parser.add_argument("--metadata-output", type=Path, default=DEFAULT_METADATA_OUTPUT)
    return parser.parse_args(arguments)


def _git_head() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(arguments: list[str] | None = None) -> None:
    options = parse_args(arguments)
    dataset = assemble_logistic_1x2_dataset(
        history=pl.read_parquet(options.history_input),
        rolling5=pl.read_parquet(options.rolling5_input),
        rolling10=pl.read_parquet(options.rolling10_input),
        home_away5=pl.read_parquet(options.home_away5_input),
        attack_defense=pl.read_parquet(options.attack_defense_input),
        league_context=pl.read_parquet(options.league_context_input),
        elo_difference=pl.read_parquet(options.elo_difference_input),
    )
    predictions = build_logistic_1x2_oof_predictions(dataset)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.write_parquet(options.output, compression="zstd")
    pipeline, training_frame = train_final_logistic_1x2_model(dataset)
    write_model_artifacts(
        pipeline=pipeline,
        training_frame=training_frame,
        model_path=options.model_output,
        metadata_path=options.metadata_output,
        git_commit_base=_git_head(),
    )


if __name__ == "__main__":
    main()
