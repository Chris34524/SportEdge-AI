from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "unit"))

import polars as pl
import pytest
from catboost import CatBoostClassifier
from logistic_1x2_test_helpers import _inputs

from football_prediction.datasets.build_catboost_1x2 import (
    DEFAULT_OUTPUT,
    main,
    parse_args,
)


def _write_inputs(tmp_path: Path) -> dict[str, Path]:
    inputs = _inputs()
    paths = {}
    for name, frame in inputs.items():
        path = tmp_path / "input" / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        if name != "history":
            numeric_columns = [
                column
                for column, dtype in zip(frame.columns, frame.dtypes, strict=True)
                if dtype.is_numeric() and column not in {"matches_played_before"}
            ]
            indexed = frame.with_row_index("synthetic_idx")
            frame = indexed.with_columns(
                [
                    (pl.col(column) + pl.col("synthetic_idx") * 0.01).alias(column)
                    for column in numeric_columns
                ]
            ).drop("synthetic_idx")
        frame.write_parquet(path)
        paths[name] = path
    return paths


def _run_builder(tmp_path: Path) -> tuple[pl.DataFrame, Path, Path]:
    paths = _write_inputs(tmp_path)
    output = tmp_path / "gold" / "catboost_1x2_oof.parquet"
    model = tmp_path / "models" / "catboost_1x2.cbm"
    metadata = tmp_path / "models" / "catboost_1x2_metadata.json"
    main(
        [
            "--history-input",
            str(paths["history"]),
            "--rolling5-input",
            str(paths["rolling5"]),
            "--rolling10-input",
            str(paths["rolling10"]),
            "--home-away5-input",
            str(paths["home_away5"]),
            "--attack-defense-input",
            str(paths["attack_defense"]),
            "--league-context-input",
            str(paths["league_context"]),
            "--elo-difference-input",
            str(paths["elo_difference"]),
            "--output",
            str(output),
            "--model-output",
            str(model),
            "--metadata-output",
            str(metadata),
            "--workers",
            "1",
        ]
    )
    assert output.exists()
    return pl.read_parquet(output), model, metadata


def test_parse_args_defaults_and_custom_paths() -> None:
    defaults = parse_args([])
    assert defaults.output == DEFAULT_OUTPUT
    custom = parse_args(["--output", "custom.parquet"])
    assert custom.output == Path("custom.parquet")


def test_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        parse_args(["--help"])
    assert exc_info.value.code == 0
    assert "CatBoost" in capsys.readouterr().out


def test_builder_writes_oof_and_model_artifacts(tmp_path: Path) -> None:
    output, model_path, metadata_path = _run_builder(tmp_path)
    assert output.height == 5
    assert output["match_key"].n_unique() == 5
    assert model_path.exists()
    assert metadata_path.exists()
    model = CatBoostClassifier()
    model.load_model(str(model_path))
    assert model.tree_count_ == 200
    metadata = json.loads(metadata_path.read_text())
    assert metadata["training_rows"] == 5
    assert metadata["feature_count"] == 36


def test_output_contract_excludes_target_and_leakage(tmp_path: Path) -> None:
    output, _, _ = _run_builder(tmp_path)
    forbidden = {
        "target",
        "result",
        "home_goals",
        "away_goals",
        "odds_home",
        "market_prob_home",
        "lambda_home",
        "poisson_prob_home_win",
        "logistic_prob_home_win",
    }
    assert forbidden.isdisjoint(output.columns)
    unavailable = output.filter(~pl.col("catboost_available"))
    assert unavailable.select(
        [
            pl.col("catboost_prob_home_win").is_null().all(),
            pl.col("catboost_prob_draw").is_null().all(),
            pl.col("catboost_prob_away_win").is_null().all(),
        ]
    ).row(0) == (True, True, True)
    available = output.filter(pl.col("catboost_available"))
    assert (
        available.select(
            [
                (
                    pl.col("catboost_prob_home_win")
                    + pl.col("catboost_prob_draw")
                    + pl.col("catboost_prob_away_win")
                    - 1
                )
                .abs()
                .max()
            ]
        ).item()
        < 1e-12
    )


def test_deterministic_parquet_content(tmp_path: Path) -> None:
    first, _, _ = _run_builder(tmp_path / "a")
    second, _, _ = _run_builder(tmp_path / "b")
    assert first.equals(second)
