from __future__ import annotations

import math

import polars as pl
import pytest
from logistic_1x2_test_helpers import _inputs

from football_prediction.features.catboost_1x2 import (
    CATBOOST_PARAMS,
    CATBOOST_PROBABILITY_COLUMNS,
    build_catboost_1x2_oof_predictions,
    train_final_catboost_1x2_model,
)
from football_prediction.features.logistic_1x2 import (
    CLASS_NAMES,
    FEATURE_NAMES,
    assemble_logistic_1x2_dataset,
    mark_feature_eligibility,
)


def _vary_dataset(dataset: pl.DataFrame) -> pl.DataFrame:
    indexed = dataset.with_row_index("synthetic_idx")
    return indexed.with_columns(
        [
            (pl.col(feature) + pl.col("synthetic_idx") * 0.01).alias(feature)
            for feature in FEATURE_NAMES
        ]
    ).drop("synthetic_idx")


def _dataset() -> pl.DataFrame:
    return _vary_dataset(assemble_logistic_1x2_dataset(**_inputs()))


def test_feature_contract_matches_w01_17_and_is_leakage_free() -> None:
    assert len(FEATURE_NAMES) == 36
    assert "elo_diff" in FEATURE_NAMES
    assert "home_ppg_last_5" in FEATURE_NAMES
    assert "away_attack_strength_last_5" in FEATURE_NAMES
    forbidden = (
        "result",
        "goal_actual",
        "odds",
        "market",
        "poisson",
        "lambda",
        "logistic",
    )
    assert all(
        not any(fragment in feature for fragment in forbidden)
        for feature in FEATURE_NAMES
    )


def test_catboost_params_are_fixed() -> None:
    assert CATBOOST_PARAMS == {
        "loss_function": "MultiClass",
        "iterations": 200,
        "depth": 6,
        "learning_rate": 0.05,
        "l2_leaf_reg": 3.0,
        "random_seed": 42,
        "random_strength": 0.0,
        "bootstrap_type": "No",
        "verbose": False,
        "allow_writing_files": False,
        "thread_count": 1,
    }


def test_assembly_preserves_fixture_level_rows() -> None:
    dataset = _dataset()
    assert dataset.height == 5
    assert dataset["match_key"].n_unique() == 5
    assert set(dataset["target"]) == set(CLASS_NAMES)


def test_complete_case_policy_marks_missing_feature_unavailable() -> None:
    dataset = _dataset().with_columns(
        pl.when(pl.col("match_key") == "m4")
        .then(None)
        .otherwise(pl.col("home_ppg_last_5"))
        .alias("home_ppg_last_5")
    )
    marked = mark_feature_eligibility(dataset)
    row = marked.filter(pl.col("match_key") == "m4").row(0, named=True)
    assert row["feature_eligible"] is False


def test_probabilities_contract_and_class_mapping() -> None:
    predictions = build_catboost_1x2_oof_predictions(_dataset())
    available = predictions.filter(pl.col("catboost_available"))
    assert available.height == 2
    for row in available.iter_rows(named=True):
        values = [row[column] for column in CATBOOST_PROBABILITY_COLUMNS]
        assert all(value is not None for value in values)
        assert all(math.isfinite(float(value)) for value in values)
        assert all(0 <= float(value) <= 1 for value in values)
        assert sum(float(value) for value in values) == pytest.approx(1.0)


def test_model_is_deterministic_after_shuffle() -> None:
    dataset = _dataset()
    expected = build_catboost_1x2_oof_predictions(dataset)
    actual = build_catboost_1x2_oof_predictions(dataset.reverse())
    assert actual.equals(expected)


def test_final_model_uses_all_eligible_rows() -> None:
    model, training_frame = train_final_catboost_1x2_model(_dataset())
    assert training_frame.height == 5
    assert [str(value) for value in model.classes_] == ["AWAY", "DRAW", "HOME"]
