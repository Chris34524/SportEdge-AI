from __future__ import annotations

import math

import polars as pl
import pytest
from logistic_1x2_test_helpers import _inputs

from football_prediction.features.logistic_1x2 import (
    CLASS_NAMES,
    FEATURE_NAMES,
    LOGISTIC_PROBABILITY_COLUMNS,
    assemble_logistic_1x2_dataset,
    build_logistic_1x2_oof_predictions,
    canonical_target,
    mark_feature_eligibility,
)


def _dataset() -> pl.DataFrame:
    return assemble_logistic_1x2_dataset(**_inputs())


def test_feature_contract_is_stable_and_leakage_free() -> None:
    assert "elo_diff" in FEATURE_NAMES
    assert "home_ppg_last_5" in FEATURE_NAMES
    assert "away_attack_strength_last_5" in FEATURE_NAMES
    forbidden = ("result", "odds", "market", "poisson", "lambda")
    assert all(not any(fragment in feature for fragment in forbidden) for feature in FEATURE_NAMES)


def test_target_canonicalization() -> None:
    assert canonical_target("W") == "HOME"
    assert canonical_target("D") == "DRAW"
    assert canonical_target("L") == "AWAY"
    with pytest.raises(ValueError):
        canonical_target("X")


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
    predictions = build_logistic_1x2_oof_predictions(_dataset())
    available = predictions.filter(pl.col("logistic_available"))
    assert available.height == 2
    for row in available.iter_rows(named=True):
        values = [row[column] for column in LOGISTIC_PROBABILITY_COLUMNS]
        assert all(value is not None for value in values)
        assert all(math.isfinite(float(value)) for value in values)
        assert all(0 <= float(value) <= 1 for value in values)
        assert sum(float(value) for value in values) == pytest.approx(1.0)


def test_model_is_deterministic_after_shuffle() -> None:
    dataset = _dataset()
    expected = build_logistic_1x2_oof_predictions(dataset)
    actual = build_logistic_1x2_oof_predictions(dataset.reverse())
    assert actual.equals(expected)
