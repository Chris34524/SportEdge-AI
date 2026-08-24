"""Temporal CatBoost challenger for 1X2 probabilities."""

from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any, Final

import catboost  # type: ignore[import-untyped]
import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool

from football_prediction.features.logistic_1x2 import (
    CLASS_NAMES,
    FEATURE_NAMES,
    OUTPUT_SORT_COLUMNS,
    SAFE_METADATA_COLUMNS,
    mark_feature_eligibility,
)

CATBOOST_OOF_WORKERS: Final = 1

CATBOOST_PARAMS: Final[dict[str, Any]] = {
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

CATBOOST_PROBABILITY_COLUMNS: Final = (
    "catboost_prob_home_win",
    "catboost_prob_draw",
    "catboost_prob_away_win",
)

CATBOOST_OUTPUT_COLUMNS: Final = (
    *SAFE_METADATA_COLUMNS,
    "catboost_available",
    "catboost_training_rows_before",
    *CATBOOST_PROBABILITY_COLUMNS,
)


def _make_model() -> CatBoostClassifier:
    return CatBoostClassifier(**CATBOOST_PARAMS)


def _probability_map(
    model: CatBoostClassifier, features: np.ndarray | Pool
) -> list[dict[str, float]]:
    probabilities = model.predict_proba(features)
    classes = [str(value) for value in model.classes_]
    class_index = {label: index for index, label in enumerate(classes)}
    missing = set(CLASS_NAMES) - set(class_index)
    if missing:
        raise RuntimeError(f"trained model is missing classes: {sorted(missing)}")
    rows: list[dict[str, float]] = []
    for row in probabilities:
        mapped = {
            "catboost_prob_home_win": float(row[class_index["HOME"]]),
            "catboost_prob_draw": float(row[class_index["DRAW"]]),
            "catboost_prob_away_win": float(row[class_index["AWAY"]]),
        }
        if any(
            (not math.isfinite(value) or value < 0 or value > 1)
            for value in mapped.values()
        ):
            raise RuntimeError(
                "CatBoost probabilities must be finite and within [0, 1]"
            )
        rows.append(mapped)
    return rows


_OOF_FEATURE_MATRIX: np.ndarray | None = None
_OOF_TARGETS: np.ndarray | None = None


def _set_oof_worker_data(feature_matrix: np.ndarray, targets: np.ndarray) -> None:
    global _OOF_FEATURE_MATRIX, _OOF_TARGETS
    _OOF_FEATURE_MATRIX = feature_matrix
    _OOF_TARGETS = targets


def _fit_predict_task(
    train_indices: tuple[int, ...],
    score_indices: tuple[int, ...],
) -> tuple[tuple[int, dict[str, float]], ...]:
    if _OOF_FEATURE_MATRIX is None or _OOF_TARGETS is None:
        raise RuntimeError("OOF worker data has not been initialized")
    train_array = np.asarray(train_indices, dtype=np.int64)
    score_array = np.asarray(score_indices, dtype=np.int64)
    train_pool = Pool(
        _OOF_FEATURE_MATRIX[train_array],
        _OOF_TARGETS[train_array],
        feature_names=list(FEATURE_NAMES),
    )
    score_pool = Pool(
        _OOF_FEATURE_MATRIX[score_array], feature_names=list(FEATURE_NAMES)
    )
    model = _make_model()
    model.fit(train_pool)
    probabilities = _probability_map(model, score_pool)
    return tuple(zip(score_indices, probabilities, strict=True))


def build_catboost_1x2_oof_predictions(
    dataset: pl.DataFrame, *, workers: int = CATBOOST_OOF_WORKERS
) -> pl.DataFrame:
    """Run expanding-date OOF predictions with no same-day leakage."""
    marked = mark_feature_eligibility(dataset).sort(["match_date", "match_key"])
    output_rows: list[dict[str, object]] = []
    feature_matrix = marked.select(list(FEATURE_NAMES)).to_numpy()
    targets = np.asarray(marked["target"].to_list())
    eligible = np.asarray(marked["feature_eligible"].to_list(), dtype=bool)
    dates = marked["match_date"].to_list()

    indices_by_date: dict[date, list[int]] = {}
    for index, prediction_date in enumerate(dates):
        indices_by_date.setdefault(prediction_date, []).append(index)

    train_indices: list[int] = []
    train_class_counts = {class_name: 0 for class_name in CLASS_NAMES}
    prediction_tasks: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    training_rows_before: dict[int, int] = {}

    for prediction_date in sorted(indices_by_date):
        test_indices = indices_by_date[prediction_date]
        score_indices = tuple(idx for idx in test_indices if eligible[idx])
        has_all_classes = all(count > 0 for count in train_class_counts.values())

        if score_indices and has_all_classes:
            prediction_tasks.append((tuple(train_indices), score_indices))

        for idx in test_indices:
            training_rows_before[idx] = len(train_indices)

        for idx in test_indices:
            if eligible[idx]:
                train_indices.append(idx)
                target = str(targets[idx])
                if target in train_class_counts:
                    train_class_counts[target] += 1

    mapped_predictions: dict[int, dict[str, float]] = {}
    if prediction_tasks:
        _set_oof_worker_data(feature_matrix, targets)
        if workers <= 1:
            task_results = [
                _fit_predict_task(train, score) for train, score in prediction_tasks
            ]
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_set_oof_worker_data,
                initargs=(feature_matrix, targets),
            ) as executor:
                future_to_position = {
                    executor.submit(_fit_predict_task, train, score): position
                    for position, (train, score) in enumerate(prediction_tasks)
                }
                task_results = [()] * len(prediction_tasks)
                for completed, future in enumerate(
                    as_completed(future_to_position), start=1
                ):
                    position = future_to_position[future]
                    task_results[position] = future.result()
                    if completed % 25 == 0 or completed == len(prediction_tasks):
                        print(
                            f"catboost oof completed {completed}/{len(prediction_tasks)} windows",
                            file=sys.stderr,
                            flush=True,
                        )
        for task_result in task_results:
            mapped_predictions.update(task_result)

    for idx in range(marked.height):
        source = marked.row(idx, named=True)
        row = {column: source[column] for column in SAFE_METADATA_COLUMNS}
        row["catboost_training_rows_before"] = training_rows_before[idx]
        prediction = mapped_predictions.get(idx)
        row["catboost_available"] = prediction is not None
        if prediction is None:
            row.update({column: None for column in CATBOOST_PROBABILITY_COLUMNS})
        else:
            row.update(prediction)
        output_rows.append(row)

    return (
        pl.DataFrame(output_rows, infer_schema_length=None)
        .select(list(CATBOOST_OUTPUT_COLUMNS))
        .sort(list(OUTPUT_SORT_COLUMNS))
    )


def train_final_catboost_1x2_model(
    dataset: pl.DataFrame,
) -> tuple[CatBoostClassifier, pl.DataFrame]:
    marked = mark_feature_eligibility(dataset)
    eligible = marked.filter(pl.col("feature_eligible"))
    classes = set(eligible["target"].to_list())
    if not set(CLASS_NAMES).issubset(classes):
        raise ValueError("final training data must contain HOME, DRAW, and AWAY")
    model = _make_model()
    model.fit(
        Pool(
            eligible.select(list(FEATURE_NAMES)).to_numpy(),
            np.asarray(eligible["target"].to_list()),
            feature_names=list(FEATURE_NAMES),
        )
    )
    return model, eligible


def feature_importances(model: CatBoostClassifier) -> list[dict[str, float | str]]:
    values = model.get_feature_importance(type="PredictionValuesChange")
    ranked = sorted(
        zip(FEATURE_NAMES, values, strict=True),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    return [
        {"feature": feature, "importance": float(value)} for feature, value in ranked
    ]


def write_model_artifacts(
    *,
    model: CatBoostClassifier,
    training_frame: pl.DataFrame,
    model_path: Path,
    metadata_path: Path,
    git_commit_base: str | None = None,
) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))
    metadata = {
        "model_type": "CatBoostClassifier 1X2 challenger",
        "catboost_version": catboost.__version__,
        "feature_names": list(FEATURE_NAMES),
        "class_names": [str(value) for value in model.classes_],
        "training_rows": training_frame.height,
        "training_start_date": str(training_frame["match_date"].min()),
        "training_end_date": str(training_frame["match_date"].max()),
        "params": CATBOOST_PARAMS,
        "tree_count": int(model.tree_count_),
        "feature_count": len(FEATURE_NAMES),
        "top_feature_importances": feature_importances(model)[:15],
        "git_commit_base": git_commit_base,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def probability_metrics(frame: pl.DataFrame) -> dict[str, float]:
    available = frame.filter(pl.col("catboost_available"))
    y = available["target"].to_list()
    probabilities = available.select(list(CATBOOST_PROBABILITY_COLUMNS)).to_numpy()
    class_to_index = {"HOME": 0, "DRAW": 1, "AWAY": 2}
    indices = np.asarray([class_to_index[str(value)] for value in y])
    clipped = np.clip(probabilities, 1e-15, 1.0)
    log_loss = float(-np.log(clipped[np.arange(len(indices)), indices]).mean())
    accuracy = float((probabilities.argmax(axis=1) == indices).mean())
    one_hot = np.zeros_like(probabilities)
    one_hot[np.arange(len(indices)), indices] = 1.0
    brier = float(((probabilities - one_hot) ** 2).sum(axis=1).mean())
    return {"log_loss": log_loss, "accuracy": accuracy, "brier": brier}
