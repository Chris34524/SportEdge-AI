"""Temporal Logistic Regression baseline for 1X2 probabilities."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Final, cast

import joblib  # type: ignore[import-untyped]
import numpy as np
import polars as pl
import sklearn  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

SAFE_METADATA_COLUMNS: Final = (
    "match_key",
    "source",
    "source_snapshot_id",
    "source_fixture_id",
    "season_code",
    "league_code",
    "league_name",
    "match_date",
    "event_time",
    "kickoff_time",
    "home_team",
    "away_team",
)

CLASS_NAMES: Final = (
    "HOME",
    "DRAW",
    "AWAY",
)

LOGISTIC_PROBABILITY_COLUMNS: Final = (
    "logistic_prob_home_win",
    "logistic_prob_draw",
    "logistic_prob_away_win",
)

LOGISTIC_OUTPUT_COLUMNS: Final = (
    *SAFE_METADATA_COLUMNS,
    "logistic_available",
    "logistic_training_rows_before",
    *LOGISTIC_PROBABILITY_COLUMNS,
)

FEATURE_NAMES: Final = (
    "elo_diff",
    "home_ppg_last_5",
    "away_ppg_last_5",
    "home_goals_for_avg_last_5",
    "away_goals_for_avg_last_5",
    "home_goals_against_avg_last_5",
    "away_goals_against_avg_last_5",
    "home_goal_difference_avg_last_5",
    "away_goal_difference_avg_last_5",
    "home_ppg_last_10",
    "away_ppg_last_10",
    "home_goals_for_avg_last_10",
    "away_goals_for_avg_last_10",
    "home_goals_against_avg_last_10",
    "away_goals_against_avg_last_10",
    "home_goal_difference_avg_last_10",
    "away_goal_difference_avg_last_10",
    "home_venue_ppg_last_5",
    "away_venue_ppg_last_5",
    "home_venue_goals_for_avg_last_5",
    "away_venue_goals_for_avg_last_5",
    "home_venue_goals_against_avg_last_5",
    "away_venue_goals_against_avg_last_5",
    "home_venue_goal_difference_avg_last_5",
    "away_venue_goal_difference_avg_last_5",
    "home_attack_strength_last_5",
    "away_attack_strength_last_5",
    "home_defense_concession_ratio_last_5",
    "away_defense_concession_ratio_last_5",
    "league_home_goals_avg_before",
    "league_away_goals_avg_before",
    "league_home_win_rate_before",
    "league_draw_rate_before",
    "league_away_win_rate_before",
    "league_btts_rate_before",
    "league_over_2_5_rate_before",
)

OUTPUT_SORT_COLUMNS: Final = (
    "league_code",
    "match_date",
    "match_key",
)

TEAM_IDENTITY: Final = (
    "match_key",
    "team",
    "venue",
)

FORBIDDEN_FEATURE_FRAGMENTS: Final = (
    "result",
    "goal_actual",
    "odds",
    "market",
    "poisson",
    "lambda",
)


def _require_columns(
    frame: pl.DataFrame,
    required: set[str],
    *,
    label: str,
) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")


def _validate_team_rows(frame: pl.DataFrame, *, label: str) -> None:
    duplicates = frame.group_by(list(TEAM_IDENTITY)).len().filter(pl.col("len") != 1)
    if duplicates.height:
        raise ValueError(f"{label} must contain one row per match_key + team + venue")


def _validate_match_structure(frame: pl.DataFrame) -> None:
    structure = frame.group_by("match_key").agg(
        pl.len().alias("rows"),
        ((pl.col("venue") == "HOME").fill_null(False).cast(pl.Int64).sum()).alias("home_rows"),
        ((pl.col("venue") == "AWAY").fill_null(False).cast(pl.Int64).sum()).alias("away_rows"),
        pl.col("team").n_unique().alias("teams"),
        pl.col("league_code").n_unique().alias("leagues"),
        pl.col("match_date").n_unique().alias("dates"),
    )
    invalid = structure.filter(
        (pl.col("rows") != 2)
        | (pl.col("home_rows") != 1)
        | (pl.col("away_rows") != 1)
        | (pl.col("teams") != 2)
        | (pl.col("leagues") != 1)
        | (pl.col("dates") != 1)
    )
    if invalid.height:
        raise ValueError("each match_key must contain exactly one HOME and one AWAY row")


def _validate_feature_contract() -> None:
    invalid = [
        feature
        for feature in FEATURE_NAMES
        if any(fragment in feature for fragment in FORBIDDEN_FEATURE_FRAGMENTS)
    ]
    if invalid:
        raise ValueError(f"forbidden leakage features in contract: {invalid}")


def canonical_target(result_for_home: str) -> str:
    if result_for_home == "W":
        return "HOME"
    if result_for_home == "D":
        return "DRAW"
    if result_for_home == "L":
        return "AWAY"
    raise ValueError(f"invalid HOME result_for: {result_for_home!r}")


def _home_away_select(
    frame: pl.DataFrame,
    columns: Sequence[str],
    prefix: str,
) -> pl.DataFrame:
    return frame.select(
        [
            "match_key",
            *[pl.col(column).alias(f"{prefix}_{column}") for column in columns],
        ]
    )


def _join_fixture_columns(
    base: pl.DataFrame,
    team_frame: pl.DataFrame,
    columns: Sequence[str],
    *,
    home_prefix: str,
    away_prefix: str,
    label: str,
) -> pl.DataFrame:
    _require_columns(team_frame, set(TEAM_IDENTITY) | set(columns), label=label)
    _validate_team_rows(team_frame, label=label)
    home = _home_away_select(team_frame.filter(pl.col("venue") == "HOME"), columns, home_prefix)
    away = _home_away_select(team_frame.filter(pl.col("venue") == "AWAY"), columns, away_prefix)
    return base.join(home, on="match_key", how="left", validate="1:1").join(
        away, on="match_key", how="left", validate="1:1"
    )


def assemble_logistic_1x2_dataset(
    *,
    history: pl.DataFrame,
    rolling5: pl.DataFrame,
    rolling10: pl.DataFrame,
    home_away5: pl.DataFrame,
    attack_defense: pl.DataFrame,
    league_context: pl.DataFrame,
    elo_difference: pl.DataFrame,
) -> pl.DataFrame:
    """Assemble one fixture-level row per match_key for W01-17."""
    _validate_feature_contract()
    _require_columns(
        history,
        set(SAFE_METADATA_COLUMNS[:10])
        | {"team", "opponent", "venue", "result_for"},
        label="team history",
    )
    _validate_team_rows(history, label="team history")
    _validate_match_structure(history)

    home_history = history.filter(pl.col("venue") == "HOME").select(
        [
            *SAFE_METADATA_COLUMNS[:10],
            pl.col("team").alias("home_team"),
            pl.col("opponent").alias("away_team"),
            pl.col("result_for").alias("home_result_for"),
        ]
    )
    away_history = history.filter(pl.col("venue") == "AWAY").select(
        [
            "match_key",
            pl.col("team").alias("away_team_check"),
            pl.col("opponent").alias("home_team_check"),
        ]
    )
    base = home_history.join(away_history, on="match_key", how="inner", validate="1:1")
    if base.height != history["match_key"].n_unique():
        raise ValueError("fixture-level history assembly dropped fixtures")
    reciprocal_bad = base.filter(
        (pl.col("home_team") != pl.col("home_team_check"))
        | (pl.col("away_team") != pl.col("away_team_check"))
    )
    if reciprocal_bad.height:
        raise ValueError("HOME/AWAY teams are not reciprocal")
    base = base.with_columns(
        pl.col("home_result_for").map_elements(canonical_target, return_dtype=pl.String).alias("target")
    ).select([*SAFE_METADATA_COLUMNS, "target"])

    rolling_columns_5 = (
        "ppg_last_5",
        "goals_for_avg_last_5",
        "goals_against_avg_last_5",
        "goal_difference_avg_last_5",
    )
    rolling_columns_10 = (
        "ppg_last_10",
        "goals_for_avg_last_10",
        "goals_against_avg_last_10",
        "goal_difference_avg_last_10",
    )
    venue_columns = (
        "venue_ppg_last_5",
        "venue_goals_for_avg_last_5",
        "venue_goals_against_avg_last_5",
        "venue_goal_difference_avg_last_5",
    )
    strength_columns = (
        "attack_strength_last_5",
        "defense_concession_ratio_last_5",
    )

    features = _join_fixture_columns(base, rolling5, rolling_columns_5, home_prefix="home", away_prefix="away", label="rolling5")
    features = _join_fixture_columns(features, rolling10, rolling_columns_10, home_prefix="home", away_prefix="away", label="rolling10")
    features = _join_fixture_columns(features, home_away5, venue_columns, home_prefix="home", away_prefix="away", label="home-away5")
    features = _join_fixture_columns(features, attack_defense, strength_columns, home_prefix="home", away_prefix="away", label="attack-defense")

    _require_columns(league_context, set(TEAM_IDENTITY) | {
        "league_home_goals_avg_before",
        "league_away_goals_avg_before",
        "league_home_win_rate_before",
        "league_draw_rate_before",
        "league_away_win_rate_before",
        "league_btts_rate_before",
        "league_over_2_5_rate_before",
    }, label="league context")
    league_home = league_context.filter(pl.col("venue") == "HOME").select([
        "match_key",
        "league_home_goals_avg_before",
        "league_away_goals_avg_before",
        "league_home_win_rate_before",
        "league_draw_rate_before",
        "league_away_win_rate_before",
        "league_btts_rate_before",
        "league_over_2_5_rate_before",
    ])
    features = features.join(league_home, on="match_key", how="left", validate="1:1")

    _require_columns(elo_difference, set(TEAM_IDENTITY) | {"elo_diff"}, label="elo difference")
    elo_home = elo_difference.filter(pl.col("venue") == "HOME").select(["match_key", "elo_diff"])
    features = features.join(elo_home, on="match_key", how="left", validate="1:1")

    if features.height != base.height:
        raise ValueError("feature assembly changed fixture row count")

    return features.select([*SAFE_METADATA_COLUMNS, "target", *FEATURE_NAMES]).sort(list(OUTPUT_SORT_COLUMNS))


def mark_feature_eligibility(dataset: pl.DataFrame) -> pl.DataFrame:
    _require_columns(dataset, set(FEATURE_NAMES) | {"target"}, label="logistic dataset")
    finite_checks = [pl.col(feature).is_not_null() & pl.col(feature).is_finite() for feature in FEATURE_NAMES]
    return dataset.with_columns(pl.all_horizontal(finite_checks).alias("feature_eligible"))


def _make_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(solver="newton-cholesky", C=1.0, max_iter=100)),
        ]
    )


def _probability_map(pipeline: Pipeline, features: np.ndarray) -> list[dict[str, float]]:
    probabilities = pipeline.predict_proba(features)
    classes = [str(value) for value in cast(LogisticRegression, pipeline.named_steps["model"]).classes_]
    class_index = {label: index for index, label in enumerate(classes)}
    missing = set(CLASS_NAMES) - set(class_index)
    if missing:
        raise RuntimeError(f"trained model is missing classes: {sorted(missing)}")
    rows: list[dict[str, float]] = []
    for row in probabilities:
        mapped = {
            "logistic_prob_home_win": float(row[class_index["HOME"]]),
            "logistic_prob_draw": float(row[class_index["DRAW"]]),
            "logistic_prob_away_win": float(row[class_index["AWAY"]]),
        }
        if any((not math.isfinite(value) or value < 0 or value > 1) for value in mapped.values()):
            raise RuntimeError("Logistic probabilities must be finite and within [0, 1]")
        rows.append(mapped)
    return rows


def build_logistic_1x2_oof_predictions(dataset: pl.DataFrame) -> pl.DataFrame:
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

    for prediction_date in sorted(indices_by_date):
        test_indices = indices_by_date[prediction_date]
        score_indices = [idx for idx in test_indices if eligible[idx]]
        mapped_predictions: dict[int, dict[str, float]] = {}
        has_all_classes = all(count > 0 for count in train_class_counts.values())

        if score_indices and has_all_classes:
            pipeline = _make_pipeline()
            train_array = np.asarray(train_indices, dtype=np.int64)
            score_array = np.asarray(score_indices, dtype=np.int64)
            pipeline.fit(feature_matrix[train_array], targets[train_array])
            probabilities = _probability_map(pipeline, feature_matrix[score_array])
            mapped_predictions = dict(zip(score_indices, probabilities, strict=True))

        for idx in test_indices:
            source = marked.row(idx, named=True)
            row = {column: source[column] for column in SAFE_METADATA_COLUMNS}
            row["logistic_training_rows_before"] = len(train_indices)
            prediction = mapped_predictions.get(idx)
            row["logistic_available"] = prediction is not None
            if prediction is None:
                row.update({column: None for column in LOGISTIC_PROBABILITY_COLUMNS})
            else:
                row.update(prediction)
            output_rows.append(row)

        for idx in test_indices:
            if eligible[idx]:
                train_indices.append(idx)
                target = str(targets[idx])
                if target in train_class_counts:
                    train_class_counts[target] += 1

    return pl.DataFrame(output_rows, infer_schema_length=None).select(list(LOGISTIC_OUTPUT_COLUMNS)).sort(list(OUTPUT_SORT_COLUMNS))


def train_final_logistic_1x2_model(dataset: pl.DataFrame) -> tuple[Pipeline, pl.DataFrame]:
    marked = mark_feature_eligibility(dataset)
    eligible = marked.filter(pl.col("feature_eligible"))
    classes = set(eligible["target"].to_list())
    if not set(CLASS_NAMES).issubset(classes):
        raise ValueError("final training data must contain HOME, DRAW, and AWAY")
    pipeline = _make_pipeline()
    pipeline.fit(eligible.select(list(FEATURE_NAMES)).to_numpy(), np.asarray(eligible["target"].to_list()))
    return pipeline, eligible


def write_model_artifacts(
    *,
    pipeline: Pipeline,
    training_frame: pl.DataFrame,
    model_path: Path,
    metadata_path: Path,
    git_commit_base: str | None = None,
) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    model = cast(LogisticRegression, pipeline.named_steps["model"])
    metadata = {
        "model_type": "LogisticRegression 1X2 baseline",
        "sklearn_version": sklearn.__version__,
        "feature_names": list(FEATURE_NAMES),
        "class_names": [str(value) for value in model.classes_],
        "training_rows": training_frame.height,
        "training_start_date": str(training_frame["match_date"].min()),
        "training_end_date": str(training_frame["match_date"].max()),
        "coefficient_shape": list(model.coef_.shape),
        "intercept_shape": list(model.intercept_.shape),
        "git_commit_base": git_commit_base,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def probability_metrics(frame: pl.DataFrame) -> dict[str, float]:
    available = frame.filter(pl.col("logistic_available"))
    y = available["target"].to_list()
    probabilities = available.select(list(LOGISTIC_PROBABILITY_COLUMNS)).to_numpy()
    class_to_index = {"HOME": 0, "DRAW": 1, "AWAY": 2}
    indices = np.asarray([class_to_index[str(value)] for value in y])
    clipped = np.clip(probabilities, 1e-15, 1.0)
    log_loss = float(-np.log(clipped[np.arange(len(indices)), indices]).mean())
    accuracy = float((probabilities.argmax(axis=1) == indices).mean())
    one_hot = np.zeros_like(probabilities)
    one_hot[np.arange(len(indices)), indices] = 1.0
    brier = float(((probabilities - one_hot) ** 2).sum(axis=1).mean())
    return {"log_loss": log_loss, "accuracy": accuracy, "brier": brier}
