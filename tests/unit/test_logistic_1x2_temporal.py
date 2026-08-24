from __future__ import annotations

import polars as pl
from logistic_1x2_test_helpers import _inputs
from test_logistic_1x2 import _dataset

from football_prediction.features.logistic_1x2 import (
    build_logistic_1x2_oof_predictions,
)


def test_same_day_fixtures_do_not_train_each_other() -> None:
    predictions = build_logistic_1x2_oof_predictions(_dataset())
    same_day = predictions.filter(pl.col("match_date") == pl.date(2025, 1, 4))
    assert same_day["logistic_training_rows_before"].to_list() == [3, 3]


def test_future_target_does_not_modify_past_prediction() -> None:
    dataset = _dataset()
    baseline = build_logistic_1x2_oof_predictions(dataset)
    changed = dataset.with_columns(
        pl.when(pl.col("match_key") == "m5")
        .then(pl.lit("AWAY"))
        .otherwise(pl.col("target"))
        .alias("target")
    )
    actual = build_logistic_1x2_oof_predictions(changed)
    assert actual.filter(pl.col("match_key") == "m4").select(baseline.columns).equals(
        baseline.filter(pl.col("match_key") == "m4")
    )


def test_prior_target_can_modify_later_prediction() -> None:
    dataset = _dataset()
    baseline = build_logistic_1x2_oof_predictions(dataset)
    changed = dataset.with_columns(
        pl.when(pl.col("match_key") == "m1")
        .then(pl.lit("AWAY"))
        .otherwise(pl.col("target"))
        .alias("target")
    )
    actual = build_logistic_1x2_oof_predictions(changed)
    assert not actual.filter(pl.col("match_key") == "m4").select([
        "logistic_prob_home_win", "logistic_prob_draw", "logistic_prob_away_win"
    ]).equals(baseline.filter(pl.col("match_key") == "m4").select([
        "logistic_prob_home_win", "logistic_prob_draw", "logistic_prob_away_win"
    ]))


def test_leakage_columns_do_not_change_assembly_or_predictions() -> None:
    inputs = _inputs()
    base = _dataset()
    polluted = inputs["history"].with_columns(
        result=pl.lit("H"),
        home_goals=pl.lit(99),
        away_goals=pl.lit(88),
        odds_home=pl.lit(1.01),
        market_prob_home=pl.lit(0.99),
        lambda_home=pl.lit(7.0),
        poisson_prob_home_win=pl.lit(0.99),
    )
    inputs["history"] = polluted
    from football_prediction.features.logistic_1x2 import assemble_logistic_1x2_dataset
    actual_dataset = assemble_logistic_1x2_dataset(**inputs)
    assert actual_dataset.equals(base)
    assert build_logistic_1x2_oof_predictions(actual_dataset).equals(build_logistic_1x2_oof_predictions(base))
