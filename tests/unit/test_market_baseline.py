from __future__ import annotations

import math

import polars as pl
import pytest

from football_prediction.features.market_baseline import (
    MARKET_FEATURE_COLUMNS,
    ODDS_COLUMNS,
    OUTPUT_COLUMNS,
    build_market_baseline_features,
)


def _frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "odds_home": [
                2.0,
                4.0,
            ],
            "odds_draw": [
                3.5,
                4.0,
            ],
            "odds_away": [
                4.0,
                4.0,
            ],
            "result": [
                "H",
                "D",
            ],
            "home_goals": [
                2,
                1,
            ],
        }
    )


def test_feature_contract_is_stable() -> None:
    assert tuple(
        ODDS_COLUMNS
    ) == (
        "odds_home",
        "odds_draw",
        "odds_away",
    )

    assert tuple(
        MARKET_FEATURE_COLUMNS
    ) == (
        "market_available",
        "market_implied_home_raw",
        "market_implied_draw_raw",
        "market_implied_away_raw",
        "market_overround",
        "market_margin",
        "market_prob_home",
        "market_prob_draw",
        "market_prob_away",
    )


def test_complete_triplet_computes_raw_implied_probabilities() -> None:
    result = (
        build_market_baseline_features(
            _frame()
        )
    )

    row = result.row(
        0,
        named=True,
    )

    assert (
        row["market_available"]
        is True
    )

    assert (
        row[
            "market_implied_home_raw"
        ]
        == pytest.approx(
            0.5
        )
    )

    assert (
        row[
            "market_implied_draw_raw"
        ]
        == pytest.approx(
            1.0 / 3.5
        )
    )

    assert (
        row[
            "market_implied_away_raw"
        ]
        == pytest.approx(
            0.25
        )
    )


def test_known_example_matches_manual_overround_math() -> None:
    result = (
        build_market_baseline_features(
            _frame()
        )
    )

    row = result.row(
        0,
        named=True,
    )

    expected_overround = (
        1.0 / 2.0
        + 1.0 / 3.5
        + 1.0 / 4.0
    )

    assert (
        row["market_overround"]
        == pytest.approx(
            expected_overround
        )
    )

    assert (
        row["market_margin"]
        == pytest.approx(
            expected_overround
            - 1.0
        )
    )


def test_margin_removed_probabilities_sum_to_one() -> None:
    result = (
        build_market_baseline_features(
            _frame()
        )
    )

    probability_sum = (
        result
        .select(
            (
                pl.col(
                    "market_prob_home"
                )
                + pl.col(
                    "market_prob_draw"
                )
                + pl.col(
                    "market_prob_away"
                )
            ).alias(
                "probability_sum"
            )
        )
    )

    assert (
        probability_sum
        .filter(
            (
                pl.col(
                    "probability_sum"
                )
                - 1.0
            )
            .abs()
            > 1e-12
        )
        .is_empty()
    )


def test_known_example_margin_removed_probabilities_are_correct() -> None:
    result = (
        build_market_baseline_features(
            _frame()
        )
    )

    row = result.row(
        0,
        named=True,
    )

    raw_home = 1.0 / 2.0
    raw_draw = 1.0 / 3.5
    raw_away = 1.0 / 4.0

    total = (
        raw_home
        + raw_draw
        + raw_away
    )

    assert (
        row["market_prob_home"]
        == pytest.approx(
            raw_home / total
        )
    )

    assert (
        row["market_prob_draw"]
        == pytest.approx(
            raw_draw / total
        )
    )

    assert (
        row["market_prob_away"]
        == pytest.approx(
            raw_away / total
        )
    )


def test_all_missing_triplet_is_unavailable() -> None:
    frame = pl.DataFrame(
        {
            "odds_home": [
                None,
            ],
            "odds_draw": [
                None,
            ],
            "odds_away": [
                None,
            ],
        },
        schema={
            "odds_home":
                pl.Float64,
            "odds_draw":
                pl.Float64,
            "odds_away":
                pl.Float64,
        },
    )

    result = (
        build_market_baseline_features(
            frame
        )
    )

    row = result.row(
        0,
        named=True,
    )

    assert (
        row["market_available"]
        is False
    )

    for column in (
        "market_implied_home_raw",
        "market_implied_draw_raw",
        "market_implied_away_raw",
        "market_overround",
        "market_margin",
        "market_prob_home",
        "market_prob_draw",
        "market_prob_away",
    ):
        assert row[column] is None


def test_partial_triplet_is_not_partially_normalized() -> None:
    frame = pl.DataFrame(
        {
            "odds_home": [
                2.0,
            ],
            "odds_draw": [
                None,
            ],
            "odds_away": [
                4.0,
            ],
        }
    )

    result = (
        build_market_baseline_features(
            frame
        )
    )

    row = result.row(
        0,
        named=True,
    )

    assert (
        row["market_available"]
        is False
    )

    assert (
        row[
            "market_implied_home_raw"
        ]
        is None
    )

    assert (
        row[
            "market_implied_draw_raw"
        ]
        is None
    )

    assert (
        row[
            "market_implied_away_raw"
        ]
        is None
    )

    assert (
        row["market_overround"]
        is None
    )

    assert (
        row["market_margin"]
        is None
    )

    assert (
        row["market_prob_home"]
        is None
    )

    assert (
        row["market_prob_draw"]
        is None
    )

    assert (
        row["market_prob_away"]
        is None
    )


@pytest.mark.parametrize(
    "invalid",
    [
        1.0,
        0.0,
        -2.0,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_decimal_odds_fail_fast(
    invalid: float,
) -> None:
    frame = pl.DataFrame(
        {
            "odds_home": [
                invalid,
            ],
            "odds_draw": [
                3.0,
            ],
            "odds_away": [
                4.0,
            ],
        }
    )

    with pytest.raises(
        ValueError,
        match=(
            "finite and > 1.0"
        ),
    ):
        build_market_baseline_features(
            frame
        )


def test_missing_required_column_fails_fast() -> None:
    frame = pl.DataFrame(
        {
            "odds_home": [
                2.0,
            ],
            "odds_draw": [
                3.0,
            ],
        }
    )

    with pytest.raises(
        ValueError,
        match=(
            "missing columns"
        ),
    ):
        build_market_baseline_features(
            frame
        )


def test_underround_is_preserved_not_rejected() -> None:
    frame = pl.DataFrame(
        {
            "odds_home": [
                4.0,
            ],
            "odds_draw": [
                4.0,
            ],
            "odds_away": [
                4.0,
            ],
        }
    )

    result = (
        build_market_baseline_features(
            frame
        )
    )

    row = result.row(
        0,
        named=True,
    )

    assert (
        row["market_overround"]
        == pytest.approx(
            0.75
        )
    )

    assert (
        row["market_margin"]
        == pytest.approx(
            -0.25
        )
    )

    assert (
        row["market_prob_home"]
        == pytest.approx(
            1.0 / 3.0
        )
    )

    assert (
        row["market_prob_draw"]
        == pytest.approx(
            1.0 / 3.0
        )
    )

    assert (
        row["market_prob_away"]
        == pytest.approx(
            1.0 / 3.0
        )
    )


def test_output_contains_only_market_contract() -> None:
    result = (
        build_market_baseline_features(
            _frame()
        )
    )

    assert result.columns == list(
        OUTPUT_COLUMNS
    )

    assert (
        "result"
        not in result.columns
    )

    assert (
        "home_goals"
        not in result.columns
    )


def test_input_row_count_is_preserved() -> None:
    frame = _frame()

    result = (
        build_market_baseline_features(
            frame
        )
    )

    assert (
        result.height
        == frame.height
    )


def test_all_complete_outputs_are_finite() -> None:
    result = (
        build_market_baseline_features(
            _frame()
        )
    )

    for column in (
        "market_implied_home_raw",
        "market_implied_draw_raw",
        "market_implied_away_raw",
        "market_overround",
        "market_margin",
        "market_prob_home",
        "market_prob_draw",
        "market_prob_away",
    ):
        values = (
            result[
                column
            ]
            .drop_nulls()
            .to_list()
        )

        assert all(
            math.isfinite(
                float(value)
            )
            for value in values
        )


def test_calculation_is_deterministic() -> None:
    frame = _frame()

    ordered = (
        build_market_baseline_features(
            frame
        )
    )

    shuffled_input = (
        frame
        .reverse()
    )

    shuffled = (
        build_market_baseline_features(
            shuffled_input
        )
        .reverse()
    )

    assert ordered.equals(
        shuffled
    )
