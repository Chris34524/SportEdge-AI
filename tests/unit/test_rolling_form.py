from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from football_prediction.datasets.build_rolling_form import parse_args
from football_prediction.features.rolling_form import build_rolling_form_features


def _history() -> pl.DataFrame:
    outcomes = [
        (3, True, False, False, 2, 0),
        (1, False, True, False, 1, 1),
        (3, True, False, False, 3, 1),
        (0, False, False, True, 0, 2),
        (3, True, False, False, 2, 1),
        (0, False, False, True, 1, 2),
        (3, True, False, False, 4, 0),
    ]
    dates = [date(2025, 1, 1) + timedelta(days=7 * index) for index in range(7)]
    return pl.DataFrame(
        {
            "match_key": [f"match-{index}" for index in range(7)],
            "source": ["test"] * 7,
            "source_fixture_id": [None] * 7,
            "source_snapshot_id": ["snapshot"] * 7,
            "season_code": ["2425"] * 5 + ["2526"] * 2,
            "league_code": ["MX1"] * 7,
            "league_name": ["Liga MX"] * 7,
            "match_date": dates,
            "event_time": [datetime.combine(value, datetime.min.time(), tzinfo=UTC) for value in dates],
            "kickoff_time": ["20:00"] * 7,
            "team": ["Juarez"] * 7,
            "opponent": [f"Opponent {index}" for index in range(7)],
            "team_source_name": ["FC Juarez"] * 5 + ["Juarez"] * 2,
            "opponent_source_name": [f"Opponent {index}" for index in range(7)],
            "venue": ["HOME"] * 7,
            "is_home": [True] * 7,
            "previous_match_date": [None, *dates[:-1]],
            "matches_played_before": list(range(7)),
            "points": [value[0] for value in outcomes],
            "win": [value[1] for value in outcomes],
            "draw": [value[2] for value in outcomes],
            "loss": [value[3] for value in outcomes],
            "goals_for": [value[4] for value in outcomes],
            "goals_against": [value[5] for value in outcomes],
            "result_for": ["W", "D", "W", "L", "W", "L", "W"],
            "shots_for": [10.0, 8.0, 12.0, 7.0, 11.0, 9.0, 15.0],
            "shots_against": [4.0, 5.0, 6.0, 8.0, 3.0, 7.0, 2.0],
            "shots_on_target_for": [5.0, 4.0, 6.0, 2.0, 7.0, 3.0, 8.0],
            "shots_on_target_against": [2.0, 3.0, 2.0, 4.0, 1.0, 3.0, 1.0],
            "corners_for": [4.0, 5.0, 6.0, 2.0, 7.0, 3.0, 8.0],
            "corners_against": [3.0, 2.0, 4.0, 6.0, 2.0, 5.0, 1.0],
        }
    )


def _row(features: pl.DataFrame, match_key: str) -> dict[str, object]:
    return features.filter(pl.col("match_key") == match_key).row(0, named=True)


def test_last_five_result_features_and_support() -> None:
    features = build_rolling_form_features(_history())

    assert _row(features, "match-0")["matches_available_last_5"] == 0
    assert _row(features, "match-4")["matches_available_last_5"] == 4
    sixth = _row(features, "match-5")
    assert sixth["matches_available_last_5"] == 5
    assert sixth["points_sum_last_5"] == 10
    assert sixth["ppg_last_5"] == 2.0
    assert sixth["wins_last_5"] == 3
    assert sixth["draws_last_5"] == 1
    assert sixth["losses_last_5"] == 1
    assert sixth["goals_for_sum_last_5"] == 8
    assert sixth["goals_against_sum_last_5"] == 5
    assert sixth["goal_difference_sum_last_5"] == 3
    assert sixth["goals_for_avg_last_5"] == 1.6
    assert sixth["goals_against_avg_last_5"] == 1.0
    assert sixth["goal_difference_avg_last_5"] == pytest.approx(0.6)
    assert _row(features, "match-4")["points_sum_last_5"] is None


def test_optional_stats_require_complete_observable_window() -> None:
    complete = build_rolling_form_features(_history())
    sixth = _row(complete, "match-5")
    assert sixth["shots_observations_last_5"] == 5
    assert sixth["shots_for_avg_last_5"] == 9.6
    assert sixth["shots_against_avg_last_5"] == 5.2

    with_null = _history().with_columns(
        pl.when(pl.col("match_key") == "match-2")
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("shots_for"))
        .alias("shots_for")
    )
    sixth_with_null = _row(build_rolling_form_features(with_null), "match-5")
    assert sixth_with_null["shots_observations_last_5"] == 4
    assert sixth_with_null["shots_for_avg_last_5"] is None

    incomplete_family = _history().with_columns(
        pl.when(pl.col("match_key") == "match-2")
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("shots_against"))
        .alias("shots_against")
    )
    sixth_incomplete = _row(build_rolling_form_features(incomplete_family), "match-5")
    assert sixth_incomplete["shots_observations_last_5"] == 4
    assert sixth_incomplete["shots_against_avg_last_5"] is None


def test_current_future_past_and_expired_mutations_follow_window_contract() -> None:
    baseline = build_rolling_form_features(_history())
    baseline_sixth = _row(baseline, "match-5")

    current_changed = _history().with_columns(
        pl.when(pl.col("match_key") == "match-5")
        .then(pl.lit(99))
        .otherwise(pl.col("points"))
        .alias("points")
    )
    assert _row(build_rolling_form_features(current_changed), "match-5")["points_sum_last_5"] == baseline_sixth["points_sum_last_5"]

    future_changed = _history().with_columns(
        pl.when(pl.col("match_key") == "match-6")
        .then(pl.lit(99))
        .otherwise(pl.col("points"))
        .alias("points")
    )
    assert _row(build_rolling_form_features(future_changed), "match-5")["points_sum_last_5"] == baseline_sixth["points_sum_last_5"]

    previous_changed = _history().with_columns(
        pl.when(pl.col("match_key") == "match-4")
        .then(pl.lit(0))
        .otherwise(pl.col("points"))
        .alias("points")
    )
    assert _row(build_rolling_form_features(previous_changed), "match-5")["points_sum_last_5"] != baseline_sixth["points_sum_last_5"]

    expired_changed = _history().with_columns(
        pl.when(pl.col("match_key") == "match-0")
        .then(pl.lit(99))
        .otherwise(pl.col("points"))
        .alias("points")
    )
    seventh = _row(baseline, "match-6")
    assert _row(build_rolling_form_features(expired_changed), "match-6")["points_sum_last_5"] == seventh["points_sum_last_5"]


def test_current_match_mutation_cannot_change_any_current_feature() -> None:
    baseline = build_rolling_form_features(_history())
    baseline_current = _row(baseline, "match-5")
    mutated = _history().with_columns(
        pl.when(pl.col("match_key") == "match-5")
        .then(pl.lit(99))
        .otherwise(pl.col("points"))
        .alias("points"),
        pl.when(pl.col("match_key") == "match-5")
        .then(pl.lit(True))
        .otherwise(pl.col("win"))
        .alias("win"),
        pl.when(pl.col("match_key") == "match-5")
        .then(pl.lit(False))
        .otherwise(pl.col("draw"))
        .alias("draw"),
        pl.when(pl.col("match_key") == "match-5")
        .then(pl.lit(False))
        .otherwise(pl.col("loss"))
        .alias("loss"),
        *[
            pl.when(pl.col("match_key") == "match-5")
            .then(pl.lit(99.0))
            .otherwise(pl.col(column))
            .alias(column)
            for column in (
                "goals_for",
                "goals_against",
                "shots_for",
                "shots_against",
                "shots_on_target_for",
                "shots_on_target_against",
                "corners_for",
                "corners_against",
            )
        ],
    )
    changed_current = _row(build_rolling_form_features(mutated), "match-5")
    feature_columns = [column for column in baseline.columns if column.endswith("last_5")]
    assert {column: changed_current[column] for column in feature_columns} == {
        column: baseline_current[column] for column in feature_columns
    }


def test_ordering_leagues_and_same_day_are_safe() -> None:
    history = _history()
    ordered = build_rolling_form_features(history)
    shuffled = build_rolling_form_features(history.sample(fraction=1.0, seed=7))
    assert ordered.equals(shuffled)

    mx2 = history.head(1).with_columns(
        pl.lit("MX2").alias("league_code"),
        pl.lit("mx2-match-0").alias("match_key"),
    )
    separated = build_rolling_form_features(pl.concat([history, mx2]))
    mx1_sixth = separated.filter(
        (pl.col("league_code") == "MX1") & (pl.col("team") == "Juarez") & (pl.col("match_key") == "match-5")
    ).row(0, named=True)
    mx2_first = separated.filter(
        (pl.col("league_code") == "MX2") & (pl.col("team") == "Juarez") & (pl.col("match_key") == "mx2-match-0")
    ).row(0, named=True)
    assert mx1_sixth["matches_available_last_5"] == 5
    assert mx2_first["matches_available_last_5"] == 0

    same_day = pl.concat(
        [history.head(1), history.head(1).with_columns(pl.lit("match-x").alias("match_key"))]
    )
    with pytest.raises(ValueError, match="ambiguous same-day team chronology"):
        build_rolling_form_features(same_day)


def test_output_hides_current_outcomes_and_uses_canonical_team() -> None:
    features = build_rolling_form_features(_history())
    forbidden = {
        "result_for", "points", "win", "draw", "loss", "goals_for", "goals_against",
        "shots_for", "shots_against", "shots_on_target_for", "shots_on_target_against",
        "corners_for", "corners_against",
    }
    assert not forbidden & set(features.columns)
    assert not any(column.startswith("odds_") for column in features.columns)
    assert features.get_column("team").unique().to_list() == ["Juarez"]


def test_cli_window_validation_and_help() -> None:
    assert parse_args(["--window", "5"]).output == Path("data/gold/team_features_last_5.parquet")
    assert parse_args(["--window", "3"]).output == Path("data/gold/team_features_last_3.parquet")
    assert parse_args(["--window", "3", "--output", "custom.parquet"]).output == Path("custom.parquet")
    with pytest.raises(SystemExit):
        parse_args(["--window", "0"])
    with pytest.raises(SystemExit):
        parse_args(["--help"])