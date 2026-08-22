from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from football_prediction.features.home_away_form import (
    build_home_away_form_features,
)

RESULTS = [
    "W", "D", "L", "W",
    "D", "L", "L", "D",
    "W", "L", "D", "W",
    "W", "L", "D", "W",
]

POINTS = {
    "W": 3,
    "D": 1,
    "L": 0,
}


def _goals(result: str) -> tuple[int, int]:
    if result == "W":
        return 2, 0
    if result == "D":
        return 1, 1
    return 0, 2


def _history() -> pl.DataFrame:
    row_count = 16

    dates = [
        date(2025, 1, 1) + timedelta(days=index)
        for index in range(row_count)
    ]

    venues = [
        "HOME" if index % 2 == 0 else "AWAY"
        for index in range(row_count)
    ]

    goals = [
        _goals(result)
        for result in RESULTS
    ]

    return pl.DataFrame(
        {
            "match_key": [f"m{index}" for index in range(row_count)],
            "source": ["test"] * row_count,
            "source_fixture_id": [None] * row_count,
            "source_snapshot_id": ["snap"] * row_count,
            "season_code": ["2425"] * 10 + ["2526"] * 6,
            "league_code": ["MX1"] * row_count,
            "league_name": ["Liga MX"] * row_count,
            "match_date": dates,
            "event_time": [
                datetime.combine(
                    value,
                    datetime.min.time(),
                    tzinfo=UTC,
                )
                for value in dates
            ],
            "kickoff_time": ["20:00"] * row_count,
            "team": ["Juarez"] * row_count,
            "opponent": [
                f"Opponent {index}"
                for index in range(row_count)
            ],
            "team_source_name": [
                "FC Juarez" if index < 8 else "Juarez"
                for index in range(row_count)
            ],
            "opponent_source_name": [
                f"Opponent {index}"
                for index in range(row_count)
            ],
            "venue": venues,
            "is_home": [value == "HOME" for value in venues],
            "previous_match_date": [None, *dates[:-1]],
            "matches_played_before": list(range(row_count)),
            "points": [POINTS[result] for result in RESULTS],
            "win": [result == "W" for result in RESULTS],
            "draw": [result == "D" for result in RESULTS],
            "loss": [result == "L" for result in RESULTS],
            "goals_for": [value[0] for value in goals],
            "goals_against": [value[1] for value in goals],
            "result_for": RESULTS,
            "shots_for": [
                float(10 + index)
                for index in range(row_count)
            ],
            "shots_against": [
                float(6 + index)
                for index in range(row_count)
            ],
            "shots_on_target_for": [
                float(4 + index)
                for index in range(row_count)
            ],
            "shots_on_target_against": [
                float(2 + index)
                for index in range(row_count)
            ],
            "corners_for": [
                float(3 + index)
                for index in range(row_count)
            ],
            "corners_against": [
                float(1 + index)
                for index in range(row_count)
            ],
            "odds_home": [1.80] * row_count,
        }
    )


def _row(features: pl.DataFrame, match_key: str) -> dict[str, object]:
    return (
        features.filter(pl.col("match_key") == match_key)
        .row(0, named=True)
    )


def _venue_snapshot(
    features: pl.DataFrame,
    match_key: str,
) -> dict[str, object]:
    row = _row(features, match_key)

    return {
        column: row[column]
        for column in features.columns
        if column.startswith("venue_")
    }


def _mutate_match(
    history: pl.DataFrame,
    match_key: str,
) -> pl.DataFrame:
    target = pl.col("match_key") == match_key

    return history.with_columns(
        pl.when(target).then(pl.lit(3)).otherwise(pl.col("points")).alias("points"),
        pl.when(target).then(pl.lit(True)).otherwise(pl.col("win")).alias("win"),
        pl.when(target).then(pl.lit(False)).otherwise(pl.col("draw")).alias("draw"),
        pl.when(target).then(pl.lit(False)).otherwise(pl.col("loss")).alias("loss"),
        pl.when(target).then(pl.lit(7)).otherwise(pl.col("goals_for")).alias("goals_for"),
        pl.when(target).then(pl.lit(0)).otherwise(pl.col("goals_against")).alias("goals_against"),
        pl.when(target).then(pl.lit("W")).otherwise(pl.col("result_for")).alias("result_for"),
        pl.when(target).then(pl.lit(40.0)).otherwise(pl.col("shots_for")).alias("shots_for"),
        pl.when(target).then(pl.lit(2.0)).otherwise(pl.col("shots_against")).alias("shots_against"),
        pl.when(target).then(pl.lit(15.0)).otherwise(pl.col("shots_on_target_for")).alias("shots_on_target_for"),
        pl.when(target).then(pl.lit(1.0)).otherwise(pl.col("shots_on_target_against")).alias("shots_on_target_against"),
        pl.when(target).then(pl.lit(12.0)).otherwise(pl.col("corners_for")).alias("corners_for"),
        pl.when(target).then(pl.lit(1.0)).otherwise(pl.col("corners_against")).alias("corners_against"),
    )


def test_home_window_uses_only_previous_five_home_matches() -> None:
    features = build_home_away_form_features(_history())
    target = _row(features, "m10")

    assert target["venue"] == "HOME"
    assert target["venue_matches_available_last_5"] == 5
    assert target["venue_points_sum_last_5"] == 7
    assert target["venue_ppg_last_5"] == pytest.approx(1.4)
    assert target["venue_wins_last_5"] == 2
    assert target["venue_draws_last_5"] == 1
    assert target["venue_losses_last_5"] == 2
    assert target["venue_goals_for_sum_last_5"] == 5
    assert target["venue_goals_against_sum_last_5"] == 5


def test_warmup_is_independent_for_home_and_away() -> None:
    features = build_home_away_form_features(_history())

    assert _row(features, "m0")["venue_matches_available_last_5"] == 0
    assert _row(features, "m1")["venue_matches_available_last_5"] == 0
    assert _row(features, "m0")["venue_points_sum_last_5"] is None
    assert _row(features, "m1")["venue_points_sum_last_5"] is None
    assert _row(features, "m10")["venue_matches_available_last_5"] == 5
    assert _row(features, "m11")["venue_matches_available_last_5"] == 5


def test_current_match_does_not_affect_its_own_home_features() -> None:
    history = _history()
    baseline = build_home_away_form_features(history)
    mutated = build_home_away_form_features(_mutate_match(history, "m12"))

    assert _venue_snapshot(baseline, "m12") == _venue_snapshot(mutated, "m12")


def test_future_home_match_does_not_affect_target() -> None:
    history = _history()
    baseline = build_home_away_form_features(history)
    mutated = build_home_away_form_features(_mutate_match(history, "m14"))

    assert _venue_snapshot(baseline, "m12") == _venue_snapshot(mutated, "m12")


def test_previous_home_match_affects_target() -> None:
    history = _history()
    baseline = build_home_away_form_features(history)
    mutated = build_home_away_form_features(_mutate_match(history, "m10"))

    assert _venue_snapshot(baseline, "m12") != _venue_snapshot(mutated, "m12")


def test_fifth_previous_home_match_is_inside_window() -> None:
    history = _history()
    baseline = build_home_away_form_features(history)
    mutated = build_home_away_form_features(_mutate_match(history, "m2"))

    assert _venue_snapshot(baseline, "m12") != _venue_snapshot(mutated, "m12")


def test_sixth_previous_home_match_is_outside_window() -> None:
    history = _history()
    baseline = build_home_away_form_features(history)
    mutated = build_home_away_form_features(_mutate_match(history, "m0"))

    assert _venue_snapshot(baseline, "m12") == _venue_snapshot(mutated, "m12")


def test_interleaved_away_matches_do_not_affect_home_window() -> None:
    history = _history()
    baseline = build_home_away_form_features(history)

    mutated = history
    for match_key in ["m3", "m5", "m7", "m9", "m11"]:
        mutated = _mutate_match(mutated, match_key)

    mutated_features = build_home_away_form_features(mutated)

    assert _venue_snapshot(baseline, "m12") == _venue_snapshot(
        mutated_features,
        "m12",
    )


def test_history_continues_across_seasons() -> None:
    features = build_home_away_form_features(_history())
    target = _row(features, "m10")

    assert target["season_code"] == "2526"
    assert target["venue_matches_available_last_5"] == 5


def test_league_histories_are_separate() -> None:
    history = _history()

    mx2 = history.head(1).with_columns(
        pl.lit("mx2-m0").alias("match_key"),
        pl.lit("MX2").alias("league_code"),
        pl.lit("Liga de Expansion MX").alias("league_name"),
    )

    features = build_home_away_form_features(
        pl.concat([history, mx2])
    )

    assert _row(features, "mx2-m0")["venue_matches_available_last_5"] == 0
    assert _row(features, "m10")["venue_matches_available_last_5"] == 5


def test_canonical_team_groups_history_despite_source_name_changes() -> None:
    history = _history().with_columns(
        pl.when(
            pl.col("match_key").is_in(["m0", "m2", "m4", "m6"])
        )
        .then(pl.lit("FC Juarez"))
        .otherwise(pl.lit("Juarez"))
        .alias("team_source_name")
    )

    features = build_home_away_form_features(history)
    target = _row(features, "m10")

    assert target["team"] == "Juarez"
    assert target["venue_matches_available_last_5"] == 5


def test_shuffled_input_is_deterministic() -> None:
    history = _history()

    ordered = build_home_away_form_features(history)
    shuffled = build_home_away_form_features(
        history.sample(fraction=1.0, seed=42)
    )

    assert ordered.equals(shuffled)


def test_optional_stats_require_complete_family_observations() -> None:
    history = _history().with_columns(
        pl.when(pl.col("match_key") == "m4")
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("shots_against"))
        .alias("shots_against")
    )

    target = _row(
        build_home_away_form_features(history),
        "m10",
    )

    assert target["venue_shots_observations_last_5"] == 4
    assert target["venue_shots_against_avg_last_5"] is None
    assert target["venue_shots_for_avg_last_5"] is not None


def test_output_excludes_current_outcomes_and_odds() -> None:
    features = build_home_away_form_features(_history())

    forbidden = {
        "result_for",
        "points",
        "win",
        "draw",
        "loss",
        "goals_for",
        "goals_against",
        "shots_for",
        "shots_against",
        "shots_on_target_for",
        "shots_on_target_against",
        "corners_for",
        "corners_against",
    }

    assert not (forbidden & set(features.columns))
    assert not any(
        column.startswith("odds_")
        for column in features.columns
    )


def test_same_day_home_and_away_for_same_team_fails_fast() -> None:
    first = _history().head(1)

    conflicting = first.with_columns(
        pl.lit("other").alias("match_key"),
        pl.lit("AWAY").alias("venue"),
        pl.lit(False).alias("is_home"),
    )

    with pytest.raises(
        ValueError,
        match="ambiguous same-day team chronology",
    ):
        build_home_away_form_features(
            pl.concat([first, conflicting])
        )
