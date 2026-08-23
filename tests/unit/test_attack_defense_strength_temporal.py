from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl
import pytest

from football_prediction.features.attack_defense_strength import (
    STRENGTH_FEATURES,
    build_attack_defense_strength_features,
)
from football_prediction.features.home_away_form import (
    build_home_away_form_features,
)
from football_prediction.features.league_context import (
    build_league_context_features,
)


def _result_contract(
    home_goals: int,
    away_goals: int,
) -> tuple[
    tuple[int, bool, bool, bool],
    tuple[int, bool, bool, bool],
]:
    if home_goals > away_goals:
        return (
            (3, True, False, False),
            (0, False, False, True),
        )

    if home_goals < away_goals:
        return (
            (0, False, False, True),
            (3, True, False, False),
        )

    return (
        (1, False, True, False),
        (1, False, True, False),
    )


def _pair(
    *,
    match_key: str,
    match_date: date,
    home_team: str,
    away_team: str,
    home_goals: int,
    away_goals: int,
) -> list[dict[str, object]]:
    home_result, away_result = (
        _result_contract(
            home_goals,
            away_goals,
        )
    )

    (
        home_points,
        home_win,
        home_draw,
        home_loss,
    ) = home_result

    (
        away_points,
        away_win,
        away_draw,
        away_loss,
    ) = away_result

    event_time = datetime(
        match_date.year,
        match_date.month,
        match_date.day,
        20,
        tzinfo=UTC,
    )

    common = {
        "match_key": match_key,
        "source": "temporal-test",
        "source_fixture_id": match_key,
        "source_snapshot_id": "snapshot",
        "season_code": "2526",
        "league_code": "MX1",
        "league_name": "Liga MX",
        "match_date": match_date,
        "event_time": event_time,
        "kickoff_time": "20:00",
        "previous_match_date": date(
            2024,
            12,
            31,
        ),
        "matches_played_before": 10,
    }

    return [
        {
            **common,
            "team": home_team,
            "opponent": away_team,
            "team_source_name": home_team,
            "opponent_source_name": away_team,
            "venue": "HOME",
            "is_home": True,
            "points": home_points,
            "win": home_win,
            "draw": home_draw,
            "loss": home_loss,
            "goals_for": home_goals,
            "goals_against": away_goals,
        },
        {
            **common,
            "team": away_team,
            "opponent": home_team,
            "team_source_name": away_team,
            "opponent_source_name": home_team,
            "venue": "AWAY",
            "is_home": False,
            "points": away_points,
            "win": away_win,
            "draw": away_draw,
            "loss": away_loss,
            "goals_for": away_goals,
            "goals_against": home_goals,
        },
    ]


def _history() -> pl.DataFrame:
    rows: list[dict[str, object]] = []

    alpha_matches = [
        ("m1", date(2025, 1, 1), 1, 0),
        ("m2", date(2025, 1, 2), 2, 0),
        ("m3", date(2025, 1, 3), 1, 1),
        ("m4", date(2025, 1, 4), 3, 1),
        ("m5", date(2025, 1, 5), 2, 1),
    ]

    background_matches = [
        ("b1", date(2025, 1, 1), 0, 1),
        ("b2", date(2025, 1, 2), 1, 1),
        ("b3", date(2025, 1, 3), 2, 2),
        ("b4", date(2025, 1, 4), 1, 0),
        ("b5", date(2025, 1, 5), 0, 0),
    ]

    for index, (
        match_key,
        match_date,
        home_goals,
        away_goals,
    ) in enumerate(
        alpha_matches,
        start=1,
    ):
        rows.extend(
            _pair(
                match_key=match_key,
                match_date=match_date,
                home_team="Alpha",
                away_team=f"AlphaOpp{index}",
                home_goals=home_goals,
                away_goals=away_goals,
            )
        )

    for index, (
        match_key,
        match_date,
        home_goals,
        away_goals,
    ) in enumerate(
        background_matches,
        start=1,
    ):
        rows.extend(
            _pair(
                match_key=match_key,
                match_date=match_date,
                home_team=f"BackgroundHome{index}",
                away_team=f"BackgroundAway{index}",
                home_goals=home_goals,
                away_goals=away_goals,
            )
        )

    # Target match.
    rows.extend(
        _pair(
            match_key="m6",
            match_date=date(
                2025,
                1,
                6,
            ),
            home_team="Alpha",
            away_team="TargetOpponent",
            home_goals=1,
            away_goals=1,
        )
    )

    # Another fixture on the exact same league date.
    rows.extend(
        _pair(
            match_key="b6",
            match_date=date(
                2025,
                1,
                6,
            ),
            home_team="SameDayHome",
            away_team="SameDayAway",
            home_goals=4,
            away_goals=2,
        )
    )

    # Future fixture for Alpha.
    rows.extend(
        _pair(
            match_key="m7",
            match_date=date(
                2025,
                1,
                7,
            ),
            home_team="Alpha",
            away_team="FutureOpponent",
            home_goals=2,
            away_goals=0,
        )
    )

    return pl.DataFrame(rows)


def _mutate_score(
    history: pl.DataFrame,
    match_key: str,
    *,
    home_goals: int,
    away_goals: int,
) -> pl.DataFrame:
    home_result, away_result = (
        _result_contract(
            home_goals,
            away_goals,
        )
    )

    home_points, home_win, home_draw, home_loss = (
        home_result
    )

    away_points, away_win, away_draw, away_loss = (
        away_result
    )

    target = (
        pl.col("match_key")
        == match_key
    )

    home = (
        target
        & (pl.col("venue") == "HOME")
    )

    away = (
        target
        & (pl.col("venue") == "AWAY")
    )

    return history.with_columns(
        pl.when(home)
        .then(pl.lit(home_goals))
        .when(away)
        .then(pl.lit(away_goals))
        .otherwise(
            pl.col("goals_for")
        )
        .alias("goals_for"),
        pl.when(home)
        .then(pl.lit(away_goals))
        .when(away)
        .then(pl.lit(home_goals))
        .otherwise(
            pl.col("goals_against")
        )
        .alias("goals_against"),
        pl.when(home)
        .then(pl.lit(home_points))
        .when(away)
        .then(pl.lit(away_points))
        .otherwise(
            pl.col("points")
        )
        .alias("points"),
        pl.when(home)
        .then(pl.lit(home_win))
        .when(away)
        .then(pl.lit(away_win))
        .otherwise(
            pl.col("win")
        )
        .alias("win"),
        pl.when(home)
        .then(pl.lit(home_draw))
        .when(away)
        .then(pl.lit(away_draw))
        .otherwise(
            pl.col("draw")
        )
        .alias("draw"),
        pl.when(home)
        .then(pl.lit(home_loss))
        .when(away)
        .then(pl.lit(away_loss))
        .otherwise(
            pl.col("loss")
        )
        .alias("loss"),
    )


def _build_strength(
    history: pl.DataFrame,
) -> pl.DataFrame:
    home_away = (
        build_home_away_form_features(
            history,
            window_size=5,
        )
    )

    league_context = (
        build_league_context_features(
            history
        )
    )

    return (
        build_attack_defense_strength_features(
            home_away,
            league_context,
        )
    )


def _target_snapshot(
    strength: pl.DataFrame,
) -> dict[str, object]:
    row = (
        strength.filter(
            (pl.col("match_key") == "m6")
            & (pl.col("team") == "Alpha")
            & (pl.col("venue") == "HOME")
        )
        .row(
            0,
            named=True,
        )
    )

    return {
        feature: row[feature]
        for feature in STRENGTH_FEATURES
    }


def test_target_strength_matches_independent_hand_calculation() -> None:
    target = _target_snapshot(
        _build_strength(
            _history()
        )
    )

    # Alpha's five previous HOME matches:
    #
    # GF = 1 + 2 + 1 + 3 + 2 = 9
    # GA = 0 + 0 + 1 + 1 + 1 = 3
    #
    # venue GF average = 9 / 5 = 1.8
    # venue GA average = 3 / 5 = 0.6
    #
    # Ten league matches exist on prior dates.
    #
    # league HOME goals = 13 -> 1.3
    # league AWAY goals = 7  -> 0.7

    assert (
        target[
            "attack_strength_last_5"
        ]
        == pytest.approx(
            1.8 / 1.3
        )
    )

    assert (
        target[
            "defense_concession_ratio_last_5"
        ]
        == pytest.approx(
            0.6 / 0.7
        )
    )


def test_current_match_outcome_does_not_affect_own_strength() -> None:
    history = _history()

    baseline = _target_snapshot(
        _build_strength(
            history
        )
    )

    mutated = _target_snapshot(
        _build_strength(
            _mutate_score(
                history,
                "m6",
                home_goals=9,
                away_goals=8,
            )
        )
    )

    assert baseline == mutated


def test_future_match_outcome_does_not_affect_target_strength() -> None:
    history = _history()

    baseline = _target_snapshot(
        _build_strength(
            history
        )
    )

    mutated = _target_snapshot(
        _build_strength(
            _mutate_score(
                history,
                "m7",
                home_goals=10,
                away_goals=0,
            )
        )
    )

    assert baseline == mutated


def test_same_day_other_match_does_not_affect_target_strength() -> None:
    history = _history()

    baseline = _target_snapshot(
        _build_strength(
            history
        )
    )

    mutated = _target_snapshot(
        _build_strength(
            _mutate_score(
                history,
                "b6",
                home_goals=10,
                away_goals=0,
            )
        )
    )

    assert baseline == mutated


def test_previous_match_does_affect_target_strength() -> None:
    history = _history()

    baseline = _target_snapshot(
        _build_strength(
            history
        )
    )

    mutated = _target_snapshot(
        _build_strength(
            _mutate_score(
                history,
                "m5",
                home_goals=8,
                away_goals=0,
            )
        )
    )

    assert baseline != mutated


def test_end_to_end_strength_output_is_deterministic() -> None:
    history = _history()

    ordered = _build_strength(
        history
    )

    shuffled = _build_strength(
        history.sample(
            fraction=1.0,
            seed=2026,
        )
    )

    assert ordered.equals(
        shuffled
    )
