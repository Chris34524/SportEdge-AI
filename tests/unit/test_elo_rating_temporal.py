from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl
import pytest

from football_prediction.features.elo_rating import (
    build_elo_rating_features,
)


def _pair(
    *,
    match_key: str,
    match_date: date,
    season_code: str,
    league_code: str,
    home_team: str,
    away_team: str,
    home_goals: int,
    away_goals: int,
) -> list[dict[str, object]]:
    common = {
        "match_key": match_key,
        "source": "elo-temporal-test",
        "source_fixture_id": match_key,
        "source_snapshot_id": "snapshot",
        "season_code": season_code,
        "league_code": league_code,
        "league_name": league_code,
        "match_date": match_date,
        "event_time": datetime(
            match_date.year,
            match_date.month,
            match_date.day,
            20,
            tzinfo=UTC,
        ),
        "kickoff_time": "20:00",
        "previous_match_date": None,
        "matches_played_before": 0,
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
            "goals_for": away_goals,
            "goals_against": home_goals,
        },
    ]


def _history() -> pl.DataFrame:
    rows: list[dict[str, object]] = []

    # First Alpha match.
    rows.extend(
        _pair(
            match_key="m1",
            match_date=date(2025, 5, 1),
            season_code="2425",
            league_code="MX1",
            home_team="Alpha",
            away_team="Beta",
            home_goals=2,
            away_goals=0,
        )
    )

    # Second Alpha match.
    rows.extend(
        _pair(
            match_key="m2",
            match_date=date(2025, 5, 2),
            season_code="2425",
            league_code="MX1",
            home_team="Gamma",
            away_team="Alpha",
            home_goals=0,
            away_goals=1,
        )
    )

    # Same canonical team in another league.
    rows.extend(
        _pair(
            match_key="sp1",
            match_date=date(2025, 6, 15),
            season_code="2425",
            league_code="SP1",
            home_team="Alpha",
            away_team="Omega",
            home_goals=5,
            away_goals=0,
        )
    )

    # Target: first Alpha match of next season.
    rows.extend(
        _pair(
            match_key="m3",
            match_date=date(2025, 7, 1),
            season_code="2526",
            league_code="MX1",
            home_team="Alpha",
            away_team="Delta",
            home_goals=1,
            away_goals=1,
        )
    )

    # Unrelated match on exact same MX1 date.
    rows.extend(
        _pair(
            match_key="same-day",
            match_date=date(2025, 7, 1),
            season_code="2526",
            league_code="MX1",
            home_team="Epsilon",
            away_team="Zeta",
            home_goals=4,
            away_goals=2,
        )
    )

    # Future Alpha match.
    rows.extend(
        _pair(
            match_key="m4",
            match_date=date(2025, 7, 2),
            season_code="2526",
            league_code="MX1",
            home_team="Alpha",
            away_team="Eta",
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
    )


def _snapshot(
    result: pl.DataFrame,
    *,
    match_key: str = "m3",
    team: str = "Alpha",
    league_code: str = "MX1",
) -> dict[str, object]:
    row = (
        result.filter(
            (pl.col("match_key") == match_key)
            & (pl.col("team") == team)
            & (
                pl.col("league_code")
                == league_code
            )
        )
        .row(
            0,
            named=True,
        )
    )

    return {
        "elo_rating_pre":
            row["elo_rating_pre"],
        "elo_matches_before":
            row["elo_matches_before"],
    }


def test_target_rating_matches_independent_manual_replay() -> None:
    result = build_elo_rating_features(
        _history()
    )

    target = _snapshot(result)

    # m1:
    # Alpha 1500 vs Beta 1500.
    # Expected Alpha = 0.5.
    # Alpha wins -> +10.
    alpha_after_m1 = 1510.0

    # m2:
    # Gamma 1500 vs Alpha 1510.
    # Alpha is AWAY, but W01-12 has no home advantage.
    expected_alpha_m2 = (
        1.0
        / (
            1.0
            + 10.0
            ** (
                (1500.0 - alpha_after_m1)
                / 400.0
            )
        )
    )

    alpha_after_m2 = (
        alpha_after_m1
        + 20.0
        * (
            1.0
            - expected_alpha_m2
        )
    )

    assert (
        target["elo_rating_pre"]
        == pytest.approx(
            alpha_after_m2
        )
    )

    assert (
        target["elo_matches_before"]
        == 2
    )


def test_current_match_result_does_not_affect_own_pre_match_rating() -> None:
    history = _history()

    baseline = _snapshot(
        build_elo_rating_features(
            history
        )
    )

    mutated = _snapshot(
        build_elo_rating_features(
            _mutate_score(
                history,
                "m3",
                home_goals=9,
                away_goals=0,
            )
        )
    )

    assert baseline == mutated


def test_future_match_result_does_not_affect_target_rating() -> None:
    history = _history()

    baseline = _snapshot(
        build_elo_rating_features(
            history
        )
    )

    mutated = _snapshot(
        build_elo_rating_features(
            _mutate_score(
                history,
                "m4",
                home_goals=0,
                away_goals=10,
            )
        )
    )

    assert baseline == mutated


def test_previous_match_result_changes_target_rating() -> None:
    history = _history()

    baseline = _snapshot(
        build_elo_rating_features(
            history
        )
    )

    mutated = _snapshot(
        build_elo_rating_features(
            _mutate_score(
                history,
                "m2",
                home_goals=4,
                away_goals=0,
            )
        )
    )

    assert (
        baseline["elo_rating_pre"]
        != mutated["elo_rating_pre"]
    )

    assert (
        baseline["elo_matches_before"]
        == mutated["elo_matches_before"]
        == 2
    )


def test_rating_continues_across_seasons() -> None:
    result = build_elo_rating_features(
        _history()
    )

    target = _snapshot(result)

    assert (
        target["elo_rating_pre"]
        != pytest.approx(1500.0)
    )

    assert (
        target["elo_matches_before"]
        == 2
    )


def test_same_team_is_isolated_between_leagues() -> None:
    history = _history()

    baseline = _snapshot(
        build_elo_rating_features(
            history
        )
    )

    mutated = _snapshot(
        build_elo_rating_features(
            _mutate_score(
                history,
                "sp1",
                home_goals=0,
                away_goals=8,
            )
        )
    )

    assert baseline == mutated

    sp1 = _snapshot(
        build_elo_rating_features(
            history
        ),
        match_key="sp1",
        league_code="SP1",
    )

    assert (
        sp1["elo_rating_pre"]
        == pytest.approx(1500.0)
    )

    assert (
        sp1["elo_matches_before"]
        == 0
    )


def test_unrelated_same_day_match_does_not_affect_target_rating() -> None:
    history = _history()

    baseline = _snapshot(
        build_elo_rating_features(
            history
        )
    )

    mutated = _snapshot(
        build_elo_rating_features(
            _mutate_score(
                history,
                "same-day",
                home_goals=10,
                away_goals=0,
            )
        )
    )

    assert baseline == mutated


def test_temporal_replay_is_deterministic_after_shuffle() -> None:
    history = _history()

    ordered = build_elo_rating_features(
        history
    )

    shuffled = build_elo_rating_features(
        history.sample(
            fraction=1.0,
            seed=2026,
        )
    )

    assert ordered.equals(
        shuffled
    )
