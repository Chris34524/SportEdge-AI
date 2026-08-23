from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl
import pytest

from football_prediction.features.elo_difference import (
    build_elo_difference_features,
)
from football_prediction.features.elo_rating import (
    build_elo_rating_features,
)

HOME_ADVANTAGE = 65.0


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
        "source": "elo-diff-temporal",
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

    # Alpha starts with a win.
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

    # Alpha wins again, now away.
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

    # Target in next season.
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

    # Unrelated fixture same league/date.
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


def _pipeline(
    history: pl.DataFrame,
    *,
    home_advantage: float = HOME_ADVANTAGE,
) -> tuple[
    pl.DataFrame,
    pl.DataFrame,
]:
    elo = build_elo_rating_features(
        history
    )

    diff = build_elo_difference_features(
        elo,
        home_advantage=home_advantage,
    )

    return elo, diff


def _target(
    diff: pl.DataFrame,
    *,
    team: str = "Alpha",
) -> dict[str, object]:
    return (
        diff
        .filter(
            (
                pl.col("match_key")
                == "m3"
            )
            & (
                pl.col("team")
                == team
            )
        )
        .row(
            0,
            named=True,
        )
    )


def test_target_diff_matches_independent_manual_replay() -> None:
    _, diff = _pipeline(
        _history()
    )

    target = _target(diff)

    # m1:
    # Alpha 1500 vs Beta 1500.
    # Win -> Alpha 1510.
    alpha_after_m1 = 1510.0

    # m2:
    # Gamma = 1500.
    # Alpha = 1510.
    expected_alpha = (
        1.0
        / (
            1.0
            + 10.0
            ** (
                (
                    1500.0
                    - alpha_after_m1
                )
                / 400.0
            )
        )
    )

    alpha_after_m2 = (
        alpha_after_m1
        + 20.0
        * (
            1.0
            - expected_alpha
        )
    )

    # Delta has no previous MX1 games,
    # so its Elo is 1500.
    expected_diff = (
        alpha_after_m2
        + HOME_ADVANTAGE
        - 1500.0
    )

    assert (
        target["elo_diff"]
        == pytest.approx(
            expected_diff
        )
    )


def test_current_result_does_not_affect_own_elo_diff() -> None:
    history = _history()

    _, baseline = _pipeline(
        history
    )

    _, mutated = _pipeline(
        _mutate_score(
            history,
            "m3",
            home_goals=9,
            away_goals=0,
        )
    )

    assert (
        _target(baseline)["elo_diff"]
        == pytest.approx(
            _target(mutated)[
                "elo_diff"
            ]
        )
    )


def test_future_result_does_not_affect_target_elo_diff() -> None:
    history = _history()

    _, baseline = _pipeline(
        history
    )

    _, mutated = _pipeline(
        _mutate_score(
            history,
            "m4",
            home_goals=0,
            away_goals=10,
        )
    )

    assert (
        _target(baseline)["elo_diff"]
        == pytest.approx(
            _target(mutated)[
                "elo_diff"
            ]
        )
    )


def test_previous_result_changes_target_elo_diff() -> None:
    history = _history()

    _, baseline = _pipeline(
        history
    )

    _, mutated = _pipeline(
        _mutate_score(
            history,
            "m2",
            home_goals=4,
            away_goals=0,
        )
    )

    assert (
        _target(baseline)["elo_diff"]
        != pytest.approx(
            _target(mutated)[
                "elo_diff"
            ]
        )
    )


def test_unrelated_same_day_result_does_not_affect_target_diff() -> None:
    history = _history()

    _, baseline = _pipeline(
        history
    )

    _, mutated = _pipeline(
        _mutate_score(
            history,
            "same-day",
            home_goals=10,
            away_goals=0,
        )
    )

    assert (
        _target(baseline)["elo_diff"]
        == pytest.approx(
            _target(mutated)[
                "elo_diff"
            ]
        )
    )


def test_other_league_history_does_not_affect_target_diff() -> None:
    history = _history()

    _, baseline = _pipeline(
        history
    )

    _, mutated = _pipeline(
        _mutate_score(
            history,
            "sp1",
            home_goals=0,
            away_goals=8,
        )
    )

    assert (
        _target(baseline)["elo_diff"]
        == pytest.approx(
            _target(mutated)[
                "elo_diff"
            ]
        )
    )


def test_cross_season_elo_is_used_by_difference_feature() -> None:
    elo, diff = _pipeline(
        _history()
    )

    alpha_elo = (
        elo
        .filter(
            (
                pl.col("match_key")
                == "m3"
            )
            & (
                pl.col("team")
                == "Alpha"
            )
        )
        .row(
            0,
            named=True,
        )
    )

    alpha_diff = _target(
        diff
    )

    assert (
        alpha_elo[
            "elo_matches_before"
        ]
        == 2
    )

    assert (
        alpha_elo[
            "elo_rating_pre"
        ]
        != pytest.approx(
            1500.0
        )
    )

    assert (
        alpha_diff["elo_diff"]
        == pytest.approx(
            alpha_elo[
                "elo_rating_pre"
            ]
            + HOME_ADVANTAGE
            - 1500.0
        )
    )


def test_home_advantage_changes_diff_but_not_upstream_elo() -> None:
    history = _history()

    elo_zero, diff_zero = _pipeline(
        history,
        home_advantage=0.0,
    )

    elo_bonus, diff_bonus = _pipeline(
        history,
        home_advantage=65.0,
    )

    assert elo_zero.equals(
        elo_bonus
    )

    home_zero = _target(
        diff_zero,
        team="Alpha",
    )

    home_bonus = _target(
        diff_bonus,
        team="Alpha",
    )

    away_zero = _target(
        diff_zero,
        team="Delta",
    )

    away_bonus = _target(
        diff_bonus,
        team="Delta",
    )

    assert (
        home_bonus["elo_diff"]
        - home_zero["elo_diff"]
        == pytest.approx(
            65.0
        )
    )

    assert (
        away_bonus["elo_diff"]
        - away_zero["elo_diff"]
        == pytest.approx(
            -65.0
        )
    )


def test_end_to_end_pipeline_is_deterministic_after_shuffle() -> None:
    history = _history()

    elo_ordered, diff_ordered = (
        _pipeline(
            history
        )
    )

    elo_shuffled, diff_shuffled = (
        _pipeline(
            history.sample(
                fraction=1.0,
                seed=2026,
            )
        )
    )

    assert elo_ordered.equals(
        elo_shuffled
    )

    assert diff_ordered.equals(
        diff_shuffled
    )
