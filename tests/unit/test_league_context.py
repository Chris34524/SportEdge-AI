from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl
import pytest

from football_prediction.features.league_context import (
    LEAGUE_FEATURES,
    build_league_context_features,
)


def _pair(
    match_key: str,
    match_date: date,
    home_team: str,
    away_team: str,
    home_goals: int,
    away_goals: int,
    *,
    league_code: str = "MX1",
    season_code: str = "2425",
) -> list[dict[str, object]]:
    event_time = datetime(
        match_date.year,
        match_date.month,
        match_date.day,
        20,
        tzinfo=UTC,
    )

    common = {
        "match_key": match_key,
        "source": "test",
        "source_fixture_id": match_key,
        "source_snapshot_id": "snapshot",
        "season_code": season_code,
        "league_code": league_code,
        "league_name": "Liga MX",
        "match_date": match_date,
        "event_time": event_time,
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
            "points": 3,
            "win": True,
            "draw": False,
            "loss": False,
            "result_for": "W",
            "shots_for": 10.0,
            "shots_against": 8.0,
            "odds_home": 1.80,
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
            "points": 0,
            "win": False,
            "draw": False,
            "loss": True,
            "result_for": "L",
            "shots_for": 8.0,
            "shots_against": 10.0,
            "odds_home": 1.80,
        },
    ]


def _history() -> pl.DataFrame:
    rows: list[dict[str, object]] = []

    rows.extend(
        _pair(
            "m1",
            date(2025, 1, 1),
            "Alpha",
            "Beta",
            2,
            1,
        )
    )

    rows.extend(
        _pair(
            "m2",
            date(2025, 1, 2),
            "Gamma",
            "Delta",
            0,
            0,
        )
    )

    rows.extend(
        _pair(
            "m3",
            date(2025, 1, 2),
            "Epsilon",
            "Zeta",
            3,
            1,
        )
    )

    return pl.DataFrame(rows)


def test_context_is_match_level_date_safe_and_pre_match() -> None:
    history = _history()
    context = build_league_context_features(history)

    first = context.filter(pl.col("match_key") == "m1")
    same_day = context.filter(
        pl.col("match_key").is_in(["m2", "m3"])
    )

    assert context.height == history.height

    assert (
        first.get_column("league_matches_before")
        .unique()
        .to_list()
        == [0]
    )

    assert (
        first.get_column("league_home_goals_avg_before")
        .null_count()
        == 2
    )

    assert (
        same_day.get_column("league_matches_before")
        .unique()
        .to_list()
        == [1]
    )

    expected = {
        "league_home_goals_avg_before": 2.0,
        "league_away_goals_avg_before": 1.0,
        "league_total_goals_avg_before": 3.0,
        "league_home_win_rate_before": 1.0,
        "league_draw_rate_before": 0.0,
        "league_away_win_rate_before": 0.0,
        "league_btts_rate_before": 1.0,
        "league_over_2_5_rate_before": 1.0,
    }

    for column, value in expected.items():
        assert (
            same_day.get_column(column)
            .unique()
            .to_list()
            == [value]
        )


def test_home_and_away_receive_identical_context() -> None:
    context = build_league_context_features(_history())

    for match_key in ("m1", "m2", "m3"):
        match = context.filter(
            pl.col("match_key") == match_key
        )

        for feature in LEAGUE_FEATURES:
            assert match.get_column(feature).n_unique() == 1


def test_output_excludes_current_outcomes_stats_and_odds() -> None:
    context = build_league_context_features(_history())

    forbidden = {
        "goals_for",
        "goals_against",
        "result_for",
        "points",
        "win",
        "draw",
        "loss",
        "shots_for",
        "shots_against",
    }

    assert not (forbidden & set(context.columns))

    assert not any(
        column.startswith("odds_")
        for column in context.columns
    )


@pytest.mark.parametrize(
    "case",
    [
        "home_home",
        "home_neutral",
        "missing_away",
        "three_rows",
        "league_mismatch",
        "date_mismatch",
    ],
)
def test_malformed_match_structure_fails_fast(case: str) -> None:
    history = _history()

    target = (
        (pl.col("match_key") == "m1")
        & (pl.col("venue") == "AWAY")
    )

    if case == "home_home":
        history = history.with_columns(
            pl.when(target)
            .then(pl.lit("HOME"))
            .otherwise(pl.col("venue"))
            .alias("venue")
        )

    elif case == "home_neutral":
        history = history.with_columns(
            pl.when(target)
            .then(pl.lit("NEUTRAL"))
            .otherwise(pl.col("venue"))
            .alias("venue")
        )

    elif case == "missing_away":
        history = history.filter(~target)

    elif case == "three_rows":
        extra = history.filter(
            (pl.col("match_key") == "m1")
            & (pl.col("venue") == "HOME")
        ).with_columns(
            pl.lit("Extra").alias("team")
        )

        history = pl.concat([history, extra])

    elif case == "league_mismatch":
        history = history.with_columns(
            pl.when(target)
            .then(pl.lit("MX2"))
            .otherwise(pl.col("league_code"))
            .alias("league_code")
        )

    elif case == "date_mismatch":
        history = history.with_columns(
            pl.when(target)
            .then(pl.lit(date(2025, 1, 3)))
            .otherwise(pl.col("match_date"))
            .alias("match_date")
        )

    with pytest.raises(
        ValueError,
        match="exactly one HOME and one AWAY",
    ):
        build_league_context_features(history)


def test_inconsistent_goals_fail_fast() -> None:
    history = _history()

    target = (
        (pl.col("match_key") == "m1")
        & (pl.col("venue") == "AWAY")
    )

    history = history.with_columns(
        pl.when(target)
        .then(pl.lit(99))
        .otherwise(pl.col("goals_against"))
        .alias("goals_against")
    )

    with pytest.raises(
        ValueError,
        match="inconsistent HOME/AWAY goals",
    ):
        build_league_context_features(history)


def test_shuffled_input_is_deterministic() -> None:
    history = _history()

    ordered = build_league_context_features(history)

    shuffled = build_league_context_features(
        history.sample(
            fraction=1.0,
            seed=42,
        )
    )

    assert ordered.equals(shuffled)


def _extended_history() -> pl.DataFrame:
    return pl.concat(
        [
            _history(),
            pl.DataFrame(
                _pair(
                    "m4",
                    date(2025, 7, 1),
                    "Eta",
                    "Theta",
                    1,
                    0,
                    season_code="2526",
                )
            ),
            pl.DataFrame(
                _pair(
                    "m5",
                    date(2025, 7, 2),
                    "Iota",
                    "Kappa",
                    2,
                    2,
                    season_code="2526",
                )
            ),
        ]
    )


def _mutate_match_score(
    history: pl.DataFrame,
    match_key: str,
    *,
    home_goals: int,
    away_goals: int,
) -> pl.DataFrame:
    target = pl.col("match_key") == match_key
    home = target & (pl.col("venue") == "HOME")
    away = target & (pl.col("venue") == "AWAY")

    return history.with_columns(
        (
            pl.when(home)
            .then(pl.lit(home_goals))
            .when(away)
            .then(pl.lit(away_goals))
            .otherwise(pl.col("goals_for"))
            .alias("goals_for")
        ),
        (
            pl.when(home)
            .then(pl.lit(away_goals))
            .when(away)
            .then(pl.lit(home_goals))
            .otherwise(pl.col("goals_against"))
            .alias("goals_against")
        ),
    )


def _league_snapshot(
    context: pl.DataFrame,
    match_key: str,
) -> dict[str, object]:
    row = (
        context.filter(
            (pl.col("match_key") == match_key)
            & (pl.col("venue") == "HOME")
        )
        .row(
            0,
            named=True,
        )
    )

    return {
        feature: row[feature]
        for feature in LEAGUE_FEATURES
    }


def test_first_league_date_has_zero_support_and_null_context() -> None:
    context = build_league_context_features(
        _extended_history()
    )

    first = _league_snapshot(
        context,
        "m1",
    )

    assert first["league_matches_before"] == 0

    for feature in LEAGUE_FEATURES[1:]:
        assert first[feature] is None


def test_exact_context_uses_matches_not_team_rows() -> None:
    context = build_league_context_features(
        _extended_history()
    )

    target = _league_snapshot(
        context,
        "m4",
    )

    # Three real historical matches:
    #
    # m1 2-1
    # m2 0-0
    # m3 3-1
    #
    # They correspond to six team-history rows, but the
    # denominator must remain three matches.
    assert target["league_matches_before"] == 3

    expected = {
        "league_home_goals_avg_before": 5 / 3,
        "league_away_goals_avg_before": 2 / 3,
        "league_total_goals_avg_before": 7 / 3,
        "league_home_win_rate_before": 2 / 3,
        "league_draw_rate_before": 1 / 3,
        "league_away_win_rate_before": 0.0,
        "league_btts_rate_before": 2 / 3,
        "league_over_2_5_rate_before": 2 / 3,
    }

    for feature, value in expected.items():
        assert target[feature] == pytest.approx(
            value
        )


def test_current_match_result_does_not_affect_its_own_context() -> None:
    history = _extended_history()

    baseline = build_league_context_features(
        history
    )

    mutated = build_league_context_features(
        _mutate_match_score(
            history,
            "m4",
            home_goals=9,
            away_goals=8,
        )
    )

    assert _league_snapshot(
        baseline,
        "m4",
    ) == _league_snapshot(
        mutated,
        "m4",
    )


def test_future_match_does_not_affect_previous_context() -> None:
    history = _extended_history()

    baseline = build_league_context_features(
        history
    )

    mutated = build_league_context_features(
        _mutate_match_score(
            history,
            "m5",
            home_goals=9,
            away_goals=0,
        )
    )

    assert _league_snapshot(
        baseline,
        "m4",
    ) == _league_snapshot(
        mutated,
        "m4",
    )


def test_same_day_match_does_not_contaminate_other_match_context() -> None:
    history = _extended_history()

    baseline = build_league_context_features(
        history
    )

    # m2 and m3 occur on the same league date.
    # Changing m3 must not alter the pre-match context
    # received by either m2 or m3.
    mutated = build_league_context_features(
        _mutate_match_score(
            history,
            "m3",
            home_goals=8,
            away_goals=0,
        )
    )

    assert _league_snapshot(
        baseline,
        "m2",
    ) == _league_snapshot(
        mutated,
        "m2",
    )

    assert _league_snapshot(
        baseline,
        "m3",
    ) == _league_snapshot(
        mutated,
        "m3",
    )


def test_previous_date_match_changes_future_context() -> None:
    history = _extended_history()

    baseline = build_league_context_features(
        history
    )

    # m3 occurs before m4, therefore it must participate
    # in m4's league baseline.
    mutated = build_league_context_features(
        _mutate_match_score(
            history,
            "m3",
            home_goals=8,
            away_goals=0,
        )
    )

    assert _league_snapshot(
        baseline,
        "m4",
    ) != _league_snapshot(
        mutated,
        "m4",
    )


def test_context_continues_across_seasons() -> None:
    context = build_league_context_features(
        _extended_history()
    )

    target_row = (
        context.filter(
            (pl.col("match_key") == "m4")
            & (pl.col("venue") == "HOME")
        )
        .row(
            0,
            named=True,
        )
    )

    assert target_row["season_code"] == "2526"
    assert target_row["league_matches_before"] == 3


def test_league_context_is_isolated_by_league() -> None:
    mx1 = _extended_history()

    mx2 = pl.concat(
        [
            pl.DataFrame(
                _pair(
                    "mx2-m1",
                    date(2025, 1, 1),
                    "Lambda",
                    "Mu",
                    4,
                    0,
                    league_code="MX2",
                )
            ),
            pl.DataFrame(
                _pair(
                    "mx2-m2",
                    date(2025, 7, 1),
                    "Nu",
                    "Xi",
                    0,
                    1,
                    league_code="MX2",
                    season_code="2526",
                )
            ),
        ]
    )

    context = build_league_context_features(
        pl.concat(
            [
                mx1,
                mx2,
            ]
        )
    )

    mx1_target = _league_snapshot(
        context,
        "m4",
    )

    mx2_target = _league_snapshot(
        context,
        "mx2-m2",
    )

    assert (
        mx1_target["league_matches_before"]
        == 3
    )

    assert (
        mx2_target["league_matches_before"]
        == 1
    )

    assert (
        mx2_target[
            "league_home_goals_avg_before"
        ]
        == pytest.approx(4.0)
    )

    assert (
        mx1_target[
            "league_home_goals_avg_before"
        ]
        == pytest.approx(5 / 3)
    )


def test_same_day_matches_have_identical_baseline() -> None:
    context = build_league_context_features(
        _extended_history()
    )

    assert _league_snapshot(
        context,
        "m2",
    ) == _league_snapshot(
        context,
        "m3",
    )

    assert (
        _league_snapshot(
            context,
            "m2",
        )["league_matches_before"]
        == 1
    )
