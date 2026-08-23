from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl
import pytest

from football_prediction.features.elo_rating import (
    ELO_FEATURES,
    build_elo_rating_features,
    expected_elo_score,
)
from football_prediction.features.rolling_form import (
    METADATA_COLUMNS,
)


def _pair(
    *,
    match_key: str,
    match_date: date,
    season_code: str,
    home_team: str,
    away_team: str,
    home_goals: int,
    away_goals: int,
    league_code: str = "MX1",
) -> list[dict[str, object]]:
    common = {
        "match_key": match_key,
        "source": "elo-test",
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
    rows: list[
        dict[str, object]
    ] = []

    rows.extend(
        _pair(
            match_key="m1",
            match_date=date(
                2025,
                1,
                1,
            ),
            season_code="2425",
            home_team="Alpha",
            away_team="Beta",
            home_goals=2,
            away_goals=0,
        )
    )

    rows.extend(
        _pair(
            match_key="m2",
            match_date=date(
                2025,
                1,
                2,
            ),
            season_code="2425",
            home_team="Alpha",
            away_team="Gamma",
            home_goals=1,
            away_goals=1,
        )
    )

    return pl.DataFrame(rows)


def _row(
    result: pl.DataFrame,
    *,
    match_key: str,
    team: str,
) -> dict[str, object]:
    return (
        result.filter(
            (
                pl.col("match_key")
                == match_key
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


def test_equal_ratings_have_fifty_percent_expectation() -> None:
    assert expected_elo_score(
        1500.0,
        1500.0,
    ) == pytest.approx(
        0.5
    )


def test_expected_scores_are_complementary() -> None:
    home = expected_elo_score(
        1600.0,
        1400.0,
    )

    away = expected_elo_score(
        1400.0,
        1600.0,
    )

    assert home > 0.5
    assert away < 0.5
    assert home + away == pytest.approx(
        1.0
    )


def test_first_match_exposes_initial_rating_before_result() -> None:
    result = build_elo_rating_features(
        _history()
    )

    alpha = _row(
        result,
        match_key="m1",
        team="Alpha",
    )

    beta = _row(
        result,
        match_key="m1",
        team="Beta",
    )

    assert (
        alpha["elo_rating_pre"]
        == pytest.approx(1500.0)
    )

    assert (
        beta["elo_rating_pre"]
        == pytest.approx(1500.0)
    )

    assert (
        alpha["elo_matches_before"]
        == 0
    )

    assert (
        beta["elo_matches_before"]
        == 0
    )


def test_previous_win_updates_next_pre_match_rating() -> None:
    result = build_elo_rating_features(
        _history()
    )

    alpha = _row(
        result,
        match_key="m2",
        team="Alpha",
    )

    # Equal 1500 ratings in m1.
    # Expected score = 0.5.
    # Alpha wins:
    # 1500 + 20 * (1 - 0.5) = 1510.
    assert (
        alpha["elo_rating_pre"]
        == pytest.approx(1510.0)
    )

    assert (
        alpha["elo_matches_before"]
        == 1
    )


def test_equal_rating_draw_does_not_change_rating() -> None:
    history = pl.DataFrame(
        _pair(
            match_key="draw",
            match_date=date(
                2025,
                1,
                1,
            ),
            season_code="2425",
            home_team="Alpha",
            away_team="Beta",
            home_goals=1,
            away_goals=1,
        )
        + _pair(
            match_key="next",
            match_date=date(
                2025,
                1,
                2,
            ),
            season_code="2425",
            home_team="Alpha",
            away_team="Beta",
            home_goals=0,
            away_goals=0,
        )
    )

    result = build_elo_rating_features(
        history
    )

    for team in (
        "Alpha",
        "Beta",
    ):
        next_row = _row(
            result,
            match_key="next",
            team=team,
        )

        assert (
            next_row["elo_rating_pre"]
            == pytest.approx(1500.0)
        )


def test_custom_initial_rating_and_k_factor_are_used() -> None:
    result = build_elo_rating_features(
        _history(),
        initial_rating=1000.0,
        k_factor=40.0,
    )

    first = _row(
        result,
        match_key="m1",
        team="Alpha",
    )

    second = _row(
        result,
        match_key="m2",
        team="Alpha",
    )

    assert (
        first["elo_rating_pre"]
        == pytest.approx(1000.0)
    )

    assert (
        second["elo_rating_pre"]
        == pytest.approx(1020.0)
    )


@pytest.mark.parametrize(
    ("initial_rating", "k_factor"),
    [
        (0.0, 20.0),
        (-1.0, 20.0),
        (float("nan"), 20.0),
        (1500.0, 0.0),
        (1500.0, -1.0),
        (1500.0, float("inf")),
    ],
)
def test_invalid_parameters_fail_fast(
    initial_rating: float,
    k_factor: float,
) -> None:
    with pytest.raises(
        ValueError,
    ):
        build_elo_rating_features(
            _history(),
            initial_rating=initial_rating,
            k_factor=k_factor,
        )


def test_output_contains_only_safe_metadata_and_elo_features() -> None:
    history = (
        _history()
        .with_columns(
            pl.lit(1.75).alias(
                "odds_home"
            )
        )
    )

    result = build_elo_rating_features(
        history
    )

    assert result.columns == [
        *METADATA_COLUMNS,
        *ELO_FEATURES,
    ]

    assert "goals_for" not in result.columns
    assert "goals_against" not in result.columns
    assert "odds_home" not in result.columns


def test_inconsistent_home_away_goals_fail_fast() -> None:
    history = (
        _history()
        .with_columns(
            pl.when(
                (
                    pl.col("match_key")
                    == "m1"
                )
                & (
                    pl.col("venue")
                    == "AWAY"
                )
            )
            .then(pl.lit(99))
            .otherwise(
                pl.col(
                    "goals_against"
                )
            )
            .alias(
                "goals_against"
            )
        )
    )

    with pytest.raises(
        ValueError,
        match=(
            "inconsistent HOME/AWAY"
        ),
    ):
        build_elo_rating_features(
            history
        )


def test_malformed_match_structure_fails_fast() -> None:
    malformed = (
        _history()
        .filter(
            ~(
                (
                    pl.col("match_key")
                    == "m1"
                )
                & (
                    pl.col("venue")
                    == "AWAY"
                )
            )
        )
    )

    with pytest.raises(
        ValueError,
        match=(
            "exactly one HOME and one AWAY"
        ),
    ):
        build_elo_rating_features(
            malformed
        )


def test_same_team_same_league_date_fails_fast() -> None:
    history = pl.DataFrame(
        _pair(
            match_key="a",
            match_date=date(
                2025,
                1,
                1,
            ),
            season_code="2425",
            home_team="Alpha",
            away_team="Beta",
            home_goals=1,
            away_goals=0,
        )
        + _pair(
            match_key="b",
            match_date=date(
                2025,
                1,
                1,
            ),
            season_code="2425",
            home_team="Alpha",
            away_team="Gamma",
            home_goals=2,
            away_goals=0,
        )
    )

    with pytest.raises(
        ValueError,
        match=(
            "same team appears more than once"
        ),
    ):
        build_elo_rating_features(
            history
        )


def test_shuffled_input_is_deterministic() -> None:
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
