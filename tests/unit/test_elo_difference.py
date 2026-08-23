from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl
import pytest

from football_prediction.features.elo_difference import (
    ELO_DIFF_FEATURES,
    HOME_ADVANTAGE_DEFAULT,
    build_elo_difference_features,
)
from football_prediction.features.rolling_form import (
    METADATA_COLUMNS,
)


def _pair(
    *,
    match_key: str,
    match_date: date,
    home_team: str,
    away_team: str,
    home_elo: float,
    away_elo: float,
) -> list[dict[str, object]]:
    common = {
        "match_key": match_key,
        "source": "elo-diff-test",
        "source_fixture_id": match_key,
        "source_snapshot_id": "snapshot",
        "season_code": "2526",
        "league_code": "MX1",
        "league_name": "Liga MX",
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
            "elo_rating_pre": home_elo,
            "elo_matches_before": 10,
        },
        {
            **common,
            "team": away_team,
            "opponent": home_team,
            "team_source_name": away_team,
            "opponent_source_name": home_team,
            "venue": "AWAY",
            "is_home": False,
            "elo_rating_pre": away_elo,
            "elo_matches_before": 10,
        },
    ]


def _frame() -> pl.DataFrame:
    return pl.DataFrame(
        _pair(
            match_key="m1",
            match_date=date(
                2025,
                8,
                1,
            ),
            home_team="Alpha",
            away_team="Beta",
            home_elo=1600.0,
            away_elo=1500.0,
        )
        + _pair(
            match_key="m2",
            match_date=date(
                2025,
                8,
                2,
            ),
            home_team="Gamma",
            away_team="Delta",
            home_elo=1500.0,
            away_elo=1500.0,
        )
    )


def _row(
    frame: pl.DataFrame,
    *,
    match_key: str,
    team: str,
) -> dict[str, object]:
    return (
        frame
        .filter(
            (
                pl.col(
                    "match_key"
                )
                == match_key
            )
            & (
                pl.col(
                    "team"
                )
                == team
            )
        )
        .row(
            0,
            named=True,
        )
    )


def test_default_home_advantage_is_zero() -> None:
    assert (
        HOME_ADVANTAGE_DEFAULT
        == 0.0
    )


def test_home_diff_without_advantage_is_raw_rating_difference() -> None:
    result = (
        build_elo_difference_features(
            _frame()
        )
    )

    home = _row(
        result,
        match_key="m1",
        team="Alpha",
    )

    assert (
        home["elo_diff"]
        == pytest.approx(
            100.0
        )
    )


def test_away_diff_is_negative_home_diff() -> None:
    result = (
        build_elo_difference_features(
            _frame()
        )
    )

    home = _row(
        result,
        match_key="m1",
        team="Alpha",
    )

    away = _row(
        result,
        match_key="m1",
        team="Beta",
    )

    assert (
        away["elo_diff"]
        == pytest.approx(
            -home["elo_diff"]
        )
    )


def test_equal_ratings_have_zero_diff_without_advantage() -> None:
    result = (
        build_elo_difference_features(
            _frame()
        )
    )

    home = _row(
        result,
        match_key="m2",
        team="Gamma",
    )

    away = _row(
        result,
        match_key="m2",
        team="Delta",
    )

    assert (
        home["elo_diff"]
        == pytest.approx(0.0)
    )

    assert (
        away["elo_diff"]
        == pytest.approx(0.0)
    )


def test_home_advantage_is_added_only_to_fixture_comparison() -> None:
    result = (
        build_elo_difference_features(
            _frame(),
            home_advantage=65.0,
        )
    )

    home = _row(
        result,
        match_key="m1",
        team="Alpha",
    )

    away = _row(
        result,
        match_key="m1",
        team="Beta",
    )

    assert (
        home["elo_diff"]
        == pytest.approx(
            165.0
        )
    )

    assert (
        away["elo_diff"]
        == pytest.approx(
            -165.0
        )
    )


def test_equal_ratings_reflect_only_home_advantage() -> None:
    result = (
        build_elo_difference_features(
            _frame(),
            home_advantage=75.0,
        )
    )

    home = _row(
        result,
        match_key="m2",
        team="Gamma",
    )

    away = _row(
        result,
        match_key="m2",
        team="Delta",
    )

    assert (
        home["elo_diff"]
        == pytest.approx(
            75.0
        )
    )

    assert (
        away["elo_diff"]
        == pytest.approx(
            -75.0
        )
    )


@pytest.mark.parametrize(
    "home_advantage",
    [
        -1.0,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_home_advantage_fails_fast(
    home_advantage: float,
) -> None:
    with pytest.raises(
        ValueError,
        match="home_advantage",
    ):
        build_elo_difference_features(
            _frame(),
            home_advantage=home_advantage,
        )


def test_duplicate_identity_fails_fast() -> None:
    frame = _frame()

    duplicate = pl.concat(
        [
            frame,
            frame.head(1),
        ],
        how="vertical",
    )

    with pytest.raises(
        ValueError,
        match="duplicate identities",
    ):
        build_elo_difference_features(
            duplicate
        )


def test_malformed_match_structure_fails_fast() -> None:
    malformed = (
        _frame()
        .filter(
            ~(
                (
                    pl.col(
                        "match_key"
                    )
                    == "m1"
                )
                & (
                    pl.col(
                        "venue"
                    )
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
        build_elo_difference_features(
            malformed
        )


def test_reciprocal_opponent_mismatch_fails_fast() -> None:
    malformed = (
        _frame()
        .with_columns(
            pl.when(
                (
                    pl.col(
                        "match_key"
                    )
                    == "m1"
                )
                & (
                    pl.col(
                        "venue"
                    )
                    == "AWAY"
                )
            )
            .then(
                pl.lit(
                    "WrongOpponent"
                )
            )
            .otherwise(
                pl.col(
                    "opponent"
                )
            )
            .alias(
                "opponent"
            )
        )
    )

    with pytest.raises(
        ValueError,
        match=(
            "inconsistent HOME/AWAY"
        ),
    ):
        build_elo_difference_features(
            malformed
        )


def test_null_elo_rating_fails_fast() -> None:
    malformed = (
        _frame()
        .with_columns(
            pl.when(
                (
                    pl.col(
                        "match_key"
                    )
                    == "m1"
                )
                & (
                    pl.col(
                        "venue"
                    )
                    == "HOME"
                )
            )
            .then(
                pl.lit(
                    None,
                    dtype=pl.Float64,
                )
            )
            .otherwise(
                pl.col(
                    "elo_rating_pre"
                )
            )
            .alias(
                "elo_rating_pre"
            )
        )
    )

    with pytest.raises(
        ValueError,
        match="finite and non-null",
    ):
        build_elo_difference_features(
            malformed
        )


def test_output_contains_only_safe_metadata_and_elo_diff() -> None:
    frame = (
        _frame()
        .with_columns(
            pl.lit(9).alias(
                "goals_for"
            ),
            pl.lit(1.8).alias(
                "odds_home"
            ),
        )
    )

    result = (
        build_elo_difference_features(
            frame,
            home_advantage=65.0,
        )
    )

    assert result.columns == [
        *METADATA_COLUMNS,
        *ELO_DIFF_FEATURES,
    ]

    assert (
        "elo_rating_pre"
        not in result.columns
    )

    assert (
        "elo_matches_before"
        not in result.columns
    )

    assert (
        "goals_for"
        not in result.columns
    )

    assert (
        "odds_home"
        not in result.columns
    )


def test_every_match_has_antisymmetric_diff() -> None:
    result = (
        build_elo_difference_features(
            _frame(),
            home_advantage=65.0,
        )
    )

    check = (
        result
        .group_by(
            "match_key"
        )
        .agg(
            pl.col(
                "elo_diff"
            )
            .sum()
            .alias(
                "diff_sum"
            )
        )
    )

    assert (
        check
        .filter(
            pl.col(
                "diff_sum"
            )
            .abs()
            > 1e-10
        )
        .is_empty()
    )


def test_shuffled_input_is_deterministic() -> None:
    frame = _frame()

    ordered = (
        build_elo_difference_features(
            frame,
            home_advantage=65.0,
        )
    )

    shuffled = (
        build_elo_difference_features(
            frame.sample(
                fraction=1.0,
                seed=2026,
            ),
            home_advantage=65.0,
        )
    )

    assert ordered.equals(
        shuffled
    )
