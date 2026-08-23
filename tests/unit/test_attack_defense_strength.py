from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl
import pytest

from football_prediction.features.attack_defense_strength import (
    STRENGTH_FEATURES,
    build_attack_defense_strength_features,
)
from football_prediction.features.rolling_form import (
    METADATA_COLUMNS,
)


def _metadata(
    *,
    match_key: str,
    team: str,
    opponent: str,
    venue: str,
) -> dict[str, object]:
    match_date = date(
        2025,
        7,
        20,
    )

    return {
        "match_key": match_key,
        "source": "test",
        "source_fixture_id": match_key,
        "source_snapshot_id": "snapshot",
        "season_code": "2526",
        "league_code": "MX1",
        "league_name": "Liga MX",
        "match_date": match_date,
        "event_time": datetime(
            2025,
            7,
            20,
            20,
            tzinfo=UTC,
        ),
        "kickoff_time": "20:00",
        "team": team,
        "opponent": opponent,
        "team_source_name": team,
        "opponent_source_name": opponent,
        "venue": venue,
        "is_home": venue == "HOME",
        "previous_match_date": date(
            2025,
            7,
            13,
        ),
        "matches_played_before": 20,
    }


def _home_away() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                **_metadata(
                    match_key="m1",
                    team="Alpha",
                    opponent="Beta",
                    venue="HOME",
                ),
                "venue_matches_available_last_5": 5,
                "venue_goals_for_avg_last_5": 1.8,
                "venue_goals_against_avg_last_5": 0.8,
            },
            {
                **_metadata(
                    match_key="m1",
                    team="Beta",
                    opponent="Alpha",
                    venue="AWAY",
                ),
                "venue_matches_available_last_5": 5,
                "venue_goals_for_avg_last_5": 1.2,
                "venue_goals_against_avg_last_5": 1.8,
            },
        ]
    )


def _league_context() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                **_metadata(
                    match_key="m1",
                    team="Alpha",
                    opponent="Beta",
                    venue="HOME",
                ),
                "league_matches_before": 100,
                "league_home_goals_avg_before": 1.5,
                "league_away_goals_avg_before": 1.0,
            },
            {
                **_metadata(
                    match_key="m1",
                    team="Beta",
                    opponent="Alpha",
                    venue="AWAY",
                ),
                "league_matches_before": 100,
                "league_home_goals_avg_before": 1.5,
                "league_away_goals_avg_before": 1.0,
            },
        ]
    )


def _strength_row(
    frame: pl.DataFrame,
    *,
    venue: str,
) -> dict[str, object]:
    return (
        frame.filter(
            pl.col("venue") == venue
        )
        .row(
            0,
            named=True,
        )
    )


def test_home_strength_uses_home_attack_and_away_concession_baselines() -> None:
    result = (
        build_attack_defense_strength_features(
            _home_away(),
            _league_context(),
        )
    )

    home = _strength_row(
        result,
        venue="HOME",
    )

    assert (
        home["attack_strength_last_5"]
        == pytest.approx(
            1.8 / 1.5
        )
    )

    assert (
        home[
            "defense_concession_ratio_last_5"
        ]
        == pytest.approx(
            0.8 / 1.0
        )
    )


def test_away_strength_uses_away_attack_and_home_concession_baselines() -> None:
    result = (
        build_attack_defense_strength_features(
            _home_away(),
            _league_context(),
        )
    )

    away = _strength_row(
        result,
        venue="AWAY",
    )

    assert (
        away["attack_strength_last_5"]
        == pytest.approx(
            1.2 / 1.0
        )
    )

    assert (
        away[
            "defense_concession_ratio_last_5"
        ]
        == pytest.approx(
            1.8 / 1.5
        )
    )


def test_venue_warmup_returns_null_strengths() -> None:
    home_away = (
        _home_away()
        .with_columns(
            pl.when(
                pl.col("venue") == "HOME"
            )
            .then(pl.lit(4))
            .otherwise(
                pl.col(
                    "venue_matches_available_last_5"
                )
            )
            .alias(
                "venue_matches_available_last_5"
            )
        )
    )

    result = (
        build_attack_defense_strength_features(
            home_away,
            _league_context(),
        )
    )

    home = _strength_row(
        result,
        venue="HOME",
    )

    assert (
        home["attack_strength_last_5"]
        is None
    )

    assert (
        home[
            "defense_concession_ratio_last_5"
        ]
        is None
    )


def test_zero_attack_baseline_returns_null_not_infinity() -> None:
    context = (
        _league_context()
        .with_columns(
            pl.lit(0.0).alias(
                "league_home_goals_avg_before"
            )
        )
    )

    result = (
        build_attack_defense_strength_features(
            _home_away(),
            context,
        )
    )

    home = _strength_row(
        result,
        venue="HOME",
    )

    away = _strength_row(
        result,
        venue="AWAY",
    )

    assert (
        home["attack_strength_last_5"]
        is None
    )

    assert (
        away[
            "defense_concession_ratio_last_5"
        ]
        is None
    )


def test_zero_concession_rate_is_valid() -> None:
    home_away = (
        _home_away()
        .with_columns(
            pl.when(
                pl.col("venue") == "HOME"
            )
            .then(pl.lit(0.0))
            .otherwise(
                pl.col(
                    "venue_goals_against_avg_last_5"
                )
            )
            .alias(
                "venue_goals_against_avg_last_5"
            )
        )
    )

    result = (
        build_attack_defense_strength_features(
            home_away,
            _league_context(),
        )
    )

    home = _strength_row(
        result,
        venue="HOME",
    )

    assert (
        home[
            "defense_concession_ratio_last_5"
        ]
        == pytest.approx(0.0)
    )


def test_zero_league_support_returns_null_strengths() -> None:
    context = (
        _league_context()
        .with_columns(
            pl.lit(0).alias(
                "league_matches_before"
            )
        )
    )

    result = (
        build_attack_defense_strength_features(
            _home_away(),
            context,
        )
    )

    for feature in STRENGTH_FEATURES:
        assert (
            result.get_column(feature)
            .null_count()
            == result.height
        )


def test_null_league_baseline_returns_null() -> None:
    context = (
        _league_context()
        .with_columns(
            pl.lit(
                None,
                dtype=pl.Float64,
            ).alias(
                "league_away_goals_avg_before"
            )
        )
    )

    result = (
        build_attack_defense_strength_features(
            _home_away(),
            context,
        )
    )

    home = _strength_row(
        result,
        venue="HOME",
    )

    away = _strength_row(
        result,
        venue="AWAY",
    )

    assert (
        home[
            "defense_concession_ratio_last_5"
        ]
        is None
    )

    assert (
        away["attack_strength_last_5"]
        is None
    )


def test_output_contains_only_safe_metadata_and_strength_features() -> None:
    home_away = (
        _home_away()
        .with_columns(
            pl.lit(99).alias(
                "goals_for"
            ),
            pl.lit(1.75).alias(
                "odds_home"
            ),
        )
    )

    result = (
        build_attack_defense_strength_features(
            home_away,
            _league_context(),
        )
    )

    assert result.columns == [
        *METADATA_COLUMNS,
        *STRENGTH_FEATURES,
    ]

    assert "goals_for" not in result.columns
    assert "odds_home" not in result.columns

    assert (
        "venue_goals_for_avg_last_5"
        not in result.columns
    )

    assert (
        "league_home_goals_avg_before"
        not in result.columns
    )


def test_duplicate_identity_fails_fast() -> None:
    duplicated = pl.concat(
        [
            _home_away(),
            _home_away().head(1),
        ]
    )

    with pytest.raises(
        ValueError,
        match=(
            "exactly one row per "
            "match_key \\+ team \\+ venue"
        ),
    ):
        build_attack_defense_strength_features(
            duplicated,
            _league_context(),
        )


def test_metadata_mismatch_fails_fast() -> None:
    context = (
        _league_context()
        .with_columns(
            pl.when(
                pl.col("venue") == "HOME"
            )
            .then(
                pl.lit("Different League")
            )
            .otherwise(
                pl.col("league_name")
            )
            .alias("league_name")
        )
    )

    with pytest.raises(
        ValueError,
        match="metadata are not aligned",
    ):
        build_attack_defense_strength_features(
            _home_away(),
            context,
        )


def test_invalid_venue_fails_fast() -> None:
    invalid = (
        _home_away()
        .with_columns(
            pl.when(
                pl.col("venue") == "HOME"
            )
            .then(
                pl.lit("NEUTRAL")
            )
            .otherwise(
                pl.col("venue")
            )
            .alias("venue")
        )
    )

    with pytest.raises(
        ValueError,
        match="venue must be HOME or AWAY",
    ):
        build_attack_defense_strength_features(
            invalid,
            _league_context(),
        )


def test_shuffled_inputs_are_deterministic() -> None:
    ordered = (
        build_attack_defense_strength_features(
            _home_away(),
            _league_context(),
        )
    )

    shuffled = (
        build_attack_defense_strength_features(
            _home_away().sample(
                fraction=1.0,
                seed=11,
            ),
            _league_context().sample(
                fraction=1.0,
                seed=22,
            ),
        )
    )

    assert ordered.equals(
        shuffled
    )
