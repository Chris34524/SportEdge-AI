from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from football_prediction.datasets.build_attack_defense_strength import (
    DEFAULT_HOME_AWAY_INPUT,
    DEFAULT_LEAGUE_CONTEXT_INPUT,
    DEFAULT_OUTPUT,
    main,
    parse_args,
)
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
    return {
        "match_key": match_key,
        "source": "integration-test",
        "source_fixture_id": match_key,
        "source_snapshot_id": "snapshot",
        "season_code": "2526",
        "league_code": "MX1",
        "league_name": "Liga MX",
        "match_date": date(2025, 7, 20),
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


def _run_builder(
    tmp_path: Path,
    *,
    home_away: pl.DataFrame | None = None,
    league_context: pl.DataFrame | None = None,
) -> pl.DataFrame:
    home_away_path = (
        tmp_path
        / "input"
        / "home_away.parquet"
    )

    league_path = (
        tmp_path
        / "input"
        / "league_context.parquet"
    )

    output_path = (
        tmp_path
        / "output"
        / "strength.parquet"
    )

    home_away_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        _home_away()
        if home_away is None
        else home_away
    ).write_parquet(
        home_away_path
    )

    (
        _league_context()
        if league_context is None
        else league_context
    ).write_parquet(
        league_path
    )

    main(
        [
            "--home-away-input",
            str(home_away_path),
            "--league-context-input",
            str(league_path),
            "--output",
            str(output_path),
        ]
    )

    assert output_path.exists()

    return pl.read_parquet(
        output_path
    )


def test_builder_writes_expected_parquet(
    tmp_path: Path,
) -> None:
    written = _run_builder(
        tmp_path
    )

    expected = (
        build_attack_defense_strength_features(
            _home_away(),
            _league_context(),
        )
    )

    assert written.equals(expected)
    assert written.height == 2


def test_parquet_preserves_home_away_math(
    tmp_path: Path,
) -> None:
    written = _run_builder(
        tmp_path
    )

    home = (
        written.filter(
            pl.col("venue") == "HOME"
        )
        .row(
            0,
            named=True,
        )
    )

    away = (
        written.filter(
            pl.col("venue") == "AWAY"
        )
        .row(
            0,
            named=True,
        )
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


def test_parquet_preserves_warmup_null_policy(
    tmp_path: Path,
) -> None:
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

    written = _run_builder(
        tmp_path,
        home_away=home_away,
    )

    home = (
        written.filter(
            pl.col("venue") == "HOME"
        )
        .row(
            0,
            named=True,
        )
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


def test_parquet_output_contains_only_safe_contract(
    tmp_path: Path,
) -> None:
    written = _run_builder(
        tmp_path
    )

    assert written.columns == [
        *METADATA_COLUMNS,
        *STRENGTH_FEATURES,
    ]

    forbidden = {
        "goals_for",
        "goals_against",
        "points",
        "venue_goals_for_avg_last_5",
        "venue_goals_against_avg_last_5",
        "league_home_goals_avg_before",
        "league_away_goals_avg_before",
    }

    assert not (
        forbidden
        & set(written.columns)
    )


def test_cli_defaults_are_stable() -> None:
    options = parse_args([])

    assert (
        options.home_away_input
        == DEFAULT_HOME_AWAY_INPUT
    )

    assert (
        options.league_context_input
        == DEFAULT_LEAGUE_CONTEXT_INPUT
    )

    assert (
        options.output
        == DEFAULT_OUTPUT
    )


def test_cli_respects_custom_paths() -> None:
    options = parse_args(
        [
            "--home-away-input",
            "ha.parquet",
            "--league-context-input",
            "lc.parquet",
            "--output",
            "strength.parquet",
        ]
    )

    assert (
        options.home_away_input
        == Path("ha.parquet")
    )

    assert (
        options.league_context_input
        == Path("lc.parquet")
    )

    assert (
        options.output
        == Path("strength.parquet")
    )


def test_cli_help_exits_without_building() -> None:
    with pytest.raises(
        SystemExit,
    ) as error:
        parse_args(
            ["--help"]
        )

    assert error.value.code == 0
