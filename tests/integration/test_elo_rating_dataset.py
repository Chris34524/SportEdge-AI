from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from football_prediction.datasets.build_elo_rating import (
    DEFAULT_INPUT,
    DEFAULT_OUTPUT,
    main,
    parse_args,
)
from football_prediction.features.elo_rating import (
    ELO_FEATURES,
    build_elo_rating_features,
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
) -> list[dict[str, object]]:
    common = {
        "match_key": match_key,
        "source": "elo-integration",
        "source_fixture_id": match_key,
        "source_snapshot_id": "snapshot",
        "season_code": season_code,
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

    rows.extend(
        _pair(
            match_key="m1",
            match_date=date(
                2025,
                5,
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
                5,
                2,
            ),
            season_code="2425",
            home_team="Gamma",
            away_team="Alpha",
            home_goals=0,
            away_goals=1,
        )
    )

    rows.extend(
        _pair(
            match_key="m3",
            match_date=date(
                2025,
                7,
                1,
            ),
            season_code="2526",
            home_team="Alpha",
            away_team="Delta",
            home_goals=1,
            away_goals=1,
        )
    )

    return pl.DataFrame(rows)


def _run_builder(
    tmp_path: Path,
    *,
    history: pl.DataFrame | None = None,
    extra_args: list[str] | None = None,
) -> pl.DataFrame:
    input_path = (
        tmp_path
        / "input"
        / "history.parquet"
    )

    output_path = (
        tmp_path
        / "output"
        / "elo.parquet"
    )

    input_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        _history()
        if history is None
        else history
    ).write_parquet(
        input_path
    )

    arguments = [
        "--input",
        str(input_path),
        "--output",
        str(output_path),
    ]

    if extra_args:
        arguments.extend(
            extra_args
        )

    main(arguments)

    assert output_path.exists()

    return pl.read_parquet(
        output_path
    )


def _row(
    frame: pl.DataFrame,
    *,
    match_key: str,
    team: str,
) -> dict[str, object]:
    return (
        frame.filter(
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


def test_builder_writes_expected_parquet(
    tmp_path: Path,
) -> None:
    written = _run_builder(
        tmp_path
    )

    expected = build_elo_rating_features(
        _history()
    )

    assert written.equals(expected)
    assert written.height == 6


def test_parquet_preserves_pre_match_rating_math(
    tmp_path: Path,
) -> None:
    written = _run_builder(
        tmp_path
    )

    first = _row(
        written,
        match_key="m1",
        team="Alpha",
    )

    second = _row(
        written,
        match_key="m2",
        team="Alpha",
    )

    assert (
        first["elo_rating_pre"]
        == pytest.approx(1500.0)
    )

    assert (
        first["elo_matches_before"]
        == 0
    )

    assert (
        second["elo_rating_pre"]
        == pytest.approx(1510.0)
    )

    assert (
        second["elo_matches_before"]
        == 1
    )


def test_parquet_preserves_cross_season_continuity(
    tmp_path: Path,
) -> None:
    written = _run_builder(
        tmp_path
    )

    target = _row(
        written,
        match_key="m3",
        team="Alpha",
    )

    assert (
        target["elo_rating_pre"]
        != pytest.approx(1500.0)
    )

    assert (
        target["elo_matches_before"]
        == 2
    )


def test_parquet_respects_custom_parameters(
    tmp_path: Path,
) -> None:
    written = _run_builder(
        tmp_path,
        extra_args=[
            "--initial-rating",
            "1000",
            "--k-factor",
            "40",
        ],
    )

    first = _row(
        written,
        match_key="m1",
        team="Alpha",
    )

    second = _row(
        written,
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


def test_parquet_output_contains_only_safe_contract(
    tmp_path: Path,
) -> None:
    written = _run_builder(
        tmp_path
    )

    assert written.columns == [
        *METADATA_COLUMNS,
        *ELO_FEATURES,
    ]

    forbidden = {
        "goals_for",
        "goals_against",
        "odds_home",
    }

    assert not (
        forbidden
        & set(written.columns)
    )


def test_parquet_same_day_ambiguity_fails_fast(
    tmp_path: Path,
) -> None:
    ambiguous = pl.DataFrame(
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
            home_goals=1,
            away_goals=0,
        )
    )

    with pytest.raises(
        ValueError,
        match=(
            "same team appears more than once"
        ),
    ):
        _run_builder(
            tmp_path,
            history=ambiguous,
        )


def test_cli_defaults_are_stable() -> None:
    options = parse_args([])

    assert (
        options.input
        == DEFAULT_INPUT
    )

    assert (
        options.output
        == DEFAULT_OUTPUT
    )

    assert (
        options.initial_rating
        == pytest.approx(1500.0)
    )

    assert (
        options.k_factor
        == pytest.approx(20.0)
    )


def test_cli_respects_custom_paths_and_parameters() -> None:
    options = parse_args(
        [
            "--input",
            "history.parquet",
            "--output",
            "elo.parquet",
            "--initial-rating",
            "1200",
            "--k-factor",
            "32",
        ]
    )

    assert (
        options.input
        == Path("history.parquet")
    )

    assert (
        options.output
        == Path("elo.parquet")
    )

    assert (
        options.initial_rating
        == pytest.approx(1200.0)
    )

    assert (
        options.k_factor
        == pytest.approx(32.0)
    )


def test_cli_help_exits_without_building() -> None:
    with pytest.raises(
        SystemExit,
    ) as error:
        parse_args(
            ["--help"]
        )

    assert error.value.code == 0
