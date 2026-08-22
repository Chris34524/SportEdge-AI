from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from football_prediction.datasets.build_league_context import (
    DEFAULT_INPUT,
    DEFAULT_OUTPUT,
    main,
    parse_args,
)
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
) -> list[dict[str, object]]:
    event_time = datetime(
        match_date.year,
        match_date.month,
        match_date.day,
        20,
        tzinfo=UTC,
    )

    if home_goals > away_goals:
        home_points = 3
        away_points = 0
        home_result = "W"
        away_result = "L"
    elif home_goals < away_goals:
        home_points = 0
        away_points = 3
        home_result = "L"
        away_result = "W"
    else:
        home_points = 1
        away_points = 1
        home_result = "D"
        away_result = "D"

    common = {
        "match_key": match_key,
        "source": "integration-test",
        "source_fixture_id": match_key,
        "source_snapshot_id": "snapshot",
        "season_code": "2526",
        "league_code": "MX1",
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
            "points": home_points,
            "win": home_result == "W",
            "draw": home_result == "D",
            "loss": home_result == "L",
            "result_for": home_result,
            "shots_for": 12.0,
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
            "points": away_points,
            "win": away_result == "W",
            "draw": away_result == "D",
            "loss": away_result == "L",
            "result_for": away_result,
            "shots_for": 8.0,
            "shots_against": 12.0,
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

    rows.extend(
        _pair(
            "m4",
            date(2025, 1, 3),
            "Eta",
            "Theta",
            1,
            2,
        )
    )

    return pl.DataFrame(rows)


def _feature_snapshot(
    frame: pl.DataFrame,
    match_key: str,
) -> dict[str, object]:
    row = (
        frame.filter(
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


def test_builder_writes_expected_parquet(
    tmp_path: Path,
) -> None:
    input_path = (
        tmp_path
        / "input"
        / "team_match_history.parquet"
    )

    output_path = (
        tmp_path
        / "output"
        / "league_context.parquet"
    )

    input_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    history = _history()

    history.write_parquet(
        input_path
    )

    main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    )

    assert output_path.exists()

    written = pl.read_parquet(
        output_path
    )

    expected = (
        build_league_context_features(
            history
        )
    )

    assert written.equals(expected)
    assert written.height == history.height


def test_parquet_same_day_matches_share_prior_baseline(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "history.parquet"
    output_path = tmp_path / "context.parquet"

    _history().write_parquet(
        input_path
    )

    main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    )

    context = pl.read_parquet(
        output_path
    )

    m2 = _feature_snapshot(
        context,
        "m2",
    )

    m3 = _feature_snapshot(
        context,
        "m3",
    )

    assert m2 == m3
    assert m2["league_matches_before"] == 1

    assert (
        m2["league_home_goals_avg_before"]
        == pytest.approx(2.0)
    )

    assert (
        m2["league_away_goals_avg_before"]
        == pytest.approx(1.0)
    )


def test_parquet_home_and_away_share_context(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "history.parquet"
    output_path = tmp_path / "context.parquet"

    _history().write_parquet(
        input_path
    )

    main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    )

    context = pl.read_parquet(
        output_path
    )

    for match_key in (
        "m1",
        "m2",
        "m3",
        "m4",
    ):
        match = context.filter(
            pl.col("match_key") == match_key
        )

        assert match.height == 2

        for feature in LEAGUE_FEATURES:
            assert (
                match.get_column(feature)
                .n_unique()
                == 1
            )


def test_parquet_output_excludes_raw_outcomes(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "history.parquet"
    output_path = tmp_path / "context.parquet"

    _history().write_parquet(
        input_path
    )

    main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    )

    context = pl.read_parquet(
        output_path
    )

    forbidden = {
        "goals_for",
        "goals_against",
        "points",
        "win",
        "draw",
        "loss",
        "result_for",
        "shots_for",
        "shots_against",
    }

    assert not (
        forbidden
        & set(context.columns)
    )

    assert not any(
        column.startswith("odds_")
        for column in context.columns
    )


def test_cli_defaults_are_stable() -> None:
    options = parse_args([])

    assert options.input == DEFAULT_INPUT
    assert options.output == DEFAULT_OUTPUT


def test_cli_respects_custom_paths() -> None:
    options = parse_args(
        [
            "--input",
            "custom-input.parquet",
            "--output",
            "custom-output.parquet",
        ]
    )

    assert options.input == Path(
        "custom-input.parquet"
    )

    assert options.output == Path(
        "custom-output.parquet"
    )


def test_cli_help_exits_without_building() -> None:
    with pytest.raises(
        SystemExit,
    ) as error:
        parse_args(
            ["--help"]
        )

    assert error.value.code == 0
