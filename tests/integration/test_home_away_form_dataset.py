from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from football_prediction.datasets.build_home_away_form import (
    main,
    parse_args,
)
from football_prediction.features.home_away_form import (
    build_home_away_form_features,
)

RESULTS = [
    "W", "D", "L", "W",
    "D", "L", "W", "D",
    "W", "L", "D", "W",
]

POINTS = {
    "W": 3,
    "D": 1,
    "L": 0,
}


def _goals(result: str) -> tuple[int, int]:
    if result == "W":
        return 2, 0

    if result == "D":
        return 1, 1

    return 0, 2


def _history() -> pl.DataFrame:
    row_count = len(RESULTS)

    dates = [
        date(2025, 1, 1)
        + timedelta(days=index)
        for index in range(row_count)
    ]

    venues = [
        "HOME"
        if index % 2 == 0
        else "AWAY"
        for index in range(row_count)
    ]

    goals = [
        _goals(result)
        for result in RESULTS
    ]

    return pl.DataFrame(
        {
            "match_key": [
                f"integration-{index}"
                for index in range(row_count)
            ],
            "source": ["integration-test"] * row_count,
            "source_fixture_id": [None] * row_count,
            "source_snapshot_id": ["snapshot"] * row_count,
            "season_code": ["2425"] * 8 + ["2526"] * 4,
            "league_code": ["MX1"] * row_count,
            "league_name": ["Liga MX"] * row_count,
            "match_date": dates,
            "event_time": [
                datetime.combine(
                    value,
                    datetime.min.time(),
                    tzinfo=UTC,
                )
                for value in dates
            ],
            "kickoff_time": ["20:00"] * row_count,
            "team": ["Juarez"] * row_count,
            "opponent": [
                f"Opponent {index}"
                for index in range(row_count)
            ],
            "team_source_name": ["Juarez"] * row_count,
            "opponent_source_name": [
                f"Opponent {index}"
                for index in range(row_count)
            ],
            "venue": venues,
            "is_home": [
                venue == "HOME"
                for venue in venues
            ],
            "previous_match_date": [
                None,
                *dates[:-1],
            ],
            "matches_played_before": list(range(row_count)),
            "points": [
                POINTS[result]
                for result in RESULTS
            ],
            "win": [
                result == "W"
                for result in RESULTS
            ],
            "draw": [
                result == "D"
                for result in RESULTS
            ],
            "loss": [
                result == "L"
                for result in RESULTS
            ],
            "goals_for": [
                value[0]
                for value in goals
            ],
            "goals_against": [
                value[1]
                for value in goals
            ],
        }
    )


def test_builder_writes_synthetic_parquet(
    tmp_path: Path,
) -> None:
    input_path = (
        tmp_path
        / "input"
        / "team_history.parquet"
    )

    output_path = (
        tmp_path
        / "output"
        / "home_away.parquet"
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
            "--window",
            "5",
        ]
    )

    assert output_path.exists()

    written = pl.read_parquet(
        output_path
    )

    expected = (
        build_home_away_form_features(
            history,
            window_size=5,
        )
    )

    assert written.equals(expected)
    assert written.height == history.height

    assert (
        "venue_points_sum_last_5"
        in written.columns
    )

    assert "points" not in written.columns
    assert "goals_for" not in written.columns


def test_builder_supports_different_window(
    tmp_path: Path,
) -> None:
    input_path = (
        tmp_path
        / "team_history.parquet"
    )

    output_path = (
        tmp_path
        / "venue_last_3.parquet"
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
            "--window",
            "3",
        ]
    )

    written = pl.read_parquet(
        output_path
    )

    expected = (
        build_home_away_form_features(
            history,
            window_size=3,
        )
    )

    assert written.equals(expected)

    assert (
        "venue_points_sum_last_3"
        in written.columns
    )

    assert not any(
        column.endswith("last_5")
        for column in written.columns
    )


def test_cli_derives_output_from_window() -> None:
    window_five = parse_args(
        ["--window", "5"]
    )

    window_three = parse_args(
        ["--window", "3"]
    )

    custom = parse_args(
        [
            "--window",
            "10",
            "--output",
            "custom.parquet",
        ]
    )

    assert (
        window_five.output
        == Path(
            "data/gold/"
            "team_home_away_features_last_5.parquet"
        )
    )

    assert (
        window_three.output
        == Path(
            "data/gold/"
            "team_home_away_features_last_3.parquet"
        )
    )

    assert custom.output == Path(
        "custom.parquet"
    )


def test_cli_rejects_invalid_window() -> None:
    with pytest.raises(SystemExit):
        parse_args(
            ["--window", "0"]
        )


def test_cli_help_exits_without_building() -> None:
    with pytest.raises(
        SystemExit,
    ) as error:
        parse_args(
            ["--help"]
        )

    assert error.value.code == 0
