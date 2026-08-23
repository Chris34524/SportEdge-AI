from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from football_prediction.datasets.build_elo_difference import (
    DEFAULT_INPUT,
    DEFAULT_OUTPUT,
    main,
    parse_args,
)
from football_prediction.features.elo_difference import (
    ELO_DIFF_FEATURES,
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
        "source": "elo-diff-integration",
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


def _elo() -> pl.DataFrame:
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


def _run_builder(
    tmp_path: Path,
    *,
    elo: pl.DataFrame | None = None,
    extra_args: list[str] | None = None,
) -> pl.DataFrame:
    input_path = (
        tmp_path
        / "input"
        / "elo.parquet"
    )

    output_path = (
        tmp_path
        / "output"
        / "elo-diff.parquet"
    )

    input_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        _elo()
        if elo is None
        else elo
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
        frame
        .filter(
            (
                pl.col(
                    "match_key"
                )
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

    expected = (
        build_elo_difference_features(
            _elo()
        )
    )

    assert written.equals(
        expected
    )

    assert written.height == 4


def test_default_builder_uses_zero_home_advantage(
    tmp_path: Path,
) -> None:
    written = _run_builder(
        tmp_path
    )

    home = _row(
        written,
        match_key="m1",
        team="Alpha",
    )

    away = _row(
        written,
        match_key="m1",
        team="Beta",
    )

    assert (
        home["elo_diff"]
        == pytest.approx(
            100.0
        )
    )

    assert (
        away["elo_diff"]
        == pytest.approx(
            -100.0
        )
    )


def test_builder_preserves_configurable_home_advantage(
    tmp_path: Path,
) -> None:
    written = _run_builder(
        tmp_path,
        extra_args=[
            "--home-advantage",
            "65",
        ],
    )

    home = _row(
        written,
        match_key="m1",
        team="Alpha",
    )

    away = _row(
        written,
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


def test_equal_ratings_reflect_only_configured_advantage(
    tmp_path: Path,
) -> None:
    written = _run_builder(
        tmp_path,
        extra_args=[
            "--home-advantage",
            "75",
        ],
    )

    home = _row(
        written,
        match_key="m2",
        team="Gamma",
    )

    away = _row(
        written,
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


def test_parquet_preserves_antisymmetry(
    tmp_path: Path,
) -> None:
    written = _run_builder(
        tmp_path,
        extra_args=[
            "--home-advantage",
            "65",
        ],
    )

    sums = (
        written
        .group_by(
            "match_key"
        )
        .agg(
            pl.col(
                "elo_diff"
            )
            .sum()
            .alias(
                "pair_sum"
            )
        )
    )

    assert (
        sums
        .filter(
            pl.col(
                "pair_sum"
            )
            .abs()
            > 1e-10
        )
        .is_empty()
    )


def test_parquet_contains_only_safe_output_contract(
    tmp_path: Path,
) -> None:
    written = _run_builder(
        tmp_path
    )

    assert written.columns == [
        *METADATA_COLUMNS,
        *ELO_DIFF_FEATURES,
    ]

    assert (
        "elo_rating_pre"
        not in written.columns
    )

    assert (
        "elo_matches_before"
        not in written.columns
    )


def test_invalid_home_advantage_fails_through_builder(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        ValueError,
        match="home_advantage",
    ):
        _run_builder(
            tmp_path,
            extra_args=[
                "--home-advantage",
                "-1",
            ],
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
        options.home_advantage
        == pytest.approx(
            0.0
        )
    )


def test_cli_respects_custom_paths_and_advantage() -> None:
    options = parse_args(
        [
            "--input",
            "elo.parquet",
            "--output",
            "diff.parquet",
            "--home-advantage",
            "65",
        ]
    )

    assert (
        options.input
        == Path(
            "elo.parquet"
        )
    )

    assert (
        options.output
        == Path(
            "diff.parquet"
        )
    )

    assert (
        options.home_advantage
        == pytest.approx(
            65.0
        )
    )


def test_cli_help_exits_without_building() -> None:
    with pytest.raises(
        SystemExit,
    ) as error:
        parse_args(
            ["--help"]
        )

    assert error.value.code == 0
