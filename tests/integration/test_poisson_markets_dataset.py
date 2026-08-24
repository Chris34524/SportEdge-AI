from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from football_prediction.datasets.build_poisson_markets import (
    DEFAULT_INPUT,
    DEFAULT_OUTPUT,
    main,
    parse_args,
)
from football_prediction.features.poisson_markets import (
    build_poisson_markets_features,
)


def _fixture(
    *,
    match_key: str = "m1",
    available: bool = True,
    lambda_home: float | None = 1.5,
    lambda_away: float | None = 1.0,
) -> dict[str, object]:
    return {
        "match_key": match_key,
        "source": "test",
        "source_snapshot_id": "snapshot",
        "source_fixture_id": match_key,
        "season_code": "2526",
        "league_code": "MX1",
        "league_name": "Liga MX",
        "match_date": date(2025, 7, 20),
        "event_time": datetime(2025, 7, 20, 20, tzinfo=UTC),
        "kickoff_time": "20:00",
        "home_team": "Alpha",
        "away_team": "Beta",
        "poisson_available": available,
        "lambda_home": lambda_home,
        "lambda_away": lambda_away,
    }


def _input() -> pl.DataFrame:
    return pl.DataFrame([
        _fixture(),
        _fixture(
            match_key="m2",
            available=False,
            lambda_home=None,
            lambda_away=None,
        ),
    ])


def _run_builder(
    tmp_path: Path,
    *,
    expected_goals: pl.DataFrame | None = None,
) -> pl.DataFrame:
    input_path = tmp_path / "input" / "poisson_expected_goals.parquet"
    output_path = tmp_path / "output" / "poisson_markets.parquet"
    input_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    (_input() if expected_goals is None else expected_goals).write_parquet(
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
    return pl.read_parquet(output_path)


def test_parse_args_defaults_are_stable() -> None:
    options = parse_args([])

    assert options.input == DEFAULT_INPUT
    assert options.output == DEFAULT_OUTPUT


def test_parse_args_custom_paths() -> None:
    options = parse_args([
        "--input",
        "custom-in.parquet",
        "--output",
        "custom-out.parquet",
    ])

    assert options.input == Path("custom-in.parquet")
    assert options.output == Path("custom-out.parquet")


def test_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        parse_args(["--help"])

    captured = capsys.readouterr()
    assert exc_info.value.code == 0
    assert "Poisson-derived" in captured.out


def test_builder_writes_expected_parquet(tmp_path: Path) -> None:
    written = _run_builder(tmp_path)
    expected = build_poisson_markets_features(_input())

    assert written.equals(expected)
    assert written.height == 2
    assert written["match_key"].n_unique() == 2


def test_builder_preserves_unavailable_without_imputation(tmp_path: Path) -> None:
    written = _run_builder(tmp_path)
    row = written.sort("match_key").row(1, named=True)

    assert row["poisson_markets_available"] is False
    assert row["poisson_prob_home_win"] is None
    assert row["poisson_prob_draw"] is None
    assert row["poisson_prob_away_win"] is None
    assert row["poisson_prob_over_2_5"] is None
    assert row["poisson_prob_under_2_5"] is None
    assert row["poisson_prob_btts_yes"] is None
    assert row["poisson_prob_btts_no"] is None


def test_builder_fails_on_duplicate_match_key(tmp_path: Path) -> None:
    duplicated = pl.DataFrame([_fixture(), _fixture()])

    with pytest.raises(ValueError, match="one row per match_key"):
        _run_builder(tmp_path, expected_goals=duplicated)


def test_builder_fails_on_available_null_lambda(tmp_path: Path) -> None:
    invalid = pl.DataFrame([_fixture(lambda_home=None)])

    with pytest.raises(ValueError, match="both lambdas"):
        _run_builder(tmp_path, expected_goals=invalid)


def test_builder_fails_on_negative_lambda(tmp_path: Path) -> None:
    invalid = pl.DataFrame([_fixture(lambda_home=-0.1)])

    with pytest.raises(ValueError, match="finite and >= 0"):
        _run_builder(tmp_path, expected_goals=invalid)


def test_builder_fails_on_nan_or_inf_lambda(tmp_path: Path) -> None:
    for value in [float("nan"), float("inf")]:
        invalid = pl.DataFrame([_fixture(lambda_home=value)])

        with pytest.raises(ValueError, match="finite and >= 0"):
            _run_builder(tmp_path, expected_goals=invalid)
