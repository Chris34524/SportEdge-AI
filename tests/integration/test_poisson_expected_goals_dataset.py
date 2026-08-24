from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from football_prediction.datasets.build_poisson_expected_goals import (
    DEFAULT_LEAGUE_CONTEXT_INPUT,
    DEFAULT_OUTPUT,
    DEFAULT_STRENGTH_INPUT,
    main,
    parse_args,
)
from football_prediction.features.poisson_model import (
    build_poisson_expected_goals_features,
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
        "source": "test",
        "source_fixture_id": match_key,
        "source_snapshot_id": "snapshot",
        "season_code": "2526",
        "league_code": "MX1",
        "league_name": "Liga MX",
        "match_date": date(2025, 7, 20),
        "event_time": datetime(2025, 7, 20, 20, tzinfo=UTC),
        "kickoff_time": "20:00",
        "team": team,
        "opponent": opponent,
        "team_source_name": team,
        "opponent_source_name": opponent,
        "venue": venue,
        "is_home": venue == "HOME",
        "previous_match_date": date(2025, 7, 13),
        "matches_played_before": 20,
    }


def _strength() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                **_metadata(
                    match_key="m1",
                    team="Alpha",
                    opponent="Beta",
                    venue="HOME",
                ),
                "attack_strength_last_5": 1.2,
                "defense_concession_ratio_last_5": 0.8,
            },
            {
                **_metadata(
                    match_key="m1",
                    team="Beta",
                    opponent="Alpha",
                    venue="AWAY",
                ),
                "attack_strength_last_5": 1.1,
                "defense_concession_ratio_last_5": 1.4,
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
                "league_home_goals_avg_before": 1.5,
                "league_away_goals_avg_before": 1.0,
            },
        ]
    )


def _run_builder(
    tmp_path: Path,
    *,
    strength: pl.DataFrame | None = None,
    league_context: pl.DataFrame | None = None,
) -> pl.DataFrame:
    strength_path = tmp_path / "input" / "strength.parquet"
    league_context_path = tmp_path / "input" / "league_context.parquet"
    output_path = tmp_path / "output" / "poisson.parquet"

    strength_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    (_strength() if strength is None else strength).write_parquet(
        strength_path
    )
    (
        _league_context()
        if league_context is None
        else league_context
    ).write_parquet(league_context_path)

    main(
        [
            "--strength-input",
            str(strength_path),
            "--league-context-input",
            str(league_context_path),
            "--output",
            str(output_path),
        ]
    )

    assert output_path.exists()
    return pl.read_parquet(output_path)


def test_parse_args_defaults_are_stable() -> None:
    options = parse_args([])

    assert options.strength_input == DEFAULT_STRENGTH_INPUT
    assert options.league_context_input == DEFAULT_LEAGUE_CONTEXT_INPUT
    assert options.output == DEFAULT_OUTPUT


def test_builder_writes_expected_fixture_level_parquet(
    tmp_path: Path,
) -> None:
    written = _run_builder(tmp_path)
    expected = build_poisson_expected_goals_features(
        _strength(),
        _league_context(),
    )

    assert written.equals(expected)
    assert written.height == 1
    assert written["match_key"].n_unique() == 1


def test_builder_preserves_unavailable_fixture_without_imputation(
    tmp_path: Path,
) -> None:
    strength = _strength().with_columns(
        pl.when(pl.col("venue") == "HOME")
        .then(None)
        .otherwise(pl.col("attack_strength_last_5"))
        .alias("attack_strength_last_5")
    )

    written = _run_builder(
        tmp_path,
        strength=strength,
    )
    row = written.row(0, named=True)

    assert row["poisson_available"] is False
    assert row["lambda_home"] is None
    assert row["lambda_away"] is None
