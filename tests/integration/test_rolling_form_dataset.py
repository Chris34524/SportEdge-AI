from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl

from football_prediction.datasets.build_rolling_form import main
from football_prediction.features.rolling_form import build_rolling_form_features


def _history() -> pl.DataFrame:
    dates = [date(2025, 1, 1) + timedelta(days=7 * index) for index in range(6)]
    return pl.DataFrame(
        {
            "match_key": [f"match-{index}" for index in range(6)],
            "source": ["test"] * 6,
            "source_fixture_id": [None] * 6,
            "source_snapshot_id": ["snapshot"] * 6,
            "season_code": ["2526"] * 6,
            "league_code": ["MX1"] * 6,
            "league_name": ["Liga MX"] * 6,
            "match_date": dates,
            "event_time": [datetime.combine(value, datetime.min.time(), tzinfo=UTC) for value in dates],
            "kickoff_time": ["20:00"] * 6,
            "team": ["Juarez"] * 6,
            "opponent": [f"Opponent {index}" for index in range(6)],
            "team_source_name": ["FC Juarez"] * 6,
            "opponent_source_name": [f"Opponent {index}" for index in range(6)],
            "venue": ["HOME"] * 6,
            "is_home": [True] * 6,
            "previous_match_date": [None, *dates[:-1]],
            "matches_played_before": list(range(6)),
            "points": [3, 1, 3, 0, 3, 0],
            "win": [True, False, True, False, True, False],
            "draw": [False, True, False, False, False, False],
            "loss": [False, False, False, True, False, True],
            "goals_for": [2, 1, 3, 0, 2, 1],
            "goals_against": [0, 1, 1, 2, 1, 2],
            "result_for": ["W", "D", "W", "L", "W", "L"],
            "shots_for": [10.0, 8.0, 12.0, 7.0, 11.0, 9.0],
            "shots_against": [4.0, 5.0, 6.0, 8.0, 3.0, 7.0],
            "shots_on_target_for": [5.0, 4.0, 6.0, 2.0, 7.0, 3.0],
            "shots_on_target_against": [2.0, 3.0, 2.0, 4.0, 1.0, 3.0],
            "corners_for": [4.0, 5.0, 6.0, 2.0, 7.0, 3.0],
            "corners_against": [3.0, 2.0, 4.0, 6.0, 2.0, 5.0],
        }
    )


def test_rolling_form_builder_writes_synthetic_parquet(tmp_path: Path) -> None:
    input_path = tmp_path / "team_history.parquet"
    output_path = tmp_path / "gold" / "team_features.parquet"
    _history().write_parquet(input_path)

    main(["--input", str(input_path), "--output", str(output_path), "--window", "5"])

    written = pl.read_parquet(output_path)
    expected = build_rolling_form_features(_history())
    assert written.equals(expected)