from datetime import date
from pathlib import Path

import polars as pl

from football_prediction.datasets.build_team_history import main


def test_team_history_builder_writes_gold_from_synthetic_silver(tmp_path: Path) -> None:
    input_path = tmp_path / "silver.parquet"
    output_path = tmp_path / "gold" / "team_match_history.parquet"
    frame = pl.DataFrame(
        {
            "source": ["test"],
            "source_fixture_id": [None],
            "source_snapshot_id": ["snapshot"],
            "season_code": ["2526"],
            "league_code": ["E0"],
            "league_name": ["Test League"],
            "match_date": [date(2025, 8, 1)],
            "event_time": [None],
            "kickoff_time": ["12:00"],
            "home_team": ["Home"],
            "away_team": ["Away"],
            "home_goals": [1],
            "away_goals": [0],
            "result": ["H"],
        }
    )
    frame.write_parquet(input_path)

    main(["--input", str(input_path), "--output", str(output_path)])

    gold = pl.read_parquet(output_path)
    assert gold.height == 2
    assert gold.get_column("matches_played_before").to_list() == [0, 0]
    assert gold.get_column("previous_match_date").null_count() == 2