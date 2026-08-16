from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from football_prediction.datasets.consolidate_historical_dataset import (
    consolidate_historical_dataset,
)
from football_prediction.normalization.api_football import normalize_fixtures
from football_prediction.normalization.football_data_uk_mexico import (
    normalize_mexico_matches,
)


def _api_frame() -> pl.DataFrame:
    payload = b'{"response": [{"fixture": {"id": 1, "date": "2024-08-01T20:00:00Z", "status": {"short": "FT"}}, "teams": {"home": {"name": "Alpha"}, "away": {"name": "Beta"}}, "score": {"halftime": {"home": 0, "away": 0}, "fulltime": {"home": 1, "away": 0}}}]}'
    return normalize_fixtures(
        payload,
        league_id=262,
        season=2024,
        source_url="https://example.test/api",
        source_snapshot_id="api-snapshot",
        collected_at=datetime(2026, 8, 15, tzinfo=UTC),
    )


def _mexico_frame() -> pl.DataFrame:
    payload = b"Country,League,Season,Date,Time,Home,Away,HG,AG,Res\nMexico,Liga MX,2025/2026,01/08/2025,20:00,Gamma,Delta,0,0,D\n"
    return normalize_mexico_matches(
        payload,
        source_url="https://example.test/mexico",
        source_snapshot_id=None,
        collected_at=datetime(2026, 8, 15, tzinfo=UTC),
    )


def test_consolidation_rebuilds_from_partitions_and_adds_legacy_fixture_id(
    tmp_path: Path,
) -> None:
    api_path = tmp_path / "api.parquet"
    legacy_path = tmp_path / "legacy.parquet"
    output_path = tmp_path / "historical_matches.parquet"
    _api_frame().write_parquet(api_path)
    _mexico_frame().drop("source_fixture_id").write_parquet(legacy_path)

    result = consolidate_historical_dataset(
        [api_path, legacy_path],
        output_path=output_path,
    )

    assert result.height == 2
    assert result.get_column("source_fixture_id").null_count() == 1
    assert result.schema["event_time"].time_zone == "UTC"
    assert output_path.exists()


def test_consolidation_rejects_duplicate_strong_fixture_id(tmp_path: Path) -> None:
    first = _api_frame()
    first_path = tmp_path / "first.parquet"
    second_path = tmp_path / "second.parquet"
    first.write_parquet(first_path)
    first.write_parquet(second_path)

    with pytest.raises(ValueError, match="duplicate source fixture ids"):
        consolidate_historical_dataset([first_path, second_path], output_path=tmp_path / "out.parquet")