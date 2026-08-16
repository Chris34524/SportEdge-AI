from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx
import polars as pl

from football_prediction.core.config import get_settings
from football_prediction.db.session import SessionLocal
from football_prediction.domain.ingestion import IngestionRun
from football_prediction.ingestion.api_football import fetch_fixtures
from football_prediction.ingestion.football_data_uk import download_csv
from football_prediction.normalization.api_football import (
    normalize_fixtures,
    validate_fixtures,
)
from football_prediction.normalization.football_data_uk_mexico import (
    normalize_mexico_matches,
    validate_mexico_matches,
)
from football_prediction.storage.bronze import store_bronze_snapshot
from football_prediction.storage.minio_client import build_minio_client, ensure_bucket

MEXICO_FOOTBALL_DATA_URL = "https://www.football-data.co.uk/new/MEX.csv"
API_PARTITIONS = (
    (262, 2022, "MX1"),
    (262, 2023, "MX1"),
    (262, 2024, "MX1"),
    (263, 2022, "MX2"),
    (263, 2023, "MX2"),
    (263, 2024, "MX2"),
)
MEXICO_PARTITIONS = (("2526", "MX1"),)


def _write_partition(
    frame: pl.DataFrame,
    output_root: Path,
    provider: str,
    season_code: str,
    league_code: str,
) -> Path:
    path = output_root / provider / f"season={season_code}" / f"league={league_code}" / "matches.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path, compression="zstd")
    return path


def _new_run(source: str, now: datetime) -> IngestionRun:
    return IngestionRun(
        source=source,
        dataset="matches",
        mode="historical-mexico",
        status="started",
        started_at=now,
        records_received=0,
        records_written=0,
        records_rejected=0,
    )


def _finish_run(run: IngestionRun, received: int, written: int, rejected: int) -> None:
    run.records_received = received
    run.records_written = written
    run.records_rejected = rejected
    run.status = "completed"
    run.finished_at = datetime.now(UTC)


def build_mexico_dataset(
    *,
    api_client: httpx.Client | None = None,
    football_data_client: httpx.Client | None = None,
    output_root: Path = Path("data/silver"),
) -> list[Path]:
    settings = get_settings()
    minio_client = build_minio_client(settings)
    ensure_bucket(minio_client, settings.minio_bucket_bronze)
    written_paths: list[Path] = []
    api_written = 0

    with SessionLocal() as session:
        api_run = _new_run("api-football", datetime.now(UTC))
        fd_run = _new_run("football-data-uk", datetime.now(UTC))
        session.add_all([api_run, fd_run])
        session.flush()
        try:
            for league_id, season, league_code in API_PARTITIONS:
                requested_at = datetime.now(UTC)
                raw = fetch_fixtures(
                    league_id,
                    season,
                    api_key=settings.api_football_key,
                    client=api_client,
                )
                collected_at = datetime.now(UTC)
                snapshot = store_bronze_snapshot(
                    client=minio_client,
                    bucket=settings.minio_bucket_bronze,
                    session=session,
                    run=api_run,
                    payload=raw.content,
                    source="api-football",
                    dataset="fixtures",
                    source_url=raw.url,
                    media_type="application/json",
                    extension="json",
                    requested_at=requested_at,
                    collected_at=collected_at,
                    season_code=str(season),
                    league_code=str(league_id),
                )
                normalized = normalize_fixtures(
                    raw.content,
                    league_id=league_id,
                    season=season,
                    source_url=raw.url,
                    source_snapshot_id=str(snapshot.id),
                    collected_at=collected_at,
                )
                valid = validate_fixtures(normalized)
                api_run.records_received += normalized.height
                api_run.records_rejected += normalized.height - valid.height
                written_paths.append(
                    _write_partition(
                        valid,
                        output_root,
                        "api_football",
                        f"{season % 100:02d}{(season + 1) % 100:02d}",
                        league_code,
                    )
                )
                api_written += valid.height

            requested_at = datetime.now(UTC)
            payload = download_csv(
                MEXICO_FOOTBALL_DATA_URL,
                client=football_data_client,
            )
            collected_at = datetime.now(UTC)
            snapshot = store_bronze_snapshot(
                client=minio_client,
                bucket=settings.minio_bucket_bronze,
                session=session,
                run=fd_run,
                payload=payload,
                source="football-data-uk",
                dataset="matches",
                source_url=MEXICO_FOOTBALL_DATA_URL,
                media_type="text/csv",
                extension="csv",
                requested_at=requested_at,
                collected_at=collected_at,
                season_code="2526",
                league_code="MX1",
            )
            normalized = normalize_mexico_matches(
                payload,
                source_url=MEXICO_FOOTBALL_DATA_URL,
                source_snapshot_id=str(snapshot.id),
                collected_at=collected_at,
            )
            valid = validate_mexico_matches(normalized)
            fd_run.records_received = normalized.height
            fd_run.records_rejected = normalized.height - valid.height
            written_paths.append(
                _write_partition(valid, output_root, "football_data_uk", "2526", "MX1")
            )
            _finish_run(api_run, api_run.records_received, api_written, api_run.records_rejected)
            _finish_run(fd_run, fd_run.records_received, valid.height, fd_run.records_rejected)
            session.commit()
        except Exception as error:
            for run in (api_run, fd_run):
                run.status = "failed"
                run.error_message = str(error)
                run.finished_at = datetime.now(UTC)
            session.commit()
            raise

    return written_paths


def main() -> None:
    paths = build_mexico_dataset()
    print(f"Wrote {len(paths)} Mexico Silver partitions")


if __name__ == "__main__":
    main()