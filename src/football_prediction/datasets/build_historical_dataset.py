from __future__ import annotations

import argparse
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

import httpx
import polars as pl
from minio import Minio
from sqlalchemy.orm import Session

from football_prediction.core.config import get_settings
from football_prediction.db.session import SessionLocal
from football_prediction.domain.ingestion import IngestionRun, SourceSnapshot
from football_prediction.ingestion.contracts import AvailabilityBasis
from football_prediction.ingestion.football_data_uk import build_url, download_csv
from football_prediction.normalization.football_data_uk import (
    deduplicate_matches,
    normalize_matches,
    validate_matches,
)
from football_prediction.storage.bronze import (
    build_bronze_object_key,
    sha256_bytes,
)
from football_prediction.storage.minio_client import build_minio_client, ensure_bucket

SOURCE = "football-data-uk"
DATASET = "matches"
MEDIA_TYPE = "text/csv"
SEASON_CODES = ("2223", "2324", "2425", "2526")
LEAGUE_CODES = ("E0", "SP1", "I1", "D1", "F1")


def _store_snapshot(
    *,
    client: Minio,
    bucket: str,
    session: Session,
    run: IngestionRun,
    payload: bytes,
    source_url: str,
    season_code: str,
    league_code: str,
    requested_at: datetime,
    collected_at: datetime,
) -> SourceSnapshot:
    content_sha256 = sha256_bytes(payload)
    object_key = build_bronze_object_key(
        source=SOURCE,
        dataset=DATASET,
        run_id=run.id,
        collected_at=collected_at,
        content_sha256=content_sha256,
        extension="csv",
        season_code=season_code,
        league_code=league_code,
    )
    client.put_object(
        bucket,
        object_key,
        BytesIO(payload),
        length=len(payload),
        content_type=MEDIA_TYPE,
    )

    snapshot = SourceSnapshot(
        ingestion_run_id=run.id,
        source_uri=source_url,
        object_key=object_key,
        content_sha256=content_sha256,
        media_type=MEDIA_TYPE,
        http_status=200,
        requested_at=requested_at,
        collected_at=collected_at,
        source_published_at=None,
        available_at=collected_at,
        availability_basis=AvailabilityBasis.COLLECTED.value,
        schema_version="football-data-uk-v1",
        byte_size=len(payload),
    )
    session.add(snapshot)
    session.flush()
    return snapshot


def _write_silver(frame: pl.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(output_path, compression="zstd")


def build_historical_dataset(
    seasons: list[str],
    leagues: list[str],
    *,
    client: httpx.Client | None = None,
    output_path: Path = Path("data/silver/historical_matches.parquet"),
) -> pl.DataFrame:
    settings = get_settings()
    minio_client = build_minio_client(settings)
    ensure_bucket(minio_client, settings.minio_bucket_bronze)
    frames: list[pl.DataFrame] = []
    started_at = datetime.now(UTC)

    with SessionLocal() as session:
        run = IngestionRun(
            source=SOURCE,
            dataset=DATASET,
            mode="historical",
            status="started",
            started_at=started_at,
            records_received=0,
            records_written=0,
            records_rejected=0,
        )
        session.add(run)
        session.flush()

        try:
            for season_code in seasons:
                for league_code in leagues:
                    source_url = build_url(season_code, league_code)
                    requested_at = datetime.now(UTC)
                    payload = download_csv(source_url, client=client)
                    collected_at = datetime.now(UTC)
                    snapshot = _store_snapshot(
                        client=minio_client,
                        bucket=settings.minio_bucket_bronze,
                        session=session,
                        run=run,
                        payload=payload,
                        source_url=source_url,
                        season_code=season_code,
                        league_code=league_code,
                        requested_at=requested_at,
                        collected_at=collected_at,
                    )
                    normalized = normalize_matches(
                        payload,
                        season_code=season_code,
                        league_code=league_code,
                        source_url=source_url,
                        source_snapshot_id=snapshot.id,
                        collected_at=collected_at,
                    )
                    valid = validate_matches(normalized)
                    run.records_received += normalized.height
                    run.records_rejected += normalized.height - valid.height
                    frames.append(valid)

            combined = pl.concat(frames, how="vertical_relaxed") if frames else pl.DataFrame()
            combined = deduplicate_matches(combined)
            combined = combined.sort(["match_date", "season_code", "league_code"])
            run.records_written = combined.height
            run.status = "completed"
            run.finished_at = datetime.now(UTC)
            session.commit()
        except Exception as error:
            run.status = "failed"
            run.error_message = str(error)
            run.finished_at = datetime.now(UTC)
            session.commit()
            raise

    _write_silver(combined, output_path)
    for (season_code, league_code), partition in combined.group_by(
        ["season_code", "league_code"], maintain_order=True
    ):
        partition_path = output_path.parent / "football_data_uk" / (
            f"season={season_code}/league={league_code}/matches.parquet"
        )
        _write_silver(partition, partition_path)
    return combined


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the historical Silver dataset")
    parser.add_argument("--seasons", nargs="+", default=list(SEASON_CODES))
    parser.add_argument("--leagues", nargs="+", default=list(LEAGUE_CODES))
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    frame = build_historical_dataset(arguments.seasons, arguments.leagues)
    print(f"Wrote {frame.height} historical matches")


if __name__ == "__main__":
    main()