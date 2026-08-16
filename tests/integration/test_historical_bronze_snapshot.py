from datetime import UTC, datetime

from football_prediction.core.config import get_settings
from football_prediction.datasets.build_historical_dataset import _store_snapshot
from football_prediction.db.session import SessionLocal
from football_prediction.domain.ingestion import IngestionRun, SourceSnapshot
from football_prediction.storage.bronze import sha256_bytes
from football_prediction.storage.minio_client import build_minio_client, ensure_bucket


def test_historical_snapshot_is_stored_and_registered() -> None:
    settings = get_settings()
    client = build_minio_client(settings)
    ensure_bucket(client, settings.minio_bucket_bronze)
    payload = b"Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR\n01/08/25,A,B,1,0,H\n"
    collected_at = datetime.now(UTC)

    with SessionLocal() as session:
        run = IngestionRun(
            source="football-data-uk",
            dataset="matches",
            mode="integration-test",
            status="started",
            started_at=collected_at,
            records_received=1,
            records_written=0,
            records_rejected=0,
        )
        session.add(run)
        session.flush()

        snapshot = _store_snapshot(
            client=client,
            bucket=settings.minio_bucket_bronze,
            session=session,
            run=run,
            payload=payload,
            source_url="https://example.test/2526/E0.csv",
            season_code="2526",
            league_code="E0",
            requested_at=collected_at,
            collected_at=collected_at,
        )

        assert snapshot.content_sha256 == sha256_bytes(payload)
        assert snapshot.byte_size == len(payload)
        assert "season=2526/league=e0/" in snapshot.object_key
        assert client.stat_object(settings.minio_bucket_bronze, snapshot.object_key).size == len(
            payload
        )

        snapshot_id = snapshot.id
        object_key = snapshot.object_key
        client.remove_object(settings.minio_bucket_bronze, object_key)
        session.rollback()

    with SessionLocal() as session:
        assert session.get(SourceSnapshot, snapshot_id) is None