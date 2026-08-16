from datetime import UTC, datetime

from football_prediction.core.config import get_settings
from football_prediction.db.session import SessionLocal
from football_prediction.domain.ingestion import IngestionRun, SourceSnapshot
from football_prediction.storage.bronze import sha256_bytes, store_bronze_snapshot
from football_prediction.storage.minio_client import build_minio_client, ensure_bucket


def test_api_football_raw_payload_is_stored_and_registered() -> None:
    settings = get_settings()
    client = build_minio_client(settings)
    ensure_bucket(client, settings.minio_bucket_bronze)
    payload = b'{"response": [], "errors": {}}'
    collected_at = datetime.now(UTC)

    with SessionLocal() as session:
        run = IngestionRun(
            source="api-football",
            dataset="fixtures",
            mode="integration-test",
            status="started",
            started_at=collected_at,
            records_received=0,
            records_written=0,
            records_rejected=0,
        )
        session.add(run)
        session.flush()
        snapshot = store_bronze_snapshot(
            client=client,
            bucket=settings.minio_bucket_bronze,
            session=session,
            run=run,
            payload=payload,
            source="api-football",
            dataset="fixtures",
            source_url="https://v3.football.api-sports.io/fixtures?league=262&season=2022",
            media_type="application/json",
            extension="json",
            requested_at=collected_at,
            collected_at=collected_at,
            season_code="2022",
            league_code="262",
        )
        assert snapshot.content_sha256 == sha256_bytes(payload)
        assert "source=api-football/" in snapshot.object_key
        assert snapshot.object_key.endswith(f"{sha256_bytes(payload)}.json")
        assert client.stat_object(settings.minio_bucket_bronze, snapshot.object_key).size == len(payload)
        object_key = snapshot.object_key
        snapshot_id = snapshot.id
        client.remove_object(settings.minio_bucket_bronze, object_key)
        session.rollback()

    with SessionLocal() as session:
        assert session.get(SourceSnapshot, snapshot_id) is None