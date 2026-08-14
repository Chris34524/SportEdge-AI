from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import delete, func, select

from football_prediction.db.session import SessionLocal
from football_prediction.domain.ingestion import (
    IngestionRun,
    SourceSnapshot,
)


def test_ingestion_run_and_snapshot_can_be_persisted() -> None:
    now = datetime.now(UTC)

    unique_suffix = uuid4().hex

    with SessionLocal() as session:
        run = IngestionRun(
            source="test-provider",
            dataset="matches",
            mode="integration-test",
            status="completed",
            started_at=now,
            finished_at=now,
            records_received=1,
            records_written=1,
            records_rejected=0,
        )

        session.add(run)
        session.flush()

        snapshot = SourceSnapshot(
            ingestion_run_id=run.id,
            source_uri="https://example.test/data.csv",
            object_key=(f"bronze/integration/{unique_suffix}.csv"),
            content_sha256="a" * 64,
            media_type="text/csv",
            http_status=200,
            requested_at=now,
            collected_at=now,
            source_published_at=None,
            available_at=now,
            availability_basis="collected",
            schema_version="1",
            byte_size=128,
        )

        session.add(snapshot)
        session.commit()

        snapshot_id = snapshot.id
        run_id = run.id

    with SessionLocal() as session:
        persisted_snapshot = session.get(
            SourceSnapshot,
            snapshot_id,
        )

        assert persisted_snapshot is not None
        assert persisted_snapshot.ingestion_run_id == run_id

        session.execute(delete(IngestionRun).where(IngestionRun.id == run_id))

        session.commit()

    with SessionLocal() as session:
        remaining = session.scalar(
            select(func.count())
            .select_from(SourceSnapshot)
            .where(SourceSnapshot.ingestion_run_id == run_id)
        )

        assert remaining == 0
