from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from pydantic import ValidationError

from football_prediction.ingestion.contracts import (
    AvailabilityBasis,
    RawSnapshotContract,
)


def build_valid_snapshot() -> dict[str, object]:
    collected_at = datetime(
        2026,
        8,
        13,
        18,
        0,
        tzinfo=UTC,
    )

    return {
        "ingestion_run_id": uuid4(),
        "source": "football-data-uk",
        "dataset": "matches",
        "source_uri": "https://example.test/data.csv",
        "object_key": "bronze/test.csv",
        "content_sha256": "a" * 64,
        "media_type": "text/csv",
        "http_status": 200,
        "requested_at": (collected_at - timedelta(seconds=2)),
        "collected_at": collected_at,
        "source_published_at": None,
        "available_at": collected_at,
        "availability_basis": (AvailabilityBasis.COLLECTED),
        "schema_version": "1",
        "byte_size": 1024,
    }


def test_raw_snapshot_contract_is_valid() -> None:
    snapshot = RawSnapshotContract(**build_valid_snapshot())

    assert snapshot.byte_size == 1024
    assert snapshot.http_status == 200


def test_raw_snapshot_rejects_naive_datetime() -> None:
    payload = build_valid_snapshot()

    payload["collected_at"] = datetime(  # noqa: DTZ001 - intentional naive datetime
        2026,
        8,
        13,
        18,
        0,
    )

    with pytest.raises(ValidationError):
        RawSnapshotContract(**payload)


def test_available_at_cannot_be_after_collection() -> None:
    payload = build_valid_snapshot()

    collected_at = payload["collected_at"]

    assert isinstance(
        collected_at,
        datetime,
    )

    payload["available_at"] = collected_at + timedelta(seconds=1)

    with pytest.raises(ValidationError):
        RawSnapshotContract(**payload)


def test_source_published_at_cannot_be_after_collection() -> None:
    payload = build_valid_snapshot()

    collected_at = payload["collected_at"]

    assert isinstance(
        collected_at,
        datetime,
    )

    payload["source_published_at"] = collected_at + timedelta(seconds=1)

    with pytest.raises(ValidationError):
        RawSnapshotContract(**payload)
