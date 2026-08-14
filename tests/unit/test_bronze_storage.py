from datetime import UTC, datetime
from uuid import UUID

import pytest

from football_prediction.storage.bronze import (
    build_bronze_object_key,
    sha256_bytes,
)

RUN_ID = UUID("12345678-1234-5678-1234-567812345678")


def test_sha256_bytes_is_deterministic() -> None:
    assert sha256_bytes(b"abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_build_bronze_object_key() -> None:
    key = build_bronze_object_key(
        source="Football Data UK",
        dataset="Match Results",
        run_id=RUN_ID,
        collected_at=datetime(
            2026,
            8,
            13,
            18,
            30,
            tzinfo=UTC,
        ),
        content_sha256="a" * 64,
        extension="csv",
    )

    assert key == (
        "bronze/"
        "source=football-data-uk/"
        "dataset=match-results/"
        "year=2026/"
        "month=08/"
        "day=13/"
        "run_id="
        "12345678-1234-5678-1234-567812345678/"
        f"{'a' * 64}.csv"
    )


def test_object_key_rejects_naive_datetime() -> None:
    with pytest.raises(ValueError):
        build_bronze_object_key(
            source="test",
            dataset="matches",
            run_id=RUN_ID,
            collected_at=datetime(  # noqa: DTZ001 - intentional naive datetime
                2026,
                8,
                13,
                18,
                30,
            ),
            content_sha256="a" * 64,
            extension="csv",
        )


def test_object_key_rejects_invalid_hash() -> None:
    with pytest.raises(ValueError):
        build_bronze_object_key(
            source="test",
            dataset="matches",
            run_id=RUN_ID,
            collected_at=datetime(
                2026,
                8,
                13,
                18,
                30,
                tzinfo=UTC,
            ),
            content_sha256="not-a-sha256",
            extension="csv",
        )
