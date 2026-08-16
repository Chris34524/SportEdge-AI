import hashlib
import re
from datetime import UTC, datetime
from io import BytesIO
from uuid import UUID

from minio import Minio
from sqlalchemy.orm import Session

from football_prediction.domain.ingestion import IngestionRun, SourceSnapshot

_PATH_COMPONENT_PATTERN = re.compile(r"[^a-z0-9]+")


def sha256_bytes(
    payload: bytes,
) -> str:
    return hashlib.sha256(payload).hexdigest()


def normalize_path_component(
    value: str,
) -> str:
    normalized = _PATH_COMPONENT_PATTERN.sub(
        "-",
        value.strip().lower(),
    ).strip("-")

    if not normalized:
        raise ValueError("path component cannot be empty")

    return normalized


def build_bronze_object_key(
    *,
    source: str,
    dataset: str,
    run_id: UUID,
    collected_at: datetime,
    content_sha256: str,
    extension: str,
    season_code: str | None = None,
    league_code: str | None = None,
) -> str:
    if collected_at.tzinfo is None or collected_at.utcoffset() is None:
        raise ValueError("collected_at must be timezone-aware")

    normalized_source = normalize_path_component(source)

    normalized_dataset = normalize_path_component(dataset)

    normalized_extension = extension.lower().lstrip(".")

    if not normalized_extension or not normalized_extension.isalnum():
        raise ValueError("extension must be alphanumeric")

    if not re.fullmatch(
        r"[0-9a-f]{64}",
        content_sha256,
    ):
        raise ValueError("content_sha256 must be a lowercase SHA-256 hex digest")

    collected_utc = collected_at.astimezone(UTC)

    partition = ""
    if season_code is not None:
        partition += f"season={normalize_path_component(season_code)}/"
    if league_code is not None:
        partition += f"league={normalize_path_component(league_code)}/"

    return (
        "bronze/"
        f"source={normalized_source}/"
        f"dataset={normalized_dataset}/"
        f"{partition}"
        f"year={collected_utc:%Y}/"
        f"month={collected_utc:%m}/"
        f"day={collected_utc:%d}/"
        f"run_id={run_id}/"
        f"{content_sha256}.{normalized_extension}"
    )


def store_bronze_snapshot(
    *,
    client: Minio,
    bucket: str,
    session: Session,
    run: IngestionRun,
    payload: bytes,
    source: str,
    dataset: str,
    source_url: str,
    media_type: str,
    extension: str,
    requested_at: datetime,
    collected_at: datetime,
    season_code: str | None = None,
    league_code: str | None = None,
) -> SourceSnapshot:
    content_sha256 = sha256_bytes(payload)
    object_key = build_bronze_object_key(
        source=source,
        dataset=dataset,
        run_id=run.id,
        collected_at=collected_at,
        content_sha256=content_sha256,
        extension=extension,
        season_code=season_code,
        league_code=league_code,
    )
    client.put_object(
        bucket,
        object_key,
        BytesIO(payload),
        length=len(payload),
        content_type=media_type,
    )
    snapshot = SourceSnapshot(
        ingestion_run_id=run.id,
        source_uri=source_url,
        object_key=object_key,
        content_sha256=content_sha256,
        media_type=media_type,
        http_status=200,
        requested_at=requested_at,
        collected_at=collected_at,
        source_published_at=None,
        available_at=collected_at,
        availability_basis="collected",
        schema_version="1",
        byte_size=len(payload),
    )
    session.add(snapshot)
    session.flush()
    return snapshot
