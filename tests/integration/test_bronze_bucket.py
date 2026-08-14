from football_prediction.core.config import get_settings
from football_prediction.storage.minio_client import (
    build_minio_client,
    ensure_bucket,
)


def test_bronze_bucket_exists() -> None:
    settings = get_settings()

    client = build_minio_client(settings)

    ensure_bucket(
        client,
        settings.minio_bucket_bronze,
    )

    assert client.bucket_exists(settings.minio_bucket_bronze)
