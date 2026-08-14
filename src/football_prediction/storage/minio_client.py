from minio import Minio

from football_prediction.core.config import Settings, get_settings


def build_minio_client(
    settings: Settings | None = None,
) -> Minio:
    resolved_settings = settings or get_settings()

    return Minio(
        resolved_settings.minio_endpoint,
        access_key=resolved_settings.minio_access_key,
        secret_key=resolved_settings.minio_secret_key,
        secure=resolved_settings.minio_secure,
    )


def ensure_bucket(
    client: Minio,
    bucket_name: str,
) -> bool:
    if client.bucket_exists(bucket_name):
        return False

    client.make_bucket(bucket_name)

    return True
