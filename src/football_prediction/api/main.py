from typing import Any

import redis
from fastapi import FastAPI
from minio import Minio
from minio.error import S3Error
from redis.exceptions import RedisError
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from urllib3.exceptions import HTTPError

from football_prediction.core.config import get_settings

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "application": settings.app_name,
        "environment": settings.app_env,
        "status": "running",
    }


@app.get("/health/live")
def health_live() -> dict[str, str]:
    return {
        "status": "ok",
        "service": settings.app_name,
    }


@app.get("/health/ready")
def health_ready() -> dict[str, Any]:
    dependencies: dict[str, str] = {}

    try:
        engine = create_engine(
            settings.database_url,
            pool_pre_ping=True,
        )

        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        engine.dispose()
        dependencies["postgres"] = "ok"

    except SQLAlchemyError:
        dependencies["postgres"] = "error"

    try:
        redis_client = redis.Redis.from_url(
            settings.redis_url,
            socket_connect_timeout=2,
        )

        redis_client.ping()
        dependencies["redis"] = "ok"

    except (RedisError, OSError):
        dependencies["redis"] = "error"

    try:
        minio_client = Minio(
            settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            secure=settings.minio_secure,
        )

        minio_client.list_buckets()
        dependencies["minio"] = "ok"

    except (S3Error, HTTPError, OSError):
        dependencies["minio"] = "error"

    ready = all(status == "ok" for status in dependencies.values())

    return {
        "status": "ready" if ready else "degraded",
        "dependencies": dependencies,
    }
