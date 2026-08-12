import os

os.environ.setdefault(
    "POSTGRES_PASSWORD",
    "test-postgres-password",
)

os.environ.setdefault(
    "MINIO_ACCESS_KEY",
    "test-minio-access",
)

os.environ.setdefault(
    "MINIO_SECRET_KEY",
    "test-minio-secret",
)


from fastapi.testclient import TestClient

from football_prediction.api.main import app

client = TestClient(app)


def test_root_endpoint() -> None:
    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == {
        "application": "SportEdge AI",
        "environment": "local",
        "status": "running",
    }


def test_liveness_endpoint() -> None:
    response = client.get("/health/live")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok",
        "service": "SportEdge AI",
    }
