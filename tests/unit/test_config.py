from football_prediction.core.config import Settings


def test_database_url_is_built_from_settings() -> None:
    settings = Settings(
        postgres_host="db",
        postgres_port=5432,
        postgres_db="sportedge_test",
        postgres_user="sportedge",
        postgres_password="test-password",
        minio_access_key="test-access",
        minio_secret_key="test-secret",
        _env_file=None,
    )

    assert settings.database_url == (
        "postgresql+psycopg://sportedge:test-password@db:5432/sportedge_test"
    )
