import hashlib

import httpx
import pytest

from football_prediction.ingestion.api_football import (
    ApiFootballError,
    ApiFootballRateLimitError,
    build_fixtures_url,
    fetch_fixtures,
)


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetch_fixtures_sends_key_header_without_putting_it_in_url() -> None:
    payload = b'{"response": [], "errors": {}}'
    synthetic_credential = "synthetic-test-credential"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["league"] == "262"
        assert request.url.params["season"] == "2022"
        assert "synthetic-test-credential" not in str(request.url)
        assert request.headers["x-apisports-key"] == synthetic_credential
        assert request.headers["user-agent"].startswith("SportEdgeAI/")
        return httpx.Response(200, content=payload, request=request)

    client = _client(handler)
    try:
        result = fetch_fixtures(262, 2022, api_key=synthetic_credential, client=client)
    finally:
        client.close()

    assert result.url == build_fixtures_url(262, 2022)
    assert result.content == payload
    assert result.content_sha256 == hashlib.sha256(payload).hexdigest()


def test_fetch_fixtures_rejects_missing_key() -> None:
    with pytest.raises(ApiFootballError, match="API_FOOTBALL_KEY"):
        fetch_fixtures(262, 2022, api_key=None)


def test_fetch_fixtures_rejects_errors_payload_without_exposing_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b'{"response": [], "errors": {"rateLimit": "blocked"}}',
            request=request,
        )

    client = _client(handler)
    try:
        with pytest.raises(ApiFootballError) as raised:
            fetch_fixtures(262, 2022, api_key="synthetic-test-credential", client=client)
    finally:
        client.close()

    assert "synthetic-test-credential" not in str(raised.value)


@pytest.mark.parametrize(
    "content, expected",
    [
        (b"", "empty response"),
        (b"not-json", "invalid JSON"),
    ],
)
def test_fetch_fixtures_rejects_empty_or_invalid_json(content: bytes, expected: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=content, request=request)

    client = _client(handler)
    try:
        with pytest.raises(ApiFootballError, match=expected):
            fetch_fixtures(262, 2022, api_key="synthetic-test-credential", client=client)
    finally:
        client.close()


def test_fetch_fixtures_rejects_http_error_and_rate_limit() -> None:
    def http_error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content=b"server error", request=request)

    client = _client(http_error_handler)
    try:
        with pytest.raises(httpx.HTTPStatusError):
            fetch_fixtures(262, 2022, api_key="synthetic-test-credential", client=client)
    finally:
        client.close()

    attempts = 0

    def transient_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, content=b"temporary", request=request)

    client = _client(transient_handler)
    try:
        with pytest.raises(httpx.HTTPStatusError):
            fetch_fixtures(262, 2022, api_key="synthetic-test-credential", client=client)
    finally:
        client.close()
    assert attempts == 3

    def rate_limit_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, content=b"{}", request=request)

    client = _client(rate_limit_handler)
    try:
        with pytest.raises(ApiFootballRateLimitError):
            fetch_fixtures(262, 2022, api_key="synthetic-test-credential", client=client)
    finally:
        client.close()


def test_build_fixtures_url_restricts_scope() -> None:
    assert build_fixtures_url(263, 2024).endswith("league=263&season=2024")
    with pytest.raises(ValueError):
        build_fixtures_url(262, 2025)
    with pytest.raises(ValueError):
        build_fixtures_url(264, 2024)