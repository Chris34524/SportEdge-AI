import httpx
import pytest

from football_prediction.ingestion.football_data_uk import (
    FootballDataUkError,
    build_url,
    download_csv,
)


def test_build_url() -> None:
    assert build_url("2526", "E0") == (
        "https://www.football-data.co.uk/mmz4281/2526/E0.csv"
    )


def test_download_csv_returns_original_bytes() -> None:
    payload = b"Date,HomeTeam,AwayTeam\n01/08/25,A,B\n"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["user-agent"] == (
            "SportEdgeAI/0.1 football-data-uk-ingestion"
        )
        return httpx.Response(200, content=payload, request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        assert download_csv("https://example.test/data.csv", client=client) == payload
    finally:
        client.close()


def test_download_csv_rejects_html() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"<html>not found</html>",
            headers={"content-type": "text/html"},
            request=request,
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(FootballDataUkError):
            download_csv("https://example.test/data.csv", client=client)
    finally:
        client.close()


def test_download_csv_rejects_empty_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b" \n", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(FootballDataUkError):
            download_csv("https://example.test/data.csv", client=client)
    finally:
        client.close()