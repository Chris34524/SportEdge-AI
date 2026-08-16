from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Final

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

BASE_URL: Final = "https://www.football-data.co.uk/mmz4281"
USER_AGENT: Final = "SportEdgeAI/0.1 football-data-uk-ingestion"
DEFAULT_TIMEOUT_SECONDS: Final = 30.0


class FootballDataUkError(ValueError):
    """Raised when Football-Data.co.uk does not return a CSV payload."""


def build_url(season: str, league: str) -> str:
    """Build the public Football-Data.co.uk results URL."""
    if not season or not league:
        raise ValueError("season and league are required")

    return f"{BASE_URL}/{season}/{league}.csv"


def _looks_like_html(response: httpx.Response, content: bytes) -> bool:
    content_type = response.headers.get("content-type", "").lower()
    if "html" in content_type:
        return True

    sample = content[:512].lstrip().lower()
    return sample.startswith((b"<!doctype html", b"<html", b"<head", b"<body"))


def _request_csv(client: httpx.Client, url: str) -> bytes:
    response = client.get(url)
    response.raise_for_status()
    content = response.content

    if not content.strip():
        raise FootballDataUkError("Football-Data.co.uk returned an empty response")
    if _looks_like_html(response, content):
        raise FootballDataUkError("Football-Data.co.uk returned HTML instead of CSV")

    return content


@retry(
    retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.2, min=0.2, max=2),
    reraise=True,
)
def _download_with_retry(client: httpx.Client, url: str) -> bytes:
    return _request_csv(client, url)


@contextmanager
def _client(timeout: float) -> Iterator[httpx.Client]:
    with httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        yield client


def download_csv(
    url: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    client: httpx.Client | None = None,
) -> bytes:
    """Download and return the original CSV bytes without rewriting them."""
    if client is not None:
        client.headers["User-Agent"] = USER_AGENT
        return _download_with_retry(client, url)

    with _client(timeout) as owned_client:
        return _download_with_retry(owned_client, url)