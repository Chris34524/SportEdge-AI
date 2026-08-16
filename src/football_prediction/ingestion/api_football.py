from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from typing import Final

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

BASE_URL: Final = "https://v3.football.api-sports.io"
FIXTURES_PATH: Final = "/fixtures"
USER_AGENT: Final = "SportEdgeAI/0.1 api-football-ingestion"
DEFAULT_TIMEOUT_SECONDS: Final = 30.0


class ApiFootballError(RuntimeError):
    """Raised when API-Football returns an unusable response."""


class ApiFootballRateLimitError(ApiFootballError):
    """Raised when API-Football rate-limits the request."""


@dataclass(frozen=True)
class ApiFootballPayload:
    url: str
    content: bytes
    content_sha256: str


def build_fixtures_url(league_id: int, season: int) -> str:
    if league_id not in {262, 263}:
        raise ValueError("league_id must be 262 or 263")
    if season not in {2022, 2023, 2024}:
        raise ValueError("season must be 2022, 2023, or 2024")
    return f"{BASE_URL}{FIXTURES_PATH}?league={league_id}&season={season}"


def _should_retry(error: BaseException) -> bool:
    if isinstance(error, (httpx.TimeoutException, httpx.NetworkError)):
        return True
    return isinstance(error, httpx.HTTPStatusError) and error.response.status_code in {
        500,
        502,
        503,
        504,
    }


def _validate_payload(response: httpx.Response, content: bytes) -> None:
    if not content.strip():
        raise ApiFootballError("API-Football returned an empty response")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as error:
        raise ApiFootballError("API-Football returned invalid JSON") from error
    if not isinstance(payload, dict):
        raise ApiFootballError("API-Football response must be a JSON object")
    errors = payload.get("errors")
    if errors:
        raise ApiFootballError("API-Football response contains errors")


@retry(
    retry=retry_if_exception(_should_retry),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.2, min=0.2, max=2),
    reraise=True,
)
def _request_fixtures(client: httpx.Client, url: str, api_key: str) -> bytes:
    response = client.get(
        url,
        headers={
            "x-apisports-key": api_key,
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        },
    )
    if response.status_code == 429:
        raise ApiFootballRateLimitError("API-Football rate limit exceeded")
    response.raise_for_status()
    content = response.content
    _validate_payload(response, content)
    return content


@contextmanager
def _client(timeout: float) -> Iterator[httpx.Client]:
    with httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        yield client


def fetch_fixtures(
    league_id: int,
    season: int,
    *,
    api_key: str | None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    client: httpx.Client | None = None,
) -> ApiFootballPayload:
    if not api_key:
        raise ApiFootballError("API_FOOTBALL_KEY is required")
    url = build_fixtures_url(league_id, season)
    if client is not None:
        content = _request_fixtures(client, url, api_key)
    else:
        with _client(timeout) as owned_client:
            content = _request_fixtures(owned_client, url, api_key)
    return ApiFootballPayload(
        url=url,
        content=content,
        content_sha256=sha256(content).hexdigest(),
    )