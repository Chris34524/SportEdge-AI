from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import polars as pl

from football_prediction.ingestion.api_football import ApiFootballError

SEASON_CODES = {2022: "2223", 2023: "2324", 2024: "2425"}
LEAGUE_INFO = {
    262: ("MX1", "Liga MX"),
    263: ("MX2", "Liga de Expansión MX"),
}
FINAL_STATUSES = {"FT", "AET", "PEN"}
CANONICAL_COLUMNS = (
    "source",
    "source_url",
    "source_snapshot_id",
    "source_fixture_id",
    "season_code",
    "league_code",
    "league_name",
    "match_date",
    "kickoff_time",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "result",
    "home_goals_ht",
    "away_goals_ht",
    "result_ht",
    "home_shots",
    "away_shots",
    "home_shots_on_target",
    "away_shots_on_target",
    "home_fouls",
    "away_fouls",
    "home_corners",
    "away_corners",
    "home_yellow_cards",
    "away_yellow_cards",
    "home_red_cards",
    "away_red_cards",
    "odds_home",
    "odds_draw",
    "odds_away",
    "odds_over_2_5",
    "odds_under_2_5",
    "event_time",
    "collected_at",
)


def _required_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ApiFootballError(f"API-Football fixture field {name} is invalid")
    return value


def _parse_event_time(value: Any) -> datetime:
    if not isinstance(value, str):
        raise ApiFootballError("API-Football fixture date is missing")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ApiFootballError("API-Football fixture date is invalid") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ApiFootballError("API-Football fixture date must include timezone")
    return parsed.astimezone(UTC)


def _result(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "H"
    if home_goals < away_goals:
        return "A"
    return "D"


def _nullable_goal(score: dict[str, Any], side: str) -> int | None:
    value = score.get(side)
    if value is None:
        return None
    if not isinstance(value, int) or value < 0:
        raise ApiFootballError("API-Football goal value is invalid")
    return value


def _build_row(
    fixture: dict[str, Any],
    *,
    league_id: int,
    season: int,
    source_url: str,
    source_snapshot_id: str | None,
    collected_at: datetime,
) -> dict[str, Any]:
    fixture_id = fixture.get("fixture", {}).get("id")
    fixture_meta = _required_mapping(fixture.get("fixture"), "fixture")
    teams = _required_mapping(fixture.get("teams"), "teams")
    home = _required_mapping(teams.get("home"), "teams.home")
    away = _required_mapping(teams.get("away"), "teams.away")
    score = _required_mapping(fixture.get("score"), "score")
    fulltime = _required_mapping(score.get("fulltime"), "score.fulltime")
    halftime = score.get("halftime")
    halftime = halftime if isinstance(halftime, dict) else {}

    if fixture_id is None:
        raise ApiFootballError("API-Football fixture id is missing")
    home_name = home.get("name")
    away_name = away.get("name")
    if not isinstance(home_name, str) or not isinstance(away_name, str):
        raise ApiFootballError("API-Football team name is missing")
    if home_name == away_name:
        raise ApiFootballError("API-Football fixture has identical teams")

    event_time = _parse_event_time(fixture_meta.get("date"))
    home_goals = _nullable_goal(fulltime, "home")
    away_goals = _nullable_goal(fulltime, "away")
    if home_goals is None or away_goals is None:
        raise ApiFootballError("API-Football fulltime score is missing")
    home_goals_ht = _nullable_goal(halftime, "home")
    away_goals_ht = _nullable_goal(halftime, "away")
    league_code, league_name = LEAGUE_INFO[league_id]

    return {
        "source": "api-football",
        "source_url": source_url,
        "source_snapshot_id": source_snapshot_id,
        "source_fixture_id": str(fixture_id),
        "season_code": SEASON_CODES[season],
        "league_code": league_code,
        "league_name": league_name,
        "match_date": event_time.date(),
        "kickoff_time": event_time.strftime("%H:%M:%S"),
        "home_team": home_name,
        "away_team": away_name,
        "home_goals": home_goals,
        "away_goals": away_goals,
        "result": _result(home_goals, away_goals),
        "home_goals_ht": home_goals_ht,
        "away_goals_ht": away_goals_ht,
        "result_ht": (
            _result(home_goals_ht, away_goals_ht)
            if home_goals_ht is not None and away_goals_ht is not None
            else None
        ),
        "home_shots": None,
        "away_shots": None,
        "home_shots_on_target": None,
        "away_shots_on_target": None,
        "home_fouls": None,
        "away_fouls": None,
        "home_corners": None,
        "away_corners": None,
        "home_yellow_cards": None,
        "away_yellow_cards": None,
        "home_red_cards": None,
        "away_red_cards": None,
        "odds_home": None,
        "odds_draw": None,
        "odds_away": None,
        "odds_over_2_5": None,
        "odds_under_2_5": None,
        "event_time": event_time,
        "collected_at": collected_at,
    }


def normalize_fixtures(
    payload: bytes,
    *,
    league_id: int,
    season: int,
    source_url: str,
    source_snapshot_id: str | None,
    collected_at: datetime,
) -> pl.DataFrame:
    if league_id not in LEAGUE_INFO or season not in SEASON_CODES:
        raise ValueError("unsupported API-Football league or season")
    document = json.loads(payload)
    fixtures = document.get("response") if isinstance(document, dict) else None
    if not isinstance(fixtures, list):
        raise ApiFootballError("API-Football response fixtures are invalid")

    rows = []
    for fixture in fixtures:
        if not isinstance(fixture, dict):
            raise ApiFootballError("API-Football fixture is invalid")
        status = _required_mapping(
            _required_mapping(fixture.get("fixture"), "fixture").get("status"),
            "fixture.status",
        )
        if status.get("short") not in FINAL_STATUSES:
            continue
        rows.append(
            _build_row(
                fixture,
                league_id=league_id,
                season=season,
                source_url=source_url,
                source_snapshot_id=source_snapshot_id,
                collected_at=collected_at,
            )
        )

    if not rows:
        return pl.DataFrame(schema={column: pl.String for column in CANONICAL_COLUMNS}).with_columns(
            pl.col("match_date").cast(pl.Date),
            pl.col("home_goals").cast(pl.Int64),
            pl.col("away_goals").cast(pl.Int64),
            pl.col("home_goals_ht").cast(pl.Int64),
            pl.col("away_goals_ht").cast(pl.Int64),
            pl.col("event_time").cast(pl.Datetime(time_zone="UTC")),
            pl.col("collected_at").cast(pl.Datetime(time_zone="UTC")),
        )

    frame = pl.DataFrame(rows)
    return frame.with_columns(
        pl.col("event_time").cast(pl.Datetime(time_zone="UTC")),
        pl.col("collected_at").cast(pl.Datetime(time_zone="UTC")),
    )


def validate_fixtures(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.filter(
        pl.col("source_fixture_id").is_not_null()
        & pl.col("home_team").is_not_null()
        & pl.col("away_team").is_not_null()
        & (pl.col("home_team") != pl.col("away_team"))
        & pl.col("event_time").is_not_null()
        & (pl.col("home_goals") >= 0)
        & (pl.col("away_goals") >= 0)
        & pl.col("result").is_in(["H", "D", "A"])
    )