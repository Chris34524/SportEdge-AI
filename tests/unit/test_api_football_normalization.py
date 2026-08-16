import json
from datetime import UTC, datetime

import pytest

from football_prediction.ingestion.api_football import ApiFootballError
from football_prediction.normalization.api_football import normalize_fixtures


def _fixture(status: str, fulltime: tuple[int, int], extratime: tuple[int, int] | None = None, penalty: tuple[int, int] | None = None) -> dict[str, object]:
    return {
        "fixture": {
            "id": 1001,
            "date": "2024-08-01T20:00:00-06:00",
            "status": {"short": status},
        },
        "league": {"id": 262, "season": 2024},
        "teams": {"home": {"name": "Alpha"}, "away": {"name": "Beta"}},
        "goals": {"home": fulltime[0], "away": fulltime[1]},
        "score": {
            "halftime": {"home": 0, "away": 0},
            "fulltime": {"home": fulltime[0], "away": fulltime[1]},
            "extratime": ({"home": extratime[0], "away": extratime[1]} if extratime else {"home": None, "away": None}),
            "penalty": ({"home": penalty[0], "away": penalty[1]} if penalty else {"home": None, "away": None}),
        },
    }


def _normalize(fixture: dict[str, object]):
    return normalize_fixtures(
        json.dumps({"response": [fixture]}).encode(),
        league_id=262,
        season=2024,
        source_url="https://v3.football.api-sports.io/fixtures?league=262&season=2024",
        source_snapshot_id="snapshot-id",
        collected_at=datetime(2026, 8, 15, tzinfo=UTC),
    )


@pytest.mark.parametrize(
    ("home", "away", "result"),
    [(2, 1, "H"), (1, 1, "D"), (0, 1, "A")],
)
def test_api_football_result_mapping(home: int, away: int, result: str) -> None:
    frame = _normalize(_fixture("FT", (home, away)))
    assert frame.item(0, frame.columns.index("result")) == result
    assert frame.item(0, frame.columns.index("source_fixture_id")) == "1001"
    assert frame.schema["event_time"].time_zone == "UTC"


def test_aet_and_penalty_use_fulltime_not_extra_or_penalty() -> None:
    aet = _normalize(_fixture("AET", (1, 1), extratime=(2, 1)))
    penalty = _normalize(_fixture("PEN", (1, 1), penalty=(4, 3)))
    assert aet.item(0, aet.columns.index("result")) == "D"
    assert penalty.item(0, penalty.columns.index("result")) == "D"


def test_halftime_is_mapped_when_available() -> None:
    frame = _normalize(_fixture("FT", (2, 1)))
    assert frame.item(0, frame.columns.index("home_goals_ht")) == 0
    assert frame.item(0, frame.columns.index("away_goals_ht")) == 0
    assert frame.item(0, frame.columns.index("result_ht")) == "D"


def test_non_final_status_is_excluded_and_stats_are_null() -> None:
    frame = normalize_fixtures(
        json.dumps({"response": [_fixture("NS", (1, 0))]}).encode(),
        league_id=263,
        season=2022,
        source_url="https://example.test",
        source_snapshot_id=None,
        collected_at=datetime(2026, 8, 15, tzinfo=UTC),
    )
    assert frame.height == 0

    final = _normalize(_fixture("FT", (1, 0)))
    assert final.get_column("home_shots").null_count() == 1
    assert final.get_column("home_fouls").null_count() == 1


def test_missing_fulltime_score_is_rejected() -> None:
    fixture = _fixture("FT", (1, 0))
    score = fixture["score"]
    assert isinstance(score, dict)
    score["fulltime"] = {"home": None, "away": None}
    with pytest.raises(ApiFootballError, match="fulltime score"):
        _normalize(fixture)