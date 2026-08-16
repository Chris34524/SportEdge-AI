from datetime import UTC, date, datetime

import polars as pl

from football_prediction.normalization.football_data_uk import (
    deduplicate_matches,
    normalize_matches,
    validate_matches,
)


def _payload() -> bytes:
    return (
        b"Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HTHG,HTAG,HTR,HS,AS,"
        b"B365H,B365D,B365A\n"
        b"01/08/25,15:00,Alpha,Beta,2,1,H,1,0,H,10,5,1.5,4.0,6.0\n"
        b"02/08/2025,16:30,Gamma,Delta,0,0,D,0,0,D,8,7,2.0,3.0,3.5\n"
    )


def test_normalize_supports_two_and_four_digit_dates() -> None:
    frame = normalize_matches(
        _payload(),
        season_code="2526",
        league_code="E0",
        source_url="https://example.test/E0.csv",
        source_snapshot_id=None,
        collected_at=datetime(2026, 8, 15, tzinfo=UTC),
    )

    assert frame.get_column("match_date").to_list() == [
        date(2025, 8, 1),
        date(2025, 8, 2),
    ]
    assert frame.get_column("kickoff_time").to_list() == ["15:00", "16:30"]
    assert frame.get_column("event_time").to_list() == [None, None]
    assert frame.get_column("league_code").to_list() == ["E0", "E0"]
    assert frame.get_column("home_goals").to_list() == [2.0, 0.0]
    assert frame.get_column("odds_home").to_list() == [1.5, 2.0]


def test_normalize_marks_absent_optional_columns_as_null() -> None:
    frame = normalize_matches(
        b"Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR\n01/08/25,Alpha,Beta,1,0,H\n",
        season_code="2526",
        league_code="E0",
        source_url="https://example.test/E0.csv",
        source_snapshot_id=None,
        collected_at=datetime(2026, 8, 15, tzinfo=UTC),
    )

    assert frame.get_column("home_shots").to_list() == [None]
    assert frame.get_column("result_ht").to_list() == [None]
    assert frame.get_column("event_time").to_list() == [None]


def test_validation_rejects_invalid_rows() -> None:
    frame = pl.DataFrame(
        {
            "home_team": ["Alpha", "Same", None, "Negative", "Unknown"],
            "away_team": ["Beta", "Same", "Beta", "Beta", "Beta"],
            "match_date": [
                date(2025, 8, 1),
                date(2025, 8, 1),
                date(2025, 8, 1),
                date(2025, 8, 1),
                date(2025, 8, 1),
            ],
            "home_goals": [1, 2, 1, -1, 1],
            "away_goals": [0, 1, 1, 0, 1],
            "result": ["H", "H", "H", "H", "X"],
        }
    )

    assert validate_matches(frame).height == 1


def test_deduplicate_uses_the_provisional_natural_key() -> None:
    frame = pl.DataFrame(
        {
            "season_code": ["2526", "2526"],
            "league_code": ["E0", "E0"],
            "match_date": [date(2025, 8, 1)] * 2,
            "home_team": ["Alpha", "Alpha"],
            "away_team": ["Beta", "Beta"],
            "source_snapshot_id": ["first", "second"],
        }
    )

    result = deduplicate_matches(frame)

    assert result.height == 1
    assert result.item(0, result.columns.index("source_snapshot_id")) == "first"