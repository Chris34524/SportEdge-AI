from datetime import UTC, datetime

from football_prediction.normalization.football_data_uk_mexico import (
    normalize_mexico_matches,
    validate_mexico_matches,
)


def _mexico_payload() -> bytes:
    return (
        b"Country,League,Season,Date,Time,Home,Away,HG,AG,Res,PSCH,PSCD,PSCA\n"
        b"Mexico,Liga MX,2025/2026,01/08/2025,20:00,Alpha,Beta,2,1,H,1.5,3.5,5.0\n"
        b"Mexico,Liga MX,2025/2026,02/08/2025,18:00,Gamma,Delta,0,0,D,,,\n"
        b"Mexico,Liga MX,2024/2025,03/08/2024,18:00,Old,Team,1,0,H,2,3,4\n"
        b"Mexico,Liga MX,2025/2026,04/08/2025,18:00,Same,Same,1,0,H,2,3,4\n"
    )


def test_mexico_normalization_filters_exact_scope_and_keeps_null_event_time() -> None:
    frame = normalize_mexico_matches(
        _mexico_payload(),
        source_url="https://www.football-data.co.uk/new/MEX.csv",
        source_snapshot_id=None,
        collected_at=datetime(2026, 8, 15, tzinfo=UTC),
    )

    assert frame.height == 3
    assert frame.get_column("season_code").unique().to_list() == ["2526"]
    assert frame.get_column("league_code").unique().to_list() == ["MX1"]
    assert frame.get_column("source_fixture_id").null_count() == 3
    assert frame.get_column("event_time").null_count() == 3
    assert str(frame.schema["event_time"]) == "Datetime(time_unit='us', time_zone='UTC')"
    assert frame.get_column("odds_home").to_list() == [1.5, None, 2.0]

    valid = validate_mexico_matches(frame)
    assert valid.height == 2