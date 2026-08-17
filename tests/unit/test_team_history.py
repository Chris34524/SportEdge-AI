from datetime import UTC, date, datetime

import polars as pl
import pytest

from football_prediction.features.team_history import build_team_match_history
from football_prediction.normalization.team_names import normalize_team_name


@pytest.mark.parametrize(
    ("source_name", "canonical_name"),
    [
        ("Atletico San Luis", "Atletico San Luis"),
        ("Atl. San Luis", "Atletico San Luis"),
        ("CF Pachuca", "Pachuca"),
        ("Pachuca", "Pachuca"),
        ("Club Queretaro", "Queretaro"),
        ("Queretaro", "Queretaro"),
        ("FC Juarez", "Juarez"),
        ("Juarez", "Juarez"),
        ("Leon", "Leon"),
        ("Club Leon", "Leon"),
        ("Mazatlán", "Mazatlan FC"),
        ("Mazatlan FC", "Mazatlan FC"),
        ("U.N.A.M. - Pumas", "UNAM Pumas"),
        ("UNAM Pumas", "UNAM Pumas"),
    ],
)
def test_mx1_team_aliases_resolve_to_audited_canonical_name(
    source_name: str,
    canonical_name: str,
) -> None:
    assert normalize_team_name("MX1", source_name) == canonical_name


def test_unknown_team_name_remains_unchanged() -> None:
    assert normalize_team_name("MX1", "Unknown Expansion Team") == "Unknown Expansion Team"
    assert normalize_team_name("E0", "Atl. San Luis") == "Atl. San Luis"


def _matches() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "source": ["football-data-uk", "football-data-uk", "api-football"],
            "source_fixture_id": [None, None, "fixture-3"],
            "source_snapshot_id": ["snap-1", "snap-2", "snap-3"],
            "season_code": ["2324", "2425", "2425"],
            "league_code": ["MX1", "MX1", "MX2"],
            "league_name": ["Liga MX", "Liga MX", "Expansion"],
            "match_date": [
                date(2024, 5, 1),
                date(2025, 8, 1),
                date(2025, 8, 1),
            ],
            "event_time": [
                None,
                None,
                datetime(2025, 8, 1, 20, tzinfo=UTC),
            ],
            "kickoff_time": ["12:00", "13:00", "20:00"],
            "home_team": ["Alpha", "Alpha", "Alpha"],
            "away_team": ["Beta", "Beta", "Beta"],
            "home_goals": [2, 0, 1],
            "away_goals": [1, 0, 2],
            "result": ["H", "D", "A"],
            "home_shots": [10.0, None, 8.0],
            "away_shots": [4.0, None, 12.0],
            "home_shots_on_target": [5.0, None, None],
            "away_shots_on_target": [2.0, None, None],
            "home_corners": [7.0, None, 3.0],
            "away_corners": [2.0, None, 6.0],
        }
    )


def _two_match_history() -> pl.DataFrame:
    return build_team_match_history(_matches().head(2))


def test_one_match_generates_home_and_away_rows() -> None:
    history = build_team_match_history(_matches().head(1))
    assert history.height == 2
    assert set(history.get_column("venue")) == {"HOME", "AWAY"}


def test_home_away_inversion_and_outcomes() -> None:
    history = build_team_match_history(_matches().head(1)).sort("venue")
    home = history.filter(pl.col("venue") == "HOME").row(0, named=True)
    away = history.filter(pl.col("venue") == "AWAY").row(0, named=True)

    assert home["team"] == "Alpha"
    assert home["opponent"] == "Beta"
    assert home["goals_for"] == 2
    assert home["goals_against"] == 1
    assert home["result_for"] == "W"
    assert home["points"] == 3
    assert home["win"] is True and home["draw"] is False and home["loss"] is False
    assert away["team"] == "Beta"
    assert away["opponent"] == "Alpha"
    assert away["goals_for"] == 1
    assert away["goals_against"] == 2
    assert away["result_for"] == "L"
    assert away["points"] == 0


def test_draw_gives_one_point_to_each_team() -> None:
    history = build_team_match_history(_matches().slice(1, 1))
    assert history.get_column("result_for").to_list() == ["D", "D"]
    assert history.get_column("points").to_list() == [1, 1]


def test_away_result_maps_loss_for_home_and_win_for_away() -> None:
    history = build_team_match_history(_matches().slice(2, 1))
    home = history.filter(pl.col("venue") == "HOME").row(0, named=True)
    away = history.filter(pl.col("venue") == "AWAY").row(0, named=True)

    assert home["result_for"] == "L"
    assert home["points"] == 0
    assert home["win"] is False
    assert home["draw"] is False
    assert home["loss"] is True

    assert away["result_for"] == "W"
    assert away["points"] == 3
    assert away["win"] is True
    assert away["draw"] is False
    assert away["loss"] is False


def test_each_match_key_has_exactly_one_home_and_one_away_row() -> None:
    history = build_team_match_history(_matches())

    for match_key, group in history.group_by("match_key", maintain_order=True):
        assert group.height == 2
        assert group.get_column("venue").to_list().count("HOME") == 1
        assert group.get_column("venue").to_list().count("AWAY") == 1
        assert group.get_column("match_key").unique().to_list() == [match_key[0]]


def test_temporal_columns_start_at_zero_and_continue_between_seasons() -> None:
    history = _two_match_history().sort(["team", "match_date"])
    alpha = history.filter(pl.col("team") == "Alpha")
    assert alpha.get_column("previous_match_date").to_list() == [None, date(2024, 5, 1)]
    assert alpha.get_column("matches_played_before").to_list() == [0, 1]
    assert alpha.get_column("previous_match_date")[1] < alpha.get_column("match_date")[1]


def test_league_histories_are_separate() -> None:
    history = build_team_match_history(_matches())
    mx2_alpha = history.filter(
        (pl.col("league_code") == "MX2") & (pl.col("team") == "Alpha")
    )
    assert mx2_alpha.get_column("matches_played_before").to_list() == [0]
    assert mx2_alpha.get_column("previous_match_date").to_list() == [None]


def test_shuffled_input_is_deterministic() -> None:
    ordered = build_team_match_history(_matches())
    shuffled = build_team_match_history(_matches().sample(fraction=1.0, seed=42))
    assert ordered.sort(ordered.columns).equals(shuffled.sort(shuffled.columns))


def test_same_day_team_chronology_fails_fast() -> None:
    same_day = pl.concat([_matches().head(1), _matches().head(1).with_columns(
        pl.lit("Gamma").alias("away_team")
    )])
    with pytest.raises(ValueError, match="ambiguous same-day team chronology"):
        build_team_match_history(same_day)


def test_duplicate_match_fails_fast() -> None:
    duplicate = pl.concat([_matches().head(1), _matches().head(1)])
    with pytest.raises(ValueError, match="duplicate Silver matches"):
        build_team_match_history(duplicate)


def test_stats_are_inverted_and_nulls_remain_null() -> None:
    history = _two_match_history()
    alpha = history.filter(pl.col("team") == "Alpha").sort("match_date")
    beta = history.filter(pl.col("team") == "Beta").sort("match_date")
    assert alpha.get_column("shots_for").to_list() == [10.0, None]
    assert beta.get_column("shots_for").to_list() == [4.0, None]
    assert alpha.get_column("corners_for").to_list() == [7.0, None]
    assert beta.get_column("corners_for").to_list() == [2.0, None]


def test_odds_are_not_in_team_history_and_metadata_is_preserved() -> None:
    history = build_team_match_history(_matches().head(1))
    assert not any(column.startswith("odds_") for column in history.columns)
    assert history.get_column("source_snapshot_id").to_list() == ["snap-1", "snap-1"]
    assert history.get_column("source_fixture_id").to_list() == [None, None]


def test_event_time_is_preserved_for_api_and_null_for_football_data() -> None:
    history = build_team_match_history(_matches())
    api = history.filter(pl.col("source") == "api-football")
    football_data = history.filter(pl.col("source") == "football-data-uk")
    assert api.get_column("event_time").null_count() == 0
    assert api.schema["event_time"].time_zone == "UTC"
    assert football_data.get_column("event_time").null_count() == football_data.height


def test_match_keys_are_reproducible_for_both_providers() -> None:
    history = build_team_match_history(_matches())
    fd_key = history.filter(pl.col("source") == "football-data-uk").get_column("match_key").unique()
    api_key = history.filter(pl.col("source") == "api-football").get_column("match_key").unique()
    assert set(fd_key.to_list()) == {
        "football-data-uk:2324:MX1:2024-05-01:Alpha:Beta",
        "football-data-uk:2425:MX1:2025-08-01:Alpha:Beta",
    }
    assert api_key.to_list() == ["api-football:fixture-3"]


def _alias_continuity_matches(first_team: str, second_team: str) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "source": ["api-football", "football-data-uk"],
            "source_fixture_id": ["fixture-2425", None],
            "source_snapshot_id": ["snap-2425", "snap-2526"],
            "season_code": ["2425", "2526"],
            "league_code": ["MX1", "MX1"],
            "league_name": ["Liga MX", "Liga MX"],
            "match_date": [date(2025, 5, 1), date(2025, 8, 1)],
            "event_time": [
                datetime(2025, 5, 1, 20, tzinfo=UTC),
                None,
            ],
            "kickoff_time": ["20:00", "18:00"],
            "home_team": [first_team, second_team],
            "away_team": ["America", "America"],
            "home_goals": [1, 0],
            "away_goals": [0, 1],
            "result": ["H", "A"],
        }
    )


@pytest.mark.parametrize(
    ("first_team", "second_team"),
    [("FC Juarez", "Juarez"), ("U.N.A.M. - Pumas", "UNAM Pumas")],
)
def test_aliases_continue_one_canonical_team_history(
    first_team: str,
    second_team: str,
) -> None:
    history = build_team_match_history(_alias_continuity_matches(first_team, second_team))
    current = history.filter(
        (pl.col("season_code") == "2526") & (pl.col("team") == normalize_team_name("MX1", second_team))
    ).row(0, named=True)

    assert current["team"] == normalize_team_name("MX1", first_team)
    assert current["team_source_name"] == second_team
    assert current["previous_match_date"] == date(2025, 5, 1)
    assert current["matches_played_before"] > 0


def test_aliases_preserve_raw_names_and_do_not_change_match_key() -> None:
    matches = _alias_continuity_matches("Atletico San Luis", "Atl. San Luis")
    history = build_team_match_history(matches)
    current = history.filter(
        (pl.col("season_code") == "2526") & (pl.col("venue") == "HOME")
    ).row(0, named=True)

    assert current["team_source_name"] == "Atl. San Luis"
    assert current["opponent_source_name"] == "America"
    assert current["team"] == "Atletico San Luis"
    assert current["match_key"] == (
        "football-data-uk:2526:MX1:2025-08-01:Atl. San Luis:America"
    )


def test_aliases_cannot_hide_same_day_collision() -> None:
    matches = pl.concat(
        [
            _alias_continuity_matches("FC Juarez", "Juarez").tail(1),
            _alias_continuity_matches("Juarez", "Juarez")
            .tail(1)
            .with_columns(pl.lit("Pachuca").alias("away_team")),
        ]
    ).with_columns(pl.lit(date(2025, 8, 1)).alias("match_date"))

    with pytest.raises(ValueError, match="ambiguous same-day team chronology"):
        build_team_match_history(matches)