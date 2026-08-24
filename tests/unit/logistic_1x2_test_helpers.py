
from __future__ import annotations

from datetime import UTC, date, datetime

import polars as pl

FEATURE_VALUES = {
    "elo_diff": 10.0,
    "home_ppg_last_5": 1.5,
    "away_ppg_last_5": 1.1,
    "home_goals_for_avg_last_5": 1.4,
    "away_goals_for_avg_last_5": 1.0,
    "home_goals_against_avg_last_5": 0.9,
    "away_goals_against_avg_last_5": 1.2,
    "home_goal_difference_avg_last_5": 0.5,
    "away_goal_difference_avg_last_5": -0.2,
    "home_ppg_last_10": 1.4,
    "away_ppg_last_10": 1.0,
    "home_goals_for_avg_last_10": 1.3,
    "away_goals_for_avg_last_10": 1.1,
    "home_goals_against_avg_last_10": 1.0,
    "away_goals_against_avg_last_10": 1.3,
    "home_goal_difference_avg_last_10": 0.3,
    "away_goal_difference_avg_last_10": -0.1,
    "home_venue_ppg_last_5": 1.7,
    "away_venue_ppg_last_5": 0.9,
    "home_venue_goals_for_avg_last_5": 1.6,
    "away_venue_goals_for_avg_last_5": 0.8,
    "home_venue_goals_against_avg_last_5": 0.8,
    "away_venue_goals_against_avg_last_5": 1.4,
    "home_venue_goal_difference_avg_last_5": 0.8,
    "away_venue_goal_difference_avg_last_5": -0.6,
    "home_attack_strength_last_5": 1.1,
    "away_attack_strength_last_5": 0.9,
    "home_defense_concession_ratio_last_5": 0.8,
    "away_defense_concession_ratio_last_5": 1.2,
    "league_home_goals_avg_before": 1.5,
    "league_away_goals_avg_before": 1.1,
    "league_home_win_rate_before": 0.45,
    "league_draw_rate_before": 0.25,
    "league_away_win_rate_before": 0.30,
    "league_btts_rate_before": 0.52,
    "league_over_2_5_rate_before": 0.48,
}

def _match_rows(match_key: str, match_date: date, result: str, offset: float = 0.0) -> list[dict[str, object]]:
    home = f"Home{match_key}"
    away = f"Away{match_key}"
    common = {
        "match_key": match_key,
        "source": "test",
        "source_fixture_id": match_key,
        "source_snapshot_id": "snap",
        "season_code": "2526",
        "league_code": "MX1",
        "league_name": "Liga MX",
        "match_date": match_date,
        "event_time": datetime(match_date.year, match_date.month, match_date.day, 20, tzinfo=UTC),
        "kickoff_time": "20:00",
        "previous_match_date": date(2025, 1, 1),
        "matches_played_before": 10,
    }
    away_result = {"W": "L", "D": "D", "L": "W"}[result]
    return [
        {**common, "team": home, "opponent": away, "team_source_name": home, "opponent_source_name": away, "venue": "HOME", "is_home": True, "result_for": result, "goals_for": 1.0, "goals_against": 0.0},
        {**common, "team": away, "opponent": home, "team_source_name": away, "opponent_source_name": home, "venue": "AWAY", "is_home": False, "result_for": away_result, "goals_for": 0.0, "goals_against": 1.0},
    ]

def _history() -> pl.DataFrame:
    rows = []
    specs = [
        ("m1", date(2025, 1, 1), "W"),
        ("m2", date(2025, 1, 2), "D"),
        ("m3", date(2025, 1, 3), "L"),
        ("m4", date(2025, 1, 4), "W"),
        ("m5", date(2025, 1, 4), "D"),
    ]
    for idx, spec in enumerate(specs):
        rows.extend(_match_rows(*spec, offset=float(idx)))
    return pl.DataFrame(rows)

def _team_frame(columns: dict[str, tuple[str, float]]) -> pl.DataFrame:
    rows = []
    for row in _history().iter_rows(named=True):
        out = {k: row[k] for k in ["match_key", "source", "source_fixture_id", "source_snapshot_id", "season_code", "league_code", "league_name", "match_date", "event_time", "kickoff_time", "team", "opponent", "team_source_name", "opponent_source_name", "venue", "is_home", "previous_match_date", "matches_played_before"]}
        for name, (feature_name, value) in columns.items():
            out[name] = value + (0.1 if row["venue"] == "HOME" else -0.1)
        rows.append(out)
    return pl.DataFrame(rows)

def _inputs() -> dict[str, pl.DataFrame]:
    rolling5 = _team_frame({
        "ppg_last_5": ("ppg", 1.2),
        "goals_for_avg_last_5": ("gf", 1.1),
        "goals_against_avg_last_5": ("ga", 0.9),
        "goal_difference_avg_last_5": ("gd", 0.2),
    })
    rolling10 = _team_frame({
        "ppg_last_10": ("ppg", 1.1),
        "goals_for_avg_last_10": ("gf", 1.0),
        "goals_against_avg_last_10": ("ga", 0.95),
        "goal_difference_avg_last_10": ("gd", 0.1),
    })
    home_away5 = _team_frame({
        "venue_ppg_last_5": ("vppg", 1.3),
        "venue_goals_for_avg_last_5": ("vgf", 1.2),
        "venue_goals_against_avg_last_5": ("vga", 0.8),
        "venue_goal_difference_avg_last_5": ("vgd", 0.4),
    })
    attack = _team_frame({
        "attack_strength_last_5": ("atk", 1.0),
        "defense_concession_ratio_last_5": ("def", 1.0),
    })
    league = _team_frame({
        "league_home_goals_avg_before": ("lhg", 1.5),
        "league_away_goals_avg_before": ("lag", 1.1),
        "league_home_win_rate_before": ("lhw", 0.45),
        "league_draw_rate_before": ("ldr", 0.25),
        "league_away_win_rate_before": ("law", 0.30),
        "league_btts_rate_before": ("lb", 0.52),
        "league_over_2_5_rate_before": ("lo", 0.48),
    })
    elo = _team_frame({"elo_diff": ("elo", 10.0)})
    return {
        "history": _history(),
        "rolling5": rolling5,
        "rolling10": rolling10,
        "home_away5": home_away5,
        "attack_defense": attack,
        "league_context": league,
        "elo_difference": elo,
    }
