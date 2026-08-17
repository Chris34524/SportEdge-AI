"""Build historical team perspectives without creating current-match features.

Outcome columns describe observation N itself. They become eligible input only
for observation N+1 or later. Future rolling features must therefore use
``value -> shift(1) -> rolling(...)`` and never include the current match.
"""

from __future__ import annotations

from typing import Final

import polars as pl

from football_prediction.normalization.team_names import normalize_team_name

REQUIRED_COLUMNS: Final = {
    "source",
    "source_fixture_id",
    "source_snapshot_id",
    "season_code",
    "league_code",
    "league_name",
    "match_date",
    "event_time",
    "kickoff_time",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "result",
}

STAT_PAIRS: Final = {
    "shots": ("home_shots", "away_shots"),
    "shots_on_target": ("home_shots_on_target", "away_shots_on_target"),
    "corners": ("home_corners", "away_corners"),
}

OUTPUT_COLUMNS: Final = (
    "match_key",
    "source",
    "source_fixture_id",
    "source_snapshot_id",
    "season_code",
    "league_code",
    "league_name",
    "match_date",
    "event_time",
    "kickoff_time",
    "team_source_name",
    "opponent_source_name",
    "team",
    "opponent",
    "venue",
    "is_home",
    "goals_for",
    "goals_against",
    "result_for",
    "points",
    "win",
    "draw",
    "loss",
    "shots_for",
    "shots_against",
    "shots_on_target_for",
    "shots_on_target_against",
    "corners_for",
    "corners_against",
    "previous_match_date",
    "matches_played_before",
)


def _require_columns(matches: pl.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(matches.columns)
    if missing:
        raise ValueError(f"Silver input is missing columns: {sorted(missing)}")


def _validate_matches(matches: pl.DataFrame) -> None:
    invalid = matches.filter(
        pl.col("match_date").is_null()
        | pl.col("home_team").is_null()
        | pl.col("away_team").is_null()
        | (pl.col("home_team") == pl.col("away_team"))
        | pl.col("home_goals").is_null()
        | pl.col("away_goals").is_null()
        | (pl.col("home_goals") < 0)
        | (pl.col("away_goals") < 0)
        | pl.col("result").is_null()
        | ~pl.col("result").is_in(["H", "D", "A"])
        | pl.col("league_code").is_null()
        | pl.col("season_code").is_null()
    )
    if invalid.height:
        raise ValueError(f"invalid Silver match rows: {invalid.height}")


def _validate_duplicate_matches(matches: pl.DataFrame) -> None:
    natural_key = [
        "source",
        "season_code",
        "league_code",
        "match_date",
        "home_team",
        "away_team",
    ]
    duplicate_natural = matches.group_by(natural_key).len().filter(pl.col("len") > 1)
    if duplicate_natural.height:
        raise ValueError("duplicate Silver matches detected")

    duplicate_fixture = (
        matches.filter(pl.col("source_fixture_id").is_not_null())
        .group_by(["source", "source_fixture_id"])
        .len()
        .filter(pl.col("len") > 1)
    )
    if duplicate_fixture.height:
        raise ValueError("duplicate source_fixture_id detected")


def _with_match_key(matches: pl.DataFrame) -> pl.DataFrame:
    natural_key = pl.concat_str(
        [
            pl.col("source"),
            pl.col("season_code"),
            pl.col("league_code"),
            pl.col("match_date").cast(pl.String),
            pl.col("home_team"),
            pl.col("away_team"),
        ],
        separator=":",
    )
    return matches.with_columns(
        pl.when(pl.col("source_fixture_id").is_not_null())
        .then(pl.concat_str([pl.col("source"), pl.col("source_fixture_id")], separator=":"))
        .otherwise(natural_key)
        .alias("match_key")
    )


def _stat_expr(frame: pl.DataFrame, name: str, home: bool) -> pl.Expr:
    source_name = STAT_PAIRS[name][0 if home else 1]
    if source_name not in frame.columns:
        return pl.lit(None, dtype=pl.Float64)
    return pl.col(source_name)


def _normalize_team_names(matches: pl.DataFrame) -> pl.DataFrame:
    return matches.with_columns(
        pl.col("home_team").alias("home_team_source_name"),
        pl.col("away_team").alias("away_team_source_name"),
        pl.Series(
            "home_team",
            [
                normalize_team_name(league_code, team_name)
                for league_code, team_name in zip(
                    matches.get_column("league_code").to_list(),
                    matches.get_column("home_team").to_list(),
                    strict=True,
                )
            ],
        ),
        pl.Series(
            "away_team",
            [
                normalize_team_name(league_code, team_name)
                for league_code, team_name in zip(
                    matches.get_column("league_code").to_list(),
                    matches.get_column("away_team").to_list(),
                    strict=True,
                )
            ],
        ),
    )


def _perspective(
    matches: pl.DataFrame,
    *,
    home: bool,
) -> pl.DataFrame:
    result_for = (
        pl.when(pl.col("result") == ("H" if home else "A"))
        .then(pl.lit("W"))
        .when(pl.col("result") == "D")
        .then(pl.lit("D"))
        .otherwise(pl.lit("L"))
    )
    return matches.select(
        [
            "match_key",
            "source",
            "source_fixture_id",
            "source_snapshot_id",
            "season_code",
            "league_code",
            "league_name",
            "match_date",
            "event_time",
            "kickoff_time",
            (
                pl.col("home_team_source_name")
                if home
                else pl.col("away_team_source_name")
            ).alias("team_source_name"),
            (
                pl.col("away_team_source_name")
                if home
                else pl.col("home_team_source_name")
            ).alias("opponent_source_name"),
            (pl.col("home_team") if home else pl.col("away_team")).alias("team"),
            (pl.col("away_team") if home else pl.col("home_team")).alias("opponent"),
            pl.lit("HOME" if home else "AWAY").alias("venue"),
            pl.lit(home).alias("is_home"),
            (pl.col("home_goals") if home else pl.col("away_goals")).alias("goals_for"),
            (pl.col("away_goals") if home else pl.col("home_goals")).alias("goals_against"),
            result_for.alias("result_for"),
            pl.when(result_for == "W")
            .then(pl.lit(3))
            .when(result_for == "D")
            .then(pl.lit(1))
            .otherwise(pl.lit(0))
            .alias("points"),
            (result_for == "W").alias("win"),
            (result_for == "D").alias("draw"),
            (result_for == "L").alias("loss"),
            _stat_expr(matches, "shots", home).alias("shots_for"),
            _stat_expr(matches, "shots", not home).alias("shots_against"),
            _stat_expr(matches, "shots_on_target", home).alias("shots_on_target_for"),
            _stat_expr(matches, "shots_on_target", not home).alias("shots_on_target_against"),
            _stat_expr(matches, "corners", home).alias("corners_for"),
            _stat_expr(matches, "corners", not home).alias("corners_against"),
        ]
    )


def _validate_temporal_ambiguity(team_matches: pl.DataFrame) -> None:
    same_day = (
        team_matches.group_by(["league_code", "team", "match_date"])
        .len()
        .filter(pl.col("len") > 1)
    )
    if same_day.height:
        raise ValueError("ambiguous same-day team chronology")


def _add_temporal_history(team_matches: pl.DataFrame) -> pl.DataFrame:
    ordered = team_matches.sort(
        ["league_code", "team", "match_date", "venue", "match_key"]
    )
    return ordered.with_columns(
        pl.col("match_date")
        .shift(1)
        .over(["league_code", "team"])
        .alias("previous_match_date"),
        (pl.col("match_date").cum_count().over(["league_code", "team"]) - 1).alias(
            "matches_played_before"
        ),
    )


def build_team_match_history(matches: pl.DataFrame) -> pl.DataFrame:
    """Expand matches into safe historical observations, never current features."""
    _require_columns(matches)
    _validate_matches(matches)
    _validate_duplicate_matches(matches)
    keyed = _normalize_team_names(_with_match_key(matches))
    history = pl.concat(
        [_perspective(keyed, home=True), _perspective(keyed, home=False)],
        how="vertical_relaxed",
    )
    _validate_temporal_ambiguity(history)
    result = _add_temporal_history(history).select(OUTPUT_COLUMNS)
    invalid_previous = result.filter(
        pl.col("previous_match_date").is_not_null()
        & (pl.col("previous_match_date") >= pl.col("match_date"))
    )
    if invalid_previous.height:
        raise ValueError("previous_match_date must be before match_date")
    return result