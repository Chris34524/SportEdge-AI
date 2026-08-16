from __future__ import annotations

from datetime import datetime
from io import BytesIO
from uuid import UUID

import polars as pl

LEAGUE_NAMES = {
    "E0": "Premier League",
    "SP1": "LaLiga",
    "I1": "Serie A",
    "D1": "Bundesliga",
    "F1": "Ligue 1",
}

NUMERIC_COLUMNS = {
    "FTHG": "home_goals",
    "FTAG": "away_goals",
    "HTHG": "home_goals_ht",
    "HTAG": "away_goals_ht",
    "HS": "home_shots",
    "AS": "away_shots",
    "HST": "home_shots_on_target",
    "AST": "away_shots_on_target",
    "HF": "home_fouls",
    "AF": "away_fouls",
    "HC": "home_corners",
    "AC": "away_corners",
    "HY": "home_yellow_cards",
    "AY": "away_yellow_cards",
    "HR": "home_red_cards",
    "AR": "away_red_cards",
}

ODDS_COLUMNS = {
    "B365H": "odds_home",
    "B365D": "odds_draw",
    "B365A": "odds_away",
    "B365>2.5": "odds_over_2_5",
    "B365<2.5": "odds_under_2_5",
}


def _text_column(frame: pl.DataFrame, name: str) -> pl.Expr:
    if name not in frame.columns:
        return pl.lit(None, dtype=pl.String)
    return pl.col(name).cast(pl.String).str.strip_chars()


def _number_column(frame: pl.DataFrame, name: str) -> pl.Expr:
    if name not in frame.columns:
        return pl.lit(None, dtype=pl.Float64)
    return pl.col(name).cast(pl.String).str.strip_chars().cast(pl.Float64, strict=False)


def _date_expression(frame: pl.DataFrame) -> pl.Expr:
    raw_date = _text_column(frame, "Date")
    return pl.when(raw_date.str.len_chars() == 10).then(
        raw_date.str.strptime(pl.Date, "%d/%m/%Y", strict=False)
    ).otherwise(
        raw_date.str.strptime(pl.Date, "%d/%m/%y", strict=False)
    )


def _source_frame(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.rename({column: column.strip() for column in frame.columns})


def normalize_matches(
    payload: bytes,
    *,
    season_code: str,
    league_code: str,
    source_url: str,
    source_snapshot_id: UUID | str | None,
    collected_at: datetime,
    league_name: str | None = None,
) -> pl.DataFrame:
    """Convert one Football-Data.co.uk CSV into the Silver match schema."""
    source_frame = _source_frame(pl.read_csv(BytesIO(payload), infer_schema_length=1000))
    expressions: list[pl.Expr] = [
        pl.lit("football-data-uk").alias("source"),
        pl.lit(source_url).alias("source_url"),
        pl.lit(str(source_snapshot_id) if source_snapshot_id is not None else None).alias(
            "source_snapshot_id"
        ),
        pl.lit(season_code).alias("season_code"),
        pl.lit(league_code).alias("league_code"),
        pl.lit(league_name or LEAGUE_NAMES.get(league_code, league_code)).alias("league_name"),
        _date_expression(source_frame).alias("match_date"),
        _text_column(source_frame, "Time").alias("kickoff_time"),
        _text_column(source_frame, "HomeTeam").alias("home_team"),
        _text_column(source_frame, "AwayTeam").alias("away_team"),
        _text_column(source_frame, "FTR").alias("result"),
        _text_column(source_frame, "HTR").alias("result_ht"),
        pl.lit(None, dtype=pl.Datetime).alias("event_time"),
        pl.lit(collected_at).alias("collected_at"),
    ]
    expressions.extend(
        _number_column(source_frame, source_name).alias(target_name)
        for source_name, target_name in NUMERIC_COLUMNS.items()
    )
    expressions.extend(
        _number_column(source_frame, source_name).alias(target_name)
        for source_name, target_name in ODDS_COLUMNS.items()
    )

    return source_frame.select(expressions).select(
        [
            "source",
            "source_url",
            "source_snapshot_id",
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
        ]
    )


def validate_matches(frame: pl.DataFrame) -> pl.DataFrame:
    """Keep only rows that satisfy the source dataset's provisional rules."""
    return frame.filter(
        pl.col("home_team").is_not_null()
        & pl.col("away_team").is_not_null()
        & (pl.col("home_team") != pl.col("away_team"))
        & pl.col("match_date").is_not_null()
        & (pl.col("home_goals").is_null() | (pl.col("home_goals") >= 0))
        & (pl.col("away_goals").is_null() | (pl.col("away_goals") >= 0))
        & pl.col("result").is_in(["H", "D", "A"])
    )


def deduplicate_matches(frame: pl.DataFrame) -> pl.DataFrame:
    natural_key = [
        "season_code",
        "league_code",
        "match_date",
        "home_team",
        "away_team",
    ]
    return frame.unique(subset=natural_key, keep="first", maintain_order=True)