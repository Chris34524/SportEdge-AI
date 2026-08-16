from __future__ import annotations

from datetime import datetime
from io import BytesIO

import polars as pl

from football_prediction.normalization.football_data_uk import (
    ODDS_COLUMNS,
    _number_column,
    _text_column,
)


def normalize_mexico_matches(
    payload: bytes,
    *,
    source_url: str,
    source_snapshot_id: str | None,
    collected_at: datetime,
) -> pl.DataFrame:
    frame = pl.read_csv(BytesIO(payload), infer_schema_length=1000)
    filtered = frame.filter(
        (pl.col("Country") == "Mexico")
        & (pl.col("League") == "Liga MX")
        & (pl.col("Season") == "2025/2026")
    )
    expressions = [
        pl.lit("football-data-uk").alias("source"),
        pl.lit(source_url).alias("source_url"),
        pl.lit(source_snapshot_id, dtype=pl.String).alias("source_snapshot_id"),
        pl.lit(None, dtype=pl.String).alias("source_fixture_id"),
        pl.lit("2526").alias("season_code"),
        pl.lit("MX1").alias("league_code"),
        pl.lit("Liga MX").alias("league_name"),
        pl.col("Date").cast(pl.String).str.strip_chars().str.strptime(
            pl.Date, "%d/%m/%Y", strict=False
        ).alias("match_date"),
        _text_column(filtered, "Time").alias("kickoff_time"),
        _text_column(filtered, "Home").alias("home_team"),
        _text_column(filtered, "Away").alias("away_team"),
        _number_column(filtered, "HG").alias("home_goals"),
        _number_column(filtered, "AG").alias("away_goals"),
        _text_column(filtered, "Res").alias("result"),
        *[
            pl.lit(None, dtype=pl.Float64).alias(name)
            for name in (
                "home_goals_ht",
                "away_goals_ht",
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
            )
        ],
        pl.lit(None, dtype=pl.String).alias("result_ht"),
        _number_column(filtered, "PSCH").alias("odds_home"),
        _number_column(filtered, "PSCD").alias("odds_draw"),
        _number_column(filtered, "PSCA").alias("odds_away"),
        *[
            pl.lit(None, dtype=pl.Float64).alias(name)
            for name in ODDS_COLUMNS.values()
            if name not in {"odds_home", "odds_draw", "odds_away"}
        ],
        pl.lit(None, dtype=pl.Datetime(time_zone="UTC")).alias("event_time"),
        pl.lit(collected_at).alias("collected_at"),
    ]
    return filtered.select(expressions).with_columns(
        pl.col("collected_at").cast(pl.Datetime(time_zone="UTC"))
    )


def validate_mexico_matches(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.filter(
        pl.col("home_team").is_not_null()
        & pl.col("away_team").is_not_null()
        & (pl.col("home_team") != pl.col("away_team"))
        & pl.col("home_goals").is_not_null()
        & pl.col("away_goals").is_not_null()
        & (pl.col("home_goals") >= 0)
        & (pl.col("away_goals") >= 0)
        & pl.col("result").is_in(["H", "D", "A"])
        & pl.col("event_time").is_null()
    )