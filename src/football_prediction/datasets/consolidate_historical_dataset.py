from __future__ import annotations

from pathlib import Path

import polars as pl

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

PARTITION_ROOTS = (
    Path("data/silver/football_data_uk"),
    Path("data/silver/api_football"),
)


def discover_partitions(roots: tuple[Path, ...] = PARTITION_ROOTS) -> list[Path]:
    return sorted(
        path
        for root in roots
        if root.exists()
        for path in root.glob("season=*/league=*/matches.parquet")
    )


def _read_partition(path: Path) -> pl.DataFrame:
    frame = pl.read_parquet(path)
    missing = set(CANONICAL_COLUMNS) - set(frame.columns)
    if missing - {"source_fixture_id"}:
        raise ValueError(f"partition {path} is missing columns: {sorted(missing)}")
    if "source_fixture_id" not in frame.columns:
        frame = frame.with_columns(pl.lit(None, dtype=pl.String).alias("source_fixture_id"))
    return frame.select(CANONICAL_COLUMNS).with_columns(
        pl.col("source_fixture_id").cast(pl.String),
        pl.col("event_time").cast(pl.Datetime(time_zone="UTC")),
        pl.col("collected_at").cast(pl.Datetime(time_zone="UTC")),
    )


def _assert_no_duplicates(frame: pl.DataFrame) -> None:
    fixture_duplicates = (
        frame.filter(pl.col("source_fixture_id").is_not_null())
        .group_by(["source", "source_fixture_id"])
        .len()
        .filter(pl.col("len") > 1)
    )
    if fixture_duplicates.height:
        raise ValueError("duplicate source fixture ids found")

    natural_key = [
        "source",
        "season_code",
        "league_code",
        "match_date",
        "home_team",
        "away_team",
    ]
    natural_duplicates = frame.group_by(natural_key).len().filter(pl.col("len") > 1)
    if natural_duplicates.height:
        raise ValueError("duplicate natural match keys found")


def consolidate_historical_dataset(
    partition_paths: list[Path] | None = None,
    *,
    output_path: Path = Path("data/silver/historical_matches.parquet"),
) -> pl.DataFrame:
    paths = partition_paths if partition_paths is not None else discover_partitions()
    if not paths:
        raise ValueError("no Silver partitions found")
    frames = [_read_partition(path) for path in sorted(paths)]
    combined = pl.concat(frames, how="vertical_relaxed").sort(
        ["event_time", "match_date", "season_code", "league_code", "source", "source_fixture_id"],
        nulls_last=True,
    )
    _assert_no_duplicates(combined)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.write_parquet(output_path, compression="zstd")
    return combined


def main() -> None:
    frame = consolidate_historical_dataset()
    print(f"Wrote {frame.height} historical matches")


if __name__ == "__main__":
    main()