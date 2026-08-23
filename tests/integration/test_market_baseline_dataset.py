from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from football_prediction.datasets.build_market_baseline import (
    DEFAULT_HISTORY_INPUT,
    DEFAULT_MATCHES_INPUT,
    DEFAULT_OUTPUT,
    MARKET_METADATA_COLUMNS,
    OUTPUT_COLUMNS,
    build_market_baseline_dataset,
    main,
    parse_args,
)


def _matches() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "source": [
                "football-data-uk",
                "api-football",
                "api-football",
            ],
            "source_snapshot_id": [
                "snap-a",
                "snap-b",
                "snap-c",
            ],
            "source_fixture_id": [
                None,
                "2001",
                "2002",
            ],
            "season_code": [
                "2425",
                "2425",
                "2425",
            ],
            "league_code": [
                "E0",
                "MX1",
                "MX1",
            ],
            "league_name": [
                "Premier League",
                "Liga MX",
                "Liga MX",
            ],
            "match_date": [
                date(2025, 1, 1),
                date(2025, 1, 2),
                date(2025, 1, 3),
            ],
            "event_time": [
                datetime(
                    2025,
                    1,
                    1,
                    20,
                    tzinfo=UTC,
                ),
                datetime(
                    2025,
                    1,
                    2,
                    20,
                    tzinfo=UTC,
                ),
                datetime(
                    2025,
                    1,
                    3,
                    20,
                    tzinfo=UTC,
                ),
            ],
            "kickoff_time": [
                "20:00",
                "20:00",
                "20:00",
            ],
            "home_team": [
                "Alpha",
                "Gamma",
                "Epsilon",
            ],
            "away_team": [
                "Beta",
                "Delta",
                "Zeta",
            ],
            "odds_home": [
                2.0,
                1.8,
                None,
            ],
            "odds_draw": [
                3.5,
                3.4,
                None,
            ],
            "odds_away": [
                4.0,
                4.5,
                None,
            ],
        }
    )


def _history() -> pl.DataFrame:
    rows: list[
        dict[str, object]
    ] = []

    fixtures = [
        (
            "gold-e0-alpha-beta",
            "football-data-uk",
            "2425",
            "E0",
            date(2025, 1, 1),
            "Alpha",
            "Beta",
        ),
        (
            "api-football:2001",
            "api-football",
            "2425",
            "MX1",
            date(2025, 1, 2),
            "Gamma",
            "Delta",
        ),
        (
            "api-football:2002",
            "api-football",
            "2425",
            "MX1",
            date(2025, 1, 3),
            "Epsilon",
            "Zeta",
        ),
    ]

    for (
        match_key,
        source,
        season,
        league,
        match_date,
        home_team,
        away_team,
    ) in fixtures:
        common = {
            "match_key":
                match_key,
            "source":
                source,
            "season_code":
                season,
            "league_code":
                league,
            "match_date":
                match_date,
        }

        rows.extend(
            [
                {
                    **common,
                    "venue":
                        "HOME",
                    "team_source_name":
                        home_team,
                    "opponent_source_name":
                        away_team,
                },
                {
                    **common,
                    "venue":
                        "AWAY",
                    "team_source_name":
                        away_team,
                    "opponent_source_name":
                        home_team,
                },
            ]
        )

    return pl.DataFrame(
        rows
    )


def _run_builder(
    tmp_path: Path,
    *,
    matches: pl.DataFrame | None = None,
    history: pl.DataFrame | None = None,
) -> pl.DataFrame:
    matches_path = (
        tmp_path
        / "input"
        / "matches.parquet"
    )

    history_path = (
        tmp_path
        / "input"
        / "history.parquet"
    )

    output_path = (
        tmp_path
        / "output"
        / "market.parquet"
    )

    matches_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        _matches()
        if matches is None
        else matches
    ).write_parquet(
        matches_path
    )

    (
        _history()
        if history is None
        else history
    ).write_parquet(
        history_path
    )

    main(
        [
            "--matches-input",
            str(matches_path),
            "--history-input",
            str(history_path),
            "--output",
            str(output_path),
        ]
    )

    assert output_path.exists()

    return pl.read_parquet(
        output_path
    )


def test_builder_preserves_all_fixture_rows(
    tmp_path: Path,
) -> None:
    result = _run_builder(
        tmp_path
    )

    assert result.height == 3

    assert result[
        "match_key"
    ].n_unique() == 3


def test_source_fixture_id_null_fixture_inherits_gold_match_key(
    tmp_path: Path,
) -> None:
    result = _run_builder(
        tmp_path
    )

    row = (
        result
        .filter(
            pl.col("source")
            == "football-data-uk"
        )
        .row(
            0,
            named=True,
        )
    )

    assert (
        row["source_fixture_id"]
        is None
    )

    assert (
        row["match_key"]
        == "gold-e0-alpha-beta"
    )


def test_builder_computes_margin_free_probabilities(
    tmp_path: Path,
) -> None:
    result = _run_builder(
        tmp_path
    )

    row = (
        result
        .filter(
            pl.col("match_key")
            == "gold-e0-alpha-beta"
        )
        .row(
            0,
            named=True,
        )
    )

    raw_home = 1.0 / 2.0
    raw_draw = 1.0 / 3.5
    raw_away = 1.0 / 4.0

    total = (
        raw_home
        + raw_draw
        + raw_away
    )

    assert (
        row["market_available"]
        is True
    )

    assert (
        row["market_prob_home"]
        == pytest.approx(
            raw_home / total
        )
    )

    assert (
        row["market_prob_draw"]
        == pytest.approx(
            raw_draw / total
        )
    )

    assert (
        row["market_prob_away"]
        == pytest.approx(
            raw_away / total
        )
    )


def test_unavailable_fixture_is_preserved_with_null_market(
    tmp_path: Path,
) -> None:
    result = _run_builder(
        tmp_path
    )

    row = (
        result
        .filter(
            pl.col("match_key")
            == "api-football:2002"
        )
        .row(
            0,
            named=True,
        )
    )

    assert (
        row["market_available"]
        is False
    )

    assert (
        row["market_prob_home"]
        is None
    )

    assert (
        row["market_prob_draw"]
        is None
    )

    assert (
        row["market_prob_away"]
        is None
    )

    assert (
        row["market_margin"]
        is None
    )


def test_output_contract_is_stable(
    tmp_path: Path,
) -> None:
    result = _run_builder(
        tmp_path
    )

    assert result.columns == list(
        OUTPUT_COLUMNS
    )

    for column in (
        MARKET_METADATA_COLUMNS
    ):
        assert column in result.columns


def test_duplicate_silver_natural_identity_fails_fast() -> None:
    matches = _matches()

    duplicate = pl.concat(
        [
            matches,
            matches.head(1),
        ],
        how="vertical",
    )

    with pytest.raises(
        ValueError,
        match=(
            "duplicate natural fixture identities"
        ),
    ):
        build_market_baseline_dataset(
            duplicate,
            _history(),
        )


def test_unmatched_fixture_fails_fast() -> None:
    matches = (
        _matches()
        .with_columns(
            pl.when(
                pl.col("source")
                == "football-data-uk"
            )
            .then(
                pl.lit(
                    "Unknown Team"
                )
            )
            .otherwise(
                pl.col(
                    "home_team"
                )
            )
            .alias(
                "home_team"
            )
        )
    )

    with pytest.raises(
        ValueError,
        match=(
            "could not be mapped"
        ),
    ):
        build_market_baseline_dataset(
            matches,
            _history(),
        )


def test_duplicate_gold_match_key_fails_fast() -> None:
    history = (
        _history()
        .with_columns(
            pl.when(
                pl.col("match_key")
                == "api-football:2001"
            )
            .then(
                pl.lit(
                    "gold-e0-alpha-beta"
                )
            )
            .otherwise(
                pl.col(
                    "match_key"
                )
            )
            .alias(
                "match_key"
            )
        )
    )

    with pytest.raises(
        ValueError,
        match=(
            "duplicate match_key"
        ),
    ):
        build_market_baseline_dataset(
            _matches(),
            history,
        )


def test_cli_defaults_are_stable() -> None:
    options = parse_args([])

    assert (
        options.matches_input
        == DEFAULT_MATCHES_INPUT
    )

    assert (
        options.history_input
        == DEFAULT_HISTORY_INPUT
    )

    assert (
        options.output
        == DEFAULT_OUTPUT
    )


def test_cli_respects_custom_paths() -> None:
    options = parse_args(
        [
            "--matches-input",
            "matches.parquet",
            "--history-input",
            "history.parquet",
            "--output",
            "market.parquet",
        ]
    )

    assert (
        options.matches_input
        == Path(
            "matches.parquet"
        )
    )

    assert (
        options.history_input
        == Path(
            "history.parquet"
        )
    )

    assert (
        options.output
        == Path(
            "market.parquet"
        )
    )


def test_cli_help_exits_without_building() -> None:
    with pytest.raises(
        SystemExit,
    ) as error:
        parse_args(
            ["--help"]
        )

    assert error.value.code == 0
