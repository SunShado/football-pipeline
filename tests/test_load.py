"""
tests/test_load.py
───────────────────
Tests for DuckDB loading logic.
Uses a temporary DuckDB file per test to ensure isolation.
"""

from __future__ import annotations

from datetime import datetime, timezone

import duckdb
import pytest

from ingestion.load import (
    initialise_schema,
    load_matches,
    load_scorers,
    load_standings,
    load_teams,
    read_table,
)
from ingestion.schemas import Match, Scorer, Standing, Team
from ingestion.settings import Settings


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture()
def settings(tmp_path):
    s = Settings(
        football_api_key="test",
        duckdb_path=str(tmp_path / "test.duckdb"),
    )
    initialise_schema(s)
    return s


def make_standing(**kwargs) -> Standing:
    defaults = dict(
        season=2024,
        table_type="TOTAL",
        position=1,
        team_id=57,
        team_name="Arsenal FC",
        played_games=10,
        won=7,
        draw=2,
        lost=1,
        points=23,
        goals_for=20,
        goals_against=10,
        goal_difference=10,
    )
    defaults.update(kwargs)
    return Standing(**defaults)


def make_match(**kwargs) -> Match:
    defaults = dict(
        match_id=1001,
        season=2024,
        utc_date=datetime(2024, 12, 26, 15, 0, tzinfo=timezone.utc),
        status="FINISHED",
        matchday=18,
        home_team_id=57,
        home_team_name="Arsenal FC",
        away_team_id=65,
        away_team_name="Manchester City FC",
        home_score_full_time=2,
        away_score_full_time=1,
        winner="HOME_TEAM",
    )
    defaults.update(kwargs)
    return Match(**defaults)


# ── Schema tests ──────────────────────────────────────────────────────────────


def test_schema_initialisation_creates_tables(settings):
    conn = duckdb.connect(settings.duckdb_path)
    tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
    conn.close()

    assert "raw_standings" in tables
    assert "raw_matches" in tables
    assert "raw_scorers" in tables
    assert "raw_teams" in tables


def test_schema_initialisation_idempotent(settings):
    """Calling initialise_schema twice must not raise."""
    initialise_schema(settings)  # second call
    conn = duckdb.connect(settings.duckdb_path)
    tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
    conn.close()
    assert "raw_matches" in tables


# ── Standings ─────────────────────────────────────────────────────────────────


def test_load_standings_inserts_rows(settings):
    rows_written = load_standings([make_standing()], settings)
    assert rows_written == 1

    df = read_table("raw_standings", settings)
    assert len(df) == 1
    assert df.iloc[0]["team_name"] == "Arsenal FC"


def test_load_standings_is_idempotent(settings):
    """Loading the same standings twice should not duplicate rows."""
    load_standings([make_standing()], settings)
    load_standings([make_standing()], settings)

    df = read_table("raw_standings", settings)
    assert len(df) == 1


def test_load_standings_upserts_updated_values(settings):
    """Updated points should overwrite old value."""
    load_standings([make_standing(points=23)], settings)
    load_standings([make_standing(points=26)], settings)

    df = read_table("raw_standings", settings)
    assert len(df) == 1
    assert df.iloc[0]["points"] == 26


# ── Matches ───────────────────────────────────────────────────────────────────


def test_load_matches_inserts_row(settings):
    rows = load_matches([make_match()], settings)
    assert rows == 1

    df = read_table("raw_matches", settings)
    assert len(df) == 1
    assert df.iloc[0]["home_score_full_time"] == 2


def test_load_matches_multiple_rows(settings):
    matches = [make_match(match_id=i) for i in range(1, 6)]
    load_matches(matches, settings)

    df = read_table("raw_matches", settings)
    assert len(df) == 5


def test_load_matches_nullable_scores(settings):
    """Scheduled matches have no scores — NULLs must be handled."""
    m = make_match(
        status="SCHEDULED",
        home_score_full_time=None,
        away_score_full_time=None,
        winner=None,
    )
    load_matches([m], settings)

    df = read_table("raw_matches", settings)
    assert df.iloc[0]["winner"] is None


# ── Teams ─────────────────────────────────────────────────────────────────────


def test_load_teams_inserts_row(settings):
    team = Team(team_id=57, name="Arsenal FC", short_name="Arsenal", tla="ARS")
    load_teams([team], settings)

    df = read_table("raw_teams", settings)
    assert len(df) == 1
    assert df.iloc[0]["tla"] == "ARS"
