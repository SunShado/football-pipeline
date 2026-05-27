"""
ingestion/load.py
──────────────────
Loads extracted data into DuckDB (raw layer).

Design decisions:
  - Uses INSERT OR REPLACE to make loads idempotent
  - Preserves full history with ingested_at timestamps
  - Creates tables on first run automatically
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd
from loguru import logger

from ingestion.schemas import Match, Scorer, Standing, Team
from ingestion.settings import Settings


def _get_connection(settings: Settings) -> duckdb.DuckDBPyConnection:
    """Open (or create) the DuckDB database file."""
    Path(settings.duckdb_path).parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(settings.duckdb_path)


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── DDL ─────────────────────────────────────────────────────────────────────


CREATE_STATEMENTS = {
    "raw_standings": """
        CREATE TABLE IF NOT EXISTS raw_standings (
            season          INTEGER,
            table_type      VARCHAR,
            position        INTEGER,
            team_id         INTEGER,
            team_name       VARCHAR,
            team_short_name VARCHAR,
            played_games    INTEGER,
            won             INTEGER,
            draw            INTEGER,
            lost            INTEGER,
            points          INTEGER,
            goals_for       INTEGER,
            goals_against   INTEGER,
            goal_difference INTEGER,
            form            VARCHAR,
            stage           VARCHAR,
            ingested_at     TIMESTAMP,
            PRIMARY KEY (season, table_type, team_id)
        )
    """,
    "raw_matches": """
        CREATE TABLE IF NOT EXISTS raw_matches (
            match_id                INTEGER PRIMARY KEY,
            season                  INTEGER,
            utc_date                TIMESTAMP WITH TIME ZONE,
            status                  VARCHAR,
            matchday                INTEGER,
            stage                   VARCHAR,
            home_team_id            INTEGER,
            home_team_name          VARCHAR,
            away_team_id            INTEGER,
            away_team_name          VARCHAR,
            home_score_full_time    INTEGER,
            away_score_full_time    INTEGER,
            home_score_half_time    INTEGER,
            away_score_half_time    INTEGER,
            winner                  VARCHAR,
            duration                VARCHAR,
            ingested_at             TIMESTAMP
        )
    """,
    "raw_scorers": """
        CREATE TABLE IF NOT EXISTS raw_scorers (
            season          INTEGER,
            rank            INTEGER,
            player_id       INTEGER,
            player_name     VARCHAR,
            nationality     VARCHAR,
            position        VARCHAR,
            date_of_birth   VARCHAR,
            team_id         INTEGER,
            team_name       VARCHAR,
            goals           INTEGER,
            assists         INTEGER,
            penalties       INTEGER,
            played_matches  INTEGER,
            ingested_at     TIMESTAMP,
            PRIMARY KEY (season, player_id)
        )
    """,
    "raw_teams": """
        CREATE TABLE IF NOT EXISTS raw_teams (
            team_id     INTEGER PRIMARY KEY,
            name        VARCHAR,
            short_name  VARCHAR,
            tla         VARCHAR,
            crest_url   VARCHAR,
            address     VARCHAR,
            website     VARCHAR,
            founded     INTEGER,
            club_colors VARCHAR,
            venue       VARCHAR,
            ingested_at TIMESTAMP
        )
    """,
}


def initialise_schema(settings: Settings | None = None) -> None:
    """Create all raw tables if they don't exist yet."""
    settings = settings or Settings()
    conn = _get_connection(settings)
    for table_name, ddl in CREATE_STATEMENTS.items():
        logger.debug(f"Ensuring table exists: {table_name}")
        conn.execute(ddl)
    conn.close()
    logger.info("Schema initialisation complete.")


# ── Loaders ──────────────────────────────────────────────────────────────────


def load_standings(standings: list[Standing], settings: Settings | None = None) -> int:
    """Upsert standings rows. Returns number of rows written."""
    settings = settings or Settings()
    conn = _get_connection(settings)
    now = _now_utc()

    rows = [
        (
            s.season, s.table_type, s.position, s.team_id, s.team_name,
            s.team_short_name, s.played_games, s.won, s.draw, s.lost,
            s.points, s.goals_for, s.goals_against, s.goal_difference,
            s.form, s.stage, now,
        )
        for s in standings
    ]

    conn.executemany(
        """
        INSERT OR REPLACE INTO raw_standings VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        """,
        rows,
    )
    conn.close()
    logger.info(f"Loaded {len(rows)} standing rows into raw_standings")
    return len(rows)


def load_matches(matches: list[Match], settings: Settings | None = None) -> int:
    """Upsert match rows. Returns number of rows written."""
    settings = settings or Settings()
    conn = _get_connection(settings)
    now = _now_utc()

    rows = [
        (
            m.match_id, m.season, m.utc_date.isoformat(), m.status,
            m.matchday, m.stage,
            m.home_team_id, m.home_team_name,
            m.away_team_id, m.away_team_name,
            m.home_score_full_time, m.away_score_full_time,
            m.home_score_half_time, m.away_score_half_time,
            m.winner, m.duration, now,
        )
        for m in matches
    ]

    conn.executemany(
        """
        INSERT OR REPLACE INTO raw_matches VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        """,
        rows,
    )
    conn.close()
    logger.info(f"Loaded {len(rows)} match rows into raw_matches")
    return len(rows)


def load_scorers(scorers: list[Scorer], settings: Settings | None = None) -> int:
    """Upsert top-scorer rows. Returns number of rows written."""
    settings = settings or Settings()
    conn = _get_connection(settings)
    now = _now_utc()

    rows = [
        (
            s.season, s.rank, s.player_id, s.player_name,
            s.nationality, s.position, s.date_of_birth,
            s.team_id, s.team_name,
            s.goals, s.assists, s.penalties, s.played_matches,
            now,
        )
        for s in scorers
    ]

    conn.executemany(
        """
        INSERT OR REPLACE INTO raw_scorers VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        """,
        rows,
    )
    conn.close()
    logger.info(f"Loaded {len(rows)} scorer rows into raw_scorers")
    return len(rows)


def load_teams(teams: list[Team], settings: Settings | None = None) -> int:
    """Upsert team rows. Returns number of rows written."""
    settings = settings or Settings()
    conn = _get_connection(settings)
    now = _now_utc()

    rows = [
        (
            t.team_id, t.name, t.short_name, t.tla,
            t.crest_url, t.address, t.website,
            t.founded, t.club_colors, t.venue, now,
        )
        for t in teams
    ]

    conn.executemany(
        """
        INSERT OR REPLACE INTO raw_teams VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        """,
        rows,
    )
    conn.close()
    logger.info(f"Loaded {len(rows)} team rows into raw_teams")
    return len(rows)


def read_table(table: str, settings: Settings | None = None) -> pd.DataFrame:
    """Read any table from DuckDB into a pandas DataFrame."""
    settings = settings or Settings()
    conn = _get_connection(settings)
    df = conn.execute(f"SELECT * FROM {table}").df()  # noqa: S608
    conn.close()
    return df
