"""
cloud/snowflake_loader.py
──────────────────────────
Loads processed data into Snowflake as an alternative to local DuckDB.

Demonstrates familiarity with cloud data warehouses (Snowflake).
Uses the COPY INTO pattern for efficient bulk loading.

Prerequisites:
    pip install snowflake-connector-python snowflake-sqlalchemy

Environment variables (add to .env):
    SNOWFLAKE_ACCOUNT=   your-account.snowflakecomputing.com
    SNOWFLAKE_USER=      your_username
    SNOWFLAKE_PASSWORD=  your_password
    SNOWFLAKE_WAREHOUSE= COMPUTE_WH
    SNOWFLAKE_DATABASE=  FOOTBALL_DB
    SNOWFLAKE_SCHEMA=    RAW
    SNOWFLAKE_ROLE=      SYSADMIN
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Generator

import pandas as pd
import snowflake.connector
from loguru import logger
from snowflake.connector.pandas_tools import write_pandas

from ingestion.load import read_table
from ingestion.settings import Settings


# ── Connection ────────────────────────────────────────────────────────────────


@contextmanager
def get_snowflake_conn() -> Generator[snowflake.connector.SnowflakeConnection, None, None]:
    """Context manager for a Snowflake connection."""
    conn = snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"],
        user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"],
        warehouse=os.getenv("SNOWFLAKE_WAREHOUSE", "COMPUTE_WH"),
        database=os.getenv("SNOWFLAKE_DATABASE", "FOOTBALL_DB"),
        schema=os.getenv("SNOWFLAKE_SCHEMA", "RAW"),
        role=os.getenv("SNOWFLAKE_ROLE", "SYSADMIN"),
    )
    try:
        yield conn
    finally:
        conn.close()


# ── Schema setup ──────────────────────────────────────────────────────────────

DDL_STATEMENTS = {
    "RAW_MATCHES": """
        CREATE TABLE IF NOT EXISTS RAW_MATCHES (
            MATCH_ID                NUMBER        PRIMARY KEY,
            SEASON                  NUMBER,
            UTC_DATE                TIMESTAMP_TZ,
            STATUS                  VARCHAR(30),
            MATCHDAY                NUMBER,
            STAGE                   VARCHAR(50),
            HOME_TEAM_ID            NUMBER,
            HOME_TEAM_NAME          VARCHAR(100),
            AWAY_TEAM_ID            NUMBER,
            AWAY_TEAM_NAME          VARCHAR(100),
            HOME_SCORE_FULL_TIME    NUMBER,
            AWAY_SCORE_FULL_TIME    NUMBER,
            HOME_SCORE_HALF_TIME    NUMBER,
            AWAY_SCORE_HALF_TIME    NUMBER,
            WINNER                  VARCHAR(20),
            DURATION                VARCHAR(20),
            INGESTED_AT             TIMESTAMP_TZ
        )
    """,
    "RAW_STANDINGS": """
        CREATE TABLE IF NOT EXISTS RAW_STANDINGS (
            SEASON          NUMBER,
            TABLE_TYPE      VARCHAR(10),
            POSITION        NUMBER,
            TEAM_ID         NUMBER,
            TEAM_NAME       VARCHAR(100),
            PLAYED_GAMES    NUMBER,
            WON             NUMBER,
            DRAW            NUMBER,
            LOST            NUMBER,
            POINTS          NUMBER,
            GOALS_FOR       NUMBER,
            GOALS_AGAINST   NUMBER,
            GOAL_DIFFERENCE NUMBER,
            FORM            VARCHAR(20),
            INGESTED_AT     TIMESTAMP_TZ,
            PRIMARY KEY (SEASON, TABLE_TYPE, TEAM_ID)
        )
    """,
}


def initialise_snowflake_schema() -> None:
    """Create tables in Snowflake if they don't exist."""
    with get_snowflake_conn() as conn:
        cursor = conn.cursor()
        for table_name, ddl in DDL_STATEMENTS.items():
            logger.info(f"Ensuring Snowflake table: {table_name}")
            cursor.execute(ddl)
        cursor.close()
    logger.info("Snowflake schema initialised.")


# ── Data loaders ──────────────────────────────────────────────────────────────


def load_table_to_snowflake(
    table_name: str,
    settings: Settings | None = None,
    overwrite: bool = False,
) -> int:
    """
    Read a table from DuckDB and write it to Snowflake.

    Uses write_pandas for efficient bulk insert.
    Returns number of rows written.
    """
    settings = settings or Settings()
    df = read_table(table_name.lower(), settings)

    if df.empty:
        logger.warning(f"No data in {table_name} — skipping Snowflake load")
        return 0

    # Snowflake column names must be uppercase
    df.columns = [c.upper() for c in df.columns]

    with get_snowflake_conn() as conn:
        if overwrite:
            conn.cursor().execute(f"TRUNCATE TABLE {table_name.upper()}")

        success, nchunks, nrows, _ = write_pandas(
            conn=conn,
            df=df,
            table_name=table_name.upper(),
            overwrite=False,
            auto_create_table=False,
        )

    if success:
        logger.info(f"Loaded {nrows} rows to Snowflake:{table_name.upper()}")
    else:
        logger.error(f"Failed to load {table_name} to Snowflake")

    return nrows


def sync_all_tables(settings: Settings | None = None) -> dict[str, int]:
    """Sync all raw tables from DuckDB to Snowflake."""
    tables = ["raw_matches", "raw_standings", "raw_scorers", "raw_teams"]
    results = {}
    for table in tables:
        try:
            results[table] = load_table_to_snowflake(table, settings)
        except Exception as e:  # noqa: BLE001
            logger.error(f"Failed to sync {table}: {e}")
            results[table] = -1
    return results


# ── Model predictions to Snowflake ───────────────────────────────────────────


def write_predictions_to_snowflake(predictions_df: pd.DataFrame) -> None:
    """
    Write ML model predictions to a Snowflake table.
    Allows downstream BI tools to consume predictions.
    """
    with get_snowflake_conn() as conn:
        conn.cursor().execute("""
            CREATE TABLE IF NOT EXISTS ML_PREDICTIONS (
                MATCH_ID        NUMBER,
                PREDICTED_OUTCOME VARCHAR(20),
                HOME_WIN_PROB   FLOAT,
                DRAW_PROB       FLOAT,
                AWAY_WIN_PROB   FLOAT,
                MODEL_VERSION   VARCHAR(50),
                PREDICTED_AT    TIMESTAMP_TZ DEFAULT CURRENT_TIMESTAMP()
            )
        """)
        predictions_df.columns = [c.upper() for c in predictions_df.columns]
        write_pandas(conn, predictions_df, "ML_PREDICTIONS")
    logger.info(f"Wrote {len(predictions_df)} predictions to Snowflake:ML_PREDICTIONS")
