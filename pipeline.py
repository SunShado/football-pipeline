"""
pipeline.py
────────────
Prefect flow: orchestrates the full ELT pipeline.

Run locally:
    python pipeline.py

Schedule (e.g. daily at 07:00 UTC):
    prefect deployment build pipeline.py:football_pipeline -n daily \
        --cron "0 7 * * *" --apply
"""

from __future__ import annotations

from loguru import logger
from prefect import flow, task
from prefect.logging import get_run_logger

from ingestion.extract import FootballAPIClient
from ingestion.load import (
    initialise_schema,
    load_matches,
    load_scorers,
    load_standings,
    load_teams,
)
from ingestion.settings import Settings
from transformations.data_quality import run_quality_checks


# ── Tasks ────────────────────────────────────────────────────────────────────


@task(name="initialise-schema", retries=2)
def task_init_schema(settings: Settings) -> None:
    log = get_run_logger()
    log.info("Initialising DuckDB schema...")
    initialise_schema(settings)


@task(name="extract-teams", retries=3, retry_delay_seconds=10)
def task_extract_teams(settings: Settings) -> int:
    log = get_run_logger()
    client = FootballAPIClient(settings)
    teams = client.get_teams()
    log.info(f"Extracted {len(teams)} teams")
    return load_teams(teams, settings)


@task(name="extract-standings", retries=3, retry_delay_seconds=10)
def task_extract_standings(settings: Settings) -> int:
    log = get_run_logger()
    client = FootballAPIClient(settings)
    standings = client.get_standings()
    log.info(f"Extracted {len(standings)} standing rows")
    return load_standings(standings, settings)


@task(name="extract-matches", retries=3, retry_delay_seconds=10)
def task_extract_matches(settings: Settings) -> int:
    log = get_run_logger()
    client = FootballAPIClient(settings)
    matches = client.get_matches()
    log.info(f"Extracted {len(matches)} matches")
    return load_matches(matches, settings)


@task(name="extract-scorers", retries=3, retry_delay_seconds=10)
def task_extract_scorers(settings: Settings) -> int:
    log = get_run_logger()
    client = FootballAPIClient(settings)
    scorers = client.get_top_scorers()
    log.info(f"Extracted {len(scorers)} scorers")
    return load_scorers(scorers, settings)


@task(name="data-quality-checks", retries=1)
def task_quality_checks(settings: Settings) -> dict:
    log = get_run_logger()
    log.info("Running data quality checks...")
    results = run_quality_checks(settings)
    failed = [k for k, v in results.items() if not v["passed"]]
    if failed:
        log.warning(f"Quality checks FAILED: {failed}")
    else:
        log.info("All quality checks passed ✓")
    return results


# ── Flow ─────────────────────────────────────────────────────────────────────


@flow(
    name="football-pipeline",
    description="Full ELT: Extract from football-data.org → Load to DuckDB → Transform with dbt",
)
def football_pipeline() -> None:
    settings = Settings()
    logger.info(
        f"Starting pipeline | competition={settings.competition_code} "
        f"season={settings.season}"
    )

    # 1. Schema init
    task_init_schema(settings)

    # 2. Extract & load (can run in parallel except standings depends on teams)
    teams_rows = task_extract_teams(settings)
    standings_rows = task_extract_standings(settings, wait_for=[teams_rows])
    matches_rows = task_extract_matches(settings)
    scorers_rows = task_extract_scorers(settings)

    # 3. Quality checks
    task_quality_checks(
        settings,
        wait_for=[teams_rows, standings_rows, matches_rows, scorers_rows],
    )

    logger.info("Pipeline completed successfully 🎉")


if __name__ == "__main__":
    football_pipeline()
