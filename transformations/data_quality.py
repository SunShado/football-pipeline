"""
transformations/data_quality.py
────────────────────────────────
Data quality checks using DuckDB SQL assertions.

Each check is a SQL query that should return 0 rows if data is clean.
A non-zero result means the check failed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import duckdb
from loguru import logger

from ingestion.settings import Settings


@dataclass
class QualityCheck:
    name: str
    description: str
    sql: str  # Should return 0 rows on success
    severity: str = "error"  # "error" | "warning"


# ── Check definitions ─────────────────────────────────────────────────────────

QUALITY_CHECKS: list[QualityCheck] = [
    # ── Completeness ─────────────────────────────────────────────────────────
    QualityCheck(
        name="standings_not_empty",
        description="raw_standings must have at least 1 row",
        sql="SELECT 1 WHERE (SELECT COUNT(*) FROM raw_standings) = 0",
    ),
    QualityCheck(
        name="matches_not_empty",
        description="raw_matches must have at least 1 row",
        sql="SELECT 1 WHERE (SELECT COUNT(*) FROM raw_matches) = 0",
    ),
    QualityCheck(
        name="teams_not_empty",
        description="raw_teams must have at least 1 row",
        sql="SELECT 1 WHERE (SELECT COUNT(*) FROM raw_teams) = 0",
    ),
    # ── Validity ─────────────────────────────────────────────────────────────
    QualityCheck(
        name="standings_points_non_negative",
        description="Points must be >= 0",
        sql="SELECT team_id, points FROM raw_standings WHERE points < 0",
    ),
    QualityCheck(
        name="standings_goals_non_negative",
        description="Goals for/against must be >= 0",
        sql="""
            SELECT team_id FROM raw_standings
            WHERE goals_for < 0 OR goals_against < 0
        """,
    ),
    QualityCheck(
        name="standings_goal_difference_consistent",
        description="goal_difference must equal goals_for - goals_against",
        sql="""
            SELECT team_id, goals_for, goals_against, goal_difference
            FROM raw_standings
            WHERE goal_difference != goals_for - goals_against
        """,
    ),
    QualityCheck(
        name="standings_games_consistent",
        description="played_games must equal won + draw + lost",
        sql="""
            SELECT team_id, played_games, won, draw, lost
            FROM raw_standings
            WHERE played_games != won + draw + lost
        """,
    ),
    QualityCheck(
        name="standings_points_consistent",
        description="Points must equal 3*won + draw",
        sql="""
            SELECT team_id, points, won, draw
            FROM raw_standings
            WHERE points != (3 * won) + draw
              AND table_type = 'TOTAL'
        """,
    ),
    QualityCheck(
        name="matches_scores_when_finished",
        description="Finished matches must have scores",
        sql="""
            SELECT match_id FROM raw_matches
            WHERE status = 'FINISHED'
              AND (home_score_full_time IS NULL OR away_score_full_time IS NULL)
        """,
    ),
    QualityCheck(
        name="matches_winner_consistent",
        description="Winner field must be consistent with scores for finished matches",
        sql="""
            SELECT match_id, home_score_full_time, away_score_full_time, winner
            FROM raw_matches
            WHERE status = 'FINISHED'
              AND (
                (home_score_full_time > away_score_full_time AND winner != 'HOME_TEAM')
                OR (away_score_full_time > home_score_full_time AND winner != 'AWAY_TEAM')
                OR (home_score_full_time = away_score_full_time AND winner != 'DRAW')
              )
        """,
    ),
    QualityCheck(
        name="no_duplicate_matches",
        description="Each match_id must be unique",
        sql="""
            SELECT match_id, COUNT(*) as cnt
            FROM raw_matches
            GROUP BY match_id
            HAVING cnt > 1
        """,
    ),
    QualityCheck(
        name="scorers_goals_non_negative",
        description="Goal counts must be >= 0",
        sql="""
            SELECT player_id FROM raw_scorers
            WHERE goals < 0 OR assists < 0 OR penalties < 0
        """,
    ),
    # ── Freshness ─────────────────────────────────────────────────────────────
    QualityCheck(
        name="standings_ingested_today",
        description="Standings should have been ingested within the last 24 hours",
        sql="""
            SELECT 1
            WHERE (
                SELECT MAX(ingested_at) FROM raw_standings
            ) < NOW() - INTERVAL '24 hours'
        """,
        severity="warning",
    ),
]


# ── Runner ────────────────────────────────────────────────────────────────────


def run_quality_checks(
    settings: Settings | None = None,
    checks: list[QualityCheck] | None = None,
) -> dict[str, dict]:
    """
    Run all quality checks against DuckDB.

    Returns a dict: { check_name: { passed: bool, failing_rows: int, message: str } }
    Raises RuntimeError if any 'error' severity check fails.
    """
    settings = settings or Settings()
    checks = checks or QUALITY_CHECKS

    conn = duckdb.connect(settings.duckdb_path)
    results: dict[str, dict] = {}
    errors: list[str] = []

    for check in checks:
        try:
            rows = conn.execute(check.sql).fetchall()
            passed = len(rows) == 0
            results[check.name] = {
                "passed": passed,
                "failing_rows": len(rows),
                "description": check.description,
                "severity": check.severity,
            }
            icon = "✓" if passed else "✗"
            level = "INFO" if passed else ("ERROR" if check.severity == "error" else "WARNING")
            logger.log(level, f"  [{icon}] {check.name}: {check.description}")

            if not passed and check.severity == "error":
                errors.append(f"{check.name} ({len(rows)} failing rows)")

        except Exception as exc:  # noqa: BLE001
            logger.error(f"  [!] {check.name} raised exception: {exc}")
            results[check.name] = {
                "passed": False,
                "failing_rows": -1,
                "description": check.description,
                "severity": check.severity,
                "error": str(exc),
            }
            errors.append(f"{check.name} (exception: {exc})")

    conn.close()

    if errors:
        raise RuntimeError(
            f"Data quality checks FAILED:\n" + "\n".join(f"  - {e}" for e in errors)
        )

    return results
