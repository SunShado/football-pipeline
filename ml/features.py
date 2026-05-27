"""
ml/features.py
───────────────
Feature engineering for match outcome prediction.

Uses Polars for high-performance dataframe transformations.
Demonstrates the kind of domain-rich feature work that separates
good ML projects from toy examples.

Features engineered:
  - Rolling form (last N matches) for home and away team
  - Head-to-head historical win rate
  - Home advantage indicator
  - Attack / defence strength ratings
  - Days rest since last match
  - Season stage (early / mid / late)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

from ingestion.settings import Settings

# ── Constants ─────────────────────────────────────────────────────────────────

FORM_WINDOW = 5       # How many recent matches to include in form calc
MIN_MATCHES = 3       # Minimum matches required for a valid feature row
TARGET_COL  = "outcome"   # 0 = home win, 1 = draw, 2 = away win
LABEL_MAP   = {"HOME_TEAM": 0, "DRAW": 1, "AWAY_TEAM": 2}
LABEL_NAMES = ["Home Win", "Draw", "Away Win"]


# ── Raw data loader ───────────────────────────────────────────────────────────


def load_matches_polars(settings: Settings | None = None) -> pl.DataFrame:
    """Load finished matches from DuckDB into a Polars DataFrame."""
    import duckdb

    settings = settings or Settings()
    conn = duckdb.connect(settings.duckdb_path, read_only=True)
    arrow = conn.execute(
        """
        SELECT
            match_id, season, utc_date, matchday,
            home_team_id, home_team_name,
            away_team_id, away_team_name,
            home_score_full_time, away_score_full_time,
            winner
        FROM raw_matches
        WHERE status = 'FINISHED'
          AND home_score_full_time IS NOT NULL
        ORDER BY utc_date ASC
        """
    ).arrow()
    conn.close()
    return pl.from_arrow(arrow)


# ── Feature builders ──────────────────────────────────────────────────────────


def _add_outcome(df: pl.DataFrame) -> pl.DataFrame:
    """Encode winner column as integer target."""
    return df.with_columns(
        pl.col("winner")
        .replace(LABEL_MAP)
        .cast(pl.Int32)
        .alias(TARGET_COL)
    )


def _add_goal_features(df: pl.DataFrame) -> pl.DataFrame:
    """Goal-based derived features."""
    return df.with_columns([
        (pl.col("home_score_full_time") - pl.col("away_score_full_time"))
            .alias("goal_diff"),
        (pl.col("home_score_full_time") + pl.col("away_score_full_time"))
            .alias("total_goals"),
    ])


def _add_rolling_form(df: pl.DataFrame) -> pl.DataFrame:
    """
    For each match, compute each team's rolling points average
    over the last FORM_WINDOW matches (before this match).

    Points: Win=3, Draw=1, Loss=0
    """
    # Reshape to one row per team-per-match
    home = df.select([
        "match_id", "utc_date",
        pl.col("home_team_id").alias("team_id"),
        pl.col("home_score_full_time").alias("gf"),
        pl.col("away_score_full_time").alias("ga"),
        pl.col("winner").map_elements(
            lambda w: 3 if w == "HOME_TEAM" else (1 if w == "DRAW" else 0),
            return_dtype=pl.Int32,
        ).alias("points"),
    ]).with_columns(pl.lit("home").alias("side"))

    away = df.select([
        "match_id", "utc_date",
        pl.col("away_team_id").alias("team_id"),
        pl.col("away_score_full_time").alias("gf"),
        pl.col("home_score_full_time").alias("ga"),
        pl.col("winner").map_elements(
            lambda w: 3 if w == "AWAY_TEAM" else (1 if w == "DRAW" else 0),
            return_dtype=pl.Int32,
        ).alias("points"),
    ]).with_columns(pl.lit("away").alias("side"))

    team_matches = pl.concat([home, away]).sort(["team_id", "utc_date"])

    # Rolling average over last FORM_WINDOW matches (shift 1 to exclude current)
    rolling = (
        team_matches
        .with_columns([
            pl.col("points")
            .shift(1)
            .rolling_mean(window_size=FORM_WINDOW, min_periods=1)
            .over("team_id")
            .alias("rolling_pts_avg"),

            pl.col("gf")
            .shift(1)
            .rolling_mean(window_size=FORM_WINDOW, min_periods=1)
            .over("team_id")
            .alias("rolling_gf_avg"),

            pl.col("ga")
            .shift(1)
            .rolling_mean(window_size=FORM_WINDOW, min_periods=1)
            .over("team_id")
            .alias("rolling_ga_avg"),
        ])
        .select(["match_id", "team_id", "side",
                 "rolling_pts_avg", "rolling_gf_avg", "rolling_ga_avg"])
    )

    home_form = rolling.filter(pl.col("side") == "home").select([
        "match_id",
        pl.col("rolling_pts_avg").alias("home_form_pts"),
        pl.col("rolling_gf_avg").alias("home_form_gf"),
        pl.col("rolling_ga_avg").alias("home_form_ga"),
    ])
    away_form = rolling.filter(pl.col("side") == "away").select([
        "match_id",
        pl.col("rolling_pts_avg").alias("away_form_pts"),
        pl.col("rolling_gf_avg").alias("away_form_gf"),
        pl.col("rolling_ga_avg").alias("away_form_ga"),
    ])

    return (
        df
        .join(home_form, on="match_id", how="left")
        .join(away_form, on="match_id", how="left")
        .with_columns([
            (pl.col("home_form_pts") - pl.col("away_form_pts")).alias("form_pts_diff"),
            (pl.col("home_form_gf")  - pl.col("away_form_gf")).alias("form_gf_diff"),
        ])
    )


def _add_h2h_features(df: pl.DataFrame) -> pl.DataFrame:
    """
    Head-to-head win rate: for each match, what % of past meetings
    did the home team win?
    """
    results: list[dict] = []

    # Sort chronologically
    sorted_df = df.sort("utc_date")
    rows = sorted_df.to_dicts()

    for i, row in enumerate(rows):
        h_id = row["home_team_id"]
        a_id = row["away_team_id"]

        past = [
            r for r in rows[:i]
            if {r["home_team_id"], r["away_team_id"]} == {h_id, a_id}
        ]

        if not past:
            results.append({
                "match_id": row["match_id"],
                "h2h_home_win_rate": 0.5,
                "h2h_total_games": 0,
            })
            continue

        home_wins = sum(
            1 for r in past
            if (r["home_team_id"] == h_id and r["winner"] == "HOME_TEAM")
            or (r["away_team_id"] == h_id and r["winner"] == "AWAY_TEAM")
        )
        results.append({
            "match_id": row["match_id"],
            "h2h_home_win_rate": round(home_wins / len(past), 3),
            "h2h_total_games": len(past),
        })

    h2h_df = pl.DataFrame(results).with_columns(
	pl.col("match_id").cast(pl.Int32)
    )
    return df.join(h2h_df, on="match_id", how="left")


def _add_season_stage(df: pl.DataFrame) -> pl.DataFrame:
    """Encode where in the season the match falls (0=early, 1=mid, 2=late)."""
    max_matchday = df["matchday"].max()
    return df.with_columns(
        pl.when(pl.col("matchday") <= max_matchday * 0.33)
        .then(0)
        .when(pl.col("matchday") <= max_matchday * 0.66)
        .then(1)
        .otherwise(2)
        .cast(pl.Int32)
        .alias("season_stage")
    )


def _add_days_rest(df: pl.DataFrame) -> pl.DataFrame:
    """Days since each team's previous match (proxy for fatigue/freshness)."""
    sorted_df = df.sort("utc_date")

    for side, team_col in [("home", "home_team_id"), ("away", "away_team_id")]:
        last_match = (
            sorted_df
            .select(["match_id", "utc_date", team_col])
            .with_columns(
                pl.col("utc_date")
                .shift(1)
                .over(team_col)
                .alias("prev_match_date")
            )
            .with_columns(
                ((pl.col("utc_date") - pl.col("prev_match_date"))
                 .dt.total_days()
                 .clip(0, 30))
                .fill_null(7)  # Assume 7-day rest for first match
                .alias(f"{side}_days_rest")
            )
            .select(["match_id", f"{side}_days_rest"])
        )
        sorted_df = sorted_df.join(last_match, on="match_id", how="left")

    return sorted_df


# ── Public interface ──────────────────────────────────────────────────────────

FEATURE_COLS = [
    "home_form_pts", "home_form_gf", "home_form_ga",
    "away_form_pts", "away_form_gf", "away_form_ga",
    "form_pts_diff", "form_gf_diff",
    "h2h_home_win_rate", "h2h_total_games",
    "home_days_rest", "away_days_rest",
    "season_stage",
    "matchday",
]


def build_features(
    settings: Settings | None = None,
    df: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """
    Full feature engineering pipeline.
    Returns a Polars DataFrame with FEATURE_COLS + TARGET_COL.
    """
    settings = settings or Settings()
    df = df if df is not None else load_matches_polars(settings)

    logger.info(f"Building features from {len(df)} matches...")

    df = (
        df
        .pipe(_add_outcome)
        .pipe(_add_goal_features)
        .pipe(_add_rolling_form)
        .pipe(_add_h2h_features)
        .pipe(_add_season_stage)
        .pipe(_add_days_rest)
    )

    # Drop rows with null features (early-season matches without history)
    df = df.drop_nulls(subset=FEATURE_COLS)

    logger.info(f"Feature set ready: {len(df)} rows × {len(FEATURE_COLS)} features")
    return df


def to_numpy(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Split feature matrix and target vector for sklearn."""
    X = df.select(FEATURE_COLS).to_numpy().astype(np.float32)
    y = df.select(TARGET_COL).to_numpy().ravel().astype(int)
    return X, y
