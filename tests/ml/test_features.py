"""
tests/ml/test_features.py
──────────────────────────
Unit tests for feature engineering (no DB needed — uses synthetic data).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ml.features import (
    FEATURE_COLS,
    TARGET_COL,
    _add_goal_features,
    _add_outcome,
    _add_rolling_form,
    _add_season_stage,
    to_numpy,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────


def make_match_df(n: int = 20) -> pl.DataFrame:
    """Create a synthetic match DataFrame for testing."""
    rng = np.random.default_rng(42)
    home_scores = rng.integers(0, 4, n).tolist()
    away_scores = rng.integers(0, 4, n).tolist()

    winners = []
    for h, a in zip(home_scores, away_scores):
        if h > a:
            winners.append("HOME_TEAM")
        elif a > h:
            winners.append("AWAY_TEAM")
        else:
            winners.append("DRAW")

    import datetime
    base_date = datetime.datetime(2024, 8, 1, tzinfo=datetime.timezone.utc)
    dates = [base_date + datetime.timedelta(days=7 * i) for i in range(n)]

    return pl.DataFrame({
        "match_id":              list(range(1, n + 1)),
        "season":                [2024] * n,
        "utc_date":              dates,
        "matchday":              list(range(1, n + 1)),
        "home_team_id":          [rng.choice([1, 2, 3, 4]).item() for _ in range(n)],
        "home_team_name":        ["Team A", "Team B", "Team C", "Team D"] * (n // 4) + ["Team A"] * (n % 4),
        "away_team_id":          [rng.choice([1, 2, 3, 4]).item() for _ in range(n)],
        "away_team_name":        ["Team C", "Team D", "Team A", "Team B"] * (n // 4) + ["Team C"] * (n % 4),
        "home_score_full_time":  home_scores,
        "away_score_full_time":  away_scores,
        "winner":                winners,
        "status":                ["FINISHED"] * n,
    })


# ── Tests ─────────────────────────────────────────────────────────────────────


def test_add_outcome_maps_correctly():
    df = make_match_df(6)
    df = _add_outcome(df)

    assert TARGET_COL in df.columns
    assert df[TARGET_COL].dtype == pl.Int32

    # Check mapping
    for row in df.iter_rows(named=True):
        if row["winner"] == "HOME_TEAM":
            assert row[TARGET_COL] == 0
        elif row["winner"] == "DRAW":
            assert row[TARGET_COL] == 1
        elif row["winner"] == "AWAY_TEAM":
            assert row[TARGET_COL] == 2


def test_add_goal_features_values():
    df = make_match_df(5)
    df = _add_goal_features(df)

    assert "goal_diff" in df.columns
    assert "total_goals" in df.columns

    for row in df.iter_rows(named=True):
        expected_diff = row["home_score_full_time"] - row["away_score_full_time"]
        assert row["goal_diff"] == expected_diff

        expected_total = row["home_score_full_time"] + row["away_score_full_time"]
        assert row["total_goals"] == expected_total


def test_rolling_form_adds_columns():
    df = make_match_df(20)
    df = _add_outcome(df)
    df = _add_rolling_form(df)

    for col in ["home_form_pts", "home_form_gf", "home_form_ga",
                "away_form_pts", "away_form_gf", "away_form_ga",
                "form_pts_diff", "form_gf_diff"]:
        assert col in df.columns, f"Missing column: {col}"


def test_rolling_form_values_in_range():
    df = make_match_df(20)
    df = _add_outcome(df)
    df = _add_rolling_form(df)
    df = df.drop_nulls(subset=["home_form_pts"])

    # Points per game must be [0, 3]
    assert df["home_form_pts"].min() >= 0.0
    assert df["home_form_pts"].max() <= 3.0
    assert df["away_form_pts"].min() >= 0.0
    assert df["away_form_pts"].max() <= 3.0


def test_season_stage_values():
    df = make_match_df(38)
    df = _add_season_stage(df)

    stages = set(df["season_stage"].to_list())
    assert stages.issubset({0, 1, 2}), f"Unexpected stage values: {stages}"


def test_to_numpy_shapes():
    df = make_match_df(30)
    df = (
        df
        .pipe(_add_outcome)
        .pipe(_add_goal_features)
        .pipe(_add_rolling_form)
        .pipe(_add_season_stage)
    )
    # Add required columns with dummy values
    df = df.with_columns([
        pl.lit(0.5).alias("h2h_home_win_rate"),
        pl.lit(5).cast(pl.Int32).alias("h2h_total_games"),
        pl.lit(7).cast(pl.Int32).alias("home_days_rest"),
        pl.lit(7).cast(pl.Int32).alias("away_days_rest"),
    ])
    df = df.drop_nulls(subset=FEATURE_COLS)

    X, y = to_numpy(df)

    assert X.ndim == 2
    assert X.shape[1] == len(FEATURE_COLS)
    assert y.ndim == 1
    assert len(X) == len(y)
    assert set(y).issubset({0, 1, 2})


def test_feature_cols_are_numeric():
    """All feature columns must be float32 after to_numpy."""
    df = make_match_df(30)
    df = (
        df
        .pipe(_add_outcome)
        .pipe(_add_goal_features)
        .pipe(_add_rolling_form)
        .pipe(_add_season_stage)
    )
    df = df.with_columns([
        pl.lit(0.5).alias("h2h_home_win_rate"),
        pl.lit(5).cast(pl.Int32).alias("h2h_total_games"),
        pl.lit(7).cast(pl.Int32).alias("home_days_rest"),
        pl.lit(7).cast(pl.Int32).alias("away_days_rest"),
    ])
    df = df.drop_nulls(subset=FEATURE_COLS)

    X, _ = to_numpy(df)
    assert X.dtype == np.float32
