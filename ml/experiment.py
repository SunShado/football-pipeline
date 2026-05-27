"""
ml/experiment.py
─────────────────
Experiment design and benchmarking.

Trains multiple models, logs everything to MLflow,
and produces a business-impact summary table.

Usage:
    python -m ml.experiment

Demonstrates:
  - Systematic model benchmarking (req: "experience designing experiments")
  - MLflow experiment tracking with nested runs
  - Business-impact framing (not just accuracy)
  - Responsible hold-out evaluation (no data leakage)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import polars as pl
from loguru import logger
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ingestion.settings import Settings
from ml.features import FEATURE_COLS, LABEL_NAMES, TARGET_COL, build_features, to_numpy

# ── Config ────────────────────────────────────────────────────────────────────

EXPERIMENT_NAME = "football-match-predictor"
MODEL_OUTPUT_DIR = Path("models")
CV_FOLDS = 5
RANDOM_STATE = 42
TEST_SIZE = 0.2

# ── Model registry ────────────────────────────────────────────────────────────


def get_model_candidates() -> dict[str, Pipeline]:
    """
    Return a dict of named sklearn Pipelines to benchmark.
    Each pipeline scales features then applies a classifier.
    """
    return {
        "baseline_majority": Pipeline([
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=1000, C=1.0,
                multi_class="multinomial",
                random_state=RANDOM_STATE,
            )),
        ]),
        "random_forest": Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
        "gradient_boosting": Pipeline([
            ("clf", GradientBoostingClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                random_state=RANDOM_STATE,
            )),
        ]),
        "xgboost": Pipeline([
            ("clf", XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                use_label_encoder=False,
                eval_metric="mlogloss",
                random_state=RANDOM_STATE,
                verbosity=0,
            )),
        ]),
    }


# ── Metrics ───────────────────────────────────────────────────────────────────


@dataclass
class ExperimentResult:
    model_name: str
    cv_accuracy_mean: float
    cv_accuracy_std: float
    cv_f1_macro_mean: float
    test_accuracy: float
    test_f1_macro: float
    test_log_loss: float
    test_roc_auc_ovr: float
    training_time_s: float
    business_value_score: float = field(init=False)

    def __post_init__(self) -> None:
        # Business value: weighted combination of accuracy + calibration
        # In betting / fantasy contexts, log_loss (calibration) matters more than raw accuracy
        self.business_value_score = round(
            0.4 * self.test_accuracy
            + 0.3 * self.test_f1_macro
            + 0.3 * (1 - min(self.test_log_loss, 1.0)),  # lower is better
            4,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "cv_acc": f"{self.cv_accuracy_mean:.3f} ± {self.cv_accuracy_std:.3f}",
            "test_acc": round(self.test_accuracy, 3),
            "test_f1": round(self.test_f1_macro, 3),
            "log_loss": round(self.test_log_loss, 3),
            "auc_ovr": round(self.test_roc_auc_ovr, 3),
            "train_s": round(self.training_time_s, 1),
            "biz_score": self.business_value_score,
        }


# ── Experiment runner ─────────────────────────────────────────────────────────


def run_experiments(settings: Settings | None = None) -> list[ExperimentResult]:
    """
    Main entry point: build features, benchmark all models, log to MLflow.
    Returns sorted list of ExperimentResult (best first).
    """
    settings = settings or Settings()
    MODEL_OUTPUT_DIR.mkdir(exist_ok=True)

    # ── Data preparation ────────────────────────────────────────────────────
    feature_df = build_features(settings)
    X, y = to_numpy(feature_df)

    logger.info(
        f"Dataset: {X.shape[0]} samples | {X.shape[1]} features | "
        f"classes: {dict(zip(*np.unique(y, return_counts=True)))}"
    )

    # Temporal split — crucially, no shuffling to avoid data leakage!
    split_idx = int(len(X) * (1 - TEST_SIZE))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    logger.info(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # ── MLflow setup ────────────────────────────────────────────────────────
    mlflow.set_tracking_uri("mlruns")
    mlflow.set_experiment(EXPERIMENT_NAME)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=False)
    models = get_model_candidates()
    results: list[ExperimentResult] = []

    with mlflow.start_run(run_name="benchmark_sweep") as parent_run:
        mlflow.log_params({
            "n_features": X.shape[1],
            "n_train": len(X_train),
            "n_test": len(X_test),
            "cv_folds": CV_FOLDS,
            "feature_cols": FEATURE_COLS,
        })

        for model_name, pipeline in models.items():
            logger.info(f"\n{'─'*50}\nTraining: {model_name}")

            with mlflow.start_run(run_name=model_name, nested=True):
                # ── Cross-validation ────────────────────────────────────────
                t0 = time.perf_counter()
                cv_scores = cross_validate(
                    pipeline, X_train, y_train,
                    cv=cv,
                    scoring=["accuracy", "f1_macro"],
                    n_jobs=-1,
                )
                cv_time = time.perf_counter() - t0

                # ── Final fit on full train set ─────────────────────────────
                t1 = time.perf_counter()
                pipeline.fit(X_train, y_train)
                train_time = time.perf_counter() - t1

                # ── Test-set evaluation ─────────────────────────────────────
                y_pred = pipeline.predict(X_test)
                y_proba = (
                    pipeline.predict_proba(X_test)
                    if hasattr(pipeline, "predict_proba")
                    else None
                )

                test_acc    = accuracy_score(y_test, y_pred)
                test_f1     = f1_score(y_test, y_pred, average="macro", zero_division=0)
                test_ll     = log_loss(y_test, y_proba) if y_proba is not None else 1.0
                test_auc    = (
                    roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
                    if y_proba is not None else 0.5
                )

                result = ExperimentResult(
                    model_name=model_name,
                    cv_accuracy_mean=cv_scores["test_accuracy"].mean(),
                    cv_accuracy_std=cv_scores["test_accuracy"].std(),
                    cv_f1_macro_mean=cv_scores["test_f1_macro"].mean(),
                    test_accuracy=test_acc,
                    test_f1_macro=test_f1,
                    test_log_loss=test_ll,
                    test_roc_auc_ovr=test_auc,
                    training_time_s=train_time,
                )
                results.append(result)

                # ── Log to MLflow ───────────────────────────────────────────
                mlflow.log_metrics({
                    "cv_accuracy_mean": result.cv_accuracy_mean,
                    "cv_accuracy_std":  result.cv_accuracy_std,
                    "cv_f1_macro_mean": result.cv_f1_macro_mean,
                    "test_accuracy":    test_acc,
                    "test_f1_macro":    test_f1,
                    "test_log_loss":    test_ll,
                    "test_roc_auc_ovr": test_auc,
                    "business_value":   result.business_value_score,
                    "training_time_s":  train_time,
                })

                # Log the model itself
                mlflow.sklearn.log_model(
                    pipeline,
                    artifact_path=model_name,
                    registered_model_name=f"football_{model_name}",
                )

                logger.info(classification_report(
                    y_test, y_pred,
                    target_names=LABEL_NAMES,
                    zero_division=0,
                ))
                logger.info(result.to_dict())

    # ── Rank by business value ───────────────────────────────────────────────
    results.sort(key=lambda r: r.business_value_score, reverse=True)

    logger.info("\n\n" + "═" * 60)
    logger.info("BENCHMARK RESULTS (ranked by business value)")
    logger.info("═" * 60)
    rows = [r.to_dict() for r in results]
    summary = pl.DataFrame(rows)
    logger.info("\n" + str(summary))

    # ── Save best model ──────────────────────────────────────────────────────
    best = results[0]
    best_pipeline = models[best.model_name]
    best_pipeline.fit(X_train, y_train)  # Re-fit on full train

    model_path = MODEL_OUTPUT_DIR / "best_model.joblib"
    joblib.dump(best_pipeline, model_path)
    logger.info(f"\n✅ Best model: {best.model_name} (biz_score={best.business_value_score})")
    logger.info(f"   Saved to: {model_path}")

    # Save feature column list alongside model
    meta_path = MODEL_OUTPUT_DIR / "feature_meta.json"
    import json
    meta_path.write_text(json.dumps({
        "feature_cols": FEATURE_COLS,
        "label_map": {"0": "Home Win", "1": "Draw", "2": "Away Win"},
        "best_model": best.model_name,
        "test_accuracy": best.test_accuracy,
    }, indent=2))

    return results


if __name__ == "__main__":
    results = run_experiments()
