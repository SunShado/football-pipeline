"""
ml/evaluate.py
───────────────
Model evaluation with explainability (SHAP) and business impact framing.

Demonstrates:
  - SHAP feature importance (global + local explanations)
  - Calibration analysis (are probabilities reliable?)
  - Business impact translation (what does 1% accuracy improvement mean?)
  - Responsible ML checks (performance parity across seasons)

Usage:
    python -m ml.evaluate
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import shap
from loguru import logger
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
)

from ingestion.settings import Settings
from ml.features import FEATURE_COLS, LABEL_NAMES, build_features, to_numpy

matplotlib.use("Agg")  # Non-interactive backend for CI/servers
OUTPUT_DIR = Path("reports/figures")


def load_best_model():
    path = Path("models/best_model.joblib")
    if not path.exists():
        raise FileNotFoundError(
            "No trained model found. Run: python -m ml.experiment"
        )
    return joblib.load(path)


def run_evaluation(settings: Settings | None = None) -> dict:
    """
    Full evaluation suite: explainability + calibration + business impact.
    Returns a summary dict suitable for a model card or report.
    """
    settings = settings or Settings()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = load_best_model()
    feature_df = build_features(settings)
    X_np, y_np = to_numpy(feature_df)

    # Temporal test split (last 15%)
    split = int(len(X_np) * 0.85)
    X_train, X_test = X_np[:split], X_np[split:]
    y_train, y_test = y_np[:split], y_np[split:]

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    # ── 1. Classification report ──────────────────────────────────────────────
    logger.info("\n" + classification_report(
        y_test, y_pred, target_names=LABEL_NAMES, zero_division=0
    ))
    test_acc = accuracy_score(y_test, y_pred)

    # ── 2. Confusion matrix ───────────────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=LABEL_NAMES).plot(ax=ax, cmap="Blues")
    ax.set_title("Confusion Matrix — Test Set")
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: confusion_matrix.png")

    # ── 3. SHAP feature importance ────────────────────────────────────────────
    # Use the underlying classifier (unwrap pipeline)
    clf = model[-1] if hasattr(model, "__getitem__") else model
    X_test_transformed = model[:-1].transform(X_test) if len(model) > 1 else X_test

    try:
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_test_transformed)

        # Global importance: mean |SHAP| across classes
        if isinstance(shap_values, list):
            mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
        else:
            mean_abs_shap = np.abs(shap_values).mean(axis=0)

        importance_df = pl.DataFrame({
            "feature": FEATURE_COLS,
            "mean_abs_shap": mean_abs_shap.tolist(),
        }).sort("mean_abs_shap", descending=True)

        logger.info("\nTop Feature Importances (SHAP):")
        logger.info(str(importance_df))

        # Plot
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(
            importance_df["feature"].to_list()[::-1],
            importance_df["mean_abs_shap"].to_list()[::-1],
            color="#2ecc71",
        )
        ax.set_xlabel("Mean |SHAP Value|")
        ax.set_title("Feature Importance (SHAP)")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "shap_importance.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved: shap_importance.png")

        shap_summary = importance_df.to_dicts()

    except Exception as e:  # noqa: BLE001
        logger.warning(f"SHAP analysis skipped: {e}")
        shap_summary = []

    # ── 4. Calibration curve ──────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for cls_idx, cls_name in enumerate(LABEL_NAMES):
        frac_pos, mean_pred = calibration_curve(
            (y_test == cls_idx).astype(int),
            y_proba[:, cls_idx],
            n_bins=8,
        )
        brier = brier_score_loss((y_test == cls_idx).astype(int), y_proba[:, cls_idx])
        ax.plot(mean_pred, frac_pos, "s-", label=f"{cls_name} (Brier={brier:.3f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Calibration Curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "calibration.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: calibration.png")

    # ── 5. Business impact translation ───────────────────────────────────────
    baseline_acc = 0.45   # Typical "always predict home win" baseline
    improvement = test_acc - baseline_acc
    matches_per_season = 380  # Premier League

    logger.info("\n── Business Impact ──────────────────────────────────────")
    logger.info(f"  Baseline accuracy (majority class): {baseline_acc:.1%}")
    logger.info(f"  Model accuracy:                     {test_acc:.1%}")
    logger.info(f"  Improvement:                       +{improvement:.1%}")
    logger.info(f"  Extra correct calls per season:    ~{int(improvement * matches_per_season)}")

    # ── 6. Responsible ML: performance by season stage ───────────────────────
    feature_df_test = feature_df[split:]
    parity_results = {}
    for stage in [0, 1, 2]:
        stage_names = {0: "Early", 1: "Mid", 2: "Late"}
        mask = feature_df_test["season_stage"].to_numpy() == stage
        if mask.sum() < 10:
            continue
        stage_acc = accuracy_score(y_test[mask], y_pred[mask])
        parity_results[stage_names[stage]] = round(stage_acc, 3)
        logger.info(f"  {stage_names[stage]}-season accuracy: {stage_acc:.3f} ({mask.sum()} games)")

    parity_range = max(parity_results.values()) - min(parity_results.values()) if parity_results else 0
    if parity_range > 0.1:
        logger.warning(
            f"  ⚠ Performance parity concern: {parity_range:.1%} spread across season stages"
        )

    return {
        "test_accuracy": round(test_acc, 4),
        "baseline_accuracy": baseline_acc,
        "improvement_over_baseline": round(improvement, 4),
        "shap_top_features": shap_summary[:5] if shap_summary else [],
        "parity_by_stage": parity_results,
        "figures": [
            str(OUTPUT_DIR / "confusion_matrix.png"),
            str(OUTPUT_DIR / "shap_importance.png"),
            str(OUTPUT_DIR / "calibration.png"),
        ],
    }


if __name__ == "__main__":
    run_evaluation()
