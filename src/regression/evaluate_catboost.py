#!/usr/bin/env python3
"""Evaluate CatBoost regressor on held-out test set with diagnostic plots."""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from catboost import CatBoostRegressor

try:
    from .common import ARTIFACTS_DIR, FIGURES_DIR, compute_metrics, ensure_dirs, load_json
except ImportError:
    from common import ARTIFACTS_DIR, FIGURES_DIR, compute_metrics, ensure_dirs, load_json


def main() -> None:
    ensure_dirs()
    model_path = ARTIFACTS_DIR / "catboost_model.cbm"
    artifacts_path = ARTIFACTS_DIR / "regression_artifacts.pkl"

    if not model_path.exists() or not artifacts_path.exists():
        raise FileNotFoundError("Run train_catboost.py first.")

    model = CatBoostRegressor()
    model.load_model(str(model_path))

    with open(artifacts_path, "rb") as f:
        bundle = pickle.load(f)

    splits = bundle["splits"]
    y_test_raw = splits["y_test_raw"]
    y_pred_log = model.predict(splits["X_test"])
    y_pred_raw = np.expm1(y_pred_log)
    residuals = y_test_raw - y_pred_raw

    metrics = compute_metrics(y_test_raw, y_pred_log)
    print("=== CatBoost test-set metrics ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    save_metrics = {k: round(v, 4) for k, v in metrics.items()}
    import json

    with open(ARTIFACTS_DIR / "test_metrics.json", "w") as f:
        json.dump(save_metrics, f, indent=2)

    # Predicted vs actual
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test_raw, y_pred_raw, alpha=0.35, s=12, edgecolors="none")
    lim = max(y_test_raw.max(), y_pred_raw.max()) * 1.05
    ax.plot([0, lim], [0, lim], "r--", lw=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual TOTAL_SALES ($)")
    ax.set_ylabel("Predicted TOTAL_SALES ($)")
    ax.set_title("CatBoost: Predicted vs Actual (test set)")
    ax.legend()
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "predicted_vs_actual.png", dpi=150)
    plt.close(fig)

    # Log-scale version for readability
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        np.log1p(y_test_raw),
        np.log1p(y_pred_raw),
        alpha=0.35,
        s=12,
        edgecolors="none",
    )
    log_lim = max(np.log1p(y_test_raw).max(), np.log1p(y_pred_raw).max()) * 1.05
    ax.plot([0, log_lim], [0, log_lim], "r--", lw=1.5)
    ax.set_xlabel("log1p(Actual TOTAL_SALES)")
    ax.set_ylabel("log1p(Predicted TOTAL_SALES)")
    ax.set_title("CatBoost: Predicted vs Actual (log scale, test set)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "predicted_vs_actual_log.png", dpi=150)
    plt.close(fig)

    # Residual plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(y_pred_raw, residuals, alpha=0.35, s=12, edgecolors="none")
    axes[0].axhline(0, color="r", linestyle="--", lw=1)
    axes[0].set_xlabel("Predicted TOTAL_SALES ($)")
    axes[0].set_ylabel("Residual ($)")
    axes[0].set_title("Residuals vs Predicted")

    axes[1].hist(residuals, bins=50, edgecolor="white", alpha=0.85)
    axes[1].axvline(0, color="r", linestyle="--", lw=1)
    axes[1].set_xlabel("Residual ($)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "residual_analysis.png", dpi=150)
    plt.close(fig)

    print(f"Figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
