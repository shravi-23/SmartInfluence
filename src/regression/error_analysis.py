#!/usr/bin/env python3
"""Segmented error analysis by follower tier and sales magnitude."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    from .common import ARTIFACTS_DIR, FIGURES_DIR, assign_follower_tier, assign_sales_quartile, ensure_dirs
except ImportError:
    from common import ARTIFACTS_DIR, FIGURES_DIR, assign_follower_tier, assign_sales_quartile, ensure_dirs


def segment_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1e-9, None))) * 100)
    return {"rmse": rmse, "mae": mae, "mape_pct": mape, "n": len(y_true)}


def main() -> None:
    ensure_dirs()
    test_path = ARTIFACTS_DIR / "test_predictions.csv"
    if not test_path.exists():
        raise FileNotFoundError("Run train_catboost.py first.")

    df = pd.read_csv(test_path)
    df["follower_tier"] = assign_follower_tier(df["INSTAGRAM_FOLLOWER_COUNT"].values)
    df["sales_quartile"] = assign_sales_quartile(df["TOTAL_SALES"].values)

    tier_order = ["nano", "micro", "mid", "macro", "mega"]
    quartile_order = ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]

    tier_rows = []
    for tier in tier_order:
        sub = df[df["follower_tier"] == tier]
        if len(sub) == 0:
            continue
        m = segment_metrics(sub["TOTAL_SALES"].values, sub["y_pred_raw"].values)
        tier_rows.append({"segment": tier, "segment_type": "follower_tier", **m})

    quartile_rows = []
    for q in quartile_order:
        sub = df[df["sales_quartile"] == q]
        m = segment_metrics(sub["TOTAL_SALES"].values, sub["y_pred_raw"].values)
        quartile_rows.append({"segment": q, "segment_type": "sales_quartile", **m})

    tier_df = pd.DataFrame(tier_rows)
    quartile_df = pd.DataFrame(quartile_rows)
    tier_df.to_csv(ARTIFACTS_DIR / "error_by_follower_tier.csv", index=False)
    quartile_df.to_csv(ARTIFACTS_DIR / "error_by_sales_quartile.csv", index=False)

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].bar(tier_df["segment"], tier_df["rmse"], color="#4C72B0", alpha=0.85)
    axes[0].set_title("RMSE ($) by Follower Tier")
    axes[0].set_ylabel("RMSE ($)")
    axes[0].tick_params(axis="x", rotation=15)

    axes[1].bar(quartile_df["segment"], quartile_df["rmse"], color="#DD8452", alpha=0.85)
    axes[1].set_title("RMSE ($) by Sales Quartile")
    axes[1].set_ylabel("RMSE ($)")
    axes[1].tick_params(axis="x", rotation=15)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "error_by_segment.png", dpi=150)
    plt.close(fig)

    # Identify failure pattern: compare mega/macro vs nano/micro
    mega_macro = df[df["follower_tier"].isin(["macro", "mega"])]
    nano_micro = df[df["follower_tier"].isin(["nano", "micro"])]
    q4 = df[df["sales_quartile"] == "Q4 (highest)"]

    failure_analysis = {
        "macro_mega_metrics": segment_metrics(
            mega_macro["TOTAL_SALES"].values, mega_macro["y_pred_raw"].values
        ),
        "nano_micro_metrics": segment_metrics(
            nano_micro["TOTAL_SALES"].values, nano_micro["y_pred_raw"].values
        ),
        "q4_highest_sales_metrics": segment_metrics(
            q4["TOTAL_SALES"].values, q4["y_pred_raw"].values
        ),
        "overall_test_metrics": segment_metrics(
            df["TOTAL_SALES"].values, df["y_pred_raw"].values
        ),
        "proposed_fix": (
            "Two-stage hurdle model: (1) classify whether an influencer will exceed "
            "a sales threshold (e.g., top quartile) using a CatBoostClassifier, then "
            "(2) regress log1p(TOTAL_SALES) only on predicted positives with a separate "
            "regressor tuned on high-sales examples. Alternatively, train per-tier "
            "models (nano/micro vs mid/macro/mega) to capture distinct conversion "
            "dynamics — mega-influencers have sparse referral-click signals relative "
            "to their audience size, causing the single global model to underfit "
            "high-variance viral spikes."
        ),
    }

    # Ratio for narrative
    if failure_analysis["nano_micro_metrics"]["rmse"] > 0:
        failure_analysis["macro_mega_rmse_ratio_vs_nano_micro"] = (
            failure_analysis["macro_mega_metrics"]["rmse"]
            / failure_analysis["nano_micro_metrics"]["rmse"]
        )

    with open(ARTIFACTS_DIR / "failure_analysis.json", "w") as f:
        json.dump(failure_analysis, f, indent=2)

    print("=== Error by follower tier ===")
    print(tier_df.to_string(index=False))
    print("\n=== Error by sales quartile ===")
    print(quartile_df.to_string(index=False))
    print(f"\nFailure analysis saved to {ARTIFACTS_DIR / 'failure_analysis.json'}")
    print(f"Figure saved to {FIGURES_DIR / 'error_by_segment.png'}")


if __name__ == "__main__":
    main()
