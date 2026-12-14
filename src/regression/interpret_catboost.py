#!/usr/bin/env python3
"""SHAP interpretability for CatBoost TOTAL_SALES model (native CatBoost SHAP)."""

from __future__ import annotations

import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

try:
    from .common import ARTIFACTS_DIR, FEATURE_COLUMNS, FIGURES_DIR, ensure_dirs
except ImportError:
    from common import ARTIFACTS_DIR, FEATURE_COLUMNS, FIGURES_DIR, ensure_dirs


def plot_shap_summary(shap_values: np.ndarray, feature_names: list[str], out_path) -> None:
    """Mean |SHAP| bar chart (global importance)."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:20]
    names = [feature_names[i] for i in order]
    values = mean_abs[order]

    fig, ax = plt.subplots(figsize=(9, 7))
    y_pos = np.arange(len(names))
    ax.barh(y_pos, values[::-1], color="#4C72B0")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names[::-1])
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Global Feature Impact (CatBoost native SHAP)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_waterfall(
    shap_row: np.ndarray,
    base_value: float,
    feature_names: list[str],
    title: str,
    out_path,
    top_n: int = 12,
) -> None:
    """Simple waterfall-style contribution plot for one prediction."""
    # shap_row includes bias as last element in CatBoost ShapValues
    contributions = shap_row[:-1]
    bias = shap_row[-1]
    order = np.argsort(np.abs(contributions))[::-1][:top_n]
    names = [feature_names[i] for i in order]
    vals = contributions[order]

    cum = bias
    fig, ax = plt.subplots(figsize=(9, 6))
    for i, (name, val) in enumerate(zip(names, vals)):
        color = "#2ca02c" if val >= 0 else "#d62728"
        ax.barh(i, val, left=cum if val >= 0 else cum + val, height=0.6, color=color)
        cum += val
    ax.axvline(bias, color="gray", linestyle=":", label=f"Base = {bias:.3f}")
    ax.axvline(cum, color="black", linestyle="--", label=f"Output = {cum:.3f}")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("log1p(TOTAL_SALES) contribution")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def interpret_top_features(shap_values: np.ndarray, feature_names: list[str], top_n: int = 5) -> list[dict]:
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:top_n]
    interpretations = {
        "REFERRAL_LINK_TOTAL_CLICKS": (
            "Referral link clicks are the strongest proxy for purchase intent — "
            "influencers who drive traffic to brand storefronts tend to convert "
            "that attention into measurable sales."
        ),
        "log_clicks": (
            "The log-transformed click volume captures diminishing returns: "
            "each incremental click matters less at very high volumes, but the "
            "signal remains the top driver of predicted revenue."
        ),
        "reach_efficiency": (
            "Clicks per follower measures conversion efficiency rather than raw "
            "audience size — a smaller account that converts well can outperform "
            "a mega-influencer with passive followers."
        ),
        "eng_x_clicks": (
            "The interaction between engagement rate and clicks amplifies accounts "
            "that both captivate their audience and drive them to act."
        ),
        "clicks_per_post": (
            "Per-post click rate reflects content quality and call-to-action "
            "effectiveness, helping brands identify influencers whose individual "
            "posts reliably drive traffic."
        ),
        "log_followers": (
            "Audience scale still matters after log compression — larger reach "
            "provides more conversion opportunities, though with diminishing returns."
        ),
        "INSTAGRAM_FOLLOWER_COUNT": (
            "Raw follower count contributes to sales potential but is less "
            "informative than efficiency metrics like clicks per follower."
        ),
        "COMMISSION_PERCENTAGE": (
            "Higher commission rates correlate with stronger sales performance, "
            "likely because top performers negotiate better terms or brands "
            "incentivize high-converting partners."
        ),
        "CAMPAIGN_OPT_INS": (
            "Campaign opt-in count reflects how many brand campaigns an influencer "
            "has committed to — repeat partnerships signal trust, proven conversion "
            "history, and sustained brand relationships that translate into sales."
        ),
        "FLAT_FEE_COMMISSION": (
            "Flat-fee contract size signals brand investment level — larger "
            "flat fees often accompany high-priority campaign partnerships."
        ),
        "engagement_density": (
            "Engagement relative to follower count indicates an active, loyal "
            "audience more likely to purchase recommended products."
        ),
    }
    results = []
    for idx in order:
        name = feature_names[idx]
        results.append(
            {
                "feature": name,
                "mean_abs_shap": float(mean_abs[idx]),
                "interpretation": interpretations.get(
                    name,
                    f"{name} contributes meaningfully to sales predictions based on "
                    "its SHAP magnitude across the test set.",
                ),
            }
        )
    return results


def main() -> None:
    ensure_dirs()
    model_path = ARTIFACTS_DIR / "catboost_model.cbm"
    artifacts_path = ARTIFACTS_DIR / "regression_artifacts.pkl"

    if not model_path.exists():
        raise FileNotFoundError("Run train_catboost.py first.")

    model = CatBoostRegressor()
    model.load_model(str(model_path))

    with open(artifacts_path, "rb") as f:
        bundle = pickle.load(f)

    splits = bundle["splits"]
    test_pool = Pool(splits["X_test"], feature_names=FEATURE_COLUMNS)

    shap_matrix = model.get_feature_importance(test_pool, type="ShapValues")
    # Shape: (n_samples, n_features + 1) — last col is expected value bias
    shap_values = shap_matrix[:, :-1]
    bias = shap_matrix[:, -1]

    plot_shap_summary(shap_values, FEATURE_COLUMNS, FIGURES_DIR / "shap_summary.png")

    # Pick exemplar influencers
    y_true_raw = splits["y_test_raw"]
    y_pred_log = model.predict(splits["X_test"])
    y_pred_raw = np.expm1(y_pred_log)
    abs_err = np.abs(y_true_raw - y_pred_raw)

    high_pred_idx = int(np.argmax(y_pred_raw))
    low_pred_idx = int(np.argmin(y_pred_raw))
    worst_idx = int(np.argmax(abs_err))

    cases = [
        (high_pred_idx, "high_predicted_sales"),
        (low_pred_idx, "low_predicted_sales"),
        (worst_idx, "largest_absolute_error"),
    ]

    case_records = []
    test_meta = pd.read_csv(ARTIFACTS_DIR / "test_predictions.csv")

    for idx, label in cases:
        row = test_meta.iloc[idx]
        plot_waterfall(
            shap_matrix[idx],
            float(bias[idx]),
            FEATURE_COLUMNS,
            title=(
                f"{label.replace('_', ' ').title()} — "
                f"actual=${row['TOTAL_SALES']:,.0f}, pred=${row['y_pred_raw']:,.0f}"
            ),
            out_path=FIGURES_DIR / f"shap_waterfall_{label}.png",
        )
        case_records.append(
            {
                "case": label,
                "index": idx,
                "actual_sales": float(row["TOTAL_SALES"]),
                "predicted_sales": float(row["y_pred_raw"]),
                "abs_error": float(row["abs_error_raw"]),
                "account": str(row.get("ACCOUNTNAME", "N/A")),
            }
        )

    top_features = interpret_top_features(shap_values, FEATURE_COLUMNS)
    import json

    with open(ARTIFACTS_DIR / "shap_interpretation.json", "w") as f:
        json.dump({"top_features": top_features, "exemplar_cases": case_records}, f, indent=2)

    print("=== Top 5 SHAP features ===")
    for item in top_features:
        print(f"\n{item['feature']} (mean |SHAP| = {item['mean_abs_shap']:.4f})")
        print(f"  {item['interpretation']}")

    print(f"\nSHAP figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
