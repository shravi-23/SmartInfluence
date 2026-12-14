"""Shared utilities for CatBoost TOTAL_SALES regression pipeline."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

# Paths relative to this package / repository root
REGRESSION_DIR = Path(__file__).resolve().parent
ROOT_DIR = REGRESSION_DIR.parents[1]
ARTIFACTS_DIR = REGRESSION_DIR / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

DEFAULT_DATA = (
    ROOT_DIR
    / "data"
    / "processed"
    / "Influencer_Classified_with_growth_features.csv"
)

FEATURE_COLUMNS = [
    "INSTAGRAM_ENGAGEMENT_RATE",
    "Growth Rate",
    "INSTAGRAM_FOLLOWER_COUNT",
    "INSTAGRAM_TOTAL_POSTS",
    "INSTAGRAM_POSTS_LAST_30_DAYS",
    "INSTAGRAM_POSTS_LAST_90_DAYS",
    "INSTAGRAM_POSTS_LAST_180_DAYS",
    "INSTAGRAM_POSTS_IN_LAST_1_YEAR",
    "INSTAGRAM_TOTAL_LIKES",
    "INSTAGRAM_TOTAL_COMMENTS",
    "INSTAGRAM_TOTAL_ENGAGEMENT",
    "COMMISSION_PERCENTAGE",
    "REFERRAL_LINK_TOTAL_CLICKS",
    "CAMPAIGN_OPT_INS",
    "FLAT_FEE_COMMISSION",
    "engagement_per_post",
    "posting_consistency",
    "posting_momentum",
    "likes_per_post",
    "comments_per_post",
    "clicks_per_post",
    "campaign_commitment",
    "virality_score",
    "reach_efficiency",
    "engagement_density",
    "engagement_x_growth",
    "absolute_engagement",
    "follower_x_growth",
    "eng_x_clicks",
    "eng_rate_sq",
    "log_followers",
    "log_engagement",
    "log_likes",
    "log_clicks",
]

LEAKAGE_COLS = [
    "TOTAL_ORDERS",
    "NEW_CUSTOMERS",
    "AVG_ORDER_SIZE",
    "TOTAL_COMMISSION",
    "PERCENTAGE_OF_BRAND_SALES",
]

FOLLOWER_TIER_BOUNDS = [
    ("nano", 0, 10_000),
    ("micro", 10_000, 100_000),
    ("mid", 100_000, 500_000),
    ("macro", 500_000, 1_000_000),
    ("mega", 1_000_000, float("inf")),
]


def ensure_dirs() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    csv_path = Path(path) if path else DEFAULT_DATA
    df = pd.read_csv(csv_path)
    missing_feats = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_feats:
        raise ValueError(f"Missing feature columns: {missing_feats}")
    if df[FEATURE_COLUMNS].isnull().any().any():
        raise ValueError("Feature columns contain missing values.")
    if (df["TOTAL_SALES"] <= 0).any():
        raise ValueError("TOTAL_SALES must be strictly positive.")
    return df


def verify_no_leakage(df: pd.DataFrame) -> pd.DataFrame:
    """Return feature-target correlations; warn if any |r| > 0.95."""
    corrs = {}
    for col in FEATURE_COLUMNS:
        corrs[col] = df[col].corr(df["TOTAL_SALES"])
    high = {k: v for k, v in corrs.items() if abs(v) > 0.95}
    if high:
        import warnings

        warnings.warn(f"High leakage correlation detected: {high}")
    return pd.Series(corrs, name="corr_with_TOTAL_SALES").sort_values(
        key=abs, ascending=False
    )


def prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    X = df[FEATURE_COLUMNS].copy()
    y_raw = df["TOTAL_SALES"].values.astype(np.float64)
    y_log = np.log1p(y_raw)
    return X, y_raw, y_log


def split_data(
    X: pd.DataFrame,
    y_log: np.ndarray,
    y_raw: np.ndarray,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """70% train / 15% val / 15% test via chained splits."""
    idx = np.arange(len(X))
    train_idx, temp_idx = train_test_split(
        idx, test_size=0.30, random_state=random_state
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=random_state
    )
    return {
        "X_train": X.iloc[train_idx].reset_index(drop=True),
        "X_val": X.iloc[val_idx].reset_index(drop=True),
        "X_test": X.iloc[test_idx].reset_index(drop=True),
        "y_train_log": y_log[train_idx],
        "y_val_log": y_log[val_idx],
        "y_test_log": y_log[test_idx],
        "y_train_raw": y_raw[train_idx],
        "y_val_raw": y_raw[val_idx],
        "y_test_raw": y_raw[test_idx],
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
    }


def log_to_dollar(y_log: np.ndarray) -> np.ndarray:
    return np.expm1(y_log)


def compute_metrics(y_true_raw: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    """Metrics on log target and dollar scale (after expm1)."""
    y_pred_raw = log_to_dollar(y_pred_log)
    y_true_raw = np.asarray(y_true_raw, dtype=np.float64)
    y_pred_raw = np.clip(y_pred_raw, 0, None)

    y_true_log = np.log1p(y_true_raw)
    log_rmse_target = float(np.sqrt(mean_squared_error(y_true_log, y_pred_log)))

    dollar_rmse = float(np.sqrt(mean_squared_error(y_true_raw, y_pred_raw)))
    dollar_mae = float(mean_absolute_error(y_true_raw, y_pred_raw))
    dollar_r2 = float(r2_score(y_true_raw, y_pred_raw))

    mask = y_true_raw > 0
    mape = float(
        np.mean(np.abs((y_true_raw[mask] - y_pred_raw[mask]) / y_true_raw[mask])) * 100
    )

    return {
        "log_rmse_on_log_target": log_rmse_target,
        "dollar_rmse": dollar_rmse,
        "dollar_mae": dollar_mae,
        "dollar_r2": dollar_r2,
        "dollar_mape_pct": mape,
    }


def measure_inference_ms(predict_fn, X_sample: pd.DataFrame, n_warmup: int = 5, n_iter: int = 100) -> float:
    """Single-sample inference latency in milliseconds (median)."""
    sample = X_sample.iloc[[0]]
    for _ in range(n_warmup):
        predict_fn(sample)
    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        predict_fn(sample)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def assign_follower_tier(followers: float | np.ndarray) -> str | np.ndarray:
    if np.isscalar(followers):
        for name, lo, hi in FOLLOWER_TIER_BOUNDS:
            if lo <= followers < hi:
                return name
        return "mega"

    tiers = np.empty(len(followers), dtype=object)
    for name, lo, hi in FOLLOWER_TIER_BOUNDS:
        mask = (followers >= lo) & (followers < hi)
        tiers[mask] = name
    return tiers


def assign_sales_quartile(sales: np.ndarray) -> np.ndarray:
    q1, q2, q3 = np.quantile(sales, [0.25, 0.50, 0.75])
    labels = np.empty(len(sales), dtype=object)
    labels[sales <= q1] = "Q1 (lowest)"
    labels[(sales > q1) & (sales <= q2)] = "Q2"
    labels[(sales > q2) & (sales <= q3)] = "Q3"
    labels[sales > q3] = "Q4 (highest)"
    return labels


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path: Path) -> Any:
    with open(path) as f:
        return json.load(f)
