#!/usr/bin/env python3
"""Train CatBoost regressor for TOTAL_SALES with hyperparameter sweep and baselines."""

from __future__ import annotations

import argparse
import pickle
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .common import (
        ARTIFACTS_DIR,
        FEATURE_COLUMNS,
        RANDOM_STATE,
        compute_metrics,
        ensure_dirs,
        load_dataset,
        measure_inference_ms,
        prepare_xy,
        save_json,
        split_data,
        verify_no_leakage,
    )
except ImportError:
    from common import (
        ARTIFACTS_DIR,
        FEATURE_COLUMNS,
        RANDOM_STATE,
        compute_metrics,
        ensure_dirs,
        load_dataset,
        measure_inference_ms,
        prepare_xy,
        save_json,
        split_data,
        verify_no_leakage,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CatBoost TOTAL_SALES regressor")
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to Influencer_Classified_with_growth_features.csv",
    )
    parser.add_argument(
        "--skip-sweep",
        action="store_true",
        help="Skip hyperparameter sweep and use default params",
    )
    return parser.parse_args()


def run_hyperparameter_sweep(
    train_pool: Pool,
    val_pool: Pool,
) -> tuple[dict, pd.DataFrame]:
    grid = {
        "depth": [4, 6, 8],
        "learning_rate": [0.01, 0.03, 0.05],
        "l2_leaf_reg": [1, 3, 5],
    }
    rows = []
    best_val_rmse = float("inf")
    best_params = None

    for depth, lr, l2 in product(grid["depth"], grid["learning_rate"], grid["l2_leaf_reg"]):
        params = {"depth": depth, "learning_rate": lr, "l2_leaf_reg": l2}
        print(f"\n--- Sweep: depth={depth}, lr={lr}, l2={l2} ---")
        model = CatBoostRegressor(
            iterations=2000,
            loss_function="RMSE",
            eval_metric="RMSE",
            early_stopping_rounds=100,
            random_seed=RANDOM_STATE,
            verbose=0,
            allow_writing_files=False,
            **params,
        )
        t0 = time.perf_counter()
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)
        train_time = time.perf_counter() - t0
        val_rmse = float(model.get_best_score()["validation"]["RMSE"])
        rows.append(
            {
                **params,
                "val_rmse_log": val_rmse,
                "best_iteration": model.get_best_iteration(),
                "train_time_sec": train_time,
            }
        )
        print(f"  val RMSE (log scale): {val_rmse:.4f}, iter={model.get_best_iteration()}")
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_params = params.copy()

    results_df = pd.DataFrame(rows).sort_values("val_rmse_log")
    assert best_params is not None
    best_params["val_rmse_log"] = best_val_rmse
    return best_params, results_df


def train_final_catboost(
    train_pool: Pool,
    val_pool: Pool,
    params: dict,
) -> tuple[CatBoostRegressor, float]:
    model = CatBoostRegressor(
        iterations=2000,
        learning_rate=params["learning_rate"],
        depth=params["depth"],
        l2_leaf_reg=params["l2_leaf_reg"],
        loss_function="RMSE",
        eval_metric="RMSE",
        early_stopping_rounds=100,
        random_seed=RANDOM_STATE,
        verbose=100,
        allow_writing_files=False,
    )
    t0 = time.perf_counter()
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    train_time = time.perf_counter() - t0
    return model, train_time


def train_mean_baseline(y_train_log: np.ndarray) -> dict:
    return {"type": "mean", "value": float(np.mean(y_train_log))}


def predict_mean_baseline(model: dict, X: pd.DataFrame) -> np.ndarray:
    return np.full(len(X), model["value"])


def train_linear_baseline(X_train: pd.DataFrame, y_train_log: np.ndarray) -> Pipeline:
    lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )
    lr.fit(X_train, y_train_log)
    return lr


def main() -> None:
    args = parse_args()
    ensure_dirs()

    df = load_dataset(args.data)
    print(f"Loaded {len(df):,} rows, {len(FEATURE_COLUMNS)} features")

    corrs = verify_no_leakage(df)
    corrs.to_csv(ARTIFACTS_DIR / "leakage_correlations.csv")
    print(f"Max |correlation| with TOTAL_SALES: {corrs.abs().max():.4f}")

    X, y_raw, y_log = prepare_xy(df)
    splits = split_data(X, y_log, y_raw)
    for key in ("X_train", "X_val", "X_test"):
        print(f"  {key}: {len(splits[key]):,} rows")

    train_pool = Pool(splits["X_train"], splits["y_train_log"], feature_names=FEATURE_COLUMNS)
    val_pool = Pool(splits["X_val"], splits["y_val_log"], feature_names=FEATURE_COLUMNS)
    test_pool = Pool(splits["X_test"], splits["y_test_log"], feature_names=FEATURE_COLUMNS)

    # Hyperparameter sweep
    if args.skip_sweep:
        best_params_path = ARTIFACTS_DIR / "best_params.json"
        if best_params_path.exists():
            import json

            with open(best_params_path) as f:
                best_params = json.load(f)
        else:
            best_params = {"depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 3.0}
        sweep_df = pd.DataFrame([best_params])
    else:
        best_params, sweep_df = run_hyperparameter_sweep(train_pool, val_pool)
        sweep_df.to_csv(ARTIFACTS_DIR / "hyperparam_sweep.csv", index=False)
        save_json(best_params, ARTIFACTS_DIR / "best_params.json")
        print(f"\nBest params: {best_params}")

    # Final CatBoost
    catboost_model, catboost_train_time = train_final_catboost(
        train_pool, val_pool, best_params
    )
    catboost_model.save_model(str(ARTIFACTS_DIR / "catboost_model.cbm"))
    with open(ARTIFACTS_DIR / "catboost_model.pkl", "wb") as f:
        pickle.dump(catboost_model, f)

    # Baselines
    mean_model = train_mean_baseline(splits["y_train_log"])
    t0 = time.perf_counter()
    linear_model = train_linear_baseline(splits["X_train"], splits["y_train_log"])
    linear_train_time = time.perf_counter() - t0

    # Evaluate all on TEST set only
    comparison = []
    models_info = [
        (
            "Mean predictor",
            predict_mean_baseline(mean_model, splits["X_test"]),
            0.0,
            lambda x: predict_mean_baseline(mean_model, x),
        ),
        (
            "Linear regression",
            linear_model.predict(splits["X_test"]),
            linear_train_time,
            linear_model.predict,
        ),
        (
            "CatBoostRegressor",
            catboost_model.predict(splits["X_test"]),
            catboost_train_time,
            catboost_model.predict,
        ),
    ]

    for name, y_pred_log, train_time, predict_fn in models_info:
        metrics = compute_metrics(splits["y_test_raw"], y_pred_log)
        latency_ms = measure_inference_ms(predict_fn, splits["X_test"])
        comparison.append(
            {
                "model": name,
                "train_time_sec": round(train_time, 2),
                "inference_latency_ms": round(latency_ms, 3),
                **{k: round(v, 4) for k, v in metrics.items()},
            }
        )

    comparison_df = pd.DataFrame(comparison)
    comparison_df.to_csv(ARTIFACTS_DIR / "baseline_comparison.csv", index=False)
    print("\n=== Test-set comparison ===")
    print(comparison_df.to_string(index=False))

    # Save artifacts for downstream scripts
    artifact_bundle = {
        "splits": splits,
        "feature_columns": FEATURE_COLUMNS,
        "best_params": best_params,
        "mean_model": mean_model,
        "comparison": comparison,
        "test_predictions": {
            "y_test_raw": splits["y_test_raw"],
            "y_test_log": splits["y_test_log"],
            "catboost_pred_log": catboost_model.predict(splits["X_test"]),
            "linear_pred_log": linear_model.predict(splits["X_test"]),
            "mean_pred_log": predict_mean_baseline(mean_model, splits["X_test"]),
        },
        "catboost_feature_importance_pvc": dict(
            zip(
                FEATURE_COLUMNS,
                catboost_model.get_feature_importance(type="PredictionValuesChange"),
            )
        ),
    }

    with open(ARTIFACTS_DIR / "regression_artifacts.pkl", "wb") as f:
        pickle.dump(artifact_bundle, f)

    with open(ARTIFACTS_DIR / "linear_model.pkl", "wb") as f:
        pickle.dump(linear_model, f)

    # Save test frame with metadata for error analysis / SHAP
    test_meta = df.iloc[splits["test_idx"]].copy().reset_index(drop=True)
    test_meta["y_pred_log"] = catboost_model.predict(splits["X_test"])
    test_meta["y_pred_raw"] = np.expm1(test_meta["y_pred_log"])
    test_meta["residual_raw"] = test_meta["TOTAL_SALES"] - test_meta["y_pred_raw"]
    test_meta["abs_error_raw"] = test_meta["residual_raw"].abs()
    test_meta.to_csv(ARTIFACTS_DIR / "test_predictions.csv", index=False)

    print(f"\nArtifacts saved to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
