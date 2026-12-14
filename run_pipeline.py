#!/usr/bin/env python3
"""
SmartInfluence — End-to-End Pipeline Runner
============================================
Executes the complete SmartInfluence workflow from raw/classified data through
feature engineering, CatBoost TOTAL_SALES regression training, evaluation,
SHAP interpretability, segmented error analysis, and RESULTS.md generation.

Usage:
    python run_pipeline.py                 # Full run (with hyperparameter sweep)
    python run_pipeline.py --skip-sweep    # Fast run using saved/default best params
    python run_pipeline.py --with-eda      # Include exploratory data analysis plots
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


def run_step(title: str, cmd: list[str]) -> None:
    print(f"\n{'=' * 72}")
    print(f"[STAGE] {title}")
    print(f"        {' '.join(cmd)}")
    print("=" * 72)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=ROOT_DIR, check=True)
    elapsed = time.perf_counter() - t0
    print(f"[OK] {title} finished in {elapsed:.1f}s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SmartInfluence end-to-end pipeline")
    parser.add_argument(
        "--with-eda",
        action="store_true",
        help="Run exploratory data analysis (src/eda.py) before feature engineering",
    )
    parser.add_argument(
        "--skip-fe",
        action="store_true",
        help="Skip feature engineering and use existing engineered CSV",
    )
    parser.add_argument(
        "--skip-sweep",
        action="store_true",
        help="Skip CatBoost hyperparameter grid search and use best_params.json/defaults",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Optional custom path to engineered feature CSV for regression training",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    py = sys.executable
    t_total = time.perf_counter()

    if args.with_eda:
        run_step("Exploratory Data Analysis", [py, "-m", "src.eda"])

    if not args.skip_fe:
        run_step("Feature Engineering", [py, "-m", "src.feature_engineering"])

    train_cmd = [py, "-m", "src.regression.train_catboost"]
    if args.skip_sweep:
        train_cmd.append("--skip-sweep")
    if args.data:
        train_cmd.extend(["--data", args.data])

    run_step("Model Training & Baseline Comparison", train_cmd)
    run_step("Model Evaluation & Diagnostic Plots", [py, "-m", "src.regression.evaluate_catboost"])
    run_step("SHAP Interpretability Analysis", [py, "-m", "src.regression.interpret_catboost"])
    run_step("Segmented Error & Failure Analysis", [py, "-m", "src.regression.error_analysis"])
    run_step("Results Summary Generation", [py, "-m", "src.regression.generate_results"])

    total_sec = time.perf_counter() - t_total
    print(f"\n{'=' * 72}")
    print(f"[DONE] SmartInfluence end-to-end pipeline completed in {total_sec:.1f}s")
    print("       Summary report: src/regression/RESULTS.md")
    print("=" * 72)


if __name__ == "__main__":
    main()
