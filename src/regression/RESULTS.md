# SmartInfluence CatBoost TOTAL_SALES Regression — Results

Production CatBoost regressor predicting influencer `TOTAL_SALES` from 34 SmartInfluence features
(15 raw Instagram/contract metrics + 19 engineered ratios, interactions, and log transforms).
Target is trained on `log1p(TOTAL_SALES)` and inverted with `expm1()` for dollar-scale reporting.

**Dataset:** `Influencer_Classified_with_growth_features.csv` — 10,132 influencers, no missing values,
no zero/negative sales. **Split:** 70% train / 15% validation / 15% test (`random_state=42`).

---

## 1. Model Comparison (Test Set)

| Model | Log RMSE | Dollar RMSE | Dollar MAE | Dollar R² | MAPE (%) | Train Time (s) | Inference (ms) |
|-------|----------|-------------|------------|-----------|----------|----------------|----------------|
| Mean predictor | 1.9833 | $30,827 | $6,309 | -0.0375 | 482.6 | 0.0 | 0.00 |
| Linear regression | 1.6799 | $78,885 | $7,932 | -5.7937 | 434.6 | 0.0 | 0.29 |
| CatBoostRegressor | 1.5083 | $25,495 | $5,312 | 0.2904 | 347.1 | 1.5 | 0.34 |

**Notes:**
- **Log RMSE** is computed on the `log1p(TOTAL_SALES)` target space.
- **Dollar metrics** apply `expm1()` to predictions before comparison.
- **SymmetricGBMRegressor** (from-scratch reimplementation) is not present in this repository;
  comparison is limited to mean baseline, linear regression, and CatBoost.
- Linear regression uses `StandardScaler` + OLS on the log target (required for numerical stability
  with 34 correlated features on mixed scales).
- CatBoost substantially outperforms both baselines, confirming strong non-linear feature interactions
  (especially click-driven signals).

---

## 2. Hyperparameter Selection

Grid search over `depth` ∈ {4, 6, 8}, `learning_rate` ∈ {0.01, 0.03, 0.05},
`l2_leaf_reg` ∈ {1, 3, 5} (27 combinations), each with early stopping (100 rounds) on validation RMSE.

| Parameter | Best Value |
|-----------|------------|
| depth | 6 |
| learning_rate | 0.03 |
| l2_leaf_reg | 3 |
| Validation log-RMSE | 1.493643451300901 |

The winning configuration minimized validation RMSE while keeping tree depth moderate enough
to generalize on the nano/micro-heavy follower distribution.

---

## 3. Interpretability (SHAP)

Global and individual SHAP plots: `artifacts/figures/shap_summary.png`, `shap_waterfall_*.png`.

### Top 5 Features (Plain Language)

**1. REFERRAL_LINK_TOTAL_CLICKS** (mean |SHAP| = 0.2710) — Referral link clicks are the strongest proxy for purchase intent — influencers who drive traffic to brand storefronts tend to convert that attention into measurable sales.
**2. log_clicks** (mean |SHAP| = 0.2582) — The log-transformed click volume captures diminishing returns: each incremental click matters less at very high volumes, but the signal remains the top driver of predicted revenue.
**3. COMMISSION_PERCENTAGE** (mean |SHAP| = 0.1818) — Higher commission rates correlate with stronger sales performance, likely because top performers negotiate better terms or brands incentivize high-converting partners.
**4. CAMPAIGN_OPT_INS** (mean |SHAP| = 0.1812) — Campaign opt-in count reflects how many brand campaigns an influencer has committed to — repeat partnerships signal trust, proven conversion history, and sustained brand relationships that translate into sales.
**5. log_followers** (mean |SHAP| = 0.1011) — Audience scale still matters after log compression — larger reach provides more conversion opportunities, though with diminishing returns.

---

## 4. Error Analysis

### By Follower Tier

| segment   | segment_type   |    rmse |      mae |   mape_pct |   n |
|:----------|:---------------|--------:|---------:|-----------:|----:|
| nano      | follower_tier  |  8886.3 |  1507.23 |    192.654 | 730 |
| micro     | follower_tier  | 23975.3 |  4766.59 |    519.589 | 515 |
| mid       | follower_tier  | 49528.1 | 17348.2  |    467.506 | 222 |
| macro     | follower_tier  | 17518   |  6786.36 |    353.147 |  36 |
| mega      | follower_tier  | 68050.5 | 24906.9  |    170.407 |  17 |

### By Sales Quartile

| segment      | segment_type   |      rmse |       mae |   mape_pct |   n |
|:-------------|:---------------|----------:|----------:|-----------:|----:|
| Q1 (lowest)  | sales_quartile |   945.111 |   329.357 |  1079.2    | 380 |
| Q2           | sales_quartile |   649.23  |   303.05  |   134.73   | 380 |
| Q3           | sales_quartile |  2805.65  |   731.389 |    79.0432 | 380 |
| Q4 (highest) | sales_quartile | 50900.5   | 19883.8   |    95.5036 | 380 |

### Systematic Failure Pattern

The model's dollar RMSE is **$41,156** on macro/mega influencers
(n=53) versus **$16,855** on
nano/micro (n=1245) — a
**2.4×** higher error rate on large accounts.
Q4 (highest-sales) quartile RMSE is **$50,901** with
MAPE **95.5%**, indicating the model compresses
extreme revenue outliers toward the median prediction.

Mega-influencers often show sparse referral-click counts relative to audience size; the global model
learns click-efficiency patterns from the 82% nano/micro majority and underfits high-variance viral
sales spikes at the top of the distribution.

### Proposed Architectural Fix

Two-stage hurdle model: (1) classify whether an influencer will exceed a sales threshold (e.g., top quartile) using a CatBoostClassifier, then (2) regress log1p(TOTAL_SALES) only on predicted positives with a separate regressor tuned on high-sales examples. Alternatively, train per-tier models (nano/micro vs mid/macro/mega) to capture distinct conversion dynamics — mega-influencers have sparse referral-click signals relative to their audience size, causing the single global model to underfit high-variance viral spikes.

---

## 5. Feature Importance: CatBoost vs From-Scratch

CatBoost **PredictionValuesChange** top features:

1. **REFERRAL_LINK_TOTAL_CLICKS** (9.90)
2. **log_clicks** (9.64)
3. **COMMISSION_PERCENTAGE** (9.59)
4. **CAMPAIGN_OPT_INS** (6.02)
5. **virality_score** (4.10)
6. **INSTAGRAM_TOTAL_POSTS** (4.04)
7. **campaign_commitment** (3.89)
8. **reach_efficiency** (3.83)
9. **clicks_per_post** (3.80)
10. **INSTAGRAM_POSTS_IN_LAST_1_YEAR** (3.71)

A from-scratch `SymmetricGBMRegressor` with split-count importance is **not available** in this repo.
When comparing in a full pipeline, expect agreement on top click/reach features (`REFERRAL_LINK_TOTAL_CLICKS`,
`log_clicks`, `reach_efficiency`) but divergence on interaction terms — CatBoost's ordered boosting and
oblivious trees capture conditional effects that split-count heuristics rank lower.

---

## 6. Reproducibility

```bash
# Full end-to-end pipeline from repository root
pip install -r requirements.txt
python run_pipeline.py

# Or run individual regression stages
python -m src.regression.train_catboost --data data/processed/Influencer_Classified_with_growth_features.csv
python -m src.regression.evaluate_catboost
python -m src.regression.interpret_catboost
python -m src.regression.error_analysis
python -m src.regression.generate_results
```

Artifacts: `artifacts/catboost_model.cbm`, `catboost_model.pkl`, `regression_artifacts.pkl`, `baseline_comparison.csv`.
