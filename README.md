# SmartInfluence

**SmartInfluence** is an end-to-end machine learning pipeline for analyzing Instagram influencer performance, engineering behavioral and campaign signals, and predicting influencer-driven brand sales (`TOTAL_SALES`) with CatBoost regression and SHAP interpretability.

---

## Key Highlights

- **End-to-End Reproducible Pipeline**: Single entrypoint (`run_pipeline.py`) orchestrating exploratory data analysis, feature engineering, model training, evaluation, SHAP interpretability, error analysis, and automated report generation.
- **Rich Feature Engineering**: Transforms the 29-column classified influencer dataset into an 85-column feature table (+56 engineered features across activity ratios, quality signals, interactions, log transforms, influence scores, brand/niche aggregates, KMeans clusters, TF-IDF text features, and quantile transforms).
- **Leakage-Free Sales Regression**: Predicts `log1p(TOTAL_SALES)` across 10,132 influencers using 34 leakage-free features (explicitly excluding downstream post-purchase columns `TOTAL_ORDERS`, `NEW_CUSTOMERS`, `AVG_ORDER_SIZE`, `TOTAL_COMMISSION`, and `PERCENTAGE_OF_BRAND_SALES`).
- **Explainable & Diagnosed**: Includes native CatBoost SHAP global/waterfall plots and segmented error analysis across follower tiers (`nano` → `mega`) and sales quartiles (`Q1` → `Q4`).

---

## Repository Structure

```text
SMARTINFLUENCE/
├── README.md
├── requirements.txt
├── run_pipeline.py                                  # End-to-end pipeline runner
├── .gitignore
│
├── data/
│   ├── raw/
│   │   ├── Influencer_identification_metrics_instagram_10k_04_02.csv   # 10,132 rows × 23 cols
│   │   ├── Brand.csv                                                   # ~345,408 rows × 45 cols
│   │   └── unique_brands.csv                                           # ~2,565 rows × 1 col
│   └── processed/
│       ├── Influencer_Classified_with_growth.csv                       # 10,132 rows × 29 cols
│       └── Influencer_Classified_with_growth_features.csv              # 10,132 rows × 85 cols
│
├── src/
│   ├── __init__.py
│   ├── eda.py                                       # Exploratory data analysis & plots
│   ├── feature_engineering.py                       # Generates 56 engineered features
│   └── regression/
│       ├── __init__.py
│       ├── common.py                                # Shared data loading, splits, metrics
│       ├── train_catboost.py                        # Hyperparameter sweep, baselines, CatBoost
│       ├── evaluate_catboost.py                     # Test metrics & diagnostic plots
│       ├── interpret_catboost.py                    # Native CatBoost SHAP global & waterfall plots
│       ├── error_analysis.py                        # Follower-tier & sales-quartile error breakdown
│       ├── generate_results.py                      # Generates src/regression/RESULTS.md
│       ├── RESULTS.md                               # Detailed regression benchmark report
│       └── artifacts/                               # Saved metrics, JSONs, figures (binaries gitignored)
│           └── figures/
│
├── eda/
│   ├── figures/
│   │   ├── brand_eda_visuals/                       # 12 brand-level EDA plots
│   │   └── eda_visualizations/                      # 5 influencer-level EDA plots
│   └── reports/
│       ├── brand_eda_report.pdf
│       └── xgboost_analysis_report.pdf
│
└── docs/
    ├── ML_model_Trials_updated.pdf
    ├── Proof_growth_rate.pdf
    └── Summaries_Research_Papers.pdf
```

---

## Setup

Create or activate a Python 3.10+ environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Quick Start (End-to-End Pipeline)

Run the full pipeline from the repository root:

```bash
# Fast run using saved/default hyperparameters (skip 27-config grid search)
python run_pipeline.py --skip-sweep

# Full run including hyperparameter grid search
python run_pipeline.py

# Include Exploratory Data Analysis plot generation before feature engineering
python run_pipeline.py --with-eda --skip-sweep

# Skip feature engineering and train directly from existing processed features
python run_pipeline.py --skip-fe --skip-sweep
```

### Running Individual Stages

```bash
# 1. Exploratory Data Analysis (writes plots to eda/figures/eda_visualizations/)
python -m src.eda

# 2. Feature Engineering (writes data/processed/Influencer_Classified_with_growth_features.csv)
python -m src.feature_engineering

# 3. Train CatBoost & Baseline Models (Mean, Scaled Linear Regression)
python -m src.regression.train_catboost --skip-sweep

# 4. Evaluate on Held-Out Test Set (predicted vs actual & residual plots)
python -m src.regression.evaluate_catboost

# 5. SHAP Interpretability (global bar chart + exemplar waterfalls)
python -m src.regression.interpret_catboost

# 6. Segmented Error Analysis (by follower tier & sales quartile)
python -m src.regression.error_analysis

# 7. Regenerate src/regression/RESULTS.md
python -m src.regression.generate_results
```

---

## Pipeline Overview

1. **Exploratory Data Analysis (`src/eda.py`)**
   Inspects the raw 10,132-row Instagram influencer dataset (`data/raw/Influencer_identification_metrics_instagram_10k_04_02.csv`), checks duplicates, missing values, invalid values, IQR outliers, correlations, skewness, and generates visualization charts in `eda/figures/eda_visualizations/`.
2. **Feature Engineering (`src/feature_engineering.py`)**
   Reads `data/processed/Influencer_Classified_with_growth.csv` and appends 56 engineered columns:
   - **Activity ratios (7)**: `engagement_per_post`, `posting_consistency`, `posting_momentum`, `likes_per_post`, `comments_per_post`, `clicks_per_post`, `campaign_commitment`
   - **Quality signals (3)**: `virality_score`, `reach_efficiency`, `engagement_density`
   - **Interaction terms (5)**: `engagement_x_growth`, `absolute_engagement`, `follower_x_growth`, `eng_x_clicks`, `eng_rate_sq`
   - **Log transforms (4)**: `log_followers`, `log_engagement`, `log_likes`, `log_clicks`
   - **Influence score (2)**: `influence_score`, `influence_x_clicks`
   - **Brand & niche aggregates (9)**: brand-level and niche-level means and relative ratios
   - **Clustering, NLP & normalization (26)**: 5-cluster KMeans labels/distances (`2`), TF-IDF components on `niche + description` (`20`), and normal QuantileTransformer features (`4`)
3. **CatBoost Sales Regression (`src/regression/`)**
   Splits data 70% train / 15% validation / 15% test (`random_state=42`; 1,520 test rows) and models `log1p(TOTAL_SALES)` from 34 leakage-free features (15 raw metrics + 19 engineered ratios, interactions, and log transforms), inverting predictions via `expm1()` for dollar-scale evaluation.

---

## Results Summary

From [`src/regression/RESULTS.md`](src/regression/RESULTS.md) (CatBoost best tuned parameters: `depth=6`, `learning_rate=0.03`, `l2_leaf_reg=3`):

| Model | Log RMSE | Dollar RMSE | Dollar MAE | Dollar R² | MAPE (%) |
|---|---:|---:|---:|---:|---:|
| Mean predictor | 1.9833 | $30,827 | $6,309 | -0.0375 | 482.6 |
| Linear regression (scaled OLS) | 1.6799 | $78,885 | $7,932 | -5.7937 | 434.6 |
| **CatBoostRegressor** | **1.5083** | **$25,495** | **$5,312** | **0.2904** | **347.1** |

- **Top SHAP Drivers (mean |SHAP|)**: `REFERRAL_LINK_TOTAL_CLICKS` (0.2710), `log_clicks` (0.2582), `COMMISSION_PERCENTAGE` (0.1818), `CAMPAIGN_OPT_INS` (0.1812), and `log_followers` (0.1011).
- **Error Profile**: Dollar RMSE is $16,855 on `nano`/`micro` accounts (`n=1,245`) versus $41,156 on `macro`/`mega` accounts (`n=53`), and $50,901 on the top sales quartile (`Q4`), pointing to a two-stage hurdle or tier-specific model as the natural next improvement.

---

## Documentation & Reports

- Regression Results & Diagnostics: [`src/regression/RESULTS.md`](src/regression/RESULTS.md)
- Brand EDA Report: [`eda/reports/brand_eda_report.pdf`](eda/reports/brand_eda_report.pdf)
- XGBoost Analysis Report: [`eda/reports/xgboost_analysis_report.pdf`](eda/reports/xgboost_analysis_report.pdf)
- ML Model Trials Summary: [`docs/ML_model_Trials_updated.pdf`](docs/ML_model_Trials_updated.pdf)
- Growth Rate Proof: [`docs/Proof_growth_rate.pdf`](docs/Proof_growth_rate.pdf)
- Research Paper Summaries: [`docs/Summaries_Research_Papers.pdf`](docs/Summaries_Research_Papers.pdf)
