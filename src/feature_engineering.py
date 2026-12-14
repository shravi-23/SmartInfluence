"""
SmartInfluence — Feature Engineering Export
============================================
Applies the engineered feature pipeline (ratios, quality signals, interactions,
log transforms, influence score, brand/niche aggregates, KMeans clusters,
TF-IDF text features, and quantile transforms) and writes the enriched CSV to:
    data/processed/Influencer_Classified_with_growth_features.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import QuantileTransformer

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_CSV = ROOT_DIR / "data" / "processed" / "Influencer_Classified_with_growth.csv"
DEFAULT_OUTPUT_CSV = ROOT_DIR / "data" / "processed" / "Influencer_Classified_with_growth_features.csv"


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Apply all feature engineering steps to the classified influencer dataframe."""
    df = df.copy()
    original_cols = list(df.columns)

    # Clean text fields
    df["niche"] = df["niche"].fillna("").str.strip().str.lower()
    df["description"] = df["description"].fillna("").str.strip().str.lower()
    df["ACCOUNTNAME"] = df["ACCOUNTNAME"].fillna("").str.strip()

    # 1. Activity ratios
    df["engagement_per_post"] = df["INSTAGRAM_TOTAL_ENGAGEMENT"] / (df["INSTAGRAM_TOTAL_POSTS"] + 1)
    df["posting_consistency"] = df["INSTAGRAM_POSTS_LAST_30_DAYS"] / (df["INSTAGRAM_POSTS_LAST_90_DAYS"] + 1)
    df["posting_momentum"] = df["INSTAGRAM_POSTS_LAST_90_DAYS"] / (df["INSTAGRAM_POSTS_LAST_180_DAYS"] + 1)
    df["likes_per_post"] = df["INSTAGRAM_TOTAL_LIKES"] / (df["INSTAGRAM_TOTAL_POSTS"] + 1)
    df["comments_per_post"] = df["INSTAGRAM_TOTAL_COMMENTS"] / (df["INSTAGRAM_TOTAL_POSTS"] + 1)
    df["clicks_per_post"] = df["REFERRAL_LINK_TOTAL_CLICKS"] / (df["INSTAGRAM_TOTAL_POSTS"] + 1)
    df["campaign_commitment"] = df["CAMPAIGN_OPT_INS"] / (df["INSTAGRAM_TOTAL_POSTS"] + 1)
    print("[+] Activity ratios done (7 features)")

    # 2. Quality signals
    df["virality_score"] = df["INSTAGRAM_TOTAL_COMMENTS"] / (df["INSTAGRAM_TOTAL_LIKES"] + 1)
    df["reach_efficiency"] = df["REFERRAL_LINK_TOTAL_CLICKS"] / (df["INSTAGRAM_FOLLOWER_COUNT"] + 1)
    df["engagement_density"] = df["INSTAGRAM_TOTAL_ENGAGEMENT"] / (df["INSTAGRAM_FOLLOWER_COUNT"] + 1)
    print("[+] Quality signals done (3 features)")

    # 3. Interaction features
    df["engagement_x_growth"] = df["INSTAGRAM_ENGAGEMENT_RATE"] * df["Growth Rate"]
    df["absolute_engagement"] = df["INSTAGRAM_FOLLOWER_COUNT"] * df["INSTAGRAM_ENGAGEMENT_RATE"] / 100
    df["follower_x_growth"] = df["INSTAGRAM_FOLLOWER_COUNT"] * df["Growth Rate"]
    df["eng_x_clicks"] = df["INSTAGRAM_ENGAGEMENT_RATE"] * df["REFERRAL_LINK_TOTAL_CLICKS"]
    df["eng_rate_sq"] = df["INSTAGRAM_ENGAGEMENT_RATE"] ** 2
    print("[+] Interaction features done (5 features)")

    # 4. Log transforms
    df["log_followers"] = np.log1p(df["INSTAGRAM_FOLLOWER_COUNT"])
    df["log_engagement"] = np.log1p(df["INSTAGRAM_TOTAL_ENGAGEMENT"])
    df["log_likes"] = np.log1p(df["INSTAGRAM_TOTAL_LIKES"])
    df["log_clicks"] = np.log1p(df["REFERRAL_LINK_TOTAL_CLICKS"])
    print("[+] Log transforms done (4 features)")

    # 5. PageRank-style influence score
    max_f = df["INSTAGRAM_FOLLOWER_COUNT"].max() or 1
    max_e = df["INSTAGRAM_ENGAGEMENT_RATE"].max() or 1
    max_g = df["Growth Rate"].max() or 1

    df["influence_score"] = (
        0.4 * (df["INSTAGRAM_FOLLOWER_COUNT"] / max_f)
        + 0.4 * (df["INSTAGRAM_ENGAGEMENT_RATE"] / max_e)
        + 0.2 * (df["Growth Rate"] / max_g)
    )
    df["influence_x_clicks"] = df["influence_score"] * df["REFERRAL_LINK_TOTAL_CLICKS"]
    print("[+] Influence score done (2 features)")

    # 6. Brand-level aggregates
    for col in ["INSTAGRAM_ENGAGEMENT_RATE", "REFERRAL_LINK_TOTAL_CLICKS", "Growth Rate"]:
        df[f"brand_mean_{col}"] = df.groupby("ACCOUNTNAME")[col].transform("mean")
        df[f"vs_brand_{col}"] = df[col] / (df[f"brand_mean_{col}"] + 1)
    print("[+] Brand-level aggregates done (6 features)")

    # 7. Niche-level aggregates
    df["niche_freq"] = df["niche"].map(df["niche"].value_counts())
    df["niche_mean_eng"] = df.groupby("niche")["INSTAGRAM_ENGAGEMENT_RATE"].transform("mean")
    df["vs_niche_eng"] = df["INSTAGRAM_ENGAGEMENT_RATE"] / (df["niche_mean_eng"] + 1)
    print("[+] Niche-level aggregates done (3 features)")

    # 8. KMeans cluster features (5 clusters)
    cluster_feats = [
        "INSTAGRAM_ENGAGEMENT_RATE",
        "Growth Rate",
        "INSTAGRAM_FOLLOWER_COUNT",
        "INSTAGRAM_TOTAL_LIKES",
        "REFERRAL_LINK_TOTAL_CLICKS",
    ]
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    df["fresh_cluster"] = kmeans.fit_predict(df[cluster_feats].fillna(0))
    df["cluster_dist"] = kmeans.transform(df[cluster_feats].fillna(0)).min(axis=1)
    print("[+] KMeans cluster features done (2 features)")

    # 9. TF-IDF on niche + description (20 components)
    combined_text = df["niche"] + " " + df["description"]
    tfidf_feat = TfidfVectorizer(max_features=20, stop_words="english")
    tfidf_feat_matrix = tfidf_feat.fit_transform(combined_text).toarray()
    for i in range(20):
        df[f"tfidf_{i}"] = tfidf_feat_matrix[:, i]
    print(f"[+] TF-IDF text features done (20 features: {tfidf_feat.get_feature_names_out().tolist()})")

    # 10. Quantile transforms (skewed continuous columns -> normal distribution)
    skewed_cols = [
        "INSTAGRAM_FOLLOWER_COUNT",
        "INSTAGRAM_TOTAL_LIKES",
        "INSTAGRAM_TOTAL_ENGAGEMENT",
        "REFERRAL_LINK_TOTAL_CLICKS",
    ]
    qt = QuantileTransformer(output_distribution="normal", random_state=42)
    qt_arr = qt.fit_transform(df[skewed_cols].fillna(0))
    qt_cols = [f"qt_{c}" for c in skewed_cols]
    for i, col in enumerate(qt_cols):
        df[col] = qt_arr[:, i]
    print(f"[+] Quantile transforms done (4 features: {qt_cols})")

    new_cols = [c for c in df.columns if c not in original_cols]
    return df, new_cols


def run(input_csv: Path = DEFAULT_INPUT_CSV, output_csv: Path = DEFAULT_OUTPUT_CSV) -> Path:
    print(f"[*] Reading: {input_csv}")
    df = pd.read_csv(input_csv)
    print(f"[+] Loaded {len(df)} rows | {len(df.columns)} original columns")

    enriched_df, new_cols = engineer_features(df)
    print(f"\n[✓] Total new engineered columns: {len(new_cols)}")
    print(f"[✓] Final DataFrame shape: {enriched_df.shape}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    enriched_df.to_csv(output_csv, index=False)
    print(f"\n[✓] Saved enriched CSV to:\n    {output_csv}")
    return output_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SmartInfluence feature engineering")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV, help="Input classified CSV")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV, help="Output features CSV")
    args = parser.parse_args()
    run(args.input, args.output)


if __name__ == "__main__":
    main()
