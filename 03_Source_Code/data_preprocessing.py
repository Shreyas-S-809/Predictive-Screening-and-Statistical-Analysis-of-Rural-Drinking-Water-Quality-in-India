"""Data cleaning, validation, imputation, and feature engineering utilities.

Implements Task 2 (Data Preparation) and Task 5 (Feature Engineering & Selection)
for the JJM Water Source Water Quality dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


SOURCE_TYPE_MAP = {
    "hand pump": "Hand Pump",
    "tube well / borewell": "Tube Well / Borewell",
    "piped water supply (pws)": "Piped Water Supply (PWS)",
    "pws": "Piped Water Supply (PWS)",
    "open well": "Open Well",
    "surface / spring": "Surface / Spring",
}

SEASON_MAP = {
    "pre-monsoon": "Pre-Monsoon",
    "monsoon": "Monsoon",
    "post-monsoon": "Post-Monsoon",
    "winter": "Winter",
}

NUMERIC_MEASUREMENT_COLS = [
    "source_depth_m",
    "ph",
    "tds_mg_l",
    "turbidity_ntu",
    "hardness_mg_l",
    "alkalinity_mg_l",
    "chloride_mg_l",
    "nitrate_mg_l",
    "fluoride_mg_l",
    "iron_mg_l",
    "arsenic_mg_l",
    "residual_chlorine_mg_l",
    "ecoli_mpn_100ml",
]

# Columns strictly excluded from ML features to prevent target leakage or ID memorization
LAB_LEAKAGE_COLUMNS = [
    "nitrate_mg_l",
    "fluoride_mg_l",
    "iron_mg_l",
    "arsenic_mg_l",
    "ecoli_mpn_100ml",
]

IDENTIFIER_COLUMNS = [
    "sample_id",
    "test_date",
    "financial_year",
    "state_lgd_code",
    "block_name",
    "gram_panchayat",
    "village_name",
]

# Rapid field-observable numeric and categorical features safe for screening ML
BASE_FIELD_NUMERIC_FEATURES = [
    "source_depth_m",
    "ph",
    "tds_mg_l",
    "turbidity_ntu",
    "hardness_mg_l",
    "alkalinity_mg_l",
    "chloride_mg_l",
    "residual_chlorine_mg_l",
]

BASE_CATEGORICAL_FEATURES = [
    "state_name",
    "district_name",
    "source_type",
    "sample_location",
    "season",
]

ENGINEERED_NUMERIC_FEATURES = [
    "ph_deviation",
    "tds_hardness_ratio",
    "alkalinity_hardness_ratio",
    "chloride_tds_ratio",
    "log_turbidity",
    "log_tds",
    "chlorine_deficit_flag",
    "is_shallow_source",
    "monsoon_shallow_risk",
    "field_limit_breach_count",
]


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_raw_data(raw_path: Path | None = None) -> pd.DataFrame:
    if raw_path is None:
        raw_path = get_project_root() / "01_Dataset" / "raw_dataset.csv"
    return pd.read_csv(raw_path)


def clean_dataset(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Clean raw JJM dataset: normalize strings/dates, deduplicate, validate bounds, impute."""
    df = df_raw.copy()
    raw_shape = df.shape
    raw_missing_total = int(df.isna().sum().sum())
    raw_missing_by_col = df.isna().sum().to_dict()

    # 1. Strip whitespace & standardize string columns before deduplication
    string_cols = [
        "sample_id", "financial_year", "test_date", "season", "state_name",
        "district_name", "block_name", "gram_panchayat", "village_name",
        "source_type", "sample_location", "contamination_status",
    ]
    for col in string_cols:
        mask = df[col].notna()
        df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()

    df["source_type"] = df["source_type"].str.lower().map(SOURCE_TYPE_MAP).fillna(df["source_type"])
    df["season"] = df["season"].str.lower().map(SEASON_MAP).fillna(df["season"])

    # 2. Identify & remove exact/near duplicates based on unique sample_id
    exact_dup_count = int(df.duplicated().sum())
    sample_id_dup_count = int(df.duplicated(subset=["sample_id"]).sum())
    df = df.drop_duplicates(subset=["sample_id"], keep="first").reset_index(drop=True)

    # 3. Parse mixed date formats into ISO YYYY-MM-DD
    parsed_dates = pd.to_datetime(df["test_date"], format="mixed", dayfirst=True, errors="coerce")
    df["test_date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    # 4. Domain-bound validation: convert physically impossible sensor readings to NaN
    invalid_counts = {
        "ph": int(((df["ph"] <= 0) | (df["ph"] > 14)).sum()),
        "tds_mg_l": int(((df["tds_mg_l"] <= 0) | (df["tds_mg_l"] > 10000)).sum()),
        "turbidity_ntu": int((df["turbidity_ntu"] < 0).sum()),
        "source_depth_m": int((df["source_depth_m"] < 0).sum()),
    }
    df.loc[(df["ph"] <= 0) | (df["ph"] > 14), "ph"] = np.nan
    df.loc[(df["tds_mg_l"] <= 0) | (df["tds_mg_l"] > 10000), "tds_mg_l"] = np.nan
    df.loc[df["turbidity_ntu"] < 0, "turbidity_ntu"] = np.nan
    df.loc[df["source_depth_m"] < 0, "source_depth_m"] = np.nan

    # 5. Impute categorical missing values using mode per source_type
    if df["sample_location"].isna().any():
        loc_modes = df.groupby("source_type")["sample_location"].transform(
            lambda s: s.mode().iloc[0] if not s.mode().empty else "Source"
        )
        df["sample_location"] = df["sample_location"].fillna(loc_modes)

    # 6. Impute numeric missing values using hydrogeological group median (state_name, source_type)
    continuous_cols = [c for c in NUMERIC_MEASUREMENT_COLS if c != "ecoli_mpn_100ml"]
    for col in continuous_cols:
        if df[col].isna().any():
            grp_med = df.groupby(["state_name", "source_type"])[col].transform("median")
            df[col] = df[col].fillna(grp_med).fillna(df[col].median())

    # Round cleanly to realistic measurement precision
    round_2 = ["ph", "turbidity_ntu", "nitrate_mg_l", "fluoride_mg_l", "iron_mg_l", "residual_chlorine_mg_l"]
    round_1 = ["source_depth_m", "tds_mg_l", "hardness_mg_l", "alkalinity_mg_l", "chloride_mg_l"]
    for c in round_2:
        df[c] = df[c].round(2)
    for c in round_1:
        df[c] = df[c].round(1)
    df["arsenic_mg_l"] = df["arsenic_mg_l"].round(4)

    # 7. Enforce clean data types & add numeric binary target helper
    df["state_lgd_code"] = df["state_lgd_code"].astype(int)
    df["ecoli_mpn_100ml"] = df["ecoli_mpn_100ml"].astype(int)
    df["is_contaminated"] = (df["contamination_status"] == "Contaminated").astype(int)

    audit = {
        "raw_shape": raw_shape,
        "clean_shape": df.shape,
        "exact_duplicates": exact_dup_count,
        "sample_id_duplicates_removed": sample_id_dup_count,
        "raw_missing_total": raw_missing_total,
        "raw_missing_by_col": raw_missing_by_col,
        "invalid_values_flagged": invalid_counts,
        "clean_missing_total": int(df.isna().sum().sum()),
    }
    return df, audit


def engineer_features(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Create non-leaky domain-engineered features from rapid field measurements and metadata."""
    df = df_clean.copy()
    df["ph_deviation"] = (df["ph"] - 7.0).abs().round(3)
    df["tds_hardness_ratio"] = (df["tds_mg_l"] / (df["hardness_mg_l"] + 1.0)).round(4)
    df["alkalinity_hardness_ratio"] = (df["alkalinity_mg_l"] / (df["hardness_mg_l"] + 1.0)).round(4)
    df["chloride_tds_ratio"] = (df["chloride_mg_l"] / (df["tds_mg_l"] + 1.0)).round(4)
    df["log_turbidity"] = np.log1p(df["turbidity_ntu"]).round(4)
    df["log_tds"] = np.log1p(df["tds_mg_l"]).round(4)
    df["chlorine_deficit_flag"] = (df["residual_chlorine_mg_l"] < 0.2).astype(int)
    df["is_shallow_source"] = (df["source_depth_m"] <= 25.0).astype(int)
    df["monsoon_shallow_risk"] = (
        (df["season"] == "Monsoon") & (df["source_depth_m"] <= 25.0)
    ).astype(int)
    df["field_limit_breach_count"] = (
        ((df["ph"] < 6.5) | (df["ph"] > 8.5)).astype(int)
        + (df["tds_mg_l"] > 500.0).astype(int)
        + (df["turbidity_ntu"] > 1.0).astype(int)
        + (df["hardness_mg_l"] > 200.0).astype(int)
        + (df["alkalinity_mg_l"] > 200.0).astype(int)
        + (df["chloride_mg_l"] > 250.0).astype(int)
    )
    return df


def compute_bis_wqi(df_clean: pd.DataFrame) -> pd.Series:
    """Compute a normalized Water Quality Index (WQI) for EDA reporting (excluded from ML)."""
    standards = {
        "ph": (7.0, 8.5),
        "tds_mg_l": (0.0, 500.0),
        "turbidity_ntu": (0.0, 5.0),
        "hardness_mg_l": (0.0, 200.0),
        "alkalinity_mg_l": (0.0, 200.0),
        "chloride_mg_l": (0.0, 250.0),
        "nitrate_mg_l": (0.0, 45.0),
        "fluoride_mg_l": (0.0, 1.5),
        "iron_mg_l": (0.0, 1.0),
        "arsenic_mg_l": (0.0, 0.01),
    }
    weights = {
        "ph": 0.08,
        "tds_mg_l": 0.08,
        "turbidity_ntu": 0.10,
        "hardness_mg_l": 0.06,
        "alkalinity_mg_l": 0.05,
        "chloride_mg_l": 0.06,
        "nitrate_mg_l": 0.14,
        "fluoride_mg_l": 0.15,
        "iron_mg_l": 0.10,
        "arsenic_mg_l": 0.18,
    }
    wqi = np.zeros(len(df_clean), dtype=float)
    for col, (ideal, std) in standards.items():
        if col == "ph":
            q_i = np.abs(df_clean[col] - ideal) / (std - ideal) * 100.0
        else:
            q_i = (df_clean[col] - ideal) / std * 100.0
        wqi += weights[col] * np.clip(q_i, 0.0, 300.0)
    return pd.Series(np.round(wqi, 2), index=df_clean.index, name="wqi_score")


def get_ml_feature_lists() -> Tuple[List[str], List[str]]:
    numeric_features = BASE_FIELD_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
    categorical_features = BASE_CATEGORICAL_FEATURES
    return numeric_features, categorical_features


def main() -> None:
    root = get_project_root()
    raw_path = root / "01_Dataset" / "raw_dataset.csv"
    clean_path = root / "01_Dataset" / "cleaned_dataset.csv"

    df_raw = load_raw_data(raw_path)
    df_clean, audit = clean_dataset(df_raw)
    df_clean.to_csv(clean_path, index=False)

    print("=== Data Preparation Summary ===")
    print(f"Raw dataset shape          : {audit['raw_shape']}")
    print(f"Cleaned dataset shape      : {audit['clean_shape']}")
    print(f"Sample ID duplicates fixed : {audit['sample_id_duplicates_removed']}")
    print(f"Invalid sensor values fixed: {audit['invalid_values_flagged']}")
    print(f"Total missing before clean : {audit['raw_missing_total']}")
    print(f"Total missing after clean  : {audit['clean_missing_total']}")
    print(f"Saved cleaned dataset to   : {clean_path}")


if __name__ == "__main__":
    main()
