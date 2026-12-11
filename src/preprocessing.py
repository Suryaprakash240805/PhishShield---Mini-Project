"""Phase 3: Data cleaning, label encoding, stratified splitting, and scaling pipeline."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Allow running either as `python src/preprocessing.py` or `python -m src.preprocessing`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BASE_FEATURE_COLUMNS,
    CLEANED_DATASET_PATH,
    LABEL_MAPPING,
    RANDOM_STATE,
    RAW_DATASET_PATH,
    TARGET_COLUMN,
    TEST_DATASET_PATH,
    TEST_SIZE,
    TRAIN_DATASET_PATH,
    URL_COLUMN,
    ensure_directories,
)


def clean_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Select required columns, drop empty/duplicate rows, and encode target labels."""
    selected_cols = [URL_COLUMN] + BASE_FEATURE_COLUMNS + [TARGET_COLUMN]
    df = raw_df[selected_cols].copy()
    initial_rows = len(df)

    # 1. Drop completely empty rows
    df = df.dropna(how="all")
    after_empty = len(df)

    # 2. Drop rows missing the URL or target label (cannot be supervised without these)
    df[URL_COLUMN] = df[URL_COLUMN].astype(str).str.strip()
    df = df[df[URL_COLUMN].ne("") & df[TARGET_COLUMN].notna()].copy()

    # 3. Drop exact duplicate rows first
    df = df.drop_duplicates()
    after_exact_dup = len(df)

    # 4. Deduplicate by URL to prevent the same URL from leaking across train and test.
    #    Prefer keeping the row whose stored length_url matches len(url) when duplicates differ.
    df["_len_match"] = (df["length_url"] == df[URL_COLUMN].str.len()).astype(int)
    df = df.sort_values(by="_len_match", ascending=False, kind="mergesort")
    df = df.drop_duplicates(subset=[URL_COLUMN], keep="first").drop(columns=["_len_match"])
    df = df.sort_index()
    after_url_dup = len(df)

    # 5. Ensure feature columns are numeric; check missing values
    for col in BASE_FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_after_coerce = int(df[BASE_FEATURE_COLUMNS].isna().sum().sum())

    # 6. Encode target labels: legitimate -> 0, phishing -> 1
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip().str.lower()
    unmapped = set(df[TARGET_COLUMN].unique()) - set(LABEL_MAPPING.keys())
    if unmapped:
        raise ValueError(f"Unexpected label values found: {unmapped}")
    df["target"] = df[TARGET_COLUMN].map(LABEL_MAPPING).astype(int)

    print("=== 1. CLEANING SUMMARY ===")
    print(f"Initial rows:                  {initial_rows}")
    print(f"After dropping empty rows:     {after_empty}")
    print(f"After exact deduplication:     {after_exact_dup}")
    print(f"After URL-level deduplication: {after_url_dup}")
    print(f"Missing numeric feature cells: {missing_after_coerce}")
    print("Encoded class counts (0=legitimate, 1=phishing):")
    print(df["target"].value_counts().sort_index())

    return df


def split_and_save(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform a stratified 80/20 train/test split and save cleaned, train, and test CSVs."""
    ensure_directories()
    df.to_csv(CLEANED_DATASET_PATH, index=False)

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["target"],
    )

    train_df.to_csv(TRAIN_DATASET_PATH, index=False)
    test_df.to_csv(TEST_DATASET_PATH, index=False)

    print("\n=== 2. STRATIFIED SPLIT SUMMARY ===")
    print(f"Saved cleaned dataset: {CLEANED_DATASET_PATH} ({len(df)} rows)")
    print(f"Saved train split:     {TRAIN_DATASET_PATH} ({len(train_df)} rows)")
    print(f"Saved test split:      {TEST_DATASET_PATH} ({len(test_df)} rows)")
    print("\nTrain class proportions:")
    print(train_df["target"].value_counts(normalize=True).round(4))
    print("\nTest class proportions:")
    print(test_df["target"].value_counts(normalize=True).round(4))

    return train_df, test_df


def build_feature_preprocessor(scale_features: bool = True) -> Pipeline:
    """Build a leak-free preprocessing pipeline for numeric features.

    - SimpleImputer(strategy='median') handles any unexpected missing feature values.
    - StandardScaler() is included when scale_features=True (needed for Logistic Regression)
      and omitted when scale_features=False (tree-based models are scale-invariant).
    """
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_features:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps=steps)


def verify_scaling_pipeline(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Fit the scaling pipeline strictly on X_train and verify transformed distributions."""
    X_train = train_df[BASE_FEATURE_COLUMNS]
    X_test = test_df[BASE_FEATURE_COLUMNS]

    scaler_pipe = build_feature_preprocessor(scale_features=True)
    X_train_scaled = scaler_pipe.fit_transform(X_train)
    X_test_scaled = scaler_pipe.transform(X_test)

    print("\n=== 3. PIPELINE SCALING CHECK (FIT ON TRAIN ONLY) ===")
    print(f"X_train_scaled shape: {X_train_scaled.shape}")
    print(f"X_test_scaled shape:  {X_test_scaled.shape}")
    train_means = np.round(X_train_scaled.mean(axis=0), 4)
    train_stds = np.round(X_train_scaled.std(axis=0), 4)
    summary = pd.DataFrame(
        {
            "feature": BASE_FEATURE_COLUMNS,
            "train_scaled_mean": train_means,
            "train_scaled_std": train_stds,
        }
    )
    print(summary.to_string(index=False))


def main() -> None:
    if not RAW_DATASET_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found at {RAW_DATASET_PATH}")

    raw_df = pd.read_csv(RAW_DATASET_PATH)
    cleaned_df = clean_dataset(raw_df)
    train_df, test_df = split_and_save(cleaned_df)
    verify_scaling_pipeline(train_df, test_df)


if __name__ == "__main__":
    main()
