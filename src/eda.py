"""Phase 2: Load, verify feature definitions, and explore the raw dataset."""

from pathlib import Path
from urllib.parse import urlparse
import ipaddress
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Allow running either as `python src/eda.py` or `python -m src.eda`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BASE_FEATURE_COLUMNS,
    FIGURES_DIR,
    LABEL_MAPPING,
    RAW_DATASET_PATH,
    TARGET_COLUMN,
    URL_COLUMN,
    ensure_directories,
)


def extract_naive_features(url: str) -> dict[str, int]:
    """Recompute the 9 baseline lexical features from a raw URL string.

    This initial implementation uses standard Python parsing so we can compare
    our definitions against the values stored in the CSV.
    """
    text = "" if pd.isna(url) else str(url).strip()
    parsed = urlparse(text if "://" in text else f"http://{text}")
    hostname = parsed.hostname or ""

    is_ip = 0
    if hostname:
        try:
            ipaddress.ip_address(hostname)
            is_ip = 1
        except ValueError:
            is_ip = 0

    return {
        "length_url": len(text),
        "length_hostname": len(hostname),
        "ip": is_ip,
        "nb_dots": text.count("."),
        "nb_hyphens": text.count("-"),
        "nb_at": text.count("@"),
        "nb_qm": text.count("?"),
        "nb_and": text.count("&"),
        "nb_or": text.count("|"),
    }


def inspect_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Print structural checks and return the selected-column subset."""
    selected_cols = [URL_COLUMN] + BASE_FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_expected = [c for c in selected_cols if c not in raw_df.columns]
    if missing_expected:
        raise ValueError(f"Missing expected columns: {missing_expected}")

    df = raw_df[selected_cols].copy()

    print("=== 1. DATASET OVERVIEW ===")
    print(f"Full CSV shape: {raw_df.shape}")
    print(f"Selected subset shape: {df.shape}")
    print("\nColumn data types:")
    print(df.dtypes)
    print("\nFirst 5 rows:")
    print(df.head().to_string())

    print("\n=== 2. DATA QUALITY CHECKS ===")
    print(f"Completely empty rows (all NaN): {df.isna().all(axis=1).sum()}")
    print("Missing values per column:")
    print(df.isna().sum())
    print(f"\nExact duplicate rows (full 89 cols): {raw_df.duplicated().sum()}")
    print(f"Exact duplicate rows (selected cols): {df.duplicated().sum()}")
    print(f"Duplicate URLs: {df[URL_COLUMN].duplicated().sum()}")

    print("\n=== 3. TARGET LABEL DISTRIBUTION ===")
    print(df[TARGET_COLUMN].value_counts(dropna=False))
    return df


def verify_feature_definitions(df: pd.DataFrame) -> None:
    """Compare CSV feature values against extract_naive_features(url)."""
    print("\n=== 4. FEATURE DEFINITION VERIFICATION ===")
    recomputed = pd.DataFrame(
        [extract_naive_features(u) for u in df[URL_COLUMN]],
        index=df.index,
    )

    for col in BASE_FEATURE_COLUMNS:
        csv_vals = df[col]
        comp_vals = recomputed[col]
        matches = (csv_vals == comp_vals).sum()
        mismatches = len(df) - matches
        print(f"{col:<18} | matches: {matches:>5} | mismatches: {mismatches:>5}")
        if mismatches > 0:
            diff_mask = csv_vals != comp_vals
            sample = pd.DataFrame(
                {
                    "url": df.loc[diff_mask, URL_COLUMN],
                    "csv_val": csv_vals.loc[diff_mask],
                    "computed_val": comp_vals.loc[diff_mask],
                }
            ).head(5)
            print("  Sample mismatches:")
            for _, row in sample.iterrows():
                print(
                    f"    csv={row['csv_val']} vs computed={row['computed_val']} | {row['url']}"
                )


def run_eda(df: pd.DataFrame) -> None:
    """Print grouped statistics and save EDA plots to reports/figures/."""
    ensure_directories()

    print("\n=== 5. FEATURE SUMMARY BY CLASS (MEAN & MEDIAN) ===")
    grouped_mean = df.groupby(TARGET_COLUMN)[BASE_FEATURE_COLUMNS].mean().round(3)
    grouped_median = df.groupby(TARGET_COLUMN)[BASE_FEATURE_COLUMNS].median().round(3)
    print("\nMean per class:")
    print(grouped_mean.to_string())
    print("\nMedian per class:")
    print(grouped_median.to_string())

    plot_df = df.copy()
    plot_df["target_binary"] = plot_df[TARGET_COLUMN].map(LABEL_MAPPING)

    corr_cols = BASE_FEATURE_COLUMNS + ["target_binary"]
    corr_matrix = plot_df[corr_cols].corr()
    print("\n=== 6. CORRELATION WITH TARGET (target_binary: 1=phishing) ===")
    print(corr_matrix["target_binary"].drop("target_binary").sort_values(ascending=False).round(4))

    sns.set_theme(style="whitegrid")

    # Plot 1: Class distribution bar chart
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = plot_df[TARGET_COLUMN].value_counts()
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=["#2e7d32", "#c62828"], legend=False, ax=ax)
    ax.set_title("Class Distribution in Dataset")
    ax.set_xlabel("Class (status)")
    ax.set_ylabel("Number of URLs")
    for idx, val in enumerate(counts.values):
        ax.text(idx, val + 50, str(val), ha="center", va="bottom", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    # Plot 2: Feature distributions per class (box plots in a 3x3 grid)
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    for ax, col in zip(axes.flat, BASE_FEATURE_COLUMNS):
        sns.boxplot(
            data=plot_df,
            x=TARGET_COLUMN,
            y=col,
            hue=TARGET_COLUMN,
            palette={"legitimate": "#2e7d32", "phishing": "#c62828"},
            legend=False,
            ax=ax,
        )
        ax.set_title(f"{col} by Class")
        ax.set_xlabel("")
    fig.suptitle("Lexical Feature Distributions: Legitimate vs Phishing", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Correlation heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        ax=ax,
    )
    ax.set_title("Feature and Target Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved EDA figures to: {FIGURES_DIR}")


def main() -> None:
    if not RAW_DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {RAW_DATASET_PATH}")

    raw_df = pd.read_csv(RAW_DATASET_PATH)
    df = inspect_dataset(raw_df)
    verify_feature_definitions(df)
    run_eda(df)


if __name__ == "__main__":
    main()
