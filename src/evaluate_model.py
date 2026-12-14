"""Phase 6: Evaluate tuned baseline and extended models on the held-out test split."""

import json
from pathlib import Path
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIGURES_DIR, MODELS_DIR, TEST_DATASET_PATH, URL_COLUMN, ensure_directories
from src.feature_extraction import EXTENDED_FEATURE_ORDER, FEATURE_ORDER, extract_features_dataframe


def evaluate_suite(
    models: dict[str, object],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    suite_name: str,
) -> tuple[list[dict[str, object]], dict[str, dict[str, object]]]:
    """Compute test metrics, confusion matrices, and ROC curves for a model suite."""
    records: list[dict[str, object]] = []
    details: dict[str, dict[str, object]] = {}

    for model_name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        record = {
            "feature_set": suite_name,
            "model": model_name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }
        records.append(record)

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        details[model_name] = {
            "y_prob": y_prob,
            "cm": cm,
            "fpr": fpr,
            "tpr": tpr,
            "roc_auc": record["roc_auc"],
        }

    return records, details


def compute_threshold_table(y_test: pd.Series, y_prob: np.ndarray) -> pd.DataFrame:
    """Evaluate precision, recall, F1, FP, and FN across decision thresholds."""
    thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]
    rows = []
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        rows.append(
            {
                "threshold": thr,
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "fp": int(fp),
                "fn": int(fn),
            }
        )
    return pd.DataFrame(rows)


def save_plots(
    summary_df: pd.DataFrame,
    base_details: dict[str, dict[str, object]],
    ext_details: dict[str, dict[str, object]],
    threshold_df: pd.DataFrame,
    top_model_label: str,
) -> None:
    """Save comparison bar charts, ROC curves, confusion matrices, and threshold curves."""
    sns.set_theme(style="whitegrid", font_scale=1.15)

    # 1. Grouped metric comparison chart (baseline vs extended)
    base_n = len(FEATURE_ORDER)
    ext_n = len(EXTENDED_FEATURE_ORDER)
    base_suite = f"baseline_{base_n}"
    ext_suite = f"extended_{ext_n}"

    melted = summary_df.melt(
        id_vars=["feature_set", "model"],
        value_vars=["accuracy", "precision", "recall", "f1", "roc_auc"],
        var_name="metric",
        value_name="score",
    )
    g = sns.catplot(
        data=melted,
        x="model",
        y="score",
        hue="metric",
        col="feature_set",
        kind="bar",
        height=5,
        aspect=1.25,
    )
    g.set_axis_labels("Model", "Score")
    g.set(ylim=(0.5, 1.0))
    for ax in g.axes.flat:
        ax.tick_params(axis="x", rotation=15)
    g.fig.suptitle(f"Held-Out Test Performance: Baseline ({base_n}) vs Extended ({ext_n})", y=1.03)
    g.savefig(FIGURES_DIR / "model_comparison_metrics.png", dpi=220, bbox_inches="tight")
    plt.close(g.fig)

    # 2. ROC Curves comparison (side-by-side)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (title, details) in zip(
        axes,
        [(f"Baseline ({base_n} features)", base_details), (f"Extended ({ext_n} features)", ext_details)],
    ):
        for model_name, d in details.items():
            ax.plot(d["fpr"], d["tpr"], lw=2, label=f"{model_name} (AUC={d['roc_auc']:.4f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Guess (0.50)")
        ax.set_title(f"ROC Curves — {title}")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate (Recall)")
        ax.legend(loc="lower right", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curves_comparison.png", dpi=220)
    plt.close(fig)

    # 3. Confusion matrices (one 2x2 grid per feature set)
    for suite_name, details in [(base_suite, base_details), (ext_suite, ext_details)]:
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        for ax, (model_name, d) in zip(axes.flat, details.items()):
            disp = ConfusionMatrixDisplay(
                confusion_matrix=d["cm"],
                display_labels=["Legitimate (0)", "Phishing (1)"],
            )
            disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d", text_kw={"fontsize": 13, "fontweight": "bold"})
            ax.set_title(model_name, fontsize=13)
            ax.grid(False)
        fig.suptitle(f"Confusion Matrices on Held-Out Test Set ({suite_name})", fontsize=15)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"confusion_matrices_{suite_name}.png", dpi=220)
        plt.close(fig)

    # 4. Threshold trade-off plot for top extended model
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(threshold_df["threshold"], threshold_df["recall"], marker="o", label="Phishing Recall")
    ax.plot(threshold_df["threshold"], threshold_df["precision"], marker="s", label="Phishing Precision")
    ax.plot(threshold_df["threshold"], threshold_df["f1"], marker="^", label="F1-Score")
    ax.axvline(0.50, color="gray", linestyle="--", label="Default Threshold (0.50)")
    ax.set_title(f"Threshold Trade-off ({top_model_label})")
    ax.set_xlabel("Decision Threshold (Phishing Probability)")
    ax.set_ylabel("Score")
    ax.set_ylim(0.5, 1.0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "threshold_tradeoff.png", dpi=220)
    plt.close(fig)


def main() -> None:
    candidates_dir = MODELS_DIR / "candidates"
    base_path = candidates_dir / "tuned_baseline_models.joblib"
    ext_path = candidates_dir / "tuned_extended_models.joblib"

    if not TEST_DATASET_PATH.exists():
        raise FileNotFoundError(f"Test split not found at {TEST_DATASET_PATH}")
    if not base_path.exists() or not ext_path.exists():
        raise FileNotFoundError("Candidate models not found. Run `python src/train_model.py` first.")

    ensure_directories()

    test_df = pd.read_csv(TEST_DATASET_PATH)
    y_test = test_df["target"]
    X_test_base = extract_features_dataframe(test_df[URL_COLUMN], extended=False)
    X_test_ext = extract_features_dataframe(test_df[URL_COLUMN], extended=True)

    base_models = joblib.load(base_path)
    ext_models = joblib.load(ext_path)

    base_suite = f"baseline_{len(FEATURE_ORDER)}"
    ext_suite = f"extended_{len(EXTENDED_FEATURE_ORDER)}"

    base_records, base_details = evaluate_suite(base_models, X_test_base, y_test, base_suite)
    ext_records, ext_details = evaluate_suite(ext_models, X_test_ext, y_test, ext_suite)

    all_records = base_records + ext_records
    summary_df = pd.DataFrame(all_records)

    print("=== 1. HELD-OUT TEST SET COMPARISON (2,286 URLs, threshold = 0.50) ===")
    print(summary_df.to_string(index=False))

    # Select winning model from 5-fold CV (models/candidates/cv_results.json) to avoid test-set selection bias
    cv_path = candidates_dir / "cv_results.json"
    if cv_path.exists():
        with open(cv_path, "r", encoding="utf-8") as f:
            cv_rows = json.load(f).get("results", [])
        best_cv = max(cv_rows, key=lambda r: (float(r["tuned_val_auc"]), -float(r["tuned_gap"])))
        top_suite = str(best_cv["feature_set"])
        top_model_name = str(best_cv["model"])
        best_row = summary_df[
            (summary_df["feature_set"] == top_suite) & (summary_df["model"] == top_model_name)
        ].iloc[0]
    else:
        best_row = summary_df.sort_values(
            by=["roc_auc", "f1", "recall"],
            ascending=False,
        ).iloc[0]
        top_suite = str(best_row["feature_set"])
        top_model_name = str(best_row["model"])

    top_details = ext_details if top_suite == ext_suite else base_details
    top_y_prob = top_details[top_model_name]["y_prob"]

    threshold_df = compute_threshold_table(y_test, top_y_prob)
    print(f"\n=== 2. THRESHOLD TRADE-OFF FOR SELECTED MODEL ({top_suite} | {top_model_name}) ===")
    print(threshold_df.to_string(index=False))

    stale_cm15 = FIGURES_DIR / "confusion_matrices_extended_15.png"
    if stale_cm15.exists() and ext_suite != "extended_15":
        stale_cm15.unlink()

    save_plots(
        summary_df=summary_df,
        base_details=base_details,
        ext_details=ext_details,
        threshold_df=threshold_df,
        top_model_label=f"{top_suite} - {top_model_name}",
    )

    output_payload = {
        "test_rows": int(len(test_df)),
        "models": all_records,
        "top_model_by_roc_auc": {
            "feature_set": top_suite,
            "model": top_model_name,
            "roc_auc": float(best_row["roc_auc"]),
            "f1": float(best_row["f1"]),
            "recall": float(best_row["recall"]),
        },
        "threshold_tradeoff": threshold_df.to_dict(orient="records"),
    }
    with open(candidates_dir / "test_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print(f"\nSaved test evaluation JSON to: {candidates_dir / 'test_evaluation.json'}")
    print(f"Saved evaluation figures to:   {FIGURES_DIR}")


if __name__ == "__main__":
    main()
