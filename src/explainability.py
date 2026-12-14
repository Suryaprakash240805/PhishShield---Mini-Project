"""Phase 9: SHAP explainability (global importance + per-URL plain-English reasons)."""
"""Phase 9: SHAP explainability (global importance + per-URL plain-English reasons)."""

from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    FIGURES_DIR,
    RANDOM_STATE,
    TEST_DATASET_PATH,
    TRAIN_DATASET_PATH,
    URL_COLUMN,
    ensure_directories,
)
from src.feature_extraction import FEATURE_ORDER, extract_features_dataframe
from src.predict import load_artifacts, predict_url


def _transform_before_classifier(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Apply all pipeline preprocessing steps before the final classifier."""
    if len(pipeline.steps) <= 1:
        return X.to_numpy(dtype=float)
    preprocessor = Pipeline(steps=pipeline.steps[:-1])
    return np.asarray(preprocessor.transform(X), dtype=float)


def build_shap_explainer(
    pipeline: Pipeline,
    background_X: pd.DataFrame | None = None,
) -> tuple[Any, str]:
    """Select the appropriate SHAP explainer based on the pipeline's final estimator."""
    classifier = pipeline.named_steps["classifier"]
    if isinstance(classifier, LogisticRegression):
        if background_X is None:
            raise ValueError("LinearExplainer requires background_X.")
        bg_transformed = _transform_before_classifier(pipeline, background_X)
        return shap.LinearExplainer(classifier, bg_transformed), "LinearExplainer"

    if classifier.__class__.__name__.startswith("XGB"):
        if background_X is None and TRAIN_DATASET_PATH.exists():
            train_df = pd.read_csv(TRAIN_DATASET_PATH)
            sample_df = train_df.sample(n=min(100, len(train_df)), random_state=RANDOM_STATE)
            n_feats = getattr(classifier, "n_features_in_", len(FEATURE_ORDER))
            background_X = extract_features_dataframe(
                sample_df[URL_COLUMN],
                extended=(n_feats > len(FEATURE_ORDER)),
            )
        if background_X is not None:
            bg_transformed = _transform_before_classifier(pipeline, background_X)
            return (
                shap.TreeExplainer(classifier, data=bg_transformed, model_output="probability"),
                "TreeExplainer",
            )

    return shap.TreeExplainer(classifier), "TreeExplainer"


def extract_positive_shap(
    raw_shap_values: Any,
    expected_value: Any,
) -> tuple[np.ndarray, float]:
    """Normalize SHAP output shapes across SHAP versions for binary class=1 (phishing)."""
    if isinstance(raw_shap_values, list):
        # Older SHAP versions return [class_0_array, class_1_array]
        arr = np.asarray(raw_shap_values[1], dtype=float)
    else:
        arr = np.asarray(raw_shap_values, dtype=float)
        if arr.ndim == 3 and arr.shape[-1] >= 2:
            # Newer SHAP versions (e.g. 0.45+) return (n_samples, n_features, n_classes)
            arr = arr[:, :, 1]
        elif arr.ndim == 1:
            arr = arr.reshape(1, -1)

    ev_arr = np.asarray(expected_value, dtype=float).ravel()
    base_val = float(ev_arr[1] if ev_arr.size >= 2 else ev_arr[0])
    return arr, base_val


def format_feature_reason(feature_name: str, feature_val: int, shap_val: float) -> str:
    """Turn one feature's value and SHAP contribution into a plain-English sentence."""
    direction = "increased" if shap_val > 0 else "decreased"
    signed = f"{shap_val:+.4f}"

    descriptions = {
        "has_https": (
            "HTTPS scheme is present"
            if feature_val == 1
            else "Missing HTTPS scheme (uses HTTP)"
        ),
        "is_shortener": (
            "Uses a URL shortener domain"
            if feature_val == 1
            else "Does not use a URL shortener domain"
        ),
        "ip": (
            "Contains an IP address or long hex/numeric token pattern"
            if feature_val == 1
            else "No IP address or long hex/numeric token pattern detected"
        ),
        "has_double_slash_in_path": (
            "Contains '//' redirection pattern in the path"
            if feature_val == 1
            else "No '//' pattern in the path"
        ),
        "length_url": f"Total URL length of {feature_val} characters",
        "length_hostname": f"Hostname length of {feature_val} characters",
        "nb_dots": f"Number of dots ({feature_val}) in the URL",
        "nb_hyphens": f"Number of hyphens ({feature_val}) in the URL",
        "nb_at": f"Presence of '@' symbols ({feature_val})",
        "nb_qm": f"Number of '?' query markers ({feature_val})",
        "nb_and": f"Number of '&' query parameters ({feature_val})",
        "nb_or": f"Number of '|' characters ({feature_val})",
        "nb_subdomains": f"Subdomain depth ({feature_val} subdomain label(s))",
        "suspicious_keyword_count": f"Detected {feature_val} suspicious keyword(s) in the URL",
        "digit_count": f"Contains {feature_val} numeric digit(s)",
        "path_length": f"Path and query length of {feature_val} characters",
    }

    phrase = descriptions.get(feature_name, f"{feature_name}={feature_val}")
    return f"{phrase} {direction} the phishing risk ({signed})."


def explain_single_url(
    raw_url: str,
    model: Pipeline | None = None,
    metadata: dict[str, Any] | None = None,
    explainer: Any | None = None,
    top_n: int = 5,
) -> dict[str, Any]:
    """Predict a URL's risk score and compute per-feature SHAP contributions."""
    if model is None or metadata is None:
        model, metadata = load_artifacts()
    if explainer is None:
        explainer, _ = build_shap_explainer(model)

    prediction = predict_url(raw_url, model=model, metadata=metadata)
    feature_order: list[str] = metadata["feature_order"]
    X_row = pd.DataFrame([prediction["features"]], columns=feature_order)
    X_transformed = _transform_before_classifier(model, X_row)

    raw_sv = explainer.shap_values(X_transformed)
    sv_pos, base_val = extract_positive_shap(raw_sv, explainer.expected_value)
    row_sv = sv_pos[0]

    contributions = []
    for name, val, sv in zip(feature_order, X_row.iloc[0].tolist(), row_sv.tolist()):
        contributions.append(
            {
                "feature": name,
                "value": int(val),
                "shap_value": round(float(sv), 4),
                "abs_shap": abs(float(sv)),
                "reason": format_feature_reason(name, int(val), float(sv)),
            }
        )

    contributions.sort(key=lambda item: item["abs_shap"], reverse=True)
    top_reasons = [item["reason"] for item in contributions[:top_n]]

    return {
        "prediction": prediction,
        "base_value": round(base_val, 4),
        "shap_sum_check": round(base_val + float(np.sum(row_sv)), 4),
        "contributions": contributions,
        "top_reasons": top_reasons,
    }


def generate_global_shap_plots(sample_size: int = 300) -> pd.DataFrame:
    """Compute global SHAP values on a test sample and save global + local plots."""
    ensure_directories()
    model, metadata = load_artifacts()
    feature_order: list[str] = metadata["feature_order"]
    explainer, explainer_name = build_shap_explainer(model)

    test_df = pd.read_csv(TEST_DATASET_PATH)
    sample_df = test_df.sample(n=min(sample_size, len(test_df)), random_state=RANDOM_STATE)
    X_sample = extract_features_dataframe(
        sample_df[URL_COLUMN],
        extended=metadata.get("feature_set", "").startswith("extended"),
    )[feature_order]
    X_transformed = _transform_before_classifier(model, X_sample)

    raw_sv = explainer.shap_values(X_transformed)
    sv_pos, base_val = extract_positive_shap(raw_sv, explainer.expected_value)

    # 1. Global SHAP bar plot (mean |SHAP value|)
    mean_abs = np.mean(np.abs(sv_pos), axis=0)
    importance_df = (
        pd.DataFrame({"feature": feature_order, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    fig, ax = plt.subplots(figsize=(10, 6.2))
    ordered_df = importance_df.iloc[::-1]
    ax.barh(ordered_df["feature"], ordered_df["mean_abs_shap"], color="#1e88e5")
    ax.set_title(f"Global Feature Importance ({explainer_name}, {len(sample_df)} Test URLs)", fontsize=14)
    ax.set_xlabel("Mean |SHAP Value| (Average Impact on Phishing Probability)", fontsize=12)
    ax.tick_params(labelsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_global_bar.png", dpi=220)
    plt.close(fig)

    # 2. Global SHAP beeswarm summary plot
    plt.figure(figsize=(10, 6.2))
    shap.summary_plot(sv_pos, X_sample, show=False)
    plt.title(f"SHAP Summary Plot ({explainer_name})", fontsize=14)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_global_summary.png", dpi=220, bbox_inches="tight")
    plt.close()

    # 3. Single-URL SHAP waterfall plot for a suspicious example
    demo_url = "http://secure-login.verify-account.example.com/ap/89e6a3b4b063b8d/?cmd=update&id=1"
    single_exp = explain_single_url(demo_url, model=model, metadata=metadata, explainer=explainer)
    row_sv = np.array([c["shap_value"] for c in sorted(
        single_exp["contributions"],
        key=lambda c: feature_order.index(c["feature"]),
    )])
    exp_obj = shap.Explanation(
        values=row_sv,
        base_values=base_val,
        data=np.array([single_exp["prediction"]["features"][f] for f in feature_order]),
        feature_names=feature_order,
    )
    plt.figure(figsize=(10, 5.8))
    shap.plots.waterfall(exp_obj, max_display=10, show=False)
    plt.title("Per-URL SHAP Explanation (Sample Suspicious URL)", fontsize=14)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_sample_url.png", dpi=220, bbox_inches="tight")
    plt.close()

    print(f"Explainer used: {explainer_name} (SHAP v{shap.__version__})")
    print(f"Base expected phishing probability: {base_val:.4f}")
    print("\n=== GLOBAL TOP FEATURES BY MEAN |SHAP| ===")
    print(importance_df.round(4).to_string(index=False))
    print(f"\nSaved SHAP figures to: {FIGURES_DIR}")
    return importance_df


if __name__ == "__main__":
    generate_global_shap_plots(sample_size=300)

    model, metadata = load_artifacts()
    explainer, _ = build_shap_explainer(model)
    sample_urls = [
        "https://www.wikipedia.org/wiki/Machine_learning",
        "github.com/scikit-learn/scikit-learn",
        "http://secure-login.verify-account.example.com/ap/89e6a3b4b063b8d/?cmd=update&id=1",
    ]
    print("\n=== PER-URL RISK SCORE & SHAP EXPLANATIONS ===")
    for u in sample_urls:
        exp = explain_single_url(u, model=model, metadata=metadata, explainer=explainer, top_n=4)
        p = exp["prediction"]
        print(
            f"\nURL: {p['normalized_url']}\n"
            f"  Prediction: {p['prediction']} | Risk Score: {p['risk_score']}/100 ({p['risk_band']} Risk) | "
            f"Base={exp['base_value']} -> Prob={p['phishing_probability']} (SHAP sum={exp['shap_sum_check']})"
        )
        for reason in exp["top_reasons"]:
            print(f"  - {reason}")
