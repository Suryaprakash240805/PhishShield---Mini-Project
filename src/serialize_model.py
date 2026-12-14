"""Phase 7: Serialize the winning pipeline, feature_order.json, and metrics.json."""

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LABEL_MAPPING, MODELS_DIR, TEST_DATASET_PATH, URL_COLUMN, ensure_directories
from src.feature_extraction import EXTENDED_FEATURE_ORDER, FEATURE_ORDER, extract_features_dataframe

CHOSEN_FEATURE_SET = f"extended_{len(EXTENDED_FEATURE_ORDER)}"
CHOSEN_MODEL_NAME = "XGBoost"
CHOSEN_THRESHOLD = 0.40


def main() -> None:
    ensure_directories()
    candidates_dir = MODELS_DIR / "candidates"
    ext_models_path = candidates_dir / "tuned_extended_models.joblib"
    cv_results_path = candidates_dir / "cv_results.json"
    test_eval_path = candidates_dir / "test_evaluation.json"

    for required in (ext_models_path, cv_results_path, test_eval_path, TEST_DATASET_PATH):
        if not required.exists():
            raise FileNotFoundError(f"Required Phase 5/6 file missing: {required}")

    ext_models = joblib.load(ext_models_path)
    if CHOSEN_MODEL_NAME not in ext_models:
        raise KeyError(f"Model '{CHOSEN_MODEL_NAME}' not found in {ext_models_path}")

    final_pipeline = ext_models[CHOSEN_MODEL_NAME]

    with open(cv_results_path, "r", encoding="utf-8") as f:
        cv_data = json.load(f)
    with open(test_eval_path, "r", encoding="utf-8") as f:
        test_data = json.load(f)

    # Compute exact test metrics at both 0.50 (standard) and 0.40 (chosen operating threshold)
    test_df = pd.read_csv(TEST_DATASET_PATH)
    y_test = test_df["target"]
    X_test_ext = extract_features_dataframe(test_df[URL_COLUMN], extended=True)
    y_prob = final_pipeline.predict_proba(X_test_ext)[:, 1]
    roc_auc = round(float(roc_auc_score(y_test, y_prob)), 4)

    def summarize_at_threshold(thr: float) -> dict[str, object]:
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        return {
            "threshold": thr,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": roc_auc,
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }

    # 1. Save full pipeline with Joblib
    model_path = MODELS_DIR / "phishshield_model.joblib"
    joblib.dump(final_pipeline, model_path, compress=3)

    # 2. Save feature_order.json
    feature_order_path = MODELS_DIR / "feature_order.json"
    feature_metadata = {
        "feature_set": CHOSEN_FEATURE_SET,
        "feature_order": EXTENDED_FEATURE_ORDER,
        "baseline_feature_order": FEATURE_ORDER,
        "num_features": len(EXTENDED_FEATURE_ORDER),
        "model_name": CHOSEN_MODEL_NAME,
        "decision_threshold": CHOSEN_THRESHOLD,
        "label_mapping": LABEL_MAPPING,
    }
    with open(feature_order_path, "w", encoding="utf-8") as f:
        json.dump(feature_metadata, f, indent=2)

    # 3. Save metrics.json
    metrics_path = MODELS_DIR / "metrics.json"
    chosen_cv = next(
        (
            r
            for r in cv_data["results"]
            if r["feature_set"] == CHOSEN_FEATURE_SET and r["model"] == CHOSEN_MODEL_NAME
        ),
        {},
    )
    metrics_payload = {
        "selected_model": {
            "feature_set": CHOSEN_FEATURE_SET,
            "model_name": CHOSEN_MODEL_NAME,
            "best_params": chosen_cv.get("best_params", {}),
            "decision_threshold": CHOSEN_THRESHOLD,
            "test_rows": int(len(test_df)),
        },
        "selected_threshold_metrics": summarize_at_threshold(CHOSEN_THRESHOLD),
        "default_threshold_metrics": summarize_at_threshold(0.50),
        "cv_results": cv_data["results"],
        "test_comparison": test_data["models"],
        "threshold_tradeoff": test_data["threshold_tradeoff"],
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # 4. Reload verification (ensure saved artifacts match live predictions exactly)
    reloaded_model = joblib.load(model_path)
    with open(feature_order_path, "r", encoding="utf-8") as f:
        reloaded_order = json.load(f)["feature_order"]

    reloaded_prob = reloaded_model.predict_proba(X_test_ext[reloaded_order])[:, 1]
    assert np.allclose(y_prob, reloaded_prob), "Reloaded model predictions do not match!"

    print("=== SERIALIZATION COMPLETE ===")
    print(f"Saved model pipeline: {model_path} ({model_path.stat().st_size / 1024:.1f} KB)")
    print(f"Saved feature order:  {feature_order_path} ({len(reloaded_order)} features)")
    print(f"Saved metrics JSON:   {metrics_path}")
    print("\nSelected model metrics at threshold 0.40:")
    print(json.dumps(metrics_payload["selected_threshold_metrics"], indent=2))
    print("\nReload verification: PASSED (probabilities match identically).")


if __name__ == "__main__":
    main()
