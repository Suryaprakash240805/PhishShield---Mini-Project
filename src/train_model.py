"""Phase 5: Train and tune 4 ML models on baseline (9) and extended (15) feature sets."""

import json
from pathlib import Path
import sys
import time

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR, RANDOM_STATE, TRAIN_DATASET_PATH, URL_COLUMN, ensure_directories
from src.feature_extraction import (
    EXTENDED_FEATURE_ORDER,
    FEATURE_ORDER,
    extract_features_dataframe,
)
from src.preprocessing import build_feature_preprocessor


def get_model_specs() -> dict[str, dict[str, object]]:
    """Return model pipelines and modest hyperparameter grids for GridSearchCV."""
    return {
        "Logistic Regression": {
            "scale": True,
            "estimator": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__C": [0.1, 1.0, 10.0],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "Decision Tree": {
            "scale": False,
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__max_depth": [4, 6, 10, None],
                "classifier__min_samples_leaf": [1, 5, 15],
            },
        },
        "Random Forest": {
            "scale": False,
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [8, 14, None],
                "classifier__min_samples_leaf": [1, 5],
            },
        },
        "XGBoost": {
            "scale": False,
            "estimator": XGBClassifier(
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                n_jobs=-1,
            ),
            "param_grid": {
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [4, 6],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__subsample": [0.9],
                "classifier__colsample_bytree": [0.9],
            },
        },
    }


def build_model_pipeline(scale_features: bool, estimator: object) -> Pipeline:
    """Attach the leak-free preprocessing pipeline before the classifier."""
    preproc = build_feature_preprocessor(scale_features=scale_features)
    return Pipeline(steps=preproc.steps + [("classifier", estimator)])


def train_and_tune_suite(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    suite_name: str,
) -> tuple[dict[str, Pipeline], list[dict[str, object]]]:
    """Run 5-fold stratified CV (untuned + GridSearchCV) for all 4 models."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "roc_auc": "roc_auc",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "accuracy": "accuracy",
    }

    specs = get_model_specs()
    tuned_models: dict[str, Pipeline] = {}
    records: list[dict[str, object]] = []

    print(f"\n================ FEATURE SET: {suite_name} ({X_train.shape[1]} features) ================")
    for model_name, spec in specs.items():
        start_time = time.perf_counter()
        base_pipe = build_model_pipeline(
            scale_features=bool(spec["scale"]),
            estimator=spec["estimator"],
        )

        # 1. Baseline 5-fold stratified CV with default hyperparameters
        untuned_cv = cross_validate(
            base_pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1,
        )
        untuned_train_auc = float(untuned_cv["train_roc_auc"].mean())
        untuned_val_auc = float(untuned_cv["test_roc_auc"].mean())

        # 2. Modest GridSearchCV tuning
        grid = GridSearchCV(
            estimator=base_pipe,
            param_grid=spec["param_grid"],
            cv=cv,
            scoring="roc_auc",
            refit=True,
            return_train_score=True,
            n_jobs=-1,
        )
        grid.fit(X_train, y_train)

        best_idx = int(grid.best_index_)
        tuned_train_auc = float(grid.cv_results_["mean_train_score"][best_idx])
        tuned_val_auc = float(grid.cv_results_["mean_test_score"][best_idx])

        # Evaluate tuned model's 5-fold CV accuracy, precision, recall, F1
        tuned_cv = cross_validate(
            grid.best_estimator_,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1,
        )

        elapsed = time.perf_counter() - start_time
        tuned_models[model_name] = grid.best_estimator_

        record = {
            "feature_set": suite_name,
            "num_features": int(X_train.shape[1]),
            "model": model_name,
            "untuned_train_auc": round(untuned_train_auc, 4),
            "untuned_val_auc": round(untuned_val_auc, 4),
            "untuned_gap": round(untuned_train_auc - untuned_val_auc, 4),
            "tuned_train_auc": round(tuned_train_auc, 4),
            "tuned_val_auc": round(tuned_val_auc, 4),
            "tuned_gap": round(tuned_train_auc - tuned_val_auc, 4),
            "cv_accuracy": round(float(tuned_cv["test_accuracy"].mean()), 4),
            "cv_precision": round(float(tuned_cv["test_precision"].mean()), 4),
            "cv_recall": round(float(tuned_cv["test_recall"].mean()), 4),
            "cv_f1": round(float(tuned_cv["test_f1"].mean()), 4),
            "best_params": {k.replace("classifier__", ""): v for k, v in grid.best_params_.items()},
            "seconds": round(elapsed, 2),
        }
        records.append(record)
        print(
            f"[{model_name}] Untuned Train/Val AUC: {record['untuned_train_auc']:.4f} / "
            f"{record['untuned_val_auc']:.4f} (gap {record['untuned_gap']:+.4f}) | "
            f"Tuned Train/Val AUC: {record['tuned_train_auc']:.4f} / {record['tuned_val_auc']:.4f} "
            f"(gap {record['tuned_gap']:+.4f}) | CV F1: {record['cv_f1']:.4f} | "
            f"Params: {record['best_params']} ({elapsed:.1f}s)"
        )

    return tuned_models, records


def main() -> None:
    if not TRAIN_DATASET_PATH.exists():
        raise FileNotFoundError(f"Training split not found at {TRAIN_DATASET_PATH}")

    ensure_directories()
    candidates_dir = MODELS_DIR / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_DATASET_PATH)
    y_train = train_df["target"]

    print(f"Loaded training split: {len(train_df)} rows (never touching test.csv)")
    print(f"Extracting baseline ({len(FEATURE_ORDER)}) and extended ({len(EXTENDED_FEATURE_ORDER)}) features via src/feature_extraction.py...")
    X_train_base = extract_features_dataframe(train_df[URL_COLUMN], extended=False)
    X_train_ext = extract_features_dataframe(train_df[URL_COLUMN], extended=True)

    base_suite = f"baseline_{len(FEATURE_ORDER)}"
    ext_suite = f"extended_{len(EXTENDED_FEATURE_ORDER)}"

    base_models, base_records = train_and_tune_suite(X_train_base, y_train, base_suite)
    ext_models, ext_records = train_and_tune_suite(X_train_ext, y_train, ext_suite)

    all_records = base_records + ext_records
    summary_df = pd.DataFrame(all_records)
    print("\n=== 5-FOLD CV COMPARISON SUMMARY (TRAIN SPLIT ONLY) ===")
    display_cols = [
        "feature_set",
        "model",
        "untuned_val_auc",
        "tuned_train_auc",
        "tuned_val_auc",
        "tuned_gap",
        "cv_recall",
        "cv_f1",
    ]
    print(summary_df[display_cols].to_string(index=False))

    joblib.dump(base_models, candidates_dir / "tuned_baseline_models.joblib")
    joblib.dump(ext_models, candidates_dir / "tuned_extended_models.joblib")
    with open(candidates_dir / "cv_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "feature_sets": {
                    base_suite: FEATURE_ORDER,
                    ext_suite: EXTENDED_FEATURE_ORDER,
                },
                "results": all_records,
            },
            f,
            indent=2,
        )

    print(f"\nSaved tuned candidate models and CV results to: {candidates_dir}")


if __name__ == "__main__":
    main()
