"""Phase 8: Dynamic URL validation and phishing prediction without network calls."""

import json
from pathlib import Path
import sys
from typing import Any

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR
from src.feature_extraction import (
    extract_extended_features,
    extract_features,
    validate_and_normalize_url,
)

DEFAULT_MODEL_PATH = MODELS_DIR / "phishshield_model.joblib"
DEFAULT_METADATA_PATH = MODELS_DIR / "feature_order.json"
SAFETY_DISCLAIMER = (
    "Detection aid only: URL-text analysis cannot guarantee that any website is safe."
)


def load_artifacts(
    model_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Load the serialized model pipeline and feature_order metadata from disk."""
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found at {model_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Feature metadata not found at {metadata_path}")

    model = joblib.load(model_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


def compute_risk_score(phishing_probability: float) -> tuple[float, str]:
    """Convert phishing probability [0, 1] into a 0-100 risk score and risk band.

    Bands:
      - 0 to 30:  Low
      - >30 to 60: Medium
      - >60 to 100: High
    """
    score = round(float(phishing_probability) * 100.0, 2)
    if score <= 30.0:
        band = "Low"
    elif score <= 60.0:
        band = "Medium"
    else:
        band = "High"
    return score, band


def predict_url(
    raw_url: str,
    model: Any | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate a raw URL, extract features in saved order, and predict phishing probability.

    Never opens, fetches, or resolves the URL.
    """
    if model is None or metadata is None:
        model, metadata = load_artifacts()

    normalized_url = validate_and_normalize_url(raw_url)
    feature_order: list[str] = metadata["feature_order"]
    feature_set: str = metadata.get("feature_set", "extended_16")
    threshold: float = float(metadata.get("decision_threshold", 0.40))

    if feature_set.startswith("extended"):
        feature_dict = extract_extended_features(normalized_url)
    else:
        feature_dict = extract_features(normalized_url)

    ordered_features = {name: int(feature_dict[name]) for name in feature_order}
    X_input = pd.DataFrame([ordered_features], columns=feature_order)

    phishing_prob = float(model.predict_proba(X_input)[0, 1])
    predicted_class = 1 if phishing_prob >= threshold else 0
    label = "Phishing" if predicted_class == 1 else "Legitimate"
    risk_score, risk_band = compute_risk_score(phishing_prob)

    return {
        "input_url": raw_url,
        "normalized_url": normalized_url,
        "prediction": label,
        "predicted_class": predicted_class,
        "phishing_probability": round(phishing_prob, 4),
        "legitimate_probability": round(1.0 - phishing_prob, 4),
        "risk_score": risk_score,
        "risk_band": risk_band,
        "threshold_used": threshold,
        "features": ordered_features,
        "disclaimer": SAFETY_DISCLAIMER,
    }


if __name__ == "__main__":
    loaded_model, loaded_metadata = load_artifacts()
    test_inputs = [
        "https://www.wikipedia.org/wiki/Machine_learning",
        "github.com/scikit-learn/scikit-learn",
        "http://secure-login.verify-account.example.com/ap/89e6a3b4b063b8d/?cmd=update&id=1",
        "http://192.168.1.45/paypal/signin.php",
        "https://bit.ly/3xYzAbC",
        "",
        "not a valid url",
        "javascript:alert(1)",
    ]

    print("=== DYNAMIC PREDICTION TEST (OFFLINE LEXICAL ONLY) ===")
    for item in test_inputs:
        try:
            res = predict_url(item, model=loaded_model, metadata=loaded_metadata)
            print(
                f"URL: {res['normalized_url']}\n"
                f"  -> Prediction: {res['prediction']} | "
                f"Phishing Prob: {res['phishing_probability']:.4f} "
                f"(threshold={res['threshold_used']})\n"
                f"  -> Note: {res['disclaimer']}"
            )
        except ValueError as err:
            print(f"URL: {repr(item)}\n  -> Validation Error (handled safely): {err}")
