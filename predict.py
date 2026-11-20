"""Load trained ML model & encoder and generate fault predictions."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.feature_spec import SYMPTOM_KEYS

_MODEL_CACHE: dict[str, Any] = {}


def load_artifacts(base_dir: Path | None = None) -> tuple[Any, dict]:
    """Load and cache trained model and preprocessor metadata."""
    if base_dir is None:
        base_dir = Path(__file__).resolve().parent.parent

    key = str(base_dir)
    if key not in _MODEL_CACHE:
        model_path = base_dir / "ml" / "model.pkl"
        encoder_path = base_dir / "ml" / "encoder.pkl"
        if not model_path.exists() or not encoder_path.exists():
            raise FileNotFoundError(
                "Trained model artifacts not found. Run `python -m ml.train_model` first."
            )
        _MODEL_CACHE[key] = (
            joblib.load(model_path),
            joblib.load(encoder_path),
        )
    return _MODEL_CACHE[key]


def build_input_dataframe(
    selected_symptoms: list[str],
    vehicle_info: dict[str, Any],
    feature_cols: list[str],
) -> pd.DataFrame:
    """Convert user-selected symptoms and vehicle metadata into a single-row DataFrame."""
    row: dict[str, Any] = {}
    selected_set = set(selected_symptoms)
    for sym in SYMPTOM_KEYS:
        row[sym] = 1 if sym in selected_set else 0

    current_year = datetime.now().year
    mfg_year = int(vehicle_info.get("manufacturing_year") or current_year - 5)
    vehicle_age = max(0, current_year - mfg_year)
    mileage = max(0, int(vehicle_info.get("mileage") or 45000))

    row["vehicle_age"] = vehicle_age
    row["mileage"] = mileage
    row["fuel_type"] = str(vehicle_info.get("fuel_type") or "Petrol")
    row["transmission_type"] = str(vehicle_info.get("transmission_type") or "Manual")

    return pd.DataFrame([row])[feature_cols]


def predict_fault(
    selected_symptoms: list[str],
    vehicle_info: dict[str, Any],
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Run actual ML prediction and return predicted fault, confidence, and top candidates."""
    model, encoder_bundle = load_artifacts(base_dir)
    preprocessor = encoder_bundle["preprocessor"]
    feature_cols = encoder_bundle["feature_cols"]
    classes = list(model.classes_)

    input_df = build_input_dataframe(selected_symptoms, vehicle_info, feature_cols)
    X_enc = preprocessor.transform(input_df)

    probs = model.predict_proba(X_enc)[0]
    best_idx = int(np.argmax(probs))
    predicted_fault = str(classes[best_idx])
    confidence_score = round(float(probs[best_idx]) * 100.0, 2)

    ranked_indices = np.argsort(probs)[::-1]
    top_candidates = [
        {
            "fault": str(classes[i]),
            "probability": round(float(probs[i]) * 100.0, 2),
        }
        for i in ranked_indices[:3]
    ]

    return {
        "predicted_fault": predicted_fault,
        "confidence_score": confidence_score,
        "class_index": best_idx,
        "top_candidates": top_candidates,
        "input_df": input_df,
        "X_enc": X_enc,
        "model_name": encoder_bundle.get("model_name", "Random Forest Classifier"),
    }
