"""Explainable AI module using SHAP TreeExplainer on the trained model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import shap

from ml.feature_spec import SYMPTOM_LABEL_MAP
from ml.predict import load_artifacts

_EXPLAINER_CACHE: dict[str, shap.TreeExplainer] = {}


def _get_explainer(model: Any, cache_key: str) -> shap.TreeExplainer:
    if cache_key not in _EXPLAINER_CACHE:
        _EXPLAINER_CACHE[cache_key] = shap.TreeExplainer(model)
    return _EXPLAINER_CACHE[cache_key]


def _extract_class_shap_values(
    shap_values: Any, class_idx: int, num_features: int
) -> np.ndarray:
    """Handle SHAP output shapes across TreeExplainer versions."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[class_idx])
        return arr[0] if arr.ndim == 2 else arr

    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        # Shape: (n_samples, n_features, n_classes)
        return arr[0, :, class_idx]
    if arr.ndim == 2:
        if arr.shape[0] == 1 and arr.shape[1] == num_features:
            return arr[0]
        return arr[:, class_idx]
    return arr.ravel()[:num_features]


def explain_prediction(
    X_enc: np.ndarray,
    input_df_row: dict[str, Any],
    predicted_fault: str,
    class_idx: int,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Calculate actual SHAP values and build human-readable explanations."""
    model, encoder_bundle = load_artifacts(base_dir)
    transformed_names: list[str] = encoder_bundle["transformed_names"]
    cache_key = str(base_dir or "default")

    explainer = _get_explainer(model, cache_key)
    raw_shap = explainer.shap_values(X_enc)
    class_shap = _extract_class_shap_values(raw_shap, class_idx, len(transformed_names))

    # Aggregate one-hot encoded categorical features back to readable features
    aggregated: dict[str, dict[str, Any]] = {}
    for feat_name, shap_val, feat_val in zip(transformed_names, class_shap, X_enc[0]):
        clean = feat_name.split("__")[-1]
        if clean.startswith("fuel_type_"):
            key = "fuel_type"
            label = f"Fuel Type ({input_df_row.get('fuel_type', 'Unknown')})"
            val_display = str(input_df_row.get("fuel_type", "Unknown"))
            is_symptom = False
        elif clean.startswith("transmission_type_"):
            key = "transmission_type"
            label = f"Transmission ({input_df_row.get('transmission_type', 'Unknown')})"
            val_display = str(input_df_row.get("transmission_type", "Unknown"))
            is_symptom = False
        elif clean == "vehicle_age":
            key = "vehicle_age"
            age = int(input_df_row.get("vehicle_age", 0))
            label = f"Vehicle Age ({age} yrs)"
            val_display = f"{age} years"
            is_symptom = False
        elif clean == "mileage":
            key = "mileage"
            km = int(input_df_row.get("mileage", 0))
            label = f"Vehicle Mileage ({km:,} km)"
            val_display = f"{km:,} km"
            is_symptom = False
        else:
            key = clean
            present = bool(round(float(feat_val)) == 1)
            label = SYMPTOM_LABEL_MAP.get(clean, clean.replace("_", " ").title())
            val_display = "Reported" if present else "Not reported"
            is_symptom = True

        if key not in aggregated:
            aggregated[key] = {
                "feature_key": key,
                "feature_label": label,
                "value_display": val_display,
                "shap_value": 0.0,
                "is_symptom": is_symptom,
                "is_present": val_display == "Reported" if is_symptom else True,
            }
        aggregated[key]["shap_value"] += float(shap_val)

    contributions = []
    for item in aggregated.values():
        val = round(item["shap_value"], 4)
        item["shap_value"] = val
        item["abs_shap"] = round(abs(val), 4)
        item["direction"] = "increases" if val >= 0 else "decreases"
        contributions.append(item)

    contributions.sort(key=lambda x: x["abs_shap"], reverse=True)

    # Build natural language explanation sentences
    nl_reasons: list[str] = []
    positive_symptoms = [
        c for c in contributions if c["is_symptom"] and c["is_present"] and c["shap_value"] > 0.005
    ]
    positive_context = [
        c for c in contributions if not c["is_symptom"] and c["shap_value"] > 0.005
    ]
    negative_factors = [
        c for c in contributions if c["shap_value"] < -0.005
    ]

    for c in positive_symptoms[:4]:
        nl_reasons.append(
            f"{c['feature_label']} was reported and increased the likelihood of "
            f"{predicted_fault} (SHAP +{c['shap_value']:.3f})."
        )

    for c in positive_context[:2]:
        nl_reasons.append(
            f"{c['feature_label']} provided supporting context for this prediction "
            f"(SHAP +{c['shap_value']:.3f})."
        )

    if negative_factors:
        top_neg = negative_factors[0]
        if top_neg["is_symptom"] and not top_neg["is_present"]:
            nl_reasons.append(
                f"The absence of {top_neg['feature_label']} slightly reduced confidence "
                f"in this category (SHAP {top_neg['shap_value']:.3f})."
            )
        else:
            nl_reasons.append(
                f"{top_neg['feature_label']} weighed slightly against this fault "
                f"(SHAP {top_neg['shap_value']:.3f})."
            )

    if not nl_reasons:
        nl_reasons.append(
            f"The combined symptom profile and vehicle metadata aligned most closely with {predicted_fault}."
        )

    summary_text = " ".join(nl_reasons[:3])

    return {
        "predicted_fault": predicted_fault,
        "contributions": contributions,
        "top_contributions": contributions[:10],
        "natural_language_explanation": nl_reasons,
        "summary_text": summary_text,
    }
