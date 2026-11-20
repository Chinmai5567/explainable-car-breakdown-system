"""Unit tests for ML prediction and SHAP explainability modules."""

from pathlib import Path
from ml.predict import predict_fault
from ml.explain import explain_prediction
from utils.severity import evaluate_severity

BASE_DIR = Path(__file__).resolve().parent.parent


def test_predict_battery_fault():
    vehicle = {
        "fuel_type": "Petrol",
        "transmission_type": "Manual",
        "manufacturing_year": 2018,
        "mileage": 65000,
    }
    res = predict_fault(
        ["difficulty_starting", "battery_warning_light", "dim_headlights"],
        vehicle,
        base_dir=BASE_DIR,
    )
    assert res["predicted_fault"] == "Battery and Electrical System Failure"
    assert 0.0 < res["confidence_score"] <= 100.0
    assert len(res["top_candidates"]) == 3


def test_shap_explanation_generated():
    vehicle = {
        "fuel_type": "Petrol",
        "transmission_type": "Manual",
        "manufacturing_year": 2019,
        "mileage": 55000,
    }
    pred = predict_fault(
        ["difficulty_starting", "battery_warning_light", "dim_headlights"],
        vehicle,
        base_dir=BASE_DIR,
    )
    shap_res = explain_prediction(
        X_enc=pred["X_enc"],
        input_df_row=pred["input_df"].iloc[0].to_dict(),
        predicted_fault=pred["predicted_fault"],
        class_idx=pred["class_index"],
        base_dir=BASE_DIR,
    )
    assert len(shap_res["contributions"]) > 0
    assert len(shap_res["natural_language_explanation"]) >= 1
    assert isinstance(shap_res["summary_text"], str) and len(shap_res["summary_text"]) > 10


def test_safety_critical_severity_override():
    sev = evaluate_severity(
        predicted_fault="Engine Performance Problems",
        selected_symptoms=["brake_problems"],
        confidence_score=60.0,
    )
    assert sev["severity_level"] == "High"
    assert sev["safety_warning"] is not None
    assert "Brake" in sev["safety_warning"]
