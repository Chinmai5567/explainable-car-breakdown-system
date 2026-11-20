"""Tests for optional local Ollama LLM integration and graceful offline fallback."""

from unittest.mock import patch
from utils.ollama_ai import check_ollama_status, generate_ollama_diagnosis_brief
from utils.chatbot import generate_chatbot_response


def test_ollama_status_offline_graceful():
    with patch("urllib.request.urlopen", side_effect=OSError("Connection refused")):
        status = check_ollama_status(preferred_model="llama3.2", timeout=0.2)
    assert status["available"] is False
    assert status["models"] == []


def test_ollama_diagnosis_brief_mocked():
    diag = {
        "manufacturer": "Honda",
        "model": "City",
        "manufacturing_year": 2019,
        "fuel_type": "Petrol",
        "transmission_type": "Manual",
        "mileage": 52000,
        "predicted_fault": "Battery and Electrical System Failure",
        "confidence_score": 91.5,
        "severity_level": "Moderate",
        "safety_warning": None,
        "user_notes": "Slow crank in the morning",
        "symptoms": [{"symptom_label": "Difficulty Starting"}],
        "shap_data": {
            "contributions": [
                {
                    "feature_label": "Difficulty Starting",
                    "value_display": "Reported",
                    "shap_value": 0.24,
                }
            ]
        },
    }
    with patch(
        "utils.ollama_ai.check_ollama_status",
        return_value={"available": True, "models": ["llama3.2"], "active_model": "llama3.2"},
    ):
        with patch(
            "utils.ollama_ai._post_ollama",
            return_value={"response": "**1. Why:** Battery voltage is likely low."},
        ):
            res = generate_ollama_diagnosis_brief(diag)
            assert res["ok"] is True
            assert res["model"] == "llama3.2"
            assert "Battery" in res["analysis"]


def test_chatbot_falls_back_to_local_kb_when_ollama_offline():
    with patch("urllib.request.urlopen", side_effect=OSError("Connection refused")):
        res = generate_chatbot_response(
            "Why is my car overheating?",
            use_ollama=True,
        )
    assert "thermostat" in res["reply"].lower()
    assert res["source"] == "Engine Overheating"
