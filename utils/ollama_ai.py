"""Optional local Ollama LLM integration for detailed, context-aware explanations."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


def check_ollama_status(
    base_url: str = "http://localhost:11434",
    preferred_model: str = "llama3.2",
    timeout: float = 1.5,
) -> dict[str, Any]:
    """Check if local Ollama server is running and list available models."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            if not models:
                return {
                    "available": False,
                    "models": [],
                    "active_model": preferred_model,
                    "reason": "Ollama is running, but no models are downloaded yet.",
                }
            active_model = preferred_model
            if not any(preferred_model in m for m in models):
                active_model = models[0]
            return {
                "available": True,
                "models": models,
                "active_model": active_model,
            }
    except Exception:
        return {
            "available": False,
            "models": [],
            "active_model": preferred_model,
        }


def _post_ollama(
    endpoint: str,
    payload: dict[str, Any],
    base_url: str = "http://localhost:11434",
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Send a JSON POST request to the local Ollama REST API."""
    url = f"{base_url.rstrip('/')}{endpoint}"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def generate_ollama_diagnosis_brief(
    diag: dict[str, Any],
    base_url: str = "http://localhost:11434",
    model: str = "llama3.2",
) -> dict[str, Any]:
    """Generate a detailed, vehicle-specific breakdown using local Ollama."""
    status = check_ollama_status(base_url=base_url, preferred_model=model)
    if not status["available"]:
        return {
            "ok": False,
            "error": (
                "Ollama is not running locally. Start it with `ollama serve` and pull a model "
                "(e.g., `ollama pull llama3.2`) to enable detailed AI breakdowns."
            ),
        }

    chosen_model = status["active_model"]
    vehicle_str = "Manual / Unspecified vehicle"
    if diag.get("manufacturer"):
        vehicle_str = (
            f"{diag.get('manufacturing_year', '')} {diag.get('manufacturer', '')} "
            f"{diag.get('model', '')} ({diag.get('fuel_type', 'Petrol')}, "
            f"{diag.get('transmission_type', 'Manual')}, {diag.get('mileage', 0):,} km)"
        )

    symptoms_list = [s.get("symptom_label", "") for s in diag.get("symptoms", [])]
    shap_contribs = diag.get("shap_data", {}).get("contributions", [])[:5]
    shap_lines = [
        f"- {c['feature_label']} ({c['value_display']}): SHAP {c['shap_value']:+.4f}"
        for c in shap_contribs
    ]

    prompt = (
        "You are an automotive diagnostic assistant explaining an ML + SHAP prediction to a vehicle owner.\n"
        "Use ONLY the provided diagnostic data. Do NOT invent sensor readings or claim 100% certainty. "
        "Keep safety first and never suggest dangerous DIY repairs.\n\n"
        f"Vehicle: {vehicle_str}\n"
        f"Reported Symptoms: {', '.join(symptoms_list) if symptoms_list else 'None'}\n"
        f"User Notes: {diag.get('user_notes') or 'None provided'}\n"
        f"ML Predicted Fault: {diag.get('predicted_fault')} ({diag.get('confidence_score')}% confidence)\n"
        f"Severity Level: {diag.get('severity_level')}\n"
        f"Safety Warning: {diag.get('safety_warning') or 'None'}\n"
        "Top SHAP Feature Contributions:\n"
        + ("\n".join(shap_lines) if shap_lines else "- No SHAP details")
        + "\n\nProvide a clear, structured response with:\n"
        "1. **Why These Symptoms Point Here** (connecting the vehicle specs, notes, and SHAP drivers)\n"
        "2. **Safe Checks You Can Do** (visual/non-invasive only)\n"
        "3. **What to Tell Your Mechanic** (specific questions/tests to request)"
    )

    try:
        res = _post_ollama(
            "/api/generate",
            {"model": chosen_model, "prompt": prompt, "stream": False},
            base_url=base_url,
        )
        text = (res.get("response") or "").strip()
        if not text:
            return {"ok": False, "error": "Ollama returned an empty response."}
        return {"ok": True, "analysis": text, "model": chosen_model}
    except Exception as exc:
        return {"ok": False, "error": f"Failed to reach Ollama: {exc}"}


def generate_ollama_chat_reply(
    user_message: str,
    recent_diagnoses: list[dict[str, Any]] | None = None,
    vehicles: list[dict[str, Any]] | None = None,
    base_url: str = "http://localhost:11434",
    model: str = "llama3.2",
) -> dict[str, Any]:
    """Answer user questions using Ollama grounded in their saved vehicles & diagnosis history."""
    status = check_ollama_status(base_url=base_url, preferred_model=model)
    if not status["available"]:
        return {"ok": False}

    chosen_model = status["active_model"]

    veh_context = "None registered."
    if vehicles:
        veh_context = "; ".join(
            f"{v['manufacturing_year']} {v['manufacturer']} {v['model']} "
            f"({v['fuel_type']}, {v['transmission_type']}, {v['mileage']:,} km)"
            for v in vehicles[:5]
        )

    diag_context = "No past diagnoses."
    if recent_diagnoses:
        diag_context = "\n".join(
            f"- {d['created_at']}: {d['predicted_fault']} ({d['confidence_score']}%, "
            f"Severity: {d['severity_level']}). Summary: {d['explanation_summary']}"
            for d in recent_diagnoses[:3]
        )

    system_prompt = (
        "You are AutoXAI, a helpful, safety-conscious automotive diagnostic assistant. "
        "You are part of a 100% software-based educational project. Never claim live OBD-II/sensor access "
        "and always recommend certified mechanical inspection for critical issues.\n\n"
        f"User's Registered Vehicles: {veh_context}\n"
        f"User's Recent Diagnoses:\n{diag_context}"
    )

    try:
        res = _post_ollama(
            "/api/chat",
            {
                "model": chosen_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                "stream": False,
            },
            base_url=base_url,
        )
        reply = ((res.get("message") or {}).get("content") or "").strip()
        if not reply:
            return {"ok": False}
        return {"ok": True, "reply": reply, "source": f"Ollama ({chosen_model})"}
    except Exception:
        return {"ok": False}
