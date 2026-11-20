"""Breakdown severity classification and safety-critical override warnings."""

from typing import Any

SEVERITY_META = {
    "Low": {
        "color": "success",
        "hex": "#10b981",
        "badge_class": "bg-success-subtle text-success border border-success-subtle",
        "guidance": "Minor issue requiring monitoring or routine inspection.",
    },
    "Moderate": {
        "color": "warning",
        "hex": "#f59e0b",
        "badge_class": "bg-warning-subtle text-warning border border-warning-subtle",
        "guidance": "Professional inspection recommended soon.",
    },
    "High": {
        "color": "danger",
        "hex": "#ef4444",
        "badge_class": "bg-danger-subtle text-danger border border-danger-subtle",
        "guidance": "Stop driving when safe and arrange immediate inspection.",
    },
}

FAULT_BASE_SEVERITY = {
    "Battery and Electrical System Failure": "Moderate",
    "Engine Overheating": "High",
    "Cooling System Problems": "Moderate",
    "Fuel System Problems": "Moderate",
    "Ignition System Problems": "Moderate",
    "Brake System Problems": "High",
    "Transmission Problems": "High",
    "Engine Performance Problems": "Moderate",
    "Exhaust System Problems": "High",
    "Steering and Suspension Problems": "High",
}

SAFETY_CRITICAL_WARNINGS = {
    "brake_problems": (
        "SAFETY WARNING (Braking System): Brake problems can lead to loss of stopping power. "
        "Avoid driving at speed and arrange immediate professional brake inspection."
    ),
    "engine_overheating": (
        "SAFETY WARNING (Overheating): Continuing to drive an overheating engine can cause severe "
        "internal engine damage. Pull over safely, turn off the engine, and never open a hot radiator cap."
    ),
    "smoke_from_exhaust": (
        "SAFETY WARNING (Exhaust Smoke): Thick exhaust smoke may indicate coolant/oil burning or "
        "exhaust hazards. Keep cabin windows ventilated and have the vehicle inspected promptly."
    ),
    "steering_difficulty": (
        "SAFETY WARNING (Steering Control): Steering difficulty compromises vehicle control. "
        "Do not drive on highways; stop safely and arrange immediate steering inspection."
    ),
}


def evaluate_severity(
    predicted_fault: str,
    selected_symptoms: list[str],
    confidence_score: float,
) -> dict[str, Any]:
    """Classify severity (Low/Moderate/High) and enforce safety-critical warnings."""
    selected_set = set(selected_symptoms)
    triggered_warnings = [
        msg for key, msg in SAFETY_CRITICAL_WARNINGS.items() if key in selected_set
    ]

    if triggered_warnings:
        level = "High"
    else:
        base = FAULT_BASE_SEVERITY.get(predicted_fault, "Moderate")
        if base == "Moderate" and len(selected_symptoms) == 1 and confidence_score < 55.0:
            level = "Low"
        else:
            level = base

    meta = SEVERITY_META[level]
    return {
        "severity_level": level,
        "severity_guidance": meta["guidance"],
        "badge_class": meta["badge_class"],
        "color": meta["color"],
        "hex": meta["hex"],
        "safety_warning": " ".join(triggered_warnings) if triggered_warnings else None,
        "safety_warnings_list": triggered_warnings,
    }
