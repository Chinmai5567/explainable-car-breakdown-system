"""Input validation helpers for forms and API payloads."""

from __future__ import annotations

import re
from datetime import datetime
from ml.feature_spec import FUEL_TYPES, TRANSMISSION_TYPES, SYMPTOM_KEYS

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def validate_registration(full_name: str, email: str, password: str, confirm_password: str) -> list[str]:
    errors = []
    if not full_name or len(full_name.strip()) < 2:
        errors.append("Full name must be at least 2 characters.")
    if not email or not EMAIL_REGEX.match(email.strip()):
        errors.append("Please enter a valid email address.")
    if not password or len(password) < 6:
        errors.append("Password must be at least 6 characters long.")
    if password != confirm_password:
        errors.append("Passwords do not match.")
    return errors


def validate_vehicle(
    manufacturer: str,
    model: str,
    manufacturing_year: str | int,
    fuel_type: str,
    transmission_type: str,
    mileage: str | int,
) -> tuple[list[str], dict]:
    errors = []
    current_year = datetime.now().year
    cleaned = {}

    if not manufacturer or len(manufacturer.strip()) < 2:
        errors.append("Vehicle manufacturer is required.")
    else:
        cleaned["manufacturer"] = manufacturer.strip()[:80]

    if not model or len(model.strip()) < 1:
        errors.append("Vehicle model is required.")
    else:
        cleaned["model"] = model.strip()[:80]

    try:
        yr = int(manufacturing_year)
        if yr < 1980 or yr > current_year + 1:
            errors.append(f"Manufacturing year must be between 1980 and {current_year + 1}.")
        else:
            cleaned["manufacturing_year"] = yr
    except (TypeError, ValueError):
        errors.append("Manufacturing year must be a valid number.")

    if fuel_type not in FUEL_TYPES:
        errors.append(f"Fuel type must be one of: {', '.join(FUEL_TYPES)}.")
    else:
        cleaned["fuel_type"] = fuel_type

    if transmission_type not in TRANSMISSION_TYPES:
        errors.append(f"Transmission type must be one of: {', '.join(TRANSMISSION_TYPES)}.")
    else:
        cleaned["transmission_type"] = transmission_type

    try:
        km = int(mileage)
        if km < 0 or km > 2_000_000:
            errors.append("Vehicle mileage must be between 0 and 2,000,000 km.")
        else:
            cleaned["mileage"] = km
    except (TypeError, ValueError):
        errors.append("Vehicle mileage must be a valid integer.")

    return errors, cleaned


def validate_symptoms_submission(selected_symptoms: list[str], user_notes: str = "") -> tuple[list[str], list[str], str]:
    errors = []
    valid_set = set(SYMPTOM_KEYS)
    filtered = [s for s in selected_symptoms if s in valid_set]

    if not filtered:
        errors.append("Please select at least one symptom before running the diagnostic model.")

    cleaned_notes = (user_notes or "").strip()[:1000]
    return errors, filtered, cleaned_notes
