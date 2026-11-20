"""Unit tests for input validation helpers."""

from utils.validators import (
    validate_registration,
    validate_symptoms_submission,
    validate_vehicle,
)


def test_validate_registration_valid_and_invalid():
    assert validate_registration("Aarav", "aarav@example.com", "secret12", "secret12") == []
    errs = validate_registration("A", "bad-email", "123", "456")
    assert len(errs) == 4


def test_validate_vehicle():
    errs, cleaned = validate_vehicle("Hyundai", "i20", "2020", "Petrol", "Manual", "35000")
    assert errs == []
    assert cleaned["manufacturing_year"] == 2020
    assert cleaned["mileage"] == 35000

    bad_errs, _ = validate_vehicle("", "", "1950", "JetFuel", "Manual", "-10")
    assert len(bad_errs) >= 4


def test_validate_symptoms_submission():
    errs, valid, notes = validate_symptoms_submission([], "test")
    assert len(errs) == 1
    assert valid == []

    errs2, valid2, notes2 = validate_symptoms_submission(
        ["engine_overheating", "invalid_key"], "  Steam from hood  "
    )
    assert errs2 == []
    assert valid2 == ["engine_overheating"]
    assert notes2 == "Steam from hood"
