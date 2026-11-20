"""Integration tests for database operations and Flask routes."""

import pytest
from app import create_app


@pytest.fixture()
def client(tmp_path):
    db_file = tmp_path / "test_car_assistant.db"
    app = create_app(
        {
            "TESTING": True,
            "DB_BACKEND": "sqlite",
            "SQLITE_PATH": str(db_file),
            "WTF_CSRF_ENABLED": False,
        }
    )
    with app.test_client() as test_client:
        yield test_client


def test_public_pages_load(client):
    assert client.get("/").status_code == 200
    assert client.get("/about").status_code == 200
    assert client.get("/login").status_code == 200
    assert client.get("/register").status_code == 200


def test_protected_routes_redirect_when_logged_out(client):
    for path in ["/dashboard", "/vehicles", "/symptom-checker", "/analytics", "/history", "/chatbot"]:
        res = client.get(path)
        assert res.status_code == 302
        assert "/login" in res.headers["Location"]


def test_full_end_to_end_user_workflow(client):
    # 1. Register user
    reg = client.post(
        "/register",
        data={
            "full_name": "Priya Nair",
            "email": "priya@example.com",
            "password": "password123",
            "confirm_password": "password123",
        },
        follow_redirects=True,
    )
    assert reg.status_code == 200
    assert b"Diagnostic Dashboard" in reg.data

    # 2. Register a vehicle
    veh = client.post(
        "/vehicles",
        data={
            "manufacturer": "Honda",
            "model": "City",
            "manufacturing_year": "2019",
            "fuel_type": "Petrol",
            "transmission_type": "Manual",
            "mileage": "52000",
        },
        follow_redirects=True,
    )
    assert veh.status_code == 200
    assert b"Honda City" in veh.data

    # 3. Run symptom checker -> ML + SHAP + DB persistence
    diag = client.post(
        "/symptom-checker",
        data={
            "symptoms": ["engine_overheating", "fluid_leakage"],
            "user_notes": "Temperature rises in traffic",
            "adhoc_fuel_type": "Petrol",
            "adhoc_transmission": "Manual",
            "adhoc_year": "2019",
            "adhoc_mileage": "52000",
        },
        follow_redirects=True,
    )
    assert diag.status_code == 200
    assert b"Critical Safety Warning" in diag.data
    assert b"SHAP Feature Contribution Chart" in diag.data

    # 4. Check explanation, analytics, history, and chatbot API
    assert client.get("/explanation").status_code == 200
    assert client.get("/analytics").status_code == 200
    hist = client.get("/history")
    assert hist.status_code == 200

    chat_res = client.post("/api/chatbot", json={"message": "What was my last diagnosis?"})
    assert chat_res.status_code == 200
    chat_json = chat_res.get_json()
    assert "reply" in chat_json
    assert "confidence" in chat_json["reply"].lower()

    # 5. Delete diagnosis record #1
    del_res = client.post("/history/delete/1", follow_redirects=True)
    assert del_res.status_code == 200
    assert b"Diagnosis record deleted" in del_res.data
