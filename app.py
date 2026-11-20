"""Main Flask application for Explainable Car Breakdown Assistant."""

from __future__ import annotations

import json
from functools import wraps
from pathlib import Path

from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from config import Config
from ml.explain import explain_prediction
from ml.feature_spec import (
    FAULT_CATEGORIES,
    FUEL_TYPES,
    SYMPTOMS,
    SYMPTOM_LABEL_MAP,
    TRANSMISSION_TYPES,
    VEHICLE_CATALOG,
)
from ml.predict import predict_fault
from utils.chatbot import generate_chatbot_response
from utils.db import DatabaseManager
from utils.ollama_ai import check_ollama_status, generate_ollama_diagnosis_brief
from utils.recommendations import get_recommendations
from utils.severity import evaluate_severity
from utils.validators import (
    validate_registration,
    validate_symptoms_submission,
    validate_vehicle,
)


def create_app(test_config: dict | None = None) -> Flask:
    """Application factory."""
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    db = DatabaseManager()
    if app.config.get("DB_BACKEND") == "sqlite":
        with app.app_context():
            db.init_sqlite_schema()

    def login_required(view_func):
        @wraps(view_func)
        def wrapped(*args, **kwargs):
            if "user_id" not in session:
                flash("Please sign in to access that page.", "warning")
                return redirect(url_for("login", next=request.path))
            return view_func(*args, **kwargs)

        return wrapped

    @app.context_processor
    def inject_globals():
        return {
            "current_user": {
                "id": session.get("user_id"),
                "name": session.get("user_name"),
                "email": session.get("user_email"),
            }
            if "user_id" in session
            else None,
            "fault_categories": FAULT_CATEGORIES,
        }

    def _load_metrics() -> dict:
        metrics_path = Path(app.config["METRICS_PATH"])
        if metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    # 1. Landing Page
    @app.route("/")
    def index():
        return render_template("index.html", metrics=_load_metrics())

    # 2. Registration Page
    @app.route("/register", methods=["GET", "POST"])
    def register():
        if "user_id" in session:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            full_name = request.form.get("full_name", "")
            email = request.form.get("email", "")
            password = request.form.get("password", "")
            confirm_password = request.form.get("confirm_password", "")

            errors = validate_registration(full_name, email, password, confirm_password)
            if not errors and db.get_user_by_email(email):
                errors.append("An account with this email already exists.")

            if errors:
                for err in errors:
                    flash(err, "danger")
                return render_template("register.html", full_name=full_name, email=email), 400

            pw_hash = generate_password_hash(password, method="pbkdf2:sha256")
            user_id = db.create_user(full_name, email, pw_hash)
            session["user_id"] = user_id
            session["user_name"] = full_name.strip()
            session["user_email"] = email.strip().lower()
            flash("Account created! Welcome to Explainable Car Breakdown Assistant.", "success")
            return redirect(url_for("dashboard"))

        return render_template("register.html")

    # 3. Login & Logout
    @app.route("/login", methods=["GET", "POST"])
    def login():
        if "user_id" in session:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            email = request.form.get("email", "").strip()
            password = request.form.get("password", "")
            user = db.get_user_by_email(email) if email else None

            if not user or not check_password_hash(user["password_hash"], password):
                flash("Invalid email or password.", "danger")
                return render_template("login.html", email=email), 401

            session["user_id"] = user["id"]
            session["user_name"] = user["full_name"]
            session["user_email"] = user["email"]
            flash(f"Welcome back, {user['full_name']}!", "success")
            next_url = request.args.get("next")
            return redirect(next_url or url_for("dashboard"))

        return render_template("login.html")

    @app.route("/logout")
    def logout():
        session.clear()
        flash("You have been signed out.", "info")
        return redirect(url_for("index"))

    # 4. Main Dashboard
    @app.route("/dashboard")
    @login_required
    def dashboard():
        uid = session["user_id"]
        vehicles = db.get_user_vehicles(uid)
        recent_diagnoses = db.get_user_diagnoses(uid, limit=5)
        analytics = db.get_analytics_summary(uid)
        return render_template(
            "dashboard.html",
            vehicles=vehicles,
            recent_diagnoses=recent_diagnoses,
            analytics=analytics,
            metrics=_load_metrics(),
        )

    # 5. Vehicle Registration & Maintenance Records
    @app.route("/vehicles", methods=["GET", "POST"])
    @login_required
    def vehicles():
        uid = session["user_id"]
        if request.method == "POST":
            errors, cleaned = validate_vehicle(
                manufacturer=request.form.get("manufacturer", ""),
                model=request.form.get("model", ""),
                manufacturing_year=request.form.get("manufacturing_year", ""),
                fuel_type=request.form.get("fuel_type", ""),
                transmission_type=request.form.get("transmission_type", ""),
                mileage=request.form.get("mileage", ""),
            )
            if errors:
                for err in errors:
                    flash(err, "danger")
            else:
                db.add_vehicle(
                    user_id=uid,
                    manufacturer=cleaned["manufacturer"],
                    model=cleaned["model"],
                    manufacturing_year=cleaned["manufacturing_year"],
                    fuel_type=cleaned["fuel_type"],
                    transmission_type=cleaned["transmission_type"],
                    mileage=cleaned["mileage"],
                )
                flash("Vehicle registered successfully.", "success")
                return redirect(url_for("vehicles"))

        user_vehicles = db.get_user_vehicles(uid)
        maintenance = db.get_user_maintenance_records(uid)
        return render_template(
            "vehicle.html",
            vehicles=user_vehicles,
            maintenance_records=maintenance,
            fuel_types=FUEL_TYPES,
            transmission_types=TRANSMISSION_TYPES,
            vehicle_catalog=VEHICLE_CATALOG,
        )

    @app.route("/vehicles/delete/<int:vehicle_id>", methods=["POST"])
    @login_required
    def delete_vehicle(vehicle_id: int):
        db.delete_vehicle(vehicle_id, session["user_id"])
        flash("Vehicle removed.", "info")
        return redirect(url_for("vehicles"))

    @app.route("/maintenance/add", methods=["POST"])
    @login_required
    def add_maintenance():
        uid = session["user_id"]
        vehicle_id = request.form.get("vehicle_id", type=int)
        service_date = request.form.get("service_date", "").strip()
        service_type = request.form.get("service_type", "").strip()
        mileage_at_service = request.form.get("mileage_at_service", type=int) or 0
        cost = request.form.get("cost", type=float) or 0.0
        notes = request.form.get("notes", "").strip()

        if not vehicle_id or not db.get_vehicle_by_id(vehicle_id, uid):
            flash("Please select a valid registered vehicle.", "danger")
            return redirect(url_for("vehicles"))
        if not service_date or not service_type:
            flash("Service date and service type are required.", "danger")
            return redirect(url_for("vehicles"))

        db.add_maintenance_record(
            vehicle_id=vehicle_id,
            user_id=uid,
            service_date=service_date,
            service_type=service_type,
            mileage_at_service=mileage_at_service,
            notes=notes,
            cost=cost,
        )
        flash("Maintenance record added.", "success")
        return redirect(url_for("vehicles"))

    # 6. Smart Symptom Checker
    @app.route("/symptom-checker", methods=["GET", "POST"])
    @login_required
    def symptom_checker():
        uid = session["user_id"]
        user_vehicles = db.get_user_vehicles(uid)

        if request.method == "POST":
            selected_symptoms = request.form.getlist("symptoms")
            user_notes = request.form.get("user_notes", "")
            vehicle_id = request.form.get("vehicle_id", type=int)

            errors, valid_symptoms, cleaned_notes = validate_symptoms_submission(
                selected_symptoms, user_notes
            )
            if errors:
                for err in errors:
                    flash(err, "danger")
                return (
                    render_template(
                        "symptom_checker.html",
                        symptoms=SYMPTOMS,
                        vehicles=user_vehicles,
                        fuel_types=FUEL_TYPES,
                        transmission_types=TRANSMISSION_TYPES,
                        selected_symptoms=selected_symptoms,
                        user_notes=user_notes,
                    ),
                    400,
                )

            vehicle_info = None
            if vehicle_id:
                vehicle_info = db.get_vehicle_by_id(vehicle_id, uid)

            if not vehicle_info:
                vehicle_id = None
                vehicle_info = {
                    "fuel_type": request.form.get("adhoc_fuel_type", "Petrol"),
                    "transmission_type": request.form.get("adhoc_transmission", "Manual"),
                    "manufacturing_year": request.form.get("adhoc_year", type=int) or 2020,
                    "mileage": request.form.get("adhoc_mileage", type=int) or 45000,
                }

            base_dir = Path(__file__).resolve().parent
            prediction = predict_fault(valid_symptoms, vehicle_info, base_dir=base_dir)
            input_row = prediction["input_df"].iloc[0].to_dict()
            shap_result = explain_prediction(
                X_enc=prediction["X_enc"],
                input_df_row=input_row,
                predicted_fault=prediction["predicted_fault"],
                class_idx=prediction["class_index"],
                base_dir=base_dir,
            )
            severity_info = evaluate_severity(
                predicted_fault=prediction["predicted_fault"],
                selected_symptoms=valid_symptoms,
                confidence_score=prediction["confidence_score"],
            )
            rec = get_recommendations(prediction["predicted_fault"])

            shap_payload = {
                "top_candidates": prediction["top_candidates"],
                "contributions": shap_result["top_contributions"],
                "natural_language_explanation": shap_result["natural_language_explanation"],
                "model_name": prediction["model_name"],
            }
            symptom_records = [
                {"key": k, "label": SYMPTOM_LABEL_MAP[k]} for k in valid_symptoms
            ]

            diag_id = db.save_diagnosis(
                user_id=uid,
                vehicle_id=vehicle_id,
                predicted_fault=prediction["predicted_fault"],
                confidence_score=prediction["confidence_score"],
                severity_level=severity_info["severity_level"],
                safety_warning=severity_info["safety_warning"],
                user_notes=cleaned_notes,
                explanation_summary=shap_result["summary_text"],
                shap_data=shap_payload,
                symptoms=symptom_records,
                recommendation=rec,
            )

            return redirect(url_for("diagnosis_detail", diagnosis_id=diag_id))

        return render_template(
            "symptom_checker.html",
            symptoms=SYMPTOMS,
            vehicles=user_vehicles,
            fuel_types=FUEL_TYPES,
            transmission_types=TRANSMISSION_TYPES,
            selected_symptoms=[],
            user_notes="",
        )

    # 7. Diagnosis Results Page
    @app.route("/diagnosis/<int:diagnosis_id>")
    @login_required
    def diagnosis_detail(diagnosis_id: int):
        diag = db.get_diagnosis_detail(diagnosis_id, session["user_id"])
        if not diag:
            flash("Diagnosis record not found.", "warning")
            return redirect(url_for("history"))
        ollama_status = check_ollama_status(
            base_url=app.config["OLLAMA_BASE_URL"],
            preferred_model=app.config["OLLAMA_MODEL"],
        )
        return render_template("diagnosis.html", diag=diag, ollama_status=ollama_status)

    @app.route("/api/ollama/diagnose/<int:diagnosis_id>", methods=["POST"])
    @login_required
    def api_ollama_diagnose(diagnosis_id: int):
        diag = db.get_diagnosis_detail(diagnosis_id, session["user_id"])
        if not diag:
            return jsonify({"ok": False, "error": "Diagnosis record not found."}), 404
        result = generate_ollama_diagnosis_brief(
            diag=diag,
            base_url=app.config["OLLAMA_BASE_URL"],
            model=app.config["OLLAMA_MODEL"],
        )
        return jsonify(result)

    @app.route("/api/ollama/status")
    @login_required
    def api_ollama_status():
        return jsonify(
            check_ollama_status(
                base_url=app.config["OLLAMA_BASE_URL"],
                preferred_model=app.config["OLLAMA_MODEL"],
            )
        )

    # 8. AI Explanation Page (SHAP Deep-Dive + Live Simulator + Model Evaluation)
    @app.route("/explanation")
    @app.route("/explanation/<int:diagnosis_id>")
    @login_required
    def explanation_page(diagnosis_id: int | None = None):
        uid = session["user_id"]
        diag = None
        if diagnosis_id:
            diag = db.get_diagnosis_detail(diagnosis_id, uid)
        else:
            recent = db.get_user_diagnoses(uid, limit=1)
            if recent:
                diag = db.get_diagnosis_detail(recent[0]["id"], uid)
        return render_template(
            "explanation.html",
            diag=diag,
            metrics=_load_metrics(),
            all_symptoms=SYMPTOMS,
        )

    @app.route("/api/simulate-shap", methods=["POST"])
    @login_required
    def api_simulate_shap():
        payload = request.get_json(silent=True) or {}
        selected = payload.get("symptoms", [])
        errors, valid_symptoms, _ = validate_symptoms_submission(selected, "")
        if errors:
            return jsonify({"error": errors[0]}), 400

        vehicle_info = {
            "fuel_type": payload.get("fuel_type", "Petrol"),
            "transmission_type": payload.get("transmission_type", "Manual"),
            "manufacturing_year": int(payload.get("manufacturing_year", 2020)),
            "mileage": int(payload.get("mileage", 45000)),
        }
        base_dir = Path(__file__).resolve().parent
        pred = predict_fault(valid_symptoms, vehicle_info, base_dir=base_dir)
        shap_res = explain_prediction(
            X_enc=pred["X_enc"],
            input_df_row=pred["input_df"].iloc[0].to_dict(),
            predicted_fault=pred["predicted_fault"],
            class_idx=pred["class_index"],
            base_dir=base_dir,
        )
        sev = evaluate_severity(
            pred["predicted_fault"], valid_symptoms, pred["confidence_score"]
        )
        return jsonify(
            {
                "predicted_fault": pred["predicted_fault"],
                "confidence_score": pred["confidence_score"],
                "severity_level": sev["severity_level"],
                "safety_warning": sev["safety_warning"],
                "contributions": shap_res["top_contributions"],
                "natural_language_explanation": shap_res["natural_language_explanation"],
            }
        )

    # 9. AI Diagnostic Chatbot
    @app.route("/chatbot")
    @login_required
    def chatbot():
        recent = db.get_user_diagnoses(session["user_id"], limit=3)
        ollama_status = check_ollama_status(
            base_url=app.config["OLLAMA_BASE_URL"],
            preferred_model=app.config["OLLAMA_MODEL"],
        )
        return render_template(
            "chatbot.html",
            recent_diagnoses=recent,
            ollama_status=ollama_status,
        )

    @app.route("/api/chatbot", methods=["POST"])
    @login_required
    def api_chatbot():
        payload = request.get_json(silent=True) or {}
        message = payload.get("message", "")
        uid = session["user_id"]
        recent = db.get_user_diagnoses(uid, limit=3)
        vehicles = db.get_user_vehicles(uid)
        result = generate_chatbot_response(
            user_message=message,
            recent_diagnoses=recent,
            vehicles=vehicles,
            use_ollama=True,
            ollama_base_url=app.config["OLLAMA_BASE_URL"],
            ollama_model=app.config["OLLAMA_MODEL"],
        )
        return jsonify(result)

    # 10. Analytics Dashboard
    @app.route("/analytics")
    @login_required
    def analytics():
        uid = session["user_id"]
        user_stats = db.get_analytics_summary(uid)
        global_stats = db.get_analytics_summary(None)
        return render_template(
            "analytics.html",
            user_stats=user_stats,
            global_stats=global_stats,
        )

    # 11. Diagnosis History
    @app.route("/history")
    @login_required
    def history():
        records = db.get_user_diagnoses(session["user_id"], limit=100)
        return render_template("history.html", records=records)

    @app.route("/history/delete/<int:diagnosis_id>", methods=["POST"])
    @login_required
    def delete_diagnosis(diagnosis_id: int):
        deleted = db.delete_diagnosis(diagnosis_id, session["user_id"])
        if deleted:
            flash("Diagnosis record deleted.", "info")
        else:
            flash("Diagnosis record could not be deleted.", "warning")
        return redirect(url_for("history"))

    # 12. About Project Page
    @app.route("/about")
    def about():
        return render_template("about.html", metrics=_load_metrics())

    # Error Handlers
    @app.errorhandler(404)
    def not_found(e):
        return render_template("error.html", code=404, message="Page not found."), 404

    @app.errorhandler(500)
    def server_error(e):
        return (
            render_template(
                "error.html",
                code=500,
                message="An unexpected internal error occurred. Please try again.",
            ),
            500,
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
