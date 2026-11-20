"""Database abstraction layer supporting MySQL (primary) and SQLite (offline/test fallback)."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mysql.connector
from flask import current_app


class DatabaseManager:
    """Parameterized SQL operations across all 6 application tables."""

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}

    def _get_cfg(self, key: str, default: Any = None) -> Any:
        if key in self.config:
            return self.config[key]
        try:
            return current_app.config.get(key, default)
        except RuntimeError:
            return default

    @property
    def backend(self) -> str:
        return str(self._get_cfg("DB_BACKEND", "mysql")).lower()

    @contextmanager
    def get_connection(self):
        if self.backend == "sqlite":
            db_path = Path(self._get_cfg("SQLITE_PATH", "database/car_breakdown_local.db"))
            db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()
        else:
            conn = mysql.connector.connect(
                host=self._get_cfg("MYSQL_HOST", "localhost"),
                port=int(self._get_cfg("MYSQL_PORT", 3306)),
                user=self._get_cfg("MYSQL_USER", "root"),
                password=self._get_cfg("MYSQL_PASSWORD", ""),
                database=self._get_cfg("MYSQL_DATABASE", "car_breakdown_assistant"),
            )
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    def _adapt_query(self, sql: str) -> str:
        """Convert %s placeholders to ? when running on SQLite."""
        if self.backend == "sqlite":
            return sql.replace("%s", "?")
        return sql

    def _fetch_all(self, conn, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        adapted = self._adapt_query(sql)
        if self.backend == "sqlite":
            cur = conn.execute(adapted, params)
            return [dict(row) for row in cur.fetchall()]
        cur = conn.cursor(dictionary=True)
        cur.execute(adapted, params)
        rows = cur.fetchall()
        cur.close()
        return rows

    def _fetch_one(self, conn, sql: str, params: tuple = ()) -> dict[str, Any] | None:
        rows = self._fetch_all(conn, sql, params)
        return rows[0] if rows else None

    def _execute(self, conn, sql: str, params: tuple = ()) -> int:
        adapted = self._adapt_query(sql)
        if self.backend == "sqlite":
            cur = conn.execute(adapted, params)
            return int(cur.lastrowid or 0)
        cur = conn.cursor()
        cur.execute(adapted, params)
        last_id = int(cur.lastrowid or 0)
        cur.close()
        return last_id

    def init_sqlite_schema(self) -> None:
        """Initialize SQLite tables for offline/test environments."""
        if self.backend != "sqlite":
            return
        ddl = """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS vehicles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            manufacturer TEXT NOT NULL,
            model TEXT NOT NULL,
            manufacturing_year INTEGER NOT NULL,
            fuel_type TEXT NOT NULL,
            transmission_type TEXT NOT NULL,
            mileage INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS diagnoses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            vehicle_id INTEGER NULL,
            predicted_fault TEXT NOT NULL,
            confidence_score REAL NOT NULL,
            severity_level TEXT NOT NULL,
            safety_warning TEXT NULL,
            user_notes TEXT NULL,
            explanation_summary TEXT NOT NULL,
            shap_data_json TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
            FOREIGN KEY (vehicle_id) REFERENCES vehicles(id) ON DELETE SET NULL
        );
        CREATE TABLE IF NOT EXISTS diagnosis_symptoms (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            diagnosis_id INTEGER NOT NULL,
            symptom_key TEXT NOT NULL,
            symptom_label TEXT NOT NULL,
            symptom_present INTEGER NOT NULL DEFAULT 1,
            FOREIGN KEY (diagnosis_id) REFERENCES diagnoses(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            diagnosis_id INTEGER NOT NULL,
            possible_causes_json TEXT NOT NULL,
            troubleshooting_steps_json TEXT NOT NULL,
            next_steps TEXT NOT NULL,
            professional_inspection_required INTEGER NOT NULL DEFAULT 1,
            preventive_tips_json TEXT NOT NULL,
            FOREIGN KEY (diagnosis_id) REFERENCES diagnoses(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS maintenance_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            vehicle_id INTEGER NOT NULL,
            user_id INTEGER NOT NULL,
            service_date TEXT NOT NULL,
            service_type TEXT NOT NULL,
            mileage_at_service INTEGER NOT NULL DEFAULT 0,
            notes TEXT NULL,
            cost REAL DEFAULT 0.0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (vehicle_id) REFERENCES vehicles(id) ON DELETE CASCADE,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );
        """
        with self.get_connection() as conn:
            conn.executescript(ddl)

    # ---- Users ----
    def create_user(self, full_name: str, email: str, password_hash: str) -> int:
        with self.get_connection() as conn:
            return self._execute(
                conn,
                "INSERT INTO users (full_name, email, password_hash) VALUES (%s, %s, %s)",
                (full_name.strip(), email.strip().lower(), password_hash),
            )

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        with self.get_connection() as conn:
            return self._fetch_one(
                conn,
                "SELECT id, full_name, email, password_hash, created_at FROM users WHERE email = %s",
                (email.strip().lower(),),
            )

    def get_user_by_id(self, user_id: int) -> dict[str, Any] | None:
        with self.get_connection() as conn:
            return self._fetch_one(
                conn,
                "SELECT id, full_name, email, created_at FROM users WHERE id = %s",
                (user_id,),
            )

    # ---- Vehicles ----
    def add_vehicle(
        self,
        user_id: int,
        manufacturer: str,
        model: str,
        manufacturing_year: int,
        fuel_type: str,
        transmission_type: str,
        mileage: int,
    ) -> int:
        with self.get_connection() as conn:
            return self._execute(
                conn,
                """INSERT INTO vehicles
                   (user_id, manufacturer, model, manufacturing_year, fuel_type, transmission_type, mileage)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (user_id, manufacturer, model, manufacturing_year, fuel_type, transmission_type, mileage),
            )

    def get_user_vehicles(self, user_id: int) -> list[dict[str, Any]]:
        with self.get_connection() as conn:
            return self._fetch_all(
                conn,
                """SELECT id, user_id, manufacturer, model, manufacturing_year,
                          fuel_type, transmission_type, mileage, created_at
                   FROM vehicles WHERE user_id = %s ORDER BY created_at DESC""",
                (user_id,),
            )

    def get_vehicle_by_id(self, vehicle_id: int, user_id: int) -> dict[str, Any] | None:
        with self.get_connection() as conn:
            return self._fetch_one(
                conn,
                """SELECT id, user_id, manufacturer, model, manufacturing_year,
                          fuel_type, transmission_type, mileage, created_at
                   FROM vehicles WHERE id = %s AND user_id = %s""",
                (vehicle_id, user_id),
            )

    def delete_vehicle(self, vehicle_id: int, user_id: int) -> None:
        with self.get_connection() as conn:
            self._execute(
                conn,
                "DELETE FROM vehicles WHERE id = %s AND user_id = %s",
                (vehicle_id, user_id),
            )

    # ---- Maintenance Records ----
    def add_maintenance_record(
        self,
        vehicle_id: int,
        user_id: int,
        service_date: str,
        service_type: str,
        mileage_at_service: int,
        notes: str = "",
        cost: float = 0.0,
    ) -> int:
        with self.get_connection() as conn:
            return self._execute(
                conn,
                """INSERT INTO maintenance_records
                   (vehicle_id, user_id, service_date, service_type, mileage_at_service, notes, cost)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (vehicle_id, user_id, service_date, service_type, mileage_at_service, notes, cost),
            )

    def get_user_maintenance_records(self, user_id: int) -> list[dict[str, Any]]:
        with self.get_connection() as conn:
            return self._fetch_all(
                conn,
                """SELECT m.*, v.manufacturer, v.model, v.manufacturing_year
                   FROM maintenance_records m
                   JOIN vehicles v ON m.vehicle_id = v.id
                   WHERE m.user_id = %s
                   ORDER BY m.service_date DESC""",
                (user_id,),
            )

    # ---- Diagnoses, Symptoms, Recommendations ----
    def save_diagnosis(
        self,
        user_id: int,
        vehicle_id: int | None,
        predicted_fault: str,
        confidence_score: float,
        severity_level: str,
        safety_warning: str | None,
        user_notes: str,
        explanation_summary: str,
        shap_data: dict[str, Any],
        symptoms: list[dict[str, str]],
        recommendation: dict[str, Any],
    ) -> int:
        with self.get_connection() as conn:
            diag_id = self._execute(
                conn,
                """INSERT INTO diagnoses
                   (user_id, vehicle_id, predicted_fault, confidence_score, severity_level,
                    safety_warning, user_notes, explanation_summary, shap_data_json)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (
                    user_id,
                    vehicle_id,
                    predicted_fault,
                    confidence_score,
                    severity_level,
                    safety_warning,
                    user_notes,
                    explanation_summary,
                    json.dumps(shap_data),
                ),
            )

            for sym in symptoms:
                self._execute(
                    conn,
                    """INSERT INTO diagnosis_symptoms
                       (diagnosis_id, symptom_key, symptom_label, symptom_present)
                       VALUES (%s, %s, %s, %s)""",
                    (diag_id, sym["key"], sym["label"], 1),
                )

            self._execute(
                conn,
                """INSERT INTO recommendations
                   (diagnosis_id, possible_causes_json, troubleshooting_steps_json,
                    next_steps, professional_inspection_required, preventive_tips_json)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                (
                    diag_id,
                    json.dumps(recommendation.get("possible_causes", [])),
                    json.dumps(recommendation.get("troubleshooting_steps", [])),
                    recommendation.get("next_steps", ""),
                    1 if recommendation.get("professional_inspection_required", True) else 0,
                    json.dumps(recommendation.get("preventive_tips", [])),
                ),
            )
            return diag_id

    def get_diagnosis_detail(self, diagnosis_id: int, user_id: int) -> dict[str, Any] | None:
        with self.get_connection() as conn:
            diag = self._fetch_one(
                conn,
                """SELECT d.*, v.manufacturer, v.model, v.manufacturing_year,
                          v.fuel_type, v.transmission_type, v.mileage
                   FROM diagnoses d
                   LEFT JOIN vehicles v ON d.vehicle_id = v.id
                   WHERE d.id = %s AND d.user_id = %s""",
                (diagnosis_id, user_id),
            )
            if not diag:
                return None

            symptoms = self._fetch_all(
                conn,
                "SELECT symptom_key, symptom_label FROM diagnosis_symptoms WHERE diagnosis_id = %s",
                (diagnosis_id,),
            )
            rec = self._fetch_one(
                conn,
                "SELECT * FROM recommendations WHERE diagnosis_id = %s",
                (diagnosis_id,),
            )

            diag["shap_data"] = json.loads(diag["shap_data_json"])
            diag["symptoms"] = symptoms
            if rec:
                diag["recommendation"] = {
                    "possible_causes": json.loads(rec["possible_causes_json"]),
                    "troubleshooting_steps": json.loads(rec["troubleshooting_steps_json"]),
                    "next_steps": rec["next_steps"],
                    "professional_inspection_required": bool(rec["professional_inspection_required"]),
                    "preventive_tips": json.loads(rec["preventive_tips_json"]),
                }
            else:
                diag["recommendation"] = None
            return diag

    def get_user_diagnoses(self, user_id: int, limit: int = 50) -> list[dict[str, Any]]:
        with self.get_connection() as conn:
            rows = self._fetch_all(
                conn,
                """SELECT d.id, d.vehicle_id, d.predicted_fault, d.confidence_score,
                          d.severity_level, d.safety_warning, d.explanation_summary, d.created_at,
                          v.manufacturer, v.model, v.manufacturing_year
                   FROM diagnoses d
                   LEFT JOIN vehicles v ON d.vehicle_id = v.id
                   WHERE d.user_id = %s
                   ORDER BY d.created_at DESC
                   LIMIT %s""",
                (user_id, limit),
            )
            for row in rows:
                syms = self._fetch_all(
                    conn,
                    "SELECT symptom_label FROM diagnosis_symptoms WHERE diagnosis_id = %s",
                    (row["id"],),
                )
                row["symptom_labels"] = [s["symptom_label"] for s in syms]
            return rows

    def delete_diagnosis(self, diagnosis_id: int, user_id: int) -> bool:
        with self.get_connection() as conn:
            existing = self._fetch_one(
                conn,
                "SELECT id FROM diagnoses WHERE id = %s AND user_id = %s",
                (diagnosis_id, user_id),
            )
            if not existing:
                return False
            self._execute(
                conn,
                "DELETE FROM diagnoses WHERE id = %s AND user_id = %s",
                (diagnosis_id, user_id),
            )
            return True

    # ---- Analytics (Real DB Aggregations) ----
    def get_analytics_summary(self, user_id: int | None = None) -> dict[str, Any]:
        """Compute analytics from actual database records."""
        with self.get_connection() as conn:
            where = "WHERE user_id = %s" if user_id is not None else ""
            params = (user_id,) if user_id is not None else ()

            total_row = self._fetch_one(
                conn, f"SELECT COUNT(*) AS cnt FROM diagnoses {where}", params
            )
            total_diagnoses = int(total_row["cnt"]) if total_row else 0

            fault_dist = self._fetch_all(
                conn,
                f"""SELECT predicted_fault, COUNT(*) AS count
                    FROM diagnoses {where}
                    GROUP BY predicted_fault
                    ORDER BY count DESC""",
                params,
            )

            severity_dist = self._fetch_all(
                conn,
                f"""SELECT severity_level, COUNT(*) AS count
                    FROM diagnoses {where}
                    GROUP BY severity_level""",
                params,
            )

            if self.backend == "sqlite":
                month_expr = "strftime('%Y-%m', created_at)"
            else:
                month_expr = "DATE_FORMAT(created_at, '%Y-%m')"

            monthly_trends = self._fetch_all(
                conn,
                f"""SELECT {month_expr} AS month, COUNT(*) AS count
                    FROM diagnoses {where}
                    GROUP BY {month_expr}
                    ORDER BY month ASC""",
                params,
            )

            if user_id is not None:
                symptom_dist = self._fetch_all(
                    conn,
                    """SELECT ds.symptom_label, COUNT(*) AS count
                       FROM diagnosis_symptoms ds
                       JOIN diagnoses d ON ds.diagnosis_id = d.id
                       WHERE d.user_id = %s
                       GROUP BY ds.symptom_label
                       ORDER BY count DESC
                       LIMIT 10""",
                    (user_id,),
                )
            else:
                symptom_dist = self._fetch_all(
                    conn,
                    """SELECT symptom_label, COUNT(*) AS count
                       FROM diagnosis_symptoms
                       GROUP BY symptom_label
                       ORDER BY count DESC
                       LIMIT 10""",
                )

            return {
                "total_diagnoses": total_diagnoses,
                "fault_distribution": fault_dist,
                "severity_distribution": severity_dist,
                "monthly_trends": monthly_trends,
                "top_symptoms": symptom_dist,
            }
