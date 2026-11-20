"""Application configuration for Explainable Car Breakdown Assistant."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    """Base configuration."""

    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-explainable-car-assistant-change-in-prod")
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"

    # Database configuration (MySQL primary; optional SQLite fallback for offline testing)
    DB_BACKEND = os.environ.get("DB_BACKEND", "mysql").lower()
    MYSQL_HOST = os.environ.get("MYSQL_HOST", "localhost")
    MYSQL_PORT = int(os.environ.get("MYSQL_PORT", "3306"))
    MYSQL_USER = os.environ.get("MYSQL_USER", "root")
    MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD", "")
    MYSQL_DATABASE = os.environ.get("MYSQL_DATABASE", "car_breakdown_assistant")

    SQLITE_PATH = os.environ.get(
        "SQLITE_PATH", str(BASE_DIR / "database" / "car_breakdown_local.db")
    )

    # Machine Learning artifact paths
    ML_DIR = BASE_DIR / "ml"
    DATASET_PATH = ML_DIR / "dataset.csv"
    MODEL_PATH = ML_DIR / "model.pkl"
    ENCODER_PATH = ML_DIR / "encoder.pkl"
    METRICS_PATH = ML_DIR / "metrics.json"

    # Static assets
    STATIC_DIR = BASE_DIR / "static"
    IMAGES_DIR = STATIC_DIR / "images"

    # Optional external LLM key for chatbot enhancement (app works 100% without it)
    OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

    # Optional Local Ollama LLM configuration (extra AI feature; graceful fallback if offline)
    OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
