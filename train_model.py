"""Train Decision Tree & Random Forest models, evaluate, and save artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from ml.feature_spec import SYMPTOM_KEYS, SYMPTOM_LABEL_MAP


def _plot_confusion_matrix(cm: np.ndarray, labels: list[str], save_path: Path) -> None:
    """Save a dark-navy themed confusion matrix plot."""
    short_labels = [lbl.replace(" Problems", "").replace(" Failure", "") for lbl in labels]
    fig, ax = plt.subplots(figsize=(10, 8), facecolor="#0f172a")
    ax.set_facecolor("#0f172a")

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#cbd5e1")

    ax.set(
        xticks=np.arange(len(short_labels)),
        yticks=np.arange(len(short_labels)),
        xticklabels=short_labels,
        yticklabels=short_labels,
        ylabel="Actual Fault Category",
        xlabel="Predicted Fault Category",
        title="Random Forest Confusion Matrix (Synthetic Educational Test Set)",
    )
    ax.title.set_color("#f8fafc")
    ax.xaxis.label.set_color("#cbd5e1")
    ax.yaxis.label.set_color("#cbd5e1")
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#0f172a",
                fontsize=9,
                fontweight="bold",
            )

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor="#0f172a")
    plt.close(fig)


def _plot_feature_importance(
    importances: np.ndarray, feature_names: list[str], save_path: Path
) -> None:
    """Save top 15 global feature importances from the trained Random Forest."""
    # Aggregate one-hot features for cleaner display
    agg = {}
    for name, imp in zip(feature_names, importances):
        clean = name.split("__")[-1]
        if clean.startswith("fuel_type_"):
            key = "Vehicle Fuel Type"
        elif clean.startswith("transmission_type_"):
            key = "Transmission Type"
        elif clean == "vehicle_age":
            key = "Vehicle Age (Years)"
        elif clean == "mileage":
            key = "Vehicle Mileage"
        else:
            key = SYMPTOM_LABEL_MAP.get(clean, clean)
        agg[key] = agg.get(key, 0.0) + float(imp)

    sorted_items = sorted(agg.items(), key=lambda x: x[1], reverse=True)[:15]
    labels = [x[0] for x in sorted_items][::-1]
    values = [x[1] for x in sorted_items][::-1]

    fig, ax = plt.subplots(figsize=(9, 6), facecolor="#0f172a")
    ax.set_facecolor("#1e293b")
    ax.barh(labels, values, color="#3b82f6", edgecolor="#60a5fa")
    ax.set_title("Top Global Feature Importances (Random Forest)", color="#f8fafc", fontsize=12)
    ax.set_xlabel("Mean Decrease in Impurity", color="#cbd5e1")
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.25, color="#94a3b8")
    for spine in ax.spines.values():
        spine.set_color("#334155")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, facecolor="#0f172a")
    plt.close(fig)


def train_and_save(base_dir: Path | None = None) -> dict:
    """Train Decision Tree and Random Forest models across all datasets in ml/datasets/."""
    if base_dir is None:
        base_dir = Path(__file__).resolve().parent.parent

    datasets_dir = base_dir / "ml" / "datasets"
    csv_files = sorted(datasets_dir.glob("dataset_*.csv")) if datasets_dir.exists() else []

    if not csv_files:
        from ml.generate_dataset import generate_multi_datasets

        generate_multi_datasets(datasets_dir, num_datasets=100, rows_per_dataset=3000)
        csv_files = sorted(datasets_dir.glob("dataset_*.csv"))

    frames = [pd.read_csv(f) for f in csv_files]
    df = pd.concat(frames, ignore_index=True)

    categorical_cols = ["fuel_type", "transmission_type"]
    numeric_cols = ["vehicle_age", "mileage"]
    feature_cols = SYMPTOM_KEYS + numeric_cols + categorical_cols

    X = df[feature_cols]
    y = df["fault_category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("symptoms_num", "passthrough", SYMPTOM_KEYS + numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ]
    )

    X_train_enc = preprocessor.fit_transform(X_train)
    X_test_enc = preprocessor.transform(X_test)
    transformed_names = list(preprocessor.get_feature_names_out())

    # 1. Decision Tree Classifier
    dt_model = DecisionTreeClassifier(max_depth=14, min_samples_leaf=3, random_state=42)
    dt_model.fit(X_train_enc, y_train)
    dt_pred = dt_model.predict(X_test_enc)

    dt_metrics = {
        "accuracy": round(float(accuracy_score(y_test, dt_pred)), 4),
        "precision": round(float(precision_score(y_test, dt_pred, average="weighted")), 4),
        "recall": round(float(recall_score(y_test, dt_pred, average="weighted")), 4),
        "f1_score": round(float(f1_score(y_test, dt_pred, average="weighted")), 4),
    }

    # 2. Random Forest Classifier
    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=16,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train_enc, y_train)
    rf_pred = rf_model.predict(X_test_enc)

    rf_metrics = {
        "accuracy": round(float(accuracy_score(y_test, rf_pred)), 4),
        "precision": round(float(precision_score(y_test, rf_pred, average="weighted")), 4),
        "recall": round(float(recall_score(y_test, rf_pred, average="weighted")), 4),
        "f1_score": round(float(f1_score(y_test, rf_pred, average="weighted")), 4),
    }

    # Select best model (Random Forest is primary; fallback if DT beats it)
    best_model = rf_model if rf_metrics["f1_score"] >= dt_metrics["f1_score"] else dt_model
    best_name = (
        "Random Forest Classifier"
        if best_model is rf_model
        else "Decision Tree Classifier"
    )
    best_pred = rf_pred if best_model is rf_model else dt_pred

    labels = list(best_model.classes_)
    cm = confusion_matrix(y_test, best_pred, labels=labels)
    report = classification_report(y_test, best_pred, output_dict=True)

    # Save visual plots
    _plot_confusion_matrix(cm, labels, base_dir / "static" / "images" / "confusion_matrix.png")
    _plot_feature_importance(
        best_model.feature_importances_,
        transformed_names,
        base_dir / "static" / "images" / "feature_importance.png",
    )

    # Persist model and encoder bundle
    model_path = base_dir / "ml" / "model.pkl"
    encoder_path = base_dir / "ml" / "encoder.pkl"
    metrics_path = base_dir / "ml" / "metrics.json"

    joblib.dump(best_model, model_path)
    joblib.dump(
        {
            "preprocessor": preprocessor,
            "feature_cols": feature_cols,
            "transformed_names": transformed_names,
            "classes": labels,
            "model_name": best_name,
        },
        encoder_path,
    )

    metrics_payload = {
        "dataset_note": "Evaluated on a 20% holdout split of a 2,500-row synthetic educational dataset. Metrics reflect synthetic pattern consistency, not real-world workshop accuracy.",
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "selected_model": best_name,
        "decision_tree": dt_metrics,
        "random_forest": rf_metrics,
        "classification_report": report,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


if __name__ == "__main__":
    results = train_and_save()
    print("Training complete. Selected model:", results["selected_model"])
    print("Decision Tree metrics:", results["decision_tree"])
    print("Random Forest metrics:", results["random_forest"])
