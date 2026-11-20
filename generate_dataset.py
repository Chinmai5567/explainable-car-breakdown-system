"""Generate 100 distinct synthetic educational datasets (3,000+ rows each) for vehicle fault prediction.

Note: Because 100 distinct public real-world automotive datasets matching these
15 user-reported symptoms and 10 fault categories do not exist, this script
generates 100 clearly labelled synthetic educational fleet datasets with varied
operating profiles (age, mileage, fuel mix, and symptom co-occurrence noise).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from ml.feature_spec import (
    SYMPTOM_KEYS,
    FAULT_CATEGORIES,
    FUEL_TYPES,
    TRANSMISSION_TYPES,
)

FAULT_PROFILES = {
    "Battery and Electrical System Failure": {
        "weights": {
            "difficulty_starting": 0.90,
            "battery_warning_light": 0.88,
            "dim_headlights": 0.82,
            "check_engine_light": 0.25,
            "rough_idling": 0.15,
        },
        "fuel_probs": [0.40, 0.25, 0.15, 0.20],
        "trans_probs": [0.45, 0.30, 0.15, 0.10],
        "age_range": (2, 14),
        "mileage_range": (15000, 180000),
        "possible_cause": "Weak or sulfated 12V battery, failing alternator, or corroded terminal connections",
        "severity": "Moderate",
        "recommended_action": "Test battery resting voltage and alternator output; clean battery terminals or replace battery.",
    },
    "Engine Overheating": {
        "weights": {
            "engine_overheating": 0.94,
            "smoke_from_exhaust": 0.45,
            "fluid_leakage": 0.55,
            "check_engine_light": 0.50,
            "poor_acceleration": 0.35,
            "unusual_engine_noise": 0.30,
        },
        "fuel_probs": [0.45, 0.35, 0.18, 0.02],
        "trans_probs": [0.45, 0.30, 0.15, 0.10],
        "age_range": (3, 16),
        "mileage_range": (35000, 220000),
        "possible_cause": "Stuck-closed thermostat, failed radiator cooling fan, or severe coolant loss",
        "severity": "High",
        "recommended_action": "Pull over safely and turn off the engine immediately; arrange professional cooling inspection.",
    },
    "Cooling System Problems": {
        "weights": {
            "fluid_leakage": 0.88,
            "engine_overheating": 0.62,
            "unusual_engine_noise": 0.35,
            "check_engine_light": 0.28,
            "smoke_from_exhaust": 0.20,
        },
        "fuel_probs": [0.44, 0.34, 0.17, 0.05],
        "trans_probs": [0.45, 0.30, 0.15, 0.10],
        "age_range": (3, 15),
        "mileage_range": (30000, 200000),
        "possible_cause": "Cracked radiator hose, leaking water pump seal, or damaged radiator core",
        "severity": "Moderate",
        "recommended_action": "Check coolant reservoir level when the engine is completely cool and schedule pressure testing.",
    },
    "Fuel System Problems": {
        "weights": {
            "excessive_fuel_consumption": 0.85,
            "poor_acceleration": 0.78,
            "difficulty_starting": 0.60,
            "rough_idling": 0.65,
            "check_engine_light": 0.58,
            "fluid_leakage": 0.18,
        },
        "fuel_probs": [0.45, 0.35, 0.20, 0.00],
        "trans_probs": [0.45, 0.30, 0.15, 0.10],
        "age_range": (3, 15),
        "mileage_range": (30000, 210000),
        "possible_cause": "Clogged fuel injectors, dirty fuel filter, or weak fuel pump pressure",
        "severity": "Moderate",
        "recommended_action": "Inspect fuel filter and fuel pressure; avoid running the tank near empty.",
    },
    "Ignition System Problems": {
        "weights": {
            "difficulty_starting": 0.84,
            "rough_idling": 0.86,
            "check_engine_light": 0.72,
            "poor_acceleration": 0.55,
            "excessive_fuel_consumption": 0.45,
            "vehicle_vibration": 0.40,
        },
        "fuel_probs": [0.65, 0.10, 0.25, 0.00],
        "trans_probs": [0.50, 0.28, 0.12, 0.10],
        "age_range": (2, 14),
        "mileage_range": (25000, 190000),
        "possible_cause": "Worn spark plugs, failing ignition coils, or faulty crankshaft position sensor",
        "severity": "Moderate",
        "recommended_action": "Inspect spark plugs and ignition coils; schedule misfire diagnostic scan.",
    },
    "Brake System Problems": {
        "weights": {
            "brake_problems": 0.96,
            "vehicle_vibration": 0.52,
            "unusual_engine_noise": 0.20,
            "fluid_leakage": 0.30,
            "steering_difficulty": 0.22,
        },
        "fuel_probs": [0.40, 0.30, 0.15, 0.15],
        "trans_probs": [0.40, 0.35, 0.15, 0.10],
        "age_range": (1, 15),
        "mileage_range": (15000, 200000),
        "possible_cause": "Worn brake pads/rotors, air in hydraulic brake lines, or leaking brake caliper",
        "severity": "High",
        "recommended_action": "Avoid high-speed driving; have brake pads, rotors, and brake fluid inspected immediately.",
    },
    "Transmission Problems": {
        "weights": {
            "gear_slipping": 0.92,
            "poor_acceleration": 0.65,
            "vehicle_vibration": 0.55,
            "unusual_engine_noise": 0.48,
            "fluid_leakage": 0.38,
            "check_engine_light": 0.45,
        },
        "fuel_probs": [0.42, 0.38, 0.15, 0.05],
        "trans_probs": [0.25, 0.40, 0.20, 0.15],
        "age_range": (4, 16),
        "mileage_range": (45000, 240000),
        "possible_cause": "Low or degraded transmission fluid, worn clutch/bands, or faulty shift solenoid",
        "severity": "High",
        "recommended_action": "Check transmission fluid level/condition and arrange specialist transmission inspection.",
    },
    "Engine Performance Problems": {
        "weights": {
            "poor_acceleration": 0.86,
            "check_engine_light": 0.80,
            "unusual_engine_noise": 0.68,
            "rough_idling": 0.60,
            "excessive_fuel_consumption": 0.55,
            "vehicle_vibration": 0.42,
        },
        "fuel_probs": [0.45, 0.35, 0.20, 0.00],
        "trans_probs": [0.45, 0.30, 0.15, 0.10],
        "age_range": (3, 15),
        "mileage_range": (35000, 220000),
        "possible_cause": "Dirty mass airflow sensor, clogged air filter, or timing/compression irregularity",
        "severity": "Moderate",
        "recommended_action": "Inspect air intake filter and throttle body; schedule engine diagnostics.",
    },
    "Exhaust System Problems": {
        "weights": {
            "smoke_from_exhaust": 0.92,
            "excessive_fuel_consumption": 0.62,
            "check_engine_light": 0.72,
            "unusual_engine_noise": 0.55,
            "poor_acceleration": 0.42,
        },
        "fuel_probs": [0.40, 0.45, 0.15, 0.00],
        "trans_probs": [0.45, 0.30, 0.15, 0.10],
        "age_range": (4, 16),
        "mileage_range": (40000, 230000),
        "possible_cause": "Clogged catalytic converter, failing oxygen sensor, or exhaust manifold/muffler leak",
        "severity": "High",
        "recommended_action": "Ensure cabin ventilation and arrange exhaust & emission system inspection promptly.",
    },
    "Steering and Suspension Problems": {
        "weights": {
            "steering_difficulty": 0.93,
            "vehicle_vibration": 0.82,
            "fluid_leakage": 0.28,
            "unusual_engine_noise": 0.25,
        },
        "fuel_probs": [0.40, 0.30, 0.15, 0.15],
        "trans_probs": [0.40, 0.35, 0.15, 0.10],
        "age_range": (2, 15),
        "mileage_range": (25000, 210000),
        "possible_cause": "Low power steering fluid, worn tie rods/ball joints, misaligned wheels, or worn struts",
        "severity": "High",
        "recommended_action": "Drive cautiously at low speed and schedule immediate steering and alignment inspection.",
    },
}


def generate_single_dataset(
    samples_per_class: int = 300,
    seed: int = 42,
    noise_level: float = 0.04,
    mileage_shift: int = 0,
) -> pd.DataFrame:
    """Create one synthetic educational dataset (default 3,000 rows = 300 x 10 classes)."""
    rng = np.random.default_rng(seed)
    rows = []

    for fault in FAULT_CATEGORIES:
        profile = FAULT_PROFILES[fault]
        weights = profile["weights"]
        min_age, max_age = profile["age_range"]
        min_km, max_km = profile["mileage_range"]

        for _ in range(samples_per_class):
            row = {}
            for sym in SYMPTOM_KEYS:
                prob = weights.get(sym, noise_level)
                row[sym] = int(rng.random() < prob)

            top_symptoms = sorted(weights.items(), key=lambda x: x[1], reverse=True)
            if sum(row[k] for k, _ in top_symptoms[:2]) == 0:
                row[top_symptoms[0][0]] = 1

            row["fuel_type"] = rng.choice(FUEL_TYPES, p=profile["fuel_probs"])
            row["transmission_type"] = rng.choice(
                TRANSMISSION_TYPES, p=profile["trans_probs"]
            )
            row["vehicle_age"] = int(rng.integers(min_age, max_age + 1))
            row["mileage"] = max(
                1000, int(rng.integers(min_km, max_km + 1)) + mileage_shift
            )
            row["fault_category"] = fault
            row["possible_cause"] = profile["possible_cause"]
            row["severity"] = profile["severity"]
            row["recommended_action"] = profile["recommended_action"]
            rows.append(row)

    return pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def generate_multi_datasets(
    datasets_dir: Path,
    num_datasets: int = 100,
    rows_per_dataset: int = 3000,
    base_seed: int = 100,
) -> tuple[int, int]:
    """Generate `num_datasets` distinct CSV files with `rows_per_dataset` rows each."""
    datasets_dir.mkdir(parents=True, exist_ok=True)
    samples_per_class = rows_per_dataset // len(FAULT_CATEGORIES)
    total_rows = 0

    for idx in range(1, num_datasets + 1):
        # Vary background noise (0.025 to 0.065) and fleet mileage shift across cohorts
        noise = 0.025 + ((idx % 9) * 0.005)
        mileage_shift = ((idx % 7) - 3) * 4000
        df = generate_single_dataset(
            samples_per_class=samples_per_class,
            seed=base_seed + idx,
            noise_level=noise,
            mileage_shift=mileage_shift,
        )
        out_file = datasets_dir / f"dataset_{idx:03d}.csv"
        df.to_csv(out_file, index=False)
        total_rows += len(df)

    return num_datasets, total_rows


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    datasets_dir = base_dir / "ml" / "datasets"
    count, total = generate_multi_datasets(
        datasets_dir=datasets_dir, num_datasets=100, rows_per_dataset=3000
    )
    print(f"Generated {count} datasets ({total:,} total rows) in {datasets_dir}")
