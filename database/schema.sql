-- ============================================================================
-- Explainable Car Breakdown Assistant - MySQL Database Schema
-- Software-Only AI/ML Vehicle Fault Detection & Diagnostic System
-- ============================================================================

CREATE DATABASE IF NOT EXISTS car_breakdown_assistant
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE car_breakdown_assistant;

-- 1. Users Table
CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    full_name VARCHAR(120) NOT NULL,
    email VARCHAR(180) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;

-- 2. Vehicles Table
CREATE TABLE IF NOT EXISTS vehicles (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    manufacturer VARCHAR(80) NOT NULL,
    model VARCHAR(80) NOT NULL,
    manufacturing_year INT NOT NULL,
    fuel_type ENUM('Petrol', 'Diesel', 'CNG', 'Electric') NOT NULL,
    transmission_type VARCHAR(40) NOT NULL,
    mileage INT NOT NULL DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_vehicles_user
        FOREIGN KEY (user_id) REFERENCES users(id)
        ON DELETE CASCADE
) ENGINE=InnoDB;

-- 3. Diagnoses Table
CREATE TABLE IF NOT EXISTS diagnoses (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    vehicle_id INT NULL,
    predicted_fault VARCHAR(120) NOT NULL,
    confidence_score DECIMAL(5, 2) NOT NULL,
    severity_level ENUM('Low', 'Moderate', 'High') NOT NULL,
    safety_warning TEXT NULL,
    user_notes TEXT NULL,
    explanation_summary TEXT NOT NULL,
    shap_data_json LONGTEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_diagnoses_user
        FOREIGN KEY (user_id) REFERENCES users(id)
        ON DELETE CASCADE,
    CONSTRAINT fk_diagnoses_vehicle
        FOREIGN KEY (vehicle_id) REFERENCES vehicles(id)
        ON DELETE SET NULL
) ENGINE=InnoDB;

-- 4. Diagnosis Symptoms Table
CREATE TABLE IF NOT EXISTS diagnosis_symptoms (
    id INT AUTO_INCREMENT PRIMARY KEY,
    diagnosis_id INT NOT NULL,
    symptom_key VARCHAR(80) NOT NULL,
    symptom_label VARCHAR(120) NOT NULL,
    symptom_present TINYINT(1) NOT NULL DEFAULT 1,
    CONSTRAINT fk_symptoms_diagnosis
        FOREIGN KEY (diagnosis_id) REFERENCES diagnoses(id)
        ON DELETE CASCADE
) ENGINE=InnoDB;

-- 5. Recommendations Table
CREATE TABLE IF NOT EXISTS recommendations (
    id INT AUTO_INCREMENT PRIMARY KEY,
    diagnosis_id INT NOT NULL,
    possible_causes_json TEXT NOT NULL,
    troubleshooting_steps_json TEXT NOT NULL,
    next_steps TEXT NOT NULL,
    professional_inspection_required TINYINT(1) NOT NULL DEFAULT 1,
    preventive_tips_json TEXT NOT NULL,
    CONSTRAINT fk_recommendations_diagnosis
        FOREIGN KEY (diagnosis_id) REFERENCES diagnoses(id)
        ON DELETE CASCADE
) ENGINE=InnoDB;

-- 6. Maintenance Records Table
CREATE TABLE IF NOT EXISTS maintenance_records (
    id INT AUTO_INCREMENT PRIMARY KEY,
    vehicle_id INT NOT NULL,
    user_id INT NOT NULL,
    service_date DATE NOT NULL,
    service_type VARCHAR(120) NOT NULL,
    mileage_at_service INT NOT NULL DEFAULT 0,
    notes TEXT NULL,
    cost DECIMAL(10, 2) NULL DEFAULT 0.00,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT fk_maintenance_vehicle
        FOREIGN KEY (vehicle_id) REFERENCES vehicles(id)
        ON DELETE CASCADE,
    CONSTRAINT fk_maintenance_user
        FOREIGN KEY (user_id) REFERENCES users(id)
        ON DELETE CASCADE
) ENGINE=InnoDB;

-- Helpful indexes for analytics & history queries
CREATE INDEX idx_vehicles_user ON vehicles(user_id);
CREATE INDEX idx_diagnoses_user_created ON diagnoses(user_id, created_at);
CREATE INDEX idx_diagnoses_fault ON diagnoses(predicted_fault);
CREATE INDEX idx_diagnoses_severity ON diagnoses(severity_level);
CREATE INDEX idx_symptoms_diagnosis ON diagnosis_symptoms(diagnosis_id);
CREATE INDEX idx_maintenance_vehicle ON maintenance_records(vehicle_id);
