"""
test_system.py — Comprehensive verification test suite
Medical Management System Using Machine Learning
"""
import os
import sys
import sqlite3

# Ensure we import from current directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import database as db
from model import train_and_evaluate, predict_diabetes_risk
from app import app


def test_database_and_crud():
    print(">>> Testing Database & CRUD Operations...")
    db.init_db()

    # 1. Check tables
    conn = db.get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cursor.fetchall()]
    conn.close()
    assert "patients" in tables, "Table 'patients' missing"
    assert "appointments" in tables, "Table 'appointments' missing"
    assert "medical_records" in tables, "Table 'medical_records' missing"

    # 2. Check patient generation & add
    pid = db.generate_patient_id()
    assert pid.startswith("P"), f"Invalid generated ID: {pid}"
    db.add_patient(pid, "Test Patient", 30, "Female", "9998887776")

    retrieved = db.get_patient_by_id(pid)
    assert retrieved is not None, "Failed to retrieve added patient"
    assert retrieved["name"] == "Test Patient"

    # 3. Check update
    db.update_patient(pid, "Test Patient Updated", 31, "Female", "9998887770")
    retrieved_upd = db.get_patient_by_id(pid)
    assert retrieved_upd["name"] == "Test Patient Updated"
    assert retrieved_upd["age"] == 31

    # 4. Check appointment scheduling
    db.add_appointment(
        pid,
        db.DOCTORS[0],
        "2026-11-01",
        "09:30 AM",
        "Verification checkup",
        "Scheduled",
    )
    apps = db.get_patient_appointments(pid)
    assert len(apps) == 1, "Appointment not found for patient"
    app_id = apps[0]["id"]

    # 5. Check appointment status change
    db.update_appointment_status(app_id, "Completed")
    apps_after = db.get_patient_appointments(pid)
    assert apps_after[0]["status"] == "Completed"

    # 6. Check medical record creation
    db.add_medical_record(
        pid,
        "2026-11-01",
        "Mild fatigue",
        "Normal Routine Checkup",
        "All vitals within normal limits.",
    )
    records = db.get_medical_records(pid)
    assert len(records) == 1, "Medical record not found"
    assert records[0]["diagnosis"] == "Normal Routine Checkup"

    # 7. Check cascade deletion
    db.delete_patient(pid)
    assert db.get_patient_by_id(pid) is None, "Patient not deleted"
    assert len(db.get_patient_appointments(pid)) == 0, "Appointments not cascaded"
    assert len(db.get_medical_records(pid)) == 0, "Medical records not cascaded"

    print("✓ Database and CRUD verification passed.")


def test_ml_pipeline():
    print(">>> Testing Machine Learning Pipeline...")
    pipeline, metrics, info = train_and_evaluate()

    assert info["total_samples"] == 768, f"Expected 768 samples, got {info['total_samples']}"
    assert metrics["accuracy"] > 60.0, f"Unreasonably low accuracy: {metrics['accuracy']}"
    assert 0.0 <= metrics["precision"] <= 100.0
    assert 0.0 <= metrics["recall"] <= 100.0
    assert 0.0 <= metrics["f1_score"] <= 1.0

    cm = metrics["confusion_matrix"]
    assert (cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"]) == info["test_samples"]

    # Test inference
    low_sample = {
        "Pregnancies": 1, "Glucose": 85, "BloodPressure": 66, "SkinThickness": 29,
        "Insulin": 0, "BMI": 26.6, "DiabetesPedigreeFunction": 0.351, "Age": 31
    }
    low_out = predict_diabetes_risk(pipeline, low_sample)
    assert low_out["prediction"] == 0, f"Expected low risk, got {low_out}"
    assert low_out["is_risk"] is False

    high_sample = {
        "Pregnancies": 6, "Glucose": 168, "BloodPressure": 88, "SkinThickness": 34,
        "Insulin": 180, "BMI": 38.2, "DiabetesPedigreeFunction": 0.850, "Age": 54
    }
    high_out = predict_diabetes_risk(pipeline, high_sample)
    assert high_out["prediction"] == 1, f"Expected high risk, got {high_out}"
    assert high_out["is_risk"] is True

    print("✓ ML Pipeline and inference verification passed.")


def test_flask_routes():
    print(">>> Testing Flask Routes & CSRF Protection...")
    app.config["TESTING"] = True
    client = app.test_client()

    # 1. GET Dashboard
    res = client.get("/")
    assert res.status_code == 200
    assert b"Hospital Overview Dashboard" in res.data
    assert b"Total Patients" in res.data

    # 2. GET Patients
    res = client.get("/patients")
    assert res.status_code == 200
    assert b"Patient Directory" in res.data

    # 3. GET New Patient Form
    res = client.get("/patients/new")
    assert res.status_code == 200
    assert b"Register New Patient" in res.data

    # 4. POST New Patient (with CSRF via session)
    with client.session_transaction() as sess:
        sess["csrf_token"] = "test_csrf_token_123"

    new_pid = db.generate_patient_id()
    res = client.post(
        "/patients/new",
        data={
            "csrf_token": "test_csrf_token_123",
            "patient_id": new_pid,
            "name": "Integration Test Patient",
            "age": "40",
            "gender": "Male",
            "contact": "9876500000",
        },
        follow_redirects=True,
    )
    assert res.status_code == 200
    assert b"Integration Test Patient" in res.data

    # 5. GET Patient Details
    res = client.get(f"/patients/{new_pid}")
    assert res.status_code == 200
    assert b"Integration Test Patient" in res.data

    # 6. GET Appointments
    res = client.get("/appointments")
    assert res.status_code == 200
    assert b"Appointment Management" in res.data

    # 7. POST Schedule Appointment
    res = client.post(
        "/appointments/new",
        data={
            "csrf_token": "test_csrf_token_123",
            "patient_id": new_pid,
            "doctor_name": db.DOCTORS[0],
            "appointment_date": "2026-11-15",
            "appointment_time": "11:00",
            "reason": "Blood sugar review",
        },
        follow_redirects=True,
    )
    assert res.status_code == 200
    assert b"Appointment successfully scheduled." in res.data

    # 8. POST Medical Record
    res = client.post(
        "/medical-records",
        data={
            "csrf_token": "test_csrf_token_123",
            "patient_id": new_pid,
            "visit_date": "2026-11-15",
            "symptoms": "Thirst, tiredness",
            "diagnosis": "Borderline Glycemia",
            "notes": "Advised diet control.",
        },
        follow_redirects=True,
    )
    assert res.status_code == 200
    assert b"Clinical visit record filed successfully." in res.data

    # 9. GET Predict Page
    res = client.get("/predict")
    assert res.status_code == 200
    assert b"Diabetes Risk Classification" in res.data
    assert b"Matplotlib Confusion Matrix Heatmap" in res.data

    # 10. POST Predict Page (ML Inference)
    res = client.post(
        "/predict",
        data={
            "csrf_token": "test_csrf_token_123",
            "Pregnancies": "6",
            "Glucose": "170",
            "BloodPressure": "90",
            "SkinThickness": "35",
            "Insulin": "180",
            "BMI": "39.0",
            "DiabetesPedigreeFunction": "0.95",
            "Age": "52",
        },
    )
    assert res.status_code == 200
    assert b"High Risk (Diabetes Indicated)" in res.data

    # 11. Clean up test patient
    db.delete_patient(new_pid)

    print("✓ All Flask routes and integrations passed.")


if __name__ == "__main__":
    test_database_and_crud()
    test_ml_pipeline()
    test_flask_routes()
    print("\n🎉 ALL SYSTEM VERIFICATIONS PASSED SUCCESSFULLY!")
