"""
app.py — Flask web application controller
Medical Management System Using Machine Learning
"""
import os
import re
import secrets
from datetime import date, datetime

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session,
)

import database as db
from model import (
    train_and_evaluate,
    predict_diabetes_risk,
    DATASET_LIMITATIONS,
    METRIC_EXPLANATIONS,
)

app = Flask(__name__)
# Secret key: loaded from environment or fallback for local demo
app.secret_key = os.environ.get("SECRET_KEY", "med_dev_secret_key_college_lab_2026")

# 1. Initialize SQLite database and demo records
db.init_db()

# 2. Train and evaluate the Logistic Regression ML pipeline once at startup
try:
    model_pipeline, ml_metrics, dataset_info = train_and_evaluate()
except Exception as e:
    print(f"Warning: ML pipeline initialization error: {e}")
    model_pipeline, ml_metrics, dataset_info = None, {
        "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1_score": 0.0,
        "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0, "raw": []},
        "explanations": METRIC_EXPLANATIONS,
    }, {"total_samples": 0, "train_samples": 0, "test_samples": 0, "limitations": DATASET_LIMITATIONS}


# ─── CSRF Protection & Global Context ─────────────────────────────────────────

@app.before_request
def csrf_protect():
    """Ensure session CSRF token exists and validate state-changing POST requests."""
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_hex(16)

    if request.method == "POST":
        token = request.form.get("csrf_token")
        if not token or token != session.get("csrf_token"):
            flash("Session expired or invalid security token. Please try again.", "danger")
            return redirect(request.referrer or url_for("dashboard"))


@app.context_processor
def inject_globals():
    """Inject common attributes to all Jinja templates."""
    return {
        "current_date": date.today().strftime("%d %b %Y"),
        "csrf_token": session.get("csrf_token", ""),
    }


# ─── Module A: Admin Dashboard ────────────────────────────────────────────────

@app.route("/")
def dashboard():
    """Display hospital statistics, quick actions, and recent activities."""
    stats = db.get_dashboard_stats()
    return render_template(
        "dashboard.html",
        active_page="dashboard",
        stats=stats,
        ml_metrics=ml_metrics,
        dataset_info=dataset_info,
    )


# ─── Module B: Patient Management ─────────────────────────────────────────────

@app.route("/patients")
def list_patients():
    """Display registered patients with optional search query."""
    search_query = request.args.get("q", "").strip()
    patients = db.get_all_patients(search_query=search_query)
    return render_template(
        "patients.html",
        active_page="patients",
        patients=patients,
        search_query=search_query,
    )


@app.route("/patients/new", methods=["GET", "POST"])
def new_patient():
    """Register a new patient with validation."""
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        age_str = request.form.get("age", "").strip()
        gender = request.form.get("gender", "").strip()
        contact = request.form.get("contact", "").strip()
        patient_id = request.form.get("patient_id", "").strip() or db.generate_patient_id()

        errors = []
        if not name or len(name) < 2 or len(name) > 100:
            errors.append("Patient full name must be between 2 and 100 characters.")

        try:
            age = int(age_str)
            if not (1 <= age <= 125):
                errors.append("Age must be between 1 and 125 years.")
        except ValueError:
            errors.append("Age must be a valid whole number.")
            age = None

        if gender not in ["Male", "Female", "Other"]:
            errors.append("Please select a valid gender option.")

        # Phone regex: allows optional +, digits, spaces, hyphens, 7 to 15 chars
        if not contact or not re.match(r"^\+?[\d\s\-]{7,15}$", contact):
            errors.append("Please enter a valid contact number (7 to 15 digits).")

        # Prevent duplicate patient IDs
        if db.get_patient_by_id(patient_id):
            errors.append(f"Patient ID {patient_id} already exists in the system.")

        if errors:
            for err in errors:
                flash(err, "danger")
            return render_template(
                "patient_form.html",
                active_page="new_patient",
                patient=None,
                new_patient_id=patient_id,
                form_data=request.form,
            )

        db.add_patient(patient_id, name, age, gender, contact)
        flash(f"Patient {name} ({patient_id}) successfully registered.", "success")
        return redirect(url_for("list_patients"))

    new_patient_id = db.generate_patient_id()
    return render_template(
        "patient_form.html",
        active_page="new_patient",
        patient=None,
        new_patient_id=new_patient_id,
        form_data={},
    )


@app.route("/patients/<patient_id>")
def view_patient(patient_id):
    """View detailed patient profile, appointments, and medical visits."""
    patient = db.get_patient_by_id(patient_id)
    if not patient:
        flash(f"Patient {patient_id} not found.", "warning")
        return redirect(url_for("list_patients"))

    appointments = db.get_patient_appointments(patient_id)
    records = db.get_medical_records(patient_id)

    return render_template(
        "patient_details.html",
        active_page="patients",
        patient=patient,
        appointments=appointments,
        medical_records=records,
    )


@app.route("/patients/<patient_id>/edit", methods=["GET", "POST"])
def edit_patient(patient_id):
    """Edit existing patient details."""
    patient = db.get_patient_by_id(patient_id)
    if not patient:
        flash(f"Patient {patient_id} not found.", "warning")
        return redirect(url_for("list_patients"))

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        age_str = request.form.get("age", "").strip()
        gender = request.form.get("gender", "").strip()
        contact = request.form.get("contact", "").strip()

        errors = []
        if not name or len(name) < 2 or len(name) > 100:
            errors.append("Patient full name must be between 2 and 100 characters.")

        try:
            age = int(age_str)
            if not (1 <= age <= 125):
                errors.append("Age must be between 1 and 125 years.")
        except ValueError:
            errors.append("Age must be a valid whole number.")
            age = None

        if gender not in ["Male", "Female", "Other"]:
            errors.append("Please select a valid gender option.")

        if not contact or not re.match(r"^\+?[\d\s\-]{7,15}$", contact):
            errors.append("Please enter a valid contact number (7 to 15 digits).")

        if errors:
            for err in errors:
                flash(err, "danger")
            return render_template(
                "patient_form.html",
                active_page="patients",
                patient=patient,
                form_data=request.form,
            )

        db.update_patient(patient_id, name, age, gender, contact)
        flash(f"Patient profile for {name} ({patient_id}) updated successfully.", "success")
        return redirect(url_for("view_patient", patient_id=patient_id))

    return render_template(
        "patient_form.html",
        active_page="patients",
        patient=patient,
        form_data={},
    )


@app.route("/patients/<patient_id>/delete", methods=["POST"])
def delete_patient_route(patient_id):
    """Safely delete patient record and cascade related data."""
    patient = db.get_patient_by_id(patient_id)
    if not patient:
        flash("Patient not found.", "warning")
        return redirect(url_for("list_patients"))

    db.delete_patient(patient_id)
    flash(f"Patient {patient['name']} ({patient_id}) and related records deleted.", "success")
    return redirect(url_for("list_patients"))


# ─── Module C: Appointment Management ─────────────────────────────────────────

@app.route("/appointments")
def list_appointments():
    """Display appointments filtered by status or date."""
    status_filter = request.args.get("status", "All").strip()
    date_filter = request.args.get("date", "").strip()

    appointments = db.get_appointments(filter_status=status_filter, filter_date=date_filter)
    return render_template(
        "appointments.html",
        active_page="appointments",
        appointments=appointments,
        selected_status=status_filter,
        selected_date=date_filter,
    )


@app.route("/appointments/new", methods=["GET", "POST"])
def new_appointment():
    """Schedule a new appointment for a registered patient."""
    all_patients = db.get_all_patients()

    if request.method == "POST":
        patient_id = request.form.get("patient_id", "").strip()
        doctor_name = request.form.get("doctor_name", "").strip()
        app_date = request.form.get("appointment_date", "").strip()
        app_time = request.form.get("appointment_time", "").strip()
        reason = request.form.get("reason", "").strip()

        errors = []
        if not patient_id or not db.get_patient_by_id(patient_id):
            errors.append("Please select a valid registered patient.")

        if doctor_name not in db.DOCTORS:
            errors.append("Please choose an authorized hospital physician.")

        if not app_date:
            errors.append("Appointment date is required.")

        if not app_time:
            errors.append("Appointment time is required.")

        if not reason or len(reason) < 3:
            errors.append("Please state a brief reason for the appointment.")

        if errors:
            for err in errors:
                flash(err, "danger")
            return render_template(
                "appointment_form.html",
                active_page="new_appointment",
                patients=all_patients,
                doctors=db.DOCTORS,
                selected_patient_id=patient_id,
                form_data=request.form,
                default_date=str(date.today()),
            )

        db.add_appointment(patient_id, doctor_name, app_date, app_time, reason, "Scheduled")
        flash("Appointment successfully scheduled.", "success")
        return redirect(url_for("list_appointments"))

    preselected_patient = request.args.get("patient_id", "")
    return render_template(
        "appointment_form.html",
        active_page="new_appointment",
        patients=all_patients,
        doctors=db.DOCTORS,
        selected_patient_id=preselected_patient,
        form_data={},
        default_date=str(date.today()),
    )


@app.route("/appointments/<int:appointment_id>/status", methods=["POST"])
def update_appointment_status_route(appointment_id):
    """Change status of an appointment to Scheduled, Completed, or Cancelled."""
    new_status = request.form.get("status", "").strip()
    if new_status not in ["Scheduled", "Completed", "Cancelled"]:
        flash("Invalid appointment status value.", "danger")
        return redirect(url_for("list_appointments"))

    db.update_appointment_status(appointment_id, new_status)
    flash(f"Appointment #{appointment_id} updated to '{new_status}'.", "success")
    return redirect(request.referrer or url_for("list_appointments"))


# ─── Module D: Basic Medical Records ──────────────────────────────────────────

@app.route("/medical-records", methods=["GET", "POST"])
def medical_records():
    """Create and display patient medical visit records."""
    all_patients = db.get_all_patients()
    patient_id_filter = request.args.get("patient_id", "").strip()

    if request.method == "POST":
        patient_id = request.form.get("patient_id", "").strip()
        visit_date = request.form.get("visit_date", "").strip()
        symptoms = request.form.get("symptoms", "").strip()
        diagnosis = request.form.get("diagnosis", "").strip()
        notes = request.form.get("notes", "").strip()

        errors = []
        if not patient_id or not db.get_patient_by_id(patient_id):
            errors.append("Valid patient selection is required.")

        if not visit_date:
            errors.append("Visit date cannot be empty.")

        if not symptoms or len(symptoms) < 2:
            errors.append("Reported symptoms cannot be empty.")

        if not diagnosis or len(diagnosis) < 2:
            errors.append("Clinical diagnosis cannot be empty.")

        if errors:
            for err in errors:
                flash(err, "danger")
            records = db.get_medical_records()
            return render_template(
                "medical_records.html",
                active_page="medical_records",
                patients=all_patients,
                records=records,
                selected_patient_id=patient_id,
                form_data=request.form,
                default_date=str(date.today()),
            )

        db.add_medical_record(patient_id, visit_date, symptoms, diagnosis, notes)
        flash("Clinical visit record filed successfully.", "success")
        return redirect(url_for("medical_records", patient_id=patient_id))

    records = db.get_medical_records(patient_id=patient_id_filter if patient_id_filter else None)
    return render_template(
        "medical_records.html",
        active_page="medical_records",
        patients=all_patients,
        records=records,
        selected_patient_id=patient_id_filter,
        form_data={},
        default_date=str(date.today()),
    )


# ─── Module E: Diabetes Risk Classification Using ML ─────────────────────────

@app.route("/predict", methods=["GET", "POST"])
def predict():
    """Execute Logistic Regression prediction on patient clinical features."""
    result = None
    form_data = {}

    if request.method == "POST":
        form_data = request.form.to_dict()
        errors = []
        parsed_inputs = {}

        # 1. Validate Pregnancies
        try:
            val = int(request.form.get("Pregnancies", "").strip())
            if not (0 <= val <= 20):
                errors.append("Pregnancies count must be between 0 and 20.")
            parsed_inputs["Pregnancies"] = val
        except ValueError:
            errors.append("Pregnancies must be a whole number.")

        # 2. Validate Glucose
        try:
            val = float(request.form.get("Glucose", "").strip())
            if not (40 <= val <= 300):
                errors.append("Glucose level must be between 40 and 300 mg/dL.")
            parsed_inputs["Glucose"] = val
        except ValueError:
            errors.append("Glucose must be a numerical value.")

        # 3. Validate Blood Pressure
        try:
            val = float(request.form.get("BloodPressure", "").strip())
            if not (40 <= val <= 140):
                errors.append("Diastolic Blood Pressure must be between 40 and 140 mmHg.")
            parsed_inputs["BloodPressure"] = val
        except ValueError:
            errors.append("Blood Pressure must be a numerical value.")

        # 4. Validate Skin Thickness
        try:
            val = float(request.form.get("SkinThickness", "").strip())
            if not (0 <= val <= 99):
                errors.append("Skin Thickness must be between 0 and 99 mm.")
            parsed_inputs["SkinThickness"] = val
        except ValueError:
            errors.append("Skin Thickness must be a numerical value.")

        # 5. Validate Insulin
        try:
            val = float(request.form.get("Insulin", "").strip())
            if not (0 <= val <= 900):
                errors.append("Insulin level must be between 0 and 900 μU/mL.")
            parsed_inputs["Insulin"] = val
        except ValueError:
            errors.append("Insulin must be a numerical value.")

        # 6. Validate BMI
        try:
            val = float(request.form.get("BMI", "").strip())
            if not (10.0 <= val <= 70.0):
                errors.append("BMI must be between 10.0 and 70.0 kg/m².")
            parsed_inputs["BMI"] = val
        except ValueError:
            errors.append("BMI must be a numerical value.")

        # 7. Validate Diabetes Pedigree Function
        try:
            val = float(request.form.get("DiabetesPedigreeFunction", "").strip())
            if not (0.05 <= val <= 2.50):
                errors.append("Diabetes Pedigree Function must be between 0.05 and 2.50.")
            parsed_inputs["DiabetesPedigreeFunction"] = val
        except ValueError:
            errors.append("Diabetes Pedigree Function must be a decimal value.")

        # 8. Validate Age
        try:
            val = int(request.form.get("Age", "").strip())
            if not (21 <= val <= 120):
                errors.append("Age for this Pima-based model must be between 21 and 120 years.")
            parsed_inputs["Age"] = val
        except ValueError:
            errors.append("Age must be a valid whole number.")

        if errors:
            for err in errors:
                flash(err, "danger")
        else:
            if model_pipeline is not None:
                result = predict_diabetes_risk(model_pipeline, parsed_inputs)
            else:
                flash("ML model is not available. Check dataset and startup logs.", "danger")

    return render_template(
        "predict.html",
        active_page="predict",
        result=result,
        form_data=form_data,
        ml_metrics=ml_metrics,
        dataset_info=dataset_info,
    )


# ─── Entry Point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "False").lower() in ("true", "1")
    app.run(host="0.0.0.0", port=5000, debug=debug_mode)
