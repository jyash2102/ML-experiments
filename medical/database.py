"""
database.py — SQLite database access layer
Medical Management System Using Machine Learning
"""
import os
import sqlite3
from datetime import date

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "medical.db")

DOCTORS = [
    "Dr. Sarah Smith (General Physician)",
    "Dr. Rajesh Patel (Endocrinologist)",
    "Dr. Emily Johnson (Cardiologist)",
    "Dr. Michael Chang (Internal Medicine)",
]


def get_db_connection():
    """Create and return an SQLite connection with Row factory and FK enforcement."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db():
    """Initialize database schema and seed fictional demonstration data if empty."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # Table 1: Patients
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            patient_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            age INTEGER NOT NULL,
            gender TEXT NOT NULL,
            contact TEXT NOT NULL,
            registered_on DATE NOT NULL
        );
    """)

    # Table 2: Appointments
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS appointments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            doctor_name TEXT NOT NULL,
            appointment_date DATE NOT NULL,
            appointment_time TEXT NOT NULL,
            reason TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('Scheduled', 'Completed', 'Cancelled')),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
        );
    """)

    # Table 3: Medical Records
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS medical_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            visit_date DATE NOT NULL,
            symptoms TEXT NOT NULL,
            diagnosis TEXT NOT NULL,
            notes TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
        );
    """)

    # Seed demonstration records if database is freshly created
    cursor.execute("SELECT COUNT(*) FROM patients")
    patient_count = cursor.fetchone()[0]

    if patient_count == 0:
        demo_patients = [
            ("P001", "Aarav Sharma", 45, "Male", "9876543210", "2026-10-15"),
            ("P002", "Priya Patel", 34, "Female", "9823456781", "2026-10-18"),
            ("P003", "Rohan Verma", 58, "Male", "9712345678", "2026-10-20"),
            ("P004", "Ananya Iyer", 29, "Female", "9934567890", "2026-10-21"),
        ]
        cursor.executemany(
            "INSERT INTO patients (patient_id, name, age, gender, contact, registered_on) VALUES (?, ?, ?, ?, ?, ?)",
            demo_patients,
        )

        demo_appointments = [
            ("P001", "Dr. Sarah Smith (General Physician)", "2026-10-25", "10:00 AM", "Routine physical checkup & blood sugar evaluation", "Scheduled"),
            ("P002", "Dr. Rajesh Patel (Endocrinologist)", "2026-10-24", "11:30 AM", "Follow-up on fasting glucose levels", "Scheduled"),
            ("P003", "Dr. Michael Chang (Internal Medicine)", "2026-10-19", "02:00 PM", "High blood pressure review and medication check", "Completed"),
            ("P004", "Dr. Emily Johnson (Cardiologist)", "2026-10-17", "04:00 PM", "Consultation regarding heart palpitations", "Cancelled"),
        ]
        cursor.executemany(
            "INSERT INTO appointments (patient_id, doctor_name, appointment_date, appointment_time, reason, status) VALUES (?, ?, ?, ?, ?, ?)",
            demo_appointments,
        )

        demo_records = [
            ("P003", "2026-10-19", "Occasional headache, dizziness, fatigue", "Stage 1 Hypertension", "Advised low-sodium diet and 30 minutes daily walking. Review in 1 month."),
            ("P001", "2026-09-15", "Mild fever, sore throat, nasal congestion", "Acute Viral Pharyngitis", "Hydration, warm saline gargles, and symptomatic paracetamol advised."),
            ("P002", "2026-08-10", "Periodic fatigue and increased thirst", "Impaired Fasting Glycemia", "Recommended laboratory HbA1c test and dietary modifications. Monitored regularly."),
        ]
        cursor.executemany(
            "INSERT INTO medical_records (patient_id, visit_date, symptoms, diagnosis, notes) VALUES (?, ?, ?, ?, ?)",
            demo_records,
        )

    conn.commit()
    conn.close()


# ─── Patient Queries ──────────────────────────────────────────────────────────

def generate_patient_id():
    """Generate sequential, unique patient ID (e.g., P001, P002)."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT patient_id FROM patients")
    rows = cursor.fetchall()
    conn.close()

    numbers = []
    for (pid,) in rows:
        if pid.startswith("P") and pid[1:].isdigit():
            numbers.append(int(pid[1:]))

    next_num = max(numbers, default=0) + 1
    return f"P{next_num:03d}"


def get_all_patients(search_query=None):
    """Retrieve patients, optionally filtered by ID or Name."""
    conn = get_db_connection()
    cursor = conn.cursor()
    if search_query:
        pattern = f"%{search_query.strip()}%"
        cursor.execute(
            "SELECT * FROM patients WHERE patient_id LIKE ? OR name LIKE ? ORDER BY registered_on DESC, patient_id DESC",
            (pattern, pattern),
        )
    else:
        cursor.execute("SELECT * FROM patients ORDER BY registered_on DESC, patient_id DESC")
    patients = cursor.fetchall()
    conn.close()
    return patients


def get_patient_by_id(patient_id):
    """Retrieve a single patient by ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,))
    patient = cursor.fetchone()
    conn.close()
    return patient


def add_patient(patient_id, name, age, gender, contact, registered_on=None):
    """Insert a new patient with parameterized query."""
    if not registered_on:
        registered_on = str(date.today())
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO patients (patient_id, name, age, gender, contact, registered_on) VALUES (?, ?, ?, ?, ?, ?)",
        (patient_id, name, age, gender, contact, registered_on),
    )
    conn.commit()
    conn.close()


def update_patient(patient_id, name, age, gender, contact):
    """Update patient details."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE patients SET name = ?, age = ?, gender = ?, contact = ? WHERE patient_id = ?",
        (name, age, gender, contact, patient_id),
    )
    conn.commit()
    conn.close()


def delete_patient(patient_id):
    """Delete patient and cascade delete associated records/appointments."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM patients WHERE patient_id = ?", (patient_id,))
    conn.commit()
    conn.close()


# ─── Appointment Queries ──────────────────────────────────────────────────────

def get_appointments(filter_status=None, filter_date=None):
    """Retrieve appointments with patient names, with optional status and date filters."""
    conn = get_db_connection()
    cursor = conn.cursor()
    query = """
        SELECT a.*, p.name AS patient_name
        FROM appointments a
        JOIN patients p ON a.patient_id = p.patient_id
    """
    conditions = []
    params = []

    if filter_status and filter_status != "All":
        conditions.append("a.status = ?")
        params.append(filter_status)

    if filter_date:
        conditions.append("a.appointment_date = ?")
        params.append(filter_date)

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY a.appointment_date DESC, a.appointment_time DESC"
    cursor.execute(query, params)
    appointments = cursor.fetchall()
    conn.close()
    return appointments


def get_patient_appointments(patient_id):
    """Retrieve appointments specifically for one patient."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM appointments WHERE patient_id = ? ORDER BY appointment_date DESC, appointment_time DESC",
        (patient_id,),
    )
    appointments = cursor.fetchall()
    conn.close()
    return appointments


def add_appointment(patient_id, doctor_name, appointment_date, appointment_time, reason, status="Scheduled"):
    """Schedule a new appointment."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO appointments (patient_id, doctor_name, appointment_date, appointment_time, reason, status) VALUES (?, ?, ?, ?, ?, ?)",
        (patient_id, doctor_name, appointment_date, appointment_time, reason, status),
    )
    conn.commit()
    conn.close()


def update_appointment_status(appointment_id, new_status):
    """Update appointment status (Scheduled / Completed / Cancelled)."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE appointments SET status = ? WHERE id = ?",
        (new_status, appointment_id),
    )
    conn.commit()
    conn.close()


# ─── Medical Records Queries ──────────────────────────────────────────────────

def get_medical_records(patient_id=None):
    """Retrieve medical visit records with patient names, optionally filtered by patient."""
    conn = get_db_connection()
    cursor = conn.cursor()
    if patient_id:
        cursor.execute(
            """
            SELECT m.*, p.name AS patient_name
            FROM medical_records m
            JOIN patients p ON m.patient_id = p.patient_id
            WHERE m.patient_id = ?
            ORDER BY m.visit_date DESC, m.id DESC
            """,
            (patient_id,),
        )
    else:
        cursor.execute(
            """
            SELECT m.*, p.name AS patient_name
            FROM medical_records m
            JOIN patients p ON m.patient_id = p.patient_id
            ORDER BY m.visit_date DESC, m.id DESC
            """
        )
    records = cursor.fetchall()
    conn.close()
    return records


def add_medical_record(patient_id, visit_date, symptoms, diagnosis, notes=""):
    """Insert a new clinical visit record."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO medical_records (patient_id, visit_date, symptoms, diagnosis, notes) VALUES (?, ?, ?, ?, ?)",
        (patient_id, visit_date, symptoms, diagnosis, notes),
    )
    conn.commit()
    conn.close()


# ─── Dashboard Stats ──────────────────────────────────────────────────────────

def get_dashboard_stats():
    """Calculate aggregate statistics dynamically from SQLite."""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM patients")
    total_patients = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM appointments")
    total_appointments = cursor.fetchone()[0]

    today_str = str(date.today())
    cursor.execute(
        "SELECT COUNT(*) FROM appointments WHERE status = 'Scheduled' AND appointment_date >= ?",
        (today_str,),
    )
    upcoming_appointments = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM medical_records")
    total_visits = cursor.fetchone()[0]

    cursor.execute("SELECT * FROM patients ORDER BY registered_on DESC, patient_id DESC LIMIT 5")
    recent_patients = cursor.fetchall()

    cursor.execute(
        """
        SELECT a.*, p.name AS patient_name
        FROM appointments a
        JOIN patients p ON a.patient_id = p.patient_id
        WHERE a.status = 'Scheduled' AND a.appointment_date >= ?
        ORDER BY a.appointment_date ASC, a.appointment_time ASC
        LIMIT 5
        """,
        (today_str,),
    )
    upcoming_list = cursor.fetchall()

    conn.close()

    return {
        "total_patients": total_patients,
        "total_appointments": total_appointments,
        "upcoming_appointments": upcoming_appointments,
        "total_visits": total_visits,
        "recent_patients": recent_patients,
        "upcoming_list": upcoming_list,
    }
