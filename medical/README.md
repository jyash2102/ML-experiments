# Medical Management System Using Machine Learning
**ML Lab Experiment 5 — College Practical Demonstration Project**

> ⚠️ **Educational & Ethical Disclaimer:**  
> This application is an educational prototype developed for academic and laboratory demonstration purposes. The machine learning model is trained on a historical educational dataset and provides non-clinical risk estimation. It must **never** be used as a medical diagnosis, clinical decision support system, or basis for patient treatment. Real clinical evaluations mandate certified laboratory diagnostic tests evaluated by qualified medical professionals.

---

## 1. Project Overview & Experiment Aim

- **Project Name:** Medical Management System Using Machine Learning
- **Course / Lab:** Machine Learning Laboratory (Experiment 5)
- **Domain:** Healthcare Management & Supervised Machine Learning
- **Primary Aim:** To build an end-to-end, full-stack hospital management web application integrated with a machine learning classification pipeline for assessing diabetes risk from patient biometric parameters.

### Problem Statement
Traditional healthcare administrative prototypes often remain isolated from analytical diagnostic tools, while many academic ML projects exist only as standalone Python scripts or Jupyter Notebooks without practical interface integration. This project bridges that gap by demonstrating how relational database management (SQLite), web server architectures (Flask), and machine learning pipelines (scikit-learn) combine into a unified, user-friendly healthcare workflow.

### Objectives
1. Provide an administrative dashboard displaying dynamic operational metrics (patient count, appointment totals, upcoming visits) calculated directly from SQLite records.
2. Implement full CRUD (Create, Read, Update, Delete) patient management with auto-generated unique IDs, strict server-side validation, and search capabilities.
3. Facilitate appointment scheduling with doctor allocation and status tracking (`Scheduled`, `Completed`, `Cancelled`).
4. Record outpatient clinical visits with symptoms, diagnoses, and physician notes.
5. Train and evaluate a Logistic Regression pipeline on the Pima Indians Diabetes dataset, properly addressing physiologically invalid zero measurements, and providing an interactive prediction interface with live probabilities and evaluation metrics.

---

## 2. Software and Hardware Requirements

### Software Requirements
- **Operating System:** Linux (Ubuntu 20.04+, Debian, Fedora, Arch) or any Unix-like environment
- **Language:** Python 3.10+ (tested on Python 3.14)
- **Web Framework:** Flask 3.x
- **Database Engine:** SQLite 3 (built into Python standard library)
- **Data Science Stack:**
  - `pandas` (Data loading and tabular transformation)
  - `scikit-learn` (Pipelines, preprocessing, imputation, scaling, Logistic Regression, evaluation metrics)
  - `matplotlib` (Automated confusion matrix heatmap generation)
- **Frontend:** HTML5, CSS3, Bootstrap 5.3, Bootstrap Icons
- **Runtime Dependencies:** Zero paid APIs, no cloud database, no Docker required. Runs 100% offline.

### Hardware Requirements
- **Processor:** 1.6 GHz dual-core CPU or higher (x86_64 / ARM64)
- **RAM:** 2 GB minimum (4 GB recommended)
- **Disk Space:** ~200 MB free disk space (including virtual environment)
- **Display:** Any standard display (responsive layout supports mobile, tablet, and desktop)

---

## 3. System Architecture & Module Descriptions

```
+---------------------------------------------------------------------------------+
|                                 Client Browser                                  |
|            Bootstrap 5 UI • Responsive Sidebar • Modals • Live Forms            |
+---------------------------------------------------------------------------------+
                                       │ HTTP / REST
                                       ▼
+---------------------------------------------------------------------------------+
|                                  Flask Server                                   |
|   app.py: Routing • Form Validation • Session CSRF Middleware • Flash Alerts   |
+---------------------------------------------------------------------------------+
            │                                                 │
            ▼ (SQL Queries via sqlite3)                       ▼ (Inference via pipeline)
+-----------------------+                         +-------------------------------+
|    database.py        |                         |         model.py              |
|  - patients           |                         |  - SimpleImputer (median)     |
|  - appointments       |                         |  - StandardScaler             |
|  - medical_records    |                         |  - LogisticRegression         |
|  (PRAGMA foreign_keys)|                         |  - Confusion Matrix Plot      |
+-----------------------+                         +-------------------------------+
            │                                                 │
            ▼                                                 ▼
     medical.db (SQLite)                              data/diabetes.csv
```

### Module Descriptions

- **Module A: Admin Dashboard (`/`)**  
  Aggregates hospital metrics dynamically from SQLite (total registered patients, total appointments, upcoming visits, recorded visits). Displays recent patient registrations and upcoming consultations with quick navigation links.

- **Module B: Patient Management (`/patients`, `/patients/new`, `/patients/<id>`)**  
  Generates sequential, unique patient identifiers (e.g., `P001`, `P002`). Validates demographic inputs (name, age 1–125, gender, contact number). Allows searching by ID or name, viewing full profile history, editing records, and deletion with a confirmation modal and cascading cleanup.

- **Module C: Appointment Management (`/appointments`, `/appointments/new`)**  
  Allows booking consultations for registered patients with hospital physicians. Supports real-time filtering by status (`Scheduled`, `Completed`, `Cancelled`) and date. Allows updating appointment statuses directly from the interface.

- **Module D: Clinical Medical Records (`/medical-records`)**  
  Allows recording outpatient clinical visits including visit date, reported symptoms, physician diagnosis, and clinical notes. Displays complete chronological visit histories.

- **Module E: Diabetes Risk Classification (`/predict`)**  
  Accepts 8 clinical biometric parameters. Executes a pre-fitted scikit-learn Logistic Regression pipeline with median imputation and feature standardization. Returns binary classification, estimated risk percentage, educational cautions, and held-out test evaluation metrics.

---

## 4. Database Schema Design

The SQLite database (`medical.db`) enables foreign key enforcement (`PRAGMA foreign_keys = ON;`) and uses cascading deletions to prevent orphaned records:

```sql
-- 1. Patients Table
CREATE TABLE patients (
    patient_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    age INTEGER NOT NULL,
    gender TEXT NOT NULL,
    contact TEXT NOT NULL,
    registered_on DATE NOT NULL
);

-- 2. Appointments Table
CREATE TABLE appointments (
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

-- 3. Medical Records Table
CREATE TABLE medical_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id TEXT NOT NULL,
    visit_date DATE NOT NULL,
    symptoms TEXT NOT NULL,
    diagnosis TEXT NOT NULL,
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
);
```

---

## 5. Dataset Source, Attributes & Population Limitations

### Data Origin & Attribution
- **Dataset:** Pima Indians Diabetes Database
- **Curated By:** National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK)
- **Local Path:** `data/diabetes.csv` (768 records, 9 columns)

### Feature Descriptions
| Feature | Type | Valid Range | Physiologically Invalid Zero? | Description |
|---|---|---|---|---|
| `Pregnancies` | Integer | 0 – 20 | No (0 is valid) | Number of times pregnant |
| `Glucose` | Numeric | 40 – 300 mg/dL | **Yes** (0 is missing) | Plasma glucose concentration at 2 hours in an OGTT |
| `BloodPressure`| Numeric | 40 – 140 mmHg | **Yes** (0 is missing) | Diastolic blood pressure |
| `SkinThickness`| Numeric | 0 – 99 mm | **Yes** (0 is missing) | Triceps skin fold thickness |
| `Insulin` | Numeric | 0 – 900 μU/mL | **Yes** (0 is missing) | 2-Hour serum insulin |
| `BMI` | Numeric | 10.0 – 70.0 kg/m² | **Yes** (0 is missing) | Body Mass Index: $\text{weight in kg} / (\text{height in m})^2$ |
| `DiabetesPedigreeFunction` | Numeric | 0.05 – 2.50 | No | Genetic family history score |
| `Age` | Integer | 21 – 120 years | No | Age in years |
| **`Outcome`** | Binary (0 / 1) | 0 or 1 | N/A | Target: 0 = Non-Diabetic, 1 = Diabetic |

### Documented Population Limitations
1. **Demographic Bias:** All subjects in this historical dataset were females of Pima Indian heritage aged at least 21 years old living near Phoenix, Arizona.
2. **Generalizability Constraint:** Learned decision boundaries may not generalize reliably to males, pediatric populations, or diverse global ethnic groups with different genetic and lifestyle risk profiles.
3. **Historical Context:** Collected in 1988 under specific clinical screening protocols; modern diagnostic standards rely heavily on HbA1c assays.

---

## 6. Machine Learning Pipeline & Algorithm Explanation

### Preprocessing & Missing Value Imputation
In raw medical data, equipment failures or omitted tests are frequently encoded as `0`. While `Pregnancies = 0` is medically valid, a blood pressure or glucose of `0` is physiologically incompatible with life.
- Fields treated as missing when `0`: `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`.
- Replaced with `np.nan` and median-imputed via `SimpleImputer(strategy='median')`.

### Feature Scaling
Logistic regression computes weighted sums ($z = \mathbf{w}^T\mathbf{x} + b$). Features with large scales (like Insulin up to 900) would unfairly dominate features with small scales (like Pedigree Function 0.05–2.5). We apply `StandardScaler()` to standardize all inputs to zero mean and unit variance ($z = \frac{x - \mu}{\sigma}$).

### Classification Algorithm: Logistic Regression
Logistic Regression is a supervised linear model for binary classification. It models the log-odds of the positive class as a linear combination of features and maps this to a probability using the sigmoid activation function:

$$P(Y=1 \mid \mathbf{x}) = \sigma(z) = \frac{1}{1 + e^{-(\mathbf{w}^T\mathbf{x} + b)}}$$

A probability threshold of $0.5$ separates Low Risk ($<50\%$) from High Risk ($\ge 50\%$).

### Strict Evaluation Protocol
- **Stratified Split:** 80% Training ($N=614$), 20% Held-Out Testing ($N=154$) using `random_state=42` and `stratify=y` to preserve the 35% diabetic class ratio.
- **No Data Leakage:** The imputer and scaler are fitted **only** on the training set and transform the test set. The model is **never** evaluated on data seen during training.

### Test Run Metrics
Metrics calculated on the 154 held-out test samples:
- **Accuracy:** ~70.8%
- **Precision:** ~60.0%
- **Recall (Sensitivity):** ~50.0%
- **F1-Score:** ~0.545
- **Confusion Matrix:** True Negative (TN) = 82, False Positive (FP) = 18, False Negative (FN) = 27, True Positive (TP) = 27

---

## 7. Installation & Running Instructions (Linux Terminal)

### Step 1: Navigate to the Medical Project Directory
```bash
cd "/home/rochak/ML Experiments/medical"
```

### Step 2: Virtual Environment Setup
If the virtual environment is already present, activate it:
```bash
source .venv/bin/activate
```
*(If setting up on a fresh machine: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`)*

### Step 3: Run the Verification Test Suite
Verify that all database tables, CRUD actions, ML pipelines, and Flask routes pass:
```bash
python test_system.py
```

### Step 4: Launch the Web Application
```bash
python app.py
```

Open your browser and navigate to:
**http://localhost:5000** or **http://127.0.0.1:5000**

---

## 8. Sample Demonstration Workflow for Lab Practical

1. **Dashboard Overview:**  
   Open `http://localhost:5000`. Show the lab examiner the live operational stat cards (patients, appointments, upcoming visits). Highlight that these are queried live from SQLite, not hardcoded.
2. **Register a Patient:**  
   Click **Register Patient** or navigate to `/patients/new`. Enter a new patient (e.g., Name: `Devika Roy`, Age: `42`, Gender: `Female`, Contact: `9876512345`). Show that the patient ID (`P005`) was generated sequentially.
3. **Search & Edit Patient:**  
   In the `/patients` directory, search for `Devika`. Click **View** to inspect her empty appointment and visit history. Click **Edit Details** to update her phone number.
4. **Schedule an Appointment:**  
   Navigate to `/appointments/new`. Select `Devika Roy`, assign `Dr. Rajesh Patel (Endocrinologist)`, set tomorrow's date and a time, and enter reason: `Routine diabetic screening`.
5. **Update Appointment Status:**  
   In `/appointments`, change her status from `Scheduled` to `Completed` using the status dropdown.
6. **File a Medical Visit Record:**  
   Navigate to `/medical-records`. Select `Devika Roy`, record symptoms (`Mild fatigue, high sugar levels`), diagnosis (`Pre-Diabetes Evaluation`), and doctor notes. Verify that the entry appears in her profile.
7. **Demonstrate ML Diabetes Classification:**  
   Navigate to `/predict`. Click **Load Low-Risk Sample** and show the result (Low Risk, ~3.5% probability). Click **Load High-Risk Sample** and show the result (High Risk, ~90.3% probability).
8. **Explain Model Performance & Confusion Matrix:**  
   Scroll down to the evaluation section on `/predict`. Show the examiner the Matplotlib-generated confusion matrix heatmap, and explain what Accuracy, Precision, Recall, and F1-Score represent.

---

## 9. Limitations & Future Improvements

- **Local SQLite Concurrency:** SQLite is ideal for single-node local prototypes; high-volume multi-user deployments would benefit from PostgreSQL or MySQL.
- **Ensemble Algorithms:** While Logistic Regression is highly interpretable, tree ensembles (Random Forest, XGBoost) could potentially improve recall on diabetic cases.
- **Multi-Factor Clinical Features:** Current inputs lack HbA1c, lipid profiles, and lifestyle factors (diet, smoking, exercise), which modern physicians use.
- **User Authentication & Role-Based Access:** Adding doctor, nurse, and admin roles with password hashing (`bcrypt`) would strengthen security for multi-department settings.

---

## 10. Viva Voce Questions & Answers

**Q1: Why did you choose Logistic Regression instead of Linear Regression?**  
*Answer:* Linear regression outputs continuous values ($-\infty$ to $+\infty$), which can predict nonsense probabilities below 0 or above 1. Logistic regression applies the sigmoid activation function $\sigma(z) = \frac{1}{1 + e^{-z}}$, bounding outputs strictly between 0 and 1, making it mathematically suitable for binary classification.

**Q2: What is the significance of the Confusion Matrix?**  
*Answer:* A confusion matrix reveals not just how many predictions were right, but *how* the model made mistakes. In a medical context, a False Negative (failing to detect a diabetic patient) is far more dangerous than a False Positive (a false alarm prompting further blood testing).

**Q3: Why is feature scaling (`StandardScaler`) necessary for Logistic Regression?**  
*Answer:* Logistic regression optimizes weights via gradient descent or numerical solvers. If one feature has values around 500 (Insulin) and another around 0.5 (Pedigree Function), the unscaled weights will converge inefficiently and features with large numerical magnitudes will dominate the regularization term.

**Q4: How did you handle zero values in the Pima dataset?**  
*Answer:* In the Pima dataset, zero is biologically impossible for Glucose, Blood Pressure, Skin Thickness, Insulin, and BMI. Rather than discarding these rows (which would lose over 40% of the dataset), we replaced those specific zeros with `NaN` and imputed them using the column medians via `SimpleImputer(strategy='median')`.

**Q5: Why is `Pregnancies = 0` not treated as missing?**  
*Answer:* Zero pregnancies is physiologically normal and valid for women who have never been pregnant, so it represents genuine clinical information rather than missing data.

**Q6: What does a Stratified Train-Test Split achieve?**  
*Answer:* The Pima dataset is imbalanced (approx. 65% non-diabetic, 35% diabetic). `stratify=y` ensures that both the training set and testing set have the exact same class proportion, preventing evaluation bias.

**Q7: Why must we never evaluate the model on the training data?**  
*Answer:* Evaluating on training data measures memorization (potential overfitting), not generalization. Evaluating on held-out test data provides an unbiased estimate of how the model will perform on previously unseen patient cases.

**Q8: What is the difference between Precision and Recall in medical screening?**  
*Answer:* Precision is $\frac{TP}{TP + FP}$ (out of all predicted positives, how many are true). Recall is $\frac{TP}{TP + FN}$ (out of all actual sick patients, how many were correctly detected). In healthcare screening, high recall is prioritized to minimize missed diagnoses.

**Q9: How are patient records and foreign keys protected in SQLite?**  
*Answer:* We explicitly execute `PRAGMA foreign_keys = ON;` on every database connection. When a patient is deleted, the `ON DELETE CASCADE` constraint automatically and safely removes associated appointments and medical records, preventing orphaned database records.

**Q10: Why are ML predictions not automatically written into patient medical diagnosis records?**  
*Answer:* Automated diagnostic writing violates medical ethics and liability protocols. ML models provide decision support estimates; only a licensed medical doctor can certify a clinical diagnosis after proper diagnostic tests.

**Q11: What is CSRF protection and how is it implemented here?**  
*Answer:* Cross-Site Request Forgery (CSRF) tricks a user's browser into executing unauthorized actions on a trusted site. We generate a cryptographically secure token (`secrets.token_hex(16)`) stored in the user's session, which must be submitted with and validated on every state-changing `POST` request.
