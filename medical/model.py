"""
model.py — Logistic Regression pipeline and evaluation module
Medical Management System Using Machine Learning
Dataset: Pima Indians Diabetes Database (NIDDK)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server generation
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "diabetes.csv")
PLOT_PATH = os.path.join(BASE_DIR, "static", "images", "confusion_matrix.png")

# Features & target in the Pima Indians Diabetes dataset
FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET = "Outcome"

# Fields where 0 is physiologically invalid and represents missing clinical data
ZERO_INVALID_FIELDS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

# Human-friendly metric explanations for college lab viva
METRIC_EXPLANATIONS = {
    "accuracy": "Overall proportion of correct predictions across all test patients (both diabetic and non-diabetic).",
    "precision": "Out of all patients the model flagged as High Risk, what percentage actually had diabetes (minimizes false alarms).",
    "recall": "Out of all patients who truly had diabetes, what percentage the model correctly detected (minimizes missed diagnoses).",
    "f1_score": "The harmonic mean of Precision and Recall, providing a balanced metric when classes are imbalanced.",
    "confusion_matrix": "A 2x2 contingency table showing True Negatives, False Positives, False Negatives, and True Positives.",
}

DATASET_LIMITATIONS = (
    "The model is trained on the Pima Indians Diabetes Database (National Institute of Diabetes "
    "and Digestive and Kidney Diseases). All patients in this historical dataset are females at least "
    "21 years old of Pima Indian descent. Consequently, the model's learned associations may not "
    "accurately generalize to males, children, or other global ethnic populations. This system is an "
    "educational demonstration and must never replace clinical diagnosis by a physician."
)


def generate_confusion_matrix_plot(cm, save_path=PLOT_PATH):
    """Plot and save a clean, labeled confusion matrix using Matplotlib."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4.2), dpi=150)

    # Display matrix
    cax = ax.matshow(cm, cmap="Blues", alpha=0.8)
    fig.colorbar(cax, fraction=0.046, pad=0.04)

    # Annotate cells with TN, FP, FN, TP labels and counts
    cell_labels = [
        [f"True Neg (TN)\n{cm[0, 0]}", f"False Pos (FP)\n{cm[0, 1]}"],
        [f"False Neg (FN)\n{cm[1, 0]}", f"True Pos (TP)\n{cm[1, 1]}"],
    ]

    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > (cm.max() / 2) else "black"
            ax.text(j, i, cell_labels[i][j], ha="center", va="center", color=color, fontsize=10, weight="bold")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Low Risk", "Pred: High Risk"], fontsize=9)
    ax.set_yticklabels(["Actual: Low Risk", "Actual: High Risk"], fontsize=9)
    ax.set_xlabel("Predicted Label", fontsize=10, weight="bold", labelpad=8)
    ax.set_ylabel("True Ground Truth", fontsize=10, weight="bold", labelpad=8)
    ax.set_title("Held-Out Test Set Confusion Matrix", fontsize=11, weight="bold", pad=12)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def train_and_evaluate(data_path=DATA_PATH):
    """
    Load dataset, handle invalid zero values, perform stratified split,
    train Logistic Regression pipeline, and evaluate on held-out test data.

    Returns:
        pipeline: Trained scikit-learn Pipeline
        metrics: Dictionary of evaluated metrics on test set
        dataset_info: Metadata about dataset and split
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Please place diabetes.csv in the data/ directory."
        )

    # 1. Load dataset
    df = pd.read_csv(data_path)

    # 2. Treat zeros as missing only where physiologically invalid
    df_cleaned = df.copy()
    for col in ZERO_INVALID_FIELDS:
        if col in df_cleaned.columns:
            df_cleaned[col] = df_cleaned[col].replace(0, np.nan)

    X = df_cleaned[FEATURES]
    y = df_cleaned[TARGET]

    # 3. Stratified train-test split (80% train, 20% test) with fixed random seed
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 4. Pipeline: Median imputation -> Standard scaling -> Logistic Regression
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(random_state=42, max_iter=1000)),
    ])

    # Fit pipeline ONLY on training data
    pipeline.fit(X_train, y_train)

    # 5. Evaluate on held-out test set (NEVER evaluated on training data)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    # 6. Calculate evaluation metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # Generate confusion matrix visualization
    try:
        generate_confusion_matrix_plot(cm)
    except Exception as e:
        print(f"Warning: Could not save confusion matrix plot: {e}")

    metrics = {
        "accuracy": round(acc * 100, 1),
        "precision": round(prec * 100, 1),
        "recall": round(rec * 100, 1),
        "f1_score": round(f1, 3),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "raw": cm.tolist(),
        },
        "explanations": METRIC_EXPLANATIONS,
    }

    dataset_info = {
        "total_samples": len(df),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "features": FEATURES,
        "zero_imputed_features": ZERO_INVALID_FIELDS,
        "limitations": DATASET_LIMITATIONS,
    }

    return pipeline, metrics, dataset_info


def predict_diabetes_risk(pipeline, input_data):
    """
    Given a dict of patient measurements, predict binary diabetes risk and probability.

    Returns:
        dict with:
            prediction: int (0 or 1)
            label: str ("Low Risk (Non-Diabetic)" or "High Risk (Diabetes Indicated)")
            probability: float (0.0 to 100.0)
            is_risk: bool
    """
    # Create single-row DataFrame in the exact feature order
    row_values = []
    for f in FEATURES:
        val = input_data.get(f)
        # If physiologically invalid zero was passed, treat as NaN so imputer handles it
        if f in ZERO_INVALID_FIELDS and (val == 0 or val == 0.0 or val is None):
            val = np.nan
        row_values.append(val)

    X_sample = pd.DataFrame([row_values], columns=FEATURES)

    pred = int(pipeline.predict(X_sample)[0])
    prob_risk = float(pipeline.predict_proba(X_sample)[0, 1]) * 100

    label = "High Risk (Diabetes Indicated)" if pred == 1 else "Low Risk (Non-Diabetic)"

    return {
        "prediction": pred,
        "label": label,
        "probability": round(prob_risk, 1),
        "is_risk": (pred == 1),
    }


# Quick self-check when executed directly
if __name__ == "__main__":
    pipe, met, info = train_and_evaluate()
    print("=== Model Self-Check ===")
    print(f"Dataset: {info['total_samples']} samples (Train: {info['train_samples']}, Test: {info['test_samples']})")
    print(f"Accuracy: {met['accuracy']}%")
    print(f"Precision: {met['precision']}%")
    print(f"Recall: {met['recall']}%")
    print(f"F1-Score: {met['f1_score']}")
    print(f"Confusion Matrix: {met['confusion_matrix']}")

    # Test sample with low risk
    low_sample = {
        "Pregnancies": 1, "Glucose": 85, "BloodPressure": 66, "SkinThickness": 29,
        "Insulin": 0, "BMI": 26.6, "DiabetesPedigreeFunction": 0.351, "Age": 31
    }
    low_res = predict_diabetes_risk(pipe, low_sample)
    print("Low-Risk Test:", low_res)
    assert low_res["prediction"] == 0, "Low-risk sample should predict 0"

    # Test sample with high risk
    high_sample = {
        "Pregnancies": 6, "Glucose": 168, "BloodPressure": 88, "SkinThickness": 34,
        "Insulin": 180, "BMI": 38.2, "DiabetesPedigreeFunction": 0.85, "Age": 54
    }
    high_res = predict_diabetes_risk(pipe, high_sample)
    print("High-Risk Test:", high_res)
    assert high_res["prediction"] == 1, "High-risk sample should predict 1"

    print("All model assertions passed successfully.")
