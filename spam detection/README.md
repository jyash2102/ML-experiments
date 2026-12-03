# Machine Learning Lab — Experiment 3
## Spam Detection Filter using Machine Learning

A beginner-friendly Machine Learning project for college practicals and lab exams. This project demonstrates how to build and evaluate a text classification system that filters SMS messages into **Spam** or **Not Spam (Ham)** using **CountVectorizer** and the **Multinomial Naive Bayes** algorithm.

---

## 📌 Project Overview

- **Objective:** Classify incoming text messages as either `Spam` or `Not Spam`.
- **Techniques Used:**
  - **Text Preprocessing:** Bag-of-Words representation using scikit-learn's `CountVectorizer`.
  - **Classification Model:** `MultinomialNB` (Multinomial Naive Bayes).
  - **Evaluation Metric:** Classification Accuracy on unseen test data.
  - **User Interface:** Interactive web application built with **Streamlit**.

---

## 📁 Project Structure

```text
spam detection/
│
├── app.py              # Streamlit web application with model training & UI
├── messages.csv        # Labeled SMS dataset (Spam / Not Spam)
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation and viva guide
```

---

## ⚙️ How It Works (The ML Pipeline)

1. **Dataset Loading (`pandas`):** Loads SMS messages labeled as `Spam` or `Not Spam` from `messages.csv`.
2. **Train-Test Split (`train_test_split`):** Divides the dataset into 80% training data (to train the classifier) and 20% testing data (to verify accuracy on unseen messages).
3. **Feature Extraction (`CountVectorizer`):** 
   - Converts raw English sentences into a matrix of token (word) counts.
   - Cleans the text by lowercasing and removing standard English stop words (e.g., "is", "the", "at").
4. **Model Training (`MultinomialNB`):** 
   - Fits the Multinomial Naive Bayes classifier using Bayes' Theorem:
     $$P(\text{Spam} \mid \text{Words}) = \frac{P(\text{Words} \mid \text{Spam}) \cdot P(\text{Spam})}{P(\text{Words})}$$
   - Assumes word occurrences are conditionally independent given the class label.
5. **Prediction & Interactive Testing (`Streamlit`):**
   - The user inputs any text message.
   - The fitted vectorizer converts the message into word counts.
   - The trained model outputs the prediction (`Spam` or `Not Spam`) along with confidence percentage.

---

## 🚀 Installation & Running

### 1. Prerequisites
- Python 3.10+ installed on your system.

### 2. Create and Activate a Virtual Environment

```bash
# Navigate to the project directory
cd "spam detection"

# Create a virtual environment
python3 -m venv .venv

# Activate the virtual environment
# On Linux / macOS:
source .venv/bin/activate
# On Windows (Command Prompt):
# .venv\Scripts\activate.bat
# On Windows (PowerShell):
# .venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

The app will automatically open in your default browser at `http://localhost:8501`.

---

## 🧪 Sample Messages to Test

| Message | Expected Output | Why? |
|---|---|---|
| `"Congratulations! You won a $1,000 Walmart gift card. Click link to claim now."` | **Spam** | Contains promotional keywords like "congratulations", "won", "gift card", "claim". |
| `"URGENT! Your bank account has been compromised. Verify details immediately."` | **Spam** | Classic phishing keywords: "urgent", "bank", "compromised", "verify". |
| `"Hey, are we still meeting at the library at 4 PM to work on the assignment?"` | **Not Spam** | Conversational words: "meeting", "library", "assignment". |
| `"Please don't forget to submit your lab record before Friday."` | **Not Spam** | Academic/routine context: "submit", "lab record", "Friday". |

---

## 🎓 College Practical Viva Questions & Answers

1. **Why use Naive Bayes for text classification?**
   - It is fast, computationally lightweight, handles high-dimensional sparse data (large vocabulary matrices) well, and works remarkably well even on small datasets.

2. **Why is it called "Naive"?**
   - Because it naively assumes that all features (words) are mutually independent given the class label, which isn't strictly true in natural human language, but still yields high classification accuracy in practice.

3. **What is CountVectorizer?**
   - It implements the Bag-of-Words (BoW) technique. It tokenizes sentences into words, builds a dictionary of all known words, and represents each document as a vector of word counts.

4. **What is the purpose of `train_test_split`?**
   - To prevent overfitting and test the model's performance on unseen data so we can measure its real-world generalization accuracy.
