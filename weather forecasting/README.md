# Machine Learning Lab — Experiment 4
## Weather Prediction using Linear Regression

A beginner-friendly Machine Learning project for college practicals and lab exams. This project demonstrates how to build, train, and evaluate a **Multiple Linear Regression** model to predict ambient temperature based on weather parameters.

> ⚠️ **Educational Disclaimer:** The dataset (`weather.csv`) is **synthetic data** generated using a fixed random seed for college laboratory demonstration. It is not an operational meteorology forecasting model.

---

## 📌 Project Overview

- **Objective:** Predict today's `temperature` (°C) based on weather features.
- **Input Features ($X$):**
  1. `humidity` (%): Relative humidity.
  2. `rainfall` (mm): Precipitation volume.
  3. `wind_speed` (km/h): Wind velocity.
  4. `previous_day_temperature` (°C): Temperature from the preceding day.
- **Target Variable ($y$):** `temperature` (°C).
- **Algorithm:** Multiple Linear Regression (Ordinary Least Squares).
- **Evaluation Metrics:** Mean Absolute Error (MAE) and Coefficient of Determination ($R^2$).
- **Interface:** Interactive web application built with **Streamlit**.

---

## 📁 Project Structure

```text
weather forecasting/
│
├── app.py              # Streamlit web application with model training & UI
├── weather.csv         # Synthetic weather dataset (150 rows)
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation and viva guide
```

---

## ⚙️ How It Works (The ML Pipeline)

1. **Dataset Loading (`pandas`):** Loads tabular weather observations from `weather.csv`.
2. **Train-Test Split (`train_test_split`):** Divides the dataset into 80% training data (120 rows) and 20% testing data (30 rows).
3. **Model Training (`LinearRegression`):** 
   - Solves for optimal weights ($\beta$) using the Multiple Linear Regression formula:
     $$\text{Temperature} = \beta_0 + \beta_1(\text{humidity}) + \beta_2(\text{rainfall}) + \beta_3(\text{wind\_speed}) + \beta_4(\text{previous\_day\_temp})$$
   - Minimizes the Residual Sum of Squares (RSS) between actual and predicted temperatures.
4. **Evaluation:**
   - **MAE (Mean Absolute Error):** Measures the average magnitude of prediction errors in degrees Celsius:
     $$\text{MAE} = \frac{1}{n} \sum_{i=1}^n |y_i - \hat{y}_i|$$
   - **$R^2$ Score (Coefficient of Determination):** Measures the proportion of variance in temperature explained by the input features ($1.0$ is a perfect fit).
5. **Interactive UI (`Streamlit`):** Allows users to adjust weather sliders/inputs and get real-time temperature predictions.

---

## 🚀 Installation & Running

### 1. Prerequisites
- Python 3.10+ installed on your system.

### 2. Activate Virtual Environment and Run

```bash
# Navigate to the weather forecasting folder
cd "weather forecasting"

# Activate the virtual environment
source .venv/bin/activate

# Run the Streamlit application
streamlit run app.py
```

*(Or run in one shot without activating:)*
```bash
.venv/bin/streamlit run app.py
```

The web application will open in your browser at `http://localhost:8501`.

---

## 🧪 Sample Inputs to Test

| Humidity (%) | Rainfall (mm) | Wind Speed (km/h) | Prev Day Temp (°C) | Expected Prediction | Physical Rationale |
|---|---|---|---|---|---|
| `65.0` | `0.0` | `15.0` | `28.0` | **~24.5 °C** | Warm previous day, clear dry conditions maintain warm temp. |
| `90.0` | `25.0` | `30.0` | `20.0` | **~14.5 °C** | Heavy rain, high humidity, and strong wind cool the air significantly. |
| `40.0` | `0.0` | `10.0` | `32.0` | **~28.7 °C** | Dry, calm conditions retain heat from high preceding temp. |

---

## 🎓 College Practical Viva Questions & Answers

1. **What is Multiple Linear Regression?**
   - It is a supervised regression algorithm that models the linear relationship between two or more independent predictor features ($X_1, X_2, \dots$) and a continuous target variable ($y$).

2. **What is the difference between Simple and Multiple Linear Regression?**
   - Simple Linear Regression uses only one predictor feature ($y = mx + c$), whereas Multiple Linear Regression uses multiple predictor features ($y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \dots$).

3. **What is the difference between MAE and MSE?**
   - **MAE (Mean Absolute Error)** measures the average absolute difference between predicted and actual values in the same units (°C).
   - **MSE (Mean Squared Error)** squares the errors, thereby penalizing larger errors more heavily.

4. **What does an $R^2$ score of 0.95 mean?**
   - It means that 95% of the variance in the target temperature is explained by the combination of humidity, rainfall, wind speed, and previous day's temperature.

5. **Why are the coefficients for humidity, rainfall, and wind speed negative?**
   - Because in atmospheric physics, increased rainfall and cloud cover reduce solar radiation, humidity dampens temperature spikes, and wind accelerates heat dissipation, lowering the ambient temperature.
