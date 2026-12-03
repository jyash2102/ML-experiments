import os
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# -----------------------------------------------------------------------------
# 1. Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Weather Prediction using Linear Regression",
    page_icon="☀️",
    layout="centered"
)

# -----------------------------------------------------------------------------
# 2. Model Training & Evaluation Function (Cached for fast reloads)
# -----------------------------------------------------------------------------
@st.cache_resource
def load_and_train_model():
    """
    Loads weather.csv, splits into train/test sets,
    and trains a Multiple Linear Regression model locally.
    """
    # Load dataset
    data_path = os.path.join(os.path.dirname(__file__), "weather.csv")
    df = pd.read_csv(data_path)

    # Input Features (independent variables) and Target (dependent variable)
    feature_cols = ["humidity", "rainfall", "wind_speed", "previous_day_temperature"]
    X = df[feature_cols]
    y = df["temperature"]

    # Train/Test Split: 80% for training, 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # Initialize and train Linear Regression model (Ordinary Least Squares)
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predict on unseen test set to evaluate performance
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    return model, feature_cols, mae, r2, df, len(X_train), len(X_test)

# Load data and train model
model, feature_cols, mae, r2, df, train_len, test_len = load_and_train_model()

# -----------------------------------------------------------------------------
# 3. Streamlit User Interface
# -----------------------------------------------------------------------------
st.title("☀️ Weather Prediction using Linear Regression")

# Display Model Evaluation Metrics
st.markdown("### 📊 Model Evaluation on Unseen Test Data")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric(label="R² Score (Accuracy)", value=f"{r2:.3f}", help="Proportion of variance explained by model (1.0 is perfect)")
with col2:
    st.metric(label="Mean Absolute Error (MAE)", value=f"{mae:.2f} °C", help="Average absolute error between prediction and actual")
with col3:
    st.metric(label="Samples (Train / Test)", value=f"{train_len} / {test_len}")

st.markdown("---")

# Input Features Section
st.markdown("### 🌡️ Enter Weather Parameters to Predict Temperature")

col_a, col_b = st.columns(2)

with col_a:
    humidity = st.number_input(
        "Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=65.0,
        step=1.0,
        help="Relative humidity in percentage (0% to 100%)"
    )
    rainfall = st.number_input(
        "Rainfall (mm)",
        min_value=0.0,
        max_value=150.0,
        value=5.0,
        step=0.5,
        help="Precipitation / rainfall amount in millimeters"
    )

with col_b:
    wind_speed = st.number_input(
        "Wind Speed (km/h)",
        min_value=0.0,
        max_value=120.0,
        value=18.0,
        step=1.0,
        help="Wind speed in kilometers per hour"
    )
    prev_temp = st.number_input(
        "Previous Day Temperature (°C)",
        min_value=-20.0,
        max_value=60.0,
        value=26.0,
        step=0.5,
        help="Recorded temperature on the preceding day in Celsius"
    )

# Prediction Button and Output
if st.button("🔮 Predict Temperature", type="primary"):
    # Format user inputs into a DataFrame with matching column names
    input_data = pd.DataFrame([[humidity, rainfall, wind_speed, prev_temp]], columns=feature_cols)

    # Perform prediction
    predicted_temp = model.predict(input_data)[0]

    # Display prediction clearly
    st.success(f"### 🌡️ Predicted Temperature: **{predicted_temp:.1f} °C**")

    st.caption(
        f"Based on historical weights: Humidity = {humidity}%, Rainfall = {rainfall} mm, "
        f"Wind = {wind_speed} km/h, Yesterday's Temp = {prev_temp} °C."
    )

# Expanders for viva explanation and dataset inspection
with st.expander("📐 View Learned Regression Coefficients & Formula"):
    st.markdown("**Multiple Linear Regression Formula:**")
    st.latex(r"Temperature = \beta_0 + \beta_1(Humidity) + \beta_2(Rainfall) + \beta_3(Wind) + \beta_4(PrevTemp)")

    coef_df = pd.DataFrame({
        "Feature": feature_cols,
        "Coefficient (Weight)": [round(c, 4) for c in model.coef_],
        "Physical Meaning": [
            "Negative impact: Higher humidity tends to reduce temperature",
            "Negative impact: Rain cools the ambient air",
            "Negative impact: Stronger winds cause wind-chill cooling",
            "Strong positive impact: Persistence from previous day's temperature"
        ]
    })
    st.table(coef_df)
    st.write(f"**Intercept (Bias $\\beta_0$):** `{model.intercept_:.4f}`")

with st.expander("📊 View Synthetic Weather Dataset Preview"):
    st.dataframe(df, width="stretch")
