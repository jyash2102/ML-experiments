import os
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# -----------------------------------------------------------------------------
# 1. Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Spam Detection Filter",
    page_icon="✉️",
    layout="centered"
)

# -----------------------------------------------------------------------------
# 2. Model Training Function (Cached so it trains once and runs quickly)
# -----------------------------------------------------------------------------
@st.cache_resource
def load_data_and_train_model():
    """
    Loads the SMS dataset, vectorizes text using CountVectorizer,
    and trains a Multinomial Naive Bayes classifier locally.
    """
    # Load dataset from the local CSV file
    data_path = os.path.join(os.path.dirname(__file__), "messages.csv")
    df = pd.read_csv(data_path)

    # Features (X) are the message texts, Target (y) is the label (Spam / Not Spam)
    X = df["message"]
    y = df["label"]

    # Split dataset: 80% for training the model, 20% for testing unseen messages
    # stratify=y preserves the Spam/Not Spam ratio in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Text Preprocessing: CountVectorizer converts text into a Bag-of-Words matrix
    # It tokenizes words, converts to lowercase, and counts word occurrences
    vectorizer = CountVectorizer(lowercase=True)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train Multinomial Naive Bayes classifier (standard algorithm for text classification)
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    # Evaluate accuracy on the testing set
    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)

    return model, vectorizer, accuracy, len(df), len(X_train), len(X_test)

# Train model locally and retrieve metrics
model, vectorizer, accuracy, total_count, train_count, test_count = load_data_and_train_model()

# -----------------------------------------------------------------------------
# 3. Streamlit User Interface
# -----------------------------------------------------------------------------
st.title("📩 Spam Detection Filter")


st.markdown("---")

# Display Model Accuracy and Dataset Details
col1, col2, col3 = st.columns(3)
with col1:
    st.metric(label="Model Test Accuracy", value=f"{accuracy * 100:.1f}%")
with col2:
    st.metric(label="Training Messages", value=train_count)
with col3:
    st.metric(label="Testing Messages", value=test_count)

st.markdown("---")

# Text Input Area for Entering SMS Message
st.markdown("### Enter an SMS Message to Test")
user_message = st.text_area(
    label="Message Content:",
    placeholder="Type or paste an SMS message here (e.g., 'Congratulations! You won a $1,000 gift card. Call now.')",
    height=120,
)

# Predict Button
if st.button("🔍 Predict", type="primary"):
    if not user_message.strip():
        st.warning("⚠️ Please enter a message before clicking Predict.")
    else:
        # Preprocess input message using the already fitted CountVectorizer
        message_vec = vectorizer.transform([user_message])

        # Predict label and confidence score
        prediction = model.predict(message_vec)[0]
        probabilities = model.predict_proba(message_vec)[0]
        classes = list(model.classes_)
        confidence = probabilities[classes.index(prediction)] * 100

        # Display result clearly to the user
        if prediction == "Spam":
            st.error(f"🚨 **Result: Spam**\n\n*Confidence: {confidence:.2f}%*")
        else:
            st.success(f"✅ **Result: Not Spam**\n\n*Confidence: {confidence:.2f}%*")

# Helper expanders for practical demonstration
with st.expander("💡 Sample messages to try"):
    st.markdown("""
    **Spam Examples:**
    - `Congratulations! You won a cash prize of 5000 dollars. Call now to claim.`
    - `URGENT! Your bank account has been compromised. Verify details immediately.`

    **Not Spam Examples:**
    - `Hey, are we still meeting at the library at 4 PM to work on the assignment?`
    - `Don't forget to bring your laptop and charger for the practical tomorrow.`
    """)

with st.expander("📊 View Dataset Preview"):
    data_path = os.path.join(os.path.dirname(__file__), "messages.csv")
    st.dataframe(pd.read_csv(data_path), width="stretch")
