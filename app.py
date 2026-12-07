
import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Page configuration
st.set_page_config(
    page_title="Emotion Classification",
    page_icon="😊",
    layout="centered"
)

st.title("😊 Emotion Classification from Text")
st.write(
    "Identify emotions from text using NLP and "
    "Multinomial Naive Bayes."
)

# File paths
DATASET_PATH = "dataset/emotion_dataset.csv"
MODEL_PATH = "models/emotion_model.pkl"

# Train model
@st.cache_resource
def train_model():

    data = pd.read_csv(DATASET_PATH)

    # Clean column names
    data.columns = data.columns.str.strip()

    # Check required columns
    if not {"Text", "Emotion"}.issubset(data.columns):
        raise ValueError(
            "Dataset must contain Text and Emotion columns."
        )

    # Remove missing values and duplicates
    data = data.dropna(subset=["Text", "Emotion"])
    data = data.drop_duplicates()

    data["Text"] = data["Text"].astype(str).str.strip()
    data["Emotion"] = data["Emotion"].astype(str).str.strip()

    data = data[data["Text"] != ""]
    data = data[data["Emotion"] != ""]

    X = data["Text"]
    y = data["Emotion"]

    if y.nunique() < 2:
        raise ValueError("Dataset must contain at least two emotions.")

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Create ML pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=10000
        )),
        ("classifier", MultinomialNB())
    ])

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=model.classes_
    )

    # Save model
    os.makedirs("models", exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    return model, accuracy, report, cm


# Load or train model
if os.path.exists(MODEL_PATH):

    model = joblib.load(MODEL_PATH)

    st.success("Trained model loaded successfully!")

else:

    if not os.path.exists(DATASET_PATH):
        st.error(
            "Dataset not found! Please place "
            "emotion_dataset.csv inside the dataset folder."
        )
        st.stop()

    try:
        with st.spinner("Training Emotion Classification Model..."):

            model, accuracy, report, cm = train_model()

        st.success("Model trained successfully!")

        # Display evaluation
        st.subheader("Model Performance")

        st.metric("Accuracy", f"{accuracy:.2%}")

        with st.expander("Classification Report"):
            st.text(report)

        with st.expander("Confusion Matrix"):
            st.write(cm)

    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()


# User input
st.subheader("Enter Your Text")

user_text = st.text_area(
    "Type a sentence or message:",
    placeholder="Example: I am feeling very happy today!"
)

# Prediction
if st.button("Predict Emotion"):

    if user_text.strip() == "":
        st.warning("Please enter some text.")

    else:

        prediction = model.predict([user_text])[0]

        st.subheader("Prediction Result")

        st.success(f"Predicted Emotion: {prediction.capitalize()}")

        # Prediction probabilities
        probabilities = model.predict_proba([user_text])[0]

        st.subheader("Emotion Probabilities")

        probability_data = pd.DataFrame({
            "Emotion": model.classes_,
            "Probability": probabilities
        })

        probability_data = probability_data.sort_values(
            by="Probability",
            ascending=False
        )

        st.bar_chart(
            probability_data.set_index("Emotion")
        )

        st.write(
            f"Prediction Confidence: {max(probabilities):.2%}"
        )

st.divider()

st.caption(
    "Built using Natural Language Processing and "
    "Multinomial Naive Bayes."
)
