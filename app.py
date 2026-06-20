import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(
    page_title="Digit Recognition",
    page_icon="✍️",
    layout="wide"
)

# Load model
model = joblib.load(r"digit_model.pkl")

st.title("✍️ Handwritten Digit Recognition")

uploaded_file = st.file_uploader(
    "Upload MNIST CSV",
    type=["csv"]
)

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    if "label" in df.columns:

        X = df.drop("label", axis=1)

        y = df["label"]

        if st.button("Predict"):

            predictions = model.predict(X)

            result = pd.DataFrame({
                "Actual": y,
                "Predicted": predictions
            })

            accuracy = (
                (result["Actual"] == result["Predicted"]).mean()
                * 100
            )

            st.success(f"Accuracy: {accuracy:.2f}%")

            st.subheader("Results")

            st.dataframe(result.head(20))

            st.download_button(
                "Download Predictions",
                result.to_csv(index=False),
                file_name="predictions.csv"
            )

    else:

        st.error("label column not found")