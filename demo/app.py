"""Streamlit demo for the surface defect classifier.

A lightweight prototype UI that lets a user upload a surface image and see the
predicted defect class, confidence, and full probability distribution - the
kind of prototype used to demonstrate a research idea to production teams
before committing to in-line deployment.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from PIL import Image

from src.inference import DefectClassifier

MODEL_PATH = Path("artifacts/model.pt")


@st.cache_resource
def load_classifier() -> DefectClassifier:
    if not MODEL_PATH.exists():
        from src.train import TrainConfig, train

        train(TrainConfig(epochs=3))
    return DefectClassifier(MODEL_PATH)


def main() -> None:
    st.set_page_config(page_title="Surface Defect Detection", layout="centered")
    st.title("In-line Surface Defect Detection")
    st.write(
        "Upload a surface image to classify it into one of six steel-surface "
        "defect categories. This prototype demonstrates a computer-vision "
        "quality-assessment model suitable for in-line deployment."
    )

    classifier = load_classifier()

    uploaded = st.file_uploader(
        "Surface image", type=["png", "jpg", "jpeg", "bmp"]
    )
    if uploaded is not None:
        image = Image.open(uploaded)
        st.image(image, caption="Uploaded surface", use_container_width=True)

        prediction = classifier.predict(image)
        st.subheader(f"Prediction: {prediction.label}")
        st.metric("Confidence", f"{prediction.confidence:.1%}")
        st.metric("Inference latency", f"{prediction.latency_ms:.1f} ms")

        st.bar_chart(prediction.probabilities)


if __name__ == "__main__":
    main()
