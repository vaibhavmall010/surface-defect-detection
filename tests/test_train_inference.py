"""Integration tests for the training loop and inference wrapper."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.inference import DefectClassifier
from src.train import TrainConfig, train


def test_training_produces_model_and_learns(tmp_path: Path) -> None:
    config = TrainConfig(
        data_root=str(tmp_path / "data"),
        output_dir=str(tmp_path / "artifacts"),
        epochs=6,
        batch_size=16,
    )
    final = train(config)

    model_file = Path(config.output_dir) / "model.pt"
    assert model_file.exists()
    # On separable synthetic data the model should beat random (1/6 = 0.167).
    assert final["accuracy"] > 0.4


def test_inference_returns_valid_prediction(tmp_path: Path) -> None:
    config = TrainConfig(
        data_root=str(tmp_path / "data"),
        output_dir=str(tmp_path / "artifacts"),
        epochs=3,
    )
    train(config)

    classifier = DefectClassifier(Path(config.output_dir) / "model.pt")
    array = (np.random.default_rng(0).random((128, 128)) * 255).astype("uint8")
    image = Image.fromarray(array, mode="L")

    prediction = classifier.predict(image)
    assert prediction.label in classifier.classes
    assert 0.0 <= prediction.confidence <= 1.0
    assert abs(sum(prediction.probabilities.values()) - 1.0) < 1e-4
    assert prediction.latency_ms >= 0.0
