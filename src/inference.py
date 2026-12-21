"""Inference wrapper for in-line deployment.

Loads a trained model once and exposes a single predict() call that takes a
PIL image and returns the predicted class, confidence, and full probability
vector. Kept deliberately small so it can be embedded in a FastAPI service or
an edge runtime on the line.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from src.dataset import DEFECT_CLASSES
from src.model import build_model
from src.transforms import build_eval_transform


@dataclass
class Prediction:
    label: str
    label_index: int
    confidence: float
    probabilities: dict[str, float]
    latency_ms: float


class DefectClassifier:
    """Stateful classifier holding a loaded model in memory."""

    def __init__(
        self,
        model_path: str | Path,
        model_name: str = "cnn",
        classes: list[str] | None = None,
        device: str | None = None,
    ) -> None:
        self.classes = classes or DEFECT_CLASSES
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = build_model(
            model_name, num_classes=len(self.classes), pretrained=False
        )
        state = torch.load(Path(model_path), map_location=self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()
        self.transform = build_eval_transform()

    def predict(self, image: Image.Image) -> Prediction:
        """Classify a single PIL image."""
        start = time.perf_counter()
        tensor = self.transform(image.convert("L")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1).squeeze(0)
        index = int(probs.argmax().item())
        latency_ms = (time.perf_counter() - start) * 1000.0
        return Prediction(
            label=self.classes[index],
            label_index=index,
            confidence=float(probs[index].item()),
            probabilities={
                cls: float(probs[i].item()) for i, cls in enumerate(self.classes)
            },
            latency_ms=latency_ms,
        )
