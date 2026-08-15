"""Model definitions for surface defect classification.

Two options are provided:

  - DefectCNN: a compact from-scratch CNN. Fast to train on CPU, small
    footprint, suitable for edge / in-line deployment where a large backbone
    is impractical.
  - build_resnet18: a transfer-learning ResNet-18 adapted to single-channel
    input, for when accuracy matters more than latency.

The compact CNN is the default because in-line deployment prioritises
inference latency and a small memory footprint on shop-floor hardware.
"""

from __future__ import annotations

import torch
from torch import nn


class DefectCNN(nn.Module):
    """Compact convolutional classifier for 128x128 grayscale surface images."""

    def __init__(self, num_classes: int = 6) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64x64
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x32
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_resnet18(num_classes: int = 6) -> nn.Module:
    """ResNet-18 transfer-learning variant adapted to single-channel input.

    Imported lazily so the compact model path has no torchvision.models
    dependency at import time.
    """
    from torchvision import models

    model = models.resnet18(weights=None)
    # Adapt the first conv layer for single-channel grayscale input.
    model.conv1 = nn.Conv2d(
        1, 64, kernel_size=7, stride=2, padding=3, bias=False
    )
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_model(name: str = "cnn", num_classes: int = 6) -> nn.Module:
    """Factory selecting a model by name."""
    if name == "cnn":
        return DefectCNN(num_classes=num_classes)
    if name == "resnet18":
        return build_resnet18(num_classes=num_classes)
    raise ValueError(f"Unknown model name: {name}")
