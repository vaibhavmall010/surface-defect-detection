"""Model definitions for surface defect classification.

Two options are provided:

  - DefectCNN: a compact from-scratch CNN. Fast to train on CPU, small
    footprint, suitable for edge / in-line deployment where a large backbone
    is impractical.
  - build_resnet18: a ResNet-18 initialised from ImageNet weights (transfer
    learning) and adapted to single-channel input, for when accuracy matters
    more than latency.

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


def build_resnet18(num_classes: int = 6, pretrained: bool = True) -> nn.Module:
    """ResNet-18 transfer-learning variant adapted to single-channel input.

    With ``pretrained=True`` the backbone starts from ImageNet weights
    (``ResNet18_Weights.DEFAULT``). The first convolution is replaced by a
    1-channel layer whose filters are the mean of the pretrained RGB filters,
    so the learned edge and texture detectors carry over to grayscale images.
    Only the new classification head starts from random weights.

    If the weights cannot be downloaded (for example on an offline machine),
    the model falls back to random initialisation and says so with a warning;
    ``model.pretrained_loaded`` records which case applied.

    Imported lazily so the compact model path has no torchvision.models
    dependency at import time.
    """
    import warnings

    from torchvision import models

    loaded = False
    model = models.resnet18(weights=None)
    if pretrained:
        try:
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            loaded = True
        except Exception as exc:  # network or cache problems
            warnings.warn(
                f"Could not load ImageNet weights ({exc}); "
                "falling back to random initialisation.",
                RuntimeWarning,
            )

    rgb_conv = model.conv1
    gray_conv = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    if loaded:
        with torch.no_grad():
            gray_conv.weight.copy_(rgb_conv.weight.mean(dim=1, keepdim=True))
    model.conv1 = gray_conv
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.pretrained_loaded = loaded
    return model


def build_model(
    name: str = "cnn", num_classes: int = 6, pretrained: bool = True
) -> nn.Module:
    """Factory selecting a model by name.

    ``pretrained`` only affects ResNet-18. Pass ``pretrained=False`` when the
    weights will be overwritten anyway, for example when loading a trained
    checkpoint for inference.
    """
    if name == "cnn":
        return DefectCNN(num_classes=num_classes)
    if name == "resnet18":
        return build_resnet18(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unknown model name: {name}")
