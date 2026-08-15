"""Dataset handling for surface defect classification.

Built around the NEU Surface Defect Database, a standard public benchmark of
hot-rolled steel strip surface defects with six classes:
    crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches

The dataset is organised on disk as one subdirectory per class:

    data/
        crazing/
            *.bmp
        inclusion/
            *.bmp
        ...

This mirrors the in-line quality-inspection setting: a camera captures a
surface image and the model must assign a defect category (or pass) in real
time on the production line.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.utils.data import Dataset

DEFECT_CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

IMAGE_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg"}


@dataclass
class Sample:
    """A single labelled image path."""

    path: Path
    label: int


def index_dataset(root: Path, classes: list[str] | None = None) -> list[Sample]:
    """Scan a class-per-directory dataset root and return labelled samples.

    Args:
        root: Directory containing one subdirectory per class.
        classes: Explicit class ordering. Defaults to DEFECT_CLASSES.

    Returns:
        A list of Sample records with integer labels matching the class index.

    Raises:
        FileNotFoundError: If the root directory does not exist.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    classes = classes or DEFECT_CLASSES
    class_to_idx = {name: idx for idx, name in enumerate(classes)}

    samples: list[Sample] = []
    for class_name in classes:
        class_dir = root / class_name
        if not class_dir.is_dir():
            continue
        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append(Sample(path=image_path, label=class_to_idx[class_name]))
    return samples


class SurfaceDefectDataset(Dataset):
    """PyTorch dataset for surface defect images."""

    def __init__(
        self,
        samples: list[Sample],
        transform: Callable | None = None,
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        image = Image.open(sample.path).convert("L")  # grayscale steel surface
        if self.transform is not None:
            image = self.transform(image)
        return image, sample.label
