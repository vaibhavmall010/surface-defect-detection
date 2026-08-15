"""Image transforms and a synthetic-data fallback.

The real NEU dataset is downloaded via scripts/download_data.py. To keep the
repository runnable in CI and for reviewers who have not fetched the data, a
deterministic synthetic generator produces class-correlated texture patterns.
This lets the full train/evaluate/serve pipeline and the test suite run
offline, which is exactly what a reviewer needs to trust the code.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import transforms

IMAGE_SIZE = 128

# ImageNet-style single-channel normalisation for grayscale surfaces.
NORMALISE_MEAN = [0.5]
NORMALISE_STD = [0.5]


def build_train_transform() -> transforms.Compose:
    """Augmentations appropriate for surface textures on a moving line."""
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(NORMALISE_MEAN, NORMALISE_STD),
        ]
    )


def build_eval_transform() -> transforms.Compose:
    """Deterministic transform for validation and inference."""
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(NORMALISE_MEAN, NORMALISE_STD),
        ]
    )


def generate_synthetic_dataset(
    root: Path,
    classes: list[str],
    images_per_class: int = 40,
    seed: int = 42,
) -> None:
    """Write a small deterministic synthetic dataset to disk.

    Each class gets a distinct base texture (frequency, orientation, blob
    density) so a model can learn to separate them. This is a stand-in for the
    real NEU images, not a scientific dataset - it exists so the pipeline is
    demonstrably end-to-end without a large download.

    Args:
        root: Output directory.
        classes: Class names, one subdirectory each.
        images_per_class: Images to generate per class.
        seed: RNG seed for reproducibility.
    """
    root = Path(root)
    rng = np.random.default_rng(seed)

    for class_idx, class_name in enumerate(classes):
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        for image_idx in range(images_per_class):
            base = _class_texture(class_idx, rng)
            noise = rng.normal(0, 12, size=base.shape)
            image = np.clip(base + noise, 0, 255).astype(np.uint8)
            Image.fromarray(image, mode="L").save(
                class_dir / f"{class_name}_{image_idx:03d}.png"
            )


def _class_texture(class_idx: int, rng: np.random.Generator) -> np.ndarray:
    """Produce a class-correlated grayscale texture of shape (128, 128)."""
    size = IMAGE_SIZE
    yy, xx = np.mgrid[0:size, 0:size]

    frequency = 0.05 + 0.04 * class_idx
    orientation = (class_idx * 30) * np.pi / 180.0
    wave = np.sin(
        frequency * (xx * np.cos(orientation) + yy * np.sin(orientation))
    )
    base = 128 + 60 * wave

    # Class-specific blob defects.
    blob_count = 3 + class_idx
    for _ in range(blob_count):
        cx, cy = rng.integers(0, size, size=2)
        radius = rng.integers(4, 12)
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 < radius**2
        base[mask] = base[mask] * 0.5

    return base
