"""Tests for dataset indexing, transforms, and model shapes."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.dataset import DEFECT_CLASSES, SurfaceDefectDataset, index_dataset
from src.model import DefectCNN, build_model
from src.transforms import build_eval_transform, generate_synthetic_dataset


@pytest.fixture(scope="module")
def synthetic_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("data")
    generate_synthetic_dataset(root, DEFECT_CLASSES, images_per_class=5, seed=1)
    return root


def test_index_dataset_finds_all_classes(synthetic_root: Path) -> None:
    samples = index_dataset(synthetic_root)
    assert len(samples) == len(DEFECT_CLASSES) * 5
    labels = {s.label for s in samples}
    assert labels == set(range(len(DEFECT_CLASSES)))


def test_index_dataset_missing_root_raises() -> None:
    with pytest.raises(FileNotFoundError):
        index_dataset(Path("does/not/exist"))


def test_dataset_returns_tensor_and_label(synthetic_root: Path) -> None:
    samples = index_dataset(synthetic_root)
    dataset = SurfaceDefectDataset(samples, transform=build_eval_transform())
    image, label = dataset[0]
    assert isinstance(image, torch.Tensor)
    assert image.shape == (1, 128, 128)
    assert isinstance(label, int)


def test_model_output_shape() -> None:
    model = DefectCNN(num_classes=len(DEFECT_CLASSES))
    batch = torch.randn(4, 1, 128, 128)
    output = model(batch)
    assert output.shape == (4, len(DEFECT_CLASSES))


def test_build_model_factory() -> None:
    model = build_model("cnn", num_classes=6)
    assert isinstance(model, DefectCNN)


def test_build_model_unknown_raises() -> None:
    with pytest.raises(ValueError):
        build_model("nonexistent")
