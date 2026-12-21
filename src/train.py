"""Training pipeline with MLflow experiment tracking.

Runs an end-to-end training loop: index data, split, train, evaluate, and log
parameters, per-epoch metrics, the final metrics and the trained model file
to MLflow. The validation indices are saved so evaluation can use exactly the
held-out images. Designed to mirror how a
research prototype would be tracked before an in-line deployment decision.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from src.dataset import DEFECT_CLASSES, SurfaceDefectDataset, index_dataset
from src.model import build_model
from src.transforms import (
    build_eval_transform,
    build_train_transform,
    generate_synthetic_dataset,
)


@dataclass
class TrainConfig:
    data_root: str = "data"
    model_name: str = "cnn"
    pretrained: bool = True  # ImageNet initialisation for resnet18
    epochs: int = 8
    batch_size: int = 16
    learning_rate: float = 1e-3
    val_fraction: float = 0.2
    seed: int = 42
    output_dir: str = "artifacts"
    use_synthetic_if_missing: bool = True


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)


def _ensure_data(config: TrainConfig) -> None:
    """Generate synthetic data if the configured root has no images."""
    root = Path(config.data_root)
    samples = index_dataset(root) if root.exists() else []
    if not samples and config.use_synthetic_if_missing:
        generate_synthetic_dataset(root, DEFECT_CLASSES, images_per_class=40, seed=config.seed)


def build_dataloaders(
    config: TrainConfig,
) -> tuple[DataLoader, DataLoader]:
    """Construct train and validation dataloaders.

    The split is seeded, so the same validation images are held out on every
    run with the same seed.
    """
    _ensure_data(config)
    samples = index_dataset(Path(config.data_root))
    if not samples:
        raise RuntimeError(
            "No images found and synthetic generation disabled. "
            "Run scripts/download_data.py or enable use_synthetic_if_missing."
        )

    full_train = SurfaceDefectDataset(samples, transform=build_train_transform())
    val_size = int(len(full_train) * config.val_fraction)
    train_size = len(full_train) - val_size

    generator = torch.Generator().manual_seed(config.seed)
    train_subset, val_subset = random_split(
        full_train, [train_size, val_size], generator=generator
    )
    # Validation must use the deterministic eval transform.
    val_subset.dataset = SurfaceDefectDataset(
        samples, transform=build_eval_transform()
    )

    train_loader = DataLoader(
        train_subset, batch_size=config.batch_size, shuffle=True
    )
    val_loader = DataLoader(val_subset, batch_size=config.batch_size)
    return train_loader, val_loader


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """Compute loss and accuracy on a dataloader."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)
    if total == 0:
        return {"loss": 0.0, "accuracy": 0.0}
    return {"loss": total_loss / total, "accuracy": correct / total}


def train(config: TrainConfig) -> dict:
    """Run the full training loop and return final validation metrics."""
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader = build_dataloaders(config)
    model = build_model(
        config.model_name,
        num_classes=len(DEFECT_CLASSES),
        pretrained=config.pretrained,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    history: list[dict] = []
    for epoch in range(config.epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        metrics = evaluate(model, val_loader, device)
        metrics["epoch"] = epoch
        history.append(metrics)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.pt"
    torch.save(model.state_dict(), model_path)
    (output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (output_dir / "config.json").write_text(json.dumps(asdict(config), indent=2))
    # Save the held-out validation indices so scripts/evaluate.py scores the
    # model only on images it was not trained on.
    val_indices = sorted(int(i) for i in val_loader.dataset.indices)
    (output_dir / "split.json").write_text(
        json.dumps({"seed": config.seed, "val_indices": val_indices}, indent=2)
    )

    _try_log_mlflow(config, history, model_path)
    return history[-1] if history else {"loss": 0.0, "accuracy": 0.0}


def _try_log_mlflow(config: TrainConfig, history: list[dict], model_path: Path) -> None:
    """Log to MLflow if available; never fail training if it is not.

    Logs the config, per-epoch validation metrics, the final metrics and the
    trained weights file, so every run can be traced back to its model.
    """
    try:
        import mlflow
    except ImportError:
        return
    try:
        with mlflow.start_run():
            mlflow.log_params(asdict(config))
            for record in history:
                mlflow.log_metrics(
                    {"val_loss": record["loss"], "val_accuracy": record["accuracy"]},
                    step=record["epoch"],
                )
            if history:
                mlflow.log_metrics(
                    {
                        "final_val_loss": history[-1]["loss"],
                        "final_val_accuracy": history[-1]["accuracy"],
                    }
                )
            mlflow.log_artifact(str(model_path), artifact_path="model")
    except Exception as exc:  # tracking must never break training
        print(f"MLflow logging skipped: {exc}")


if __name__ == "__main__":
    final = train(TrainConfig())
    print(f"Final validation accuracy: {final['accuracy']:.3f}")
