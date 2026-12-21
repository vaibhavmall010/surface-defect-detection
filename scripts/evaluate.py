"""Evaluate a trained model and write a confusion matrix and metrics report.

Produces artifacts a reviewer expects to see for a quality-inspection model:
per-class precision/recall/F1 and a confusion matrix image.

Evaluation uses only the held-out validation images recorded in
``artifacts/split.json`` by the training run, so the scores are not inflated
by images the model was trained on. The model type is read from
``artifacts/config.json``. In an in-line
setting the confusion matrix is what a process engineer reads to decide which
defect classes are safe to automate and which still need human review.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from src.dataset import DEFECT_CLASSES, SurfaceDefectDataset, index_dataset
from src.model import build_model
from src.transforms import build_eval_transform


def main(
    data_root: str = "data",
    model_path: str = "artifacts/model.pt",
    output_dir: str = "artifacts",
) -> None:
    root = Path(data_root)
    artifacts = Path(model_path).parent
    if not root.exists() or not index_dataset(root):
        raise SystemExit(
            f"No images found in {root}. Train first with `python -m src.train`, "
            "which also creates the synthetic dataset if needed."
        )

    samples = index_dataset(root)
    split_path = artifacts / "split.json"
    if split_path.exists():
        val_indices = json.loads(split_path.read_text())["val_indices"]
        samples = [samples[i] for i in val_indices]
        print(f"Evaluating on {len(samples)} held-out validation images")
    else:
        print(
            "WARNING: no split.json found, evaluating on ALL images. "
            "These scores include training images and are optimistic."
        )
    dataset = SurfaceDefectDataset(samples, transform=build_eval_transform())

    config_path = artifacts / "config.json"
    model_name = "cnn"
    if config_path.exists():
        model_name = json.loads(config_path.read_text()).get("model_name", "cnn")

    device = torch.device("cpu")
    model = build_model(model_name, num_classes=len(DEFECT_CLASSES), pretrained=False)
    model.load_state_dict(torch.load(Path(model_path), map_location=device))
    model.eval()

    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.no_grad():
        for image, label in dataset:
            logits = model(image.unsqueeze(0))
            y_pred.append(int(logits.argmax(1).item()))
            y_true.append(int(label))

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(DEFECT_CLASSES))),
        target_names=DEFECT_CLASSES,
        output_dict=True,
        zero_division=0,
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "classification_report.json").write_text(json.dumps(report, indent=2))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(DEFECT_CLASSES))))
    _plot_confusion_matrix(cm, DEFECT_CLASSES, out / "confusion_matrix.png")
    print(f"Overall accuracy: {report['accuracy']:.3f}")
    print(f"Artifacts written to {out}")


def _plot_confusion_matrix(cm: np.ndarray, classes: list[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Surface Defect Confusion Matrix")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
