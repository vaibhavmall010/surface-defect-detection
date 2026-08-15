"""Helper for obtaining the real NEU Surface Defect Database.

The NEU-DET / NEU-CLS dataset is a public benchmark of hot-rolled steel strip
surface defects. It is distributed by Northeastern University and mirrored on
several public dataset hosts (for example Kaggle). Automated redistribution
terms vary, so this script does not scrape it; instead it documents the
expected layout and validates a manual download.

Usage:
    1. Download the NEU surface defect dataset from a public source.
    2. Arrange images as data/<class_name>/*.bmp for the six classes.
    3. Run: python scripts/download_data.py --verify

Without a real download, the training pipeline falls back to a synthetic
generator so the project remains fully runnable.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.dataset import DEFECT_CLASSES, index_dataset


def verify(data_root: str) -> None:
    root = Path(data_root)
    if not root.exists():
        print(f"Data root {root} does not exist. See module docstring for setup.")
        return
    samples = index_dataset(root)
    counts: dict[str, int] = {c: 0 for c in DEFECT_CLASSES}
    for sample in samples:
        counts[DEFECT_CLASSES[sample.label]] += 1
    print("Image counts per class:")
    for class_name, count in counts.items():
        print(f"  {class_name:20s} {count}")
    print(f"Total: {len(samples)} images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify the NEU dataset layout.")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.data_root)
    else:
        print(__doc__)
