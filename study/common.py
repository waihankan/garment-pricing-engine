"""Resolve external study artifacts and reproduce the frozen feature layout."""

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("GARMENT_STUDY", "artifacts")).expanduser()
V = ROOT / "stage1_v2"
A = V / "artifacts"
CATEGORIES = ["dress", "jacket", "pants", "shirt", "shorts"]
LEVELS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path.name}. Set GARMENT_STUDY to the external study artifact directory before importing the API."
        )
    return path


def read_json(name: str) -> dict:
    return json.loads(require_file(ROOT / "output" / name).read_text())


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def categories(values):
    return np.eye(len(CATEGORIES), dtype=np.float32)[
        [CATEGORIES.index(c) for c in values]
    ]
