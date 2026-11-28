"""Shared paths, constants and helpers for the histopathology interpretability study.

All identifiers, comments and log messages are written in English.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("CRC_XAI_ROOT", Path(__file__).resolve().parents[1]))
NCT_DIR = ROOT / "NCT-CRC-HE-100K"
VAL_DIR = ROOT / "CRC-VAL-HE-7K"
RESULTS = ROOT / "results"
SPLITS = ROOT / "splits"
FIGURES = RESULTS / "figures"

for _p in (RESULTS, SPLITS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SEED = 42


def dump_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)


def set_deterministic(seed: int = SEED) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_count() -> int:
    return max(4, min(12, os.cpu_count() or 4))
