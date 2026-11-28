"""Preflight for the public release: packages, cohorts, class counts.

This script is read-only with respect to the datasets. It creates the local
results directories through common.py, then reports what is missing.

Exit code 1 means the core cohorts are absent or a class folder is empty.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, NCT_DIR, VAL_DIR  # noqa: E402

PACKAGES = {
    "torch": "torch",
    "torchvision": "torchvision",
    "numpy": "numpy",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "cv2": "opencv-python-headless",
    "skimage": "scikit-image",
    "timm": "timm",
    "PIL": "Pillow",
    "requests": "requests",
    "tqdm": "tqdm",
    "tiffslide": "tiffslide",
    "safetensors": "safetensors",
}

IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


def check_packages() -> list[str]:
    missing = []
    for module, package in PACKAGES.items():
        try:
            importlib.import_module(module)
        except Exception as exc:
            missing.append(f"{package} ({module}: {exc.__class__.__name__})")
    return missing


def count_images(root: Path, cls: str) -> int:
    folder = root / cls
    if not folder.is_dir():
        return -1
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def check_cohort(name: str, root: Path) -> tuple[bool, list[str]]:
    if not root.is_dir():
        return False, [f"{name}: directory not found at {root}"]
    problems = []
    print(f"\n{name}: {root}")
    print(f"  {'class':6s}  {'patches':>9s}")
    for cls in CLASSES:
        n = count_images(root, cls)
        if n < 0:
            problems.append(f"{name}: missing class folder {cls}")
            print(f"  {cls:6s}  {'missing':>9s}")
        elif n == 0:
            problems.append(f"{name}: empty class folder {cls}")
            print(f"  {cls:6s}  {n:9d}")
        else:
            print(f"  {cls:6s}  {n:9d}")
    return not problems, problems


def main() -> None:
    print("Package check")
    missing_packages = check_packages()
    if missing_packages:
        for item in missing_packages:
            print(f"  [missing] {item}")
    else:
        print("  all required packages import")

    ok_nct, p_nct = check_cohort("NCT-CRC-HE-100K", NCT_DIR)
    ok_val, p_val = check_cohort("CRC-VAL-HE-7K", VAL_DIR)

    tcga = NCT_DIR.parent / "TCGA-CRC"
    if tcga.is_dir():
        tiles = list((tcga / "tiles").rglob("*.png")) if (tcga / "tiles").is_dir() else []
        slides = list((tcga / "slides").glob("*.svs")) if (tcga / "slides").is_dir() else []
        print(f"\nTCGA-CRC (optional): {tcga}")
        print(f"  slides: {len(slides)}  tiles: {len(tiles)}")
    else:
        print(f"\nTCGA-CRC (optional): not found at {tcga}")

    problems = p_nct + p_val
    if missing_packages:
        problems.append("required Python packages are missing")
    if not (ok_nct and ok_val):
        problems.append("core cohorts are incomplete")

    if problems:
        print("\nPreflight failed:")
        for item in problems:
            print(f"  - {item}")
        sys.exit(1)
    print("\nPreflight passed: core cohorts and packages are ready.")


if __name__ == "__main__":
    main()
