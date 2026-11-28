"""Deterministic tissue-concept extractor for H&E patches.

The extractor needs no annotations and returns a small set of measurable
morphological concepts that can later serve as an objective anchor for
explanation faithfulness evaluation.

Two properties of the public NCT-CRC-HE-100K release motivated the design:
  * scanner glass is not pure white, so absolute brightness cannot separate
    tissue from background;
  * the background class is almost structureless, so local contrast is a more
    reliable tissue indicator than colour alone.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.color import rgb2hed
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import remove_small_objects


def structure_mask(rgb: np.ndarray, sd_threshold: float = 0.05, window: int = 15) -> np.ndarray:
    """Tissue mask based on local intensity variation."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    mu = cv2.blur(gray, (window, window))
    sq = cv2.blur(gray * gray, (window, window))
    sd = np.sqrt(np.maximum(sq - mu * mu, 0.0))
    return sd > sd_threshold


def nuclei_mask(hed: np.ndarray, structure: np.ndarray, min_area: int = 25,
                max_area: int = 3000) -> np.ndarray:
    h = hed[..., 0]
    values = h[structure] if structure.any() else h.ravel()
    if values.size < 64 or values.std() < 1e-4:
        return np.zeros_like(structure, dtype=bool)
    try:
        thr = float(threshold_otsu(values))
    except ValueError:
        thr = float(np.quantile(values, 0.8))
    mask = (h > thr) & structure
    mask = remove_small_objects(mask, min_size=min_area)
    lab = label(mask)
    if lab.max() > 0:
        areas = np.array([p.area for p in regionprops(lab)], dtype=np.float32)
        keep = {p.label for p in regionprops(lab) if p.area <= max_area}
        mask = np.isin(lab, list(keep)) if keep else np.zeros_like(mask, dtype=bool)
    else:
        areas = np.zeros(1, dtype=np.float32)
    return mask


def stroma_mask(hed: np.ndarray, structure: np.ndarray, h_quantile: float = 0.25,
                e_quantile: float = 0.55) -> np.ndarray:
    h = hed[..., 0]
    e = hed[..., 1]
    if not structure.any():
        return np.zeros_like(structure, dtype=bool)
    h_hi = float(np.quantile(h[structure], h_quantile))
    e_lo = float(np.quantile(e[structure], e_quantile))
    return structure & (h <= h_hi) & (e >= e_lo)


def extract_concepts(rgb: np.ndarray, min_coverage: float = 0.15, margin: int = 12) -> dict:
    # The public release contains tiles with dark scanner borders; cropping a thin
    # margin removes those edges before any measurement is taken.
    inner = rgb[margin:-margin, margin:-margin] if rgb.shape[0] > 2 * margin else rgb
    structure = structure_mask(inner)
    hed = rgb2hed(inner.astype(np.float32) / 255.0)
    nuc = nuclei_mask(hed, structure)
    stroma = stroma_mask(hed, structure)

    lab = label(nuc)
    areas = np.array([p.area for p in regionprops(lab)], dtype=np.float32)

    total = float(inner.shape[0] * inner.shape[1])
    structure_area = float(structure.sum())
    coverage = structure_area / total
    # Patches made almost entirely of glass carry no tissue concept; forcing the
    # cellular measures to zero avoids amplifying noise from a handful of pixels.
    valid = coverage >= min_coverage
    concepts = {
        "structure_coverage": coverage,
        "nuclei_area_fraction": float(nuc.sum()) / max(structure_area, 1.0) if valid else 0.0,
        "nuclei_count": float(len(areas)) if valid else 0.0,
        "nuclei_area_mean": float(areas.mean()) if (valid and areas.size) else 0.0,
        "nuclei_area_std": float(areas.std()) if (valid and areas.size) else 0.0,
        "stroma_fraction": float(stroma.sum()) / max(structure_area, 1.0) if valid else 0.0,
        "stain_h_mean": float(hed[..., 0][structure].mean()) if structure.any() else 0.0,
        "stain_e_mean": float(hed[..., 1][structure].mean()) if structure.any() else 0.0,
    }
    return concepts


def concept_masks(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    structure = structure_mask(rgb)
    hed = rgb2hed(rgb.astype(np.float32) / 255.0)
    return structure, nuclei_mask(hed, structure), stroma_mask(hed, structure)
