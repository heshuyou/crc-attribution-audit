"""Shared attribution and perturbation-curve helpers for the stain ladder.

Kept separate from three_helpers.py so the step-3 pipeline is untouched.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from common import IMAGE_SIZE

BLOCK = 16
GRID = IMAGE_SIZE // BLOCK
MEAN_FILL = np.array([150, 140, 160], dtype=np.uint8)
STEPS = 20


def gradcam(model, x: torch.Tensor, cls: int) -> np.ndarray:
    acts: list[torch.Tensor] = []

    def hook(_m, _i, out):
        acts.append(out)

    handle = model.layer4.register_forward_hook(hook)
    model.zero_grad(set_to_none=True)
    logits = model(x)
    handle.remove()
    a = acts[-1]
    g = torch.autograd.grad(logits[0, cls], a, retain_graph=False, allow_unused=True)[0]
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * a.detach()).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().float().cpu().numpy()
    cam = cam - cam.min()
    return cam / (cam.max() + 1e-8)


def block_scores(sal: np.ndarray) -> np.ndarray:
    return sal.reshape(GRID, BLOCK, GRID, BLOCK).mean(axis=(1, 3)).ravel()


def paste_blocks(base: np.ndarray, source: np.ndarray, order: np.ndarray, keep_n: int) -> np.ndarray:
    out = base.copy()
    for idx in order[:keep_n]:
        r, c = divmod(int(idx), GRID)
        out[r * BLOCK:(r + 1) * BLOCK, c * BLOCK:(c + 1) * BLOCK] = \
            source[r * BLOCK:(r + 1) * BLOCK, c * BLOCK:(c + 1) * BLOCK]
    return out


def prob_of(model, img: np.ndarray, cls: int, device) -> float:
    from three_helpers import to_tensor

    with torch.no_grad():
        return float(torch.softmax(model(to_tensor(img).unsqueeze(0).to(device)), 1)[0, cls].item())


def curve_auc(model, img: np.ndarray, order: np.ndarray, cls: int, device,
              mode: str, fill: np.ndarray, steps: int = STEPS) -> float:
    base_prob = prob_of(model, img, cls, device)
    total = GRID * GRID
    values = []
    for s in range(steps + 1):
        n = int(round(total * s / steps))
        if mode == "deletion":
            pert = img.copy()
            if n > 0:
                for idx in order[total - n:]:
                    r, c = divmod(int(idx), GRID)
                    block = (slice(r * BLOCK, (r + 1) * BLOCK), slice(c * BLOCK, (c + 1) * BLOCK))
                    pert[block] = fill if fill.ndim == 1 else fill[block]
            values.append(prob_of(model, pert, cls, device) / max(base_prob, 1e-6))
        else:
            pert = paste_blocks(fill, img, order, n) if n > 0 else fill.copy()
            values.append(prob_of(model, pert, cls, device))
    return float(np.trapz(np.array(values), dx=1.0 / steps))


def read_image(path: str) -> np.ndarray:
    img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if img.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return img


def lab_stats(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0) + 1e-6


def hed_shift(img: np.ndarray, delta: float) -> np.ndarray:
    """Stain-concentration imbalance.

    Hematoxylin density is scaled by (1 + delta) and eosin by (1 - delta) in
    optical-density space, then converted back to RGB. delta = 0 is the
    original patch; positive delta means over-stained nuclei with faded
    eosinophilic cytoplasm, negative delta the opposite. Both directions are
    physically plausible slide-preparation errors, so the ladder is symmetric
    around a meaningful origin and does not rely on an external target.
    """
    if delta == 0:
        return img
    from skimage.color import hed2rgb, rgb2hed

    hed = rgb2hed(img.astype(np.float32) / 255.0)
    hed[..., 0] = hed[..., 0] * (1.0 + delta)
    hed[..., 1] = hed[..., 1] * (1.0 - delta)
    rgb = np.clip(hed2rgb(hed), 0.0, 1.0)
    return (rgb * 255.0).astype(np.uint8)
