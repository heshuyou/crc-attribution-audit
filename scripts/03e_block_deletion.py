"""Block-level deletion benchmark with a matched random control.

The earlier pixel-level deletion used a per-pixel random map, which behaves
like salt-and-pepper noise and destroys the image faster than any coherent
saliency map; that makes Grad-CAM look worse than chance by construction.

This script fixes the granularity: every attribution is reduced to a grid of
16x16 blocks, blocks are removed in ranked order, and the random control
removes the same number of blocks in random order. All three orderings use
the same fill value, so the comparison is like for like.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from common import CLASSES, IMAGE_SIZE, RESULTS, SEED, SPLITS
from concepts import structure_mask
from three_helpers import GradCAM, build_model, load_external, to_tensor

STEPS = 20
PER_CLASS = 4
BLOCK = 16
GRID = IMAGE_SIZE // BLOCK
MEAN_RGB = np.array([150, 140, 160], dtype=np.uint8)
PROTOCOL = "naive"


def load_weights(path, device):
    model = build_model(len(CLASSES))
    state = torch.load(path, map_location=device)
    if isinstance(state, dict):
        for key in ("model", "state_dict"):
            if key in state:
                state = state[key]
                break
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def internal_sample() -> pd.DataFrame:
    split = pd.read_csv(SPLITS / f"{PROTOCOL}_fold1.csv")
    val = split[split["role"] == "val"]
    rows = []
    for cls in CLASSES:
        sub = val[val["class"] == cls]
        rows.append(sub.sample(min(len(sub), PER_CLASS), random_state=SEED))
    return pd.concat(rows).reset_index(drop=True)


def read_image(path: str) -> np.ndarray:
    img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if img.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return img


def block_scores(sal: np.ndarray) -> np.ndarray:
    pooled = sal.reshape(GRID, BLOCK, GRID, BLOCK).mean(axis=(1, 3))
    return pooled.ravel()


def block_deletion_auc(model, img: np.ndarray, order: np.ndarray, pred: int, device) -> float:
    with torch.no_grad():
        base = torch.softmax(model(to_tensor(img).unsqueeze(0).to(device)), 1)[0, pred].item()
    values = []
    total = GRID * GRID
    for s in range(STEPS + 1):
        keep_n = int(round(total * (1.0 - s / STEPS)))
        pert = img.copy()
        if keep_n < total:
            removed = order[keep_n:]
            for idx in removed:
                r, c = divmod(int(idx), GRID)
                pert[r * BLOCK:(r + 1) * BLOCK, c * BLOCK:(c + 1) * BLOCK] = MEAN_RGB
        with torch.no_grad():
            p = torch.softmax(model(to_tensor(pert).unsqueeze(0).to(device)), 1)[0, pred].item()
        values.append(p / max(base, 1e-6))
    return float(np.trapz(np.array(values), dx=1.0 / STEPS))


def occlusion_block_scores(model, img: np.ndarray, pred: int, device) -> np.ndarray:
    x0 = to_tensor(img).unsqueeze(0).to(device)
    with torch.no_grad():
        base = torch.softmax(model(x0), 1)[0, pred].item()
    batch = [to_tensor(img).clone() for _ in range(GRID * GRID)]
    for idx in range(GRID * GRID):
        r, c = divmod(idx, GRID)
        batch[idx][:, r * BLOCK:(r + 1) * BLOCK, c * BLOCK:(c + 1) * BLOCK] = torch.tensor(
            (MEAN_RGB / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225]),
            dtype=torch.float32,
        ).view(3, 1, 1)
    with torch.no_grad():
        probs = torch.softmax(model(torch.stack(batch).to(device)), 1)[:, pred].cpu().numpy()
    return np.maximum(base - probs, 0.0)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_weights(RESULTS / f"03_{PROTOCOL}_fold1.pt", device)
    cam_fn = GradCAM(model, model.layer4)

    internal = internal_sample()
    external = load_external(per_class=PER_CLASS)
    reports = {}
    for name, frame in (("internal", internal), ("external", external)):
        recs = []
        rng = np.random.default_rng(SEED)
        for row in tqdm(frame.to_dict("records"), desc=name):
            img = read_image(row["path"])
            x = to_tensor(img).unsqueeze(0).to(device)
            x.requires_grad_(True)
            cam = cam_fn(x)
            with torch.no_grad():
                prob = torch.softmax(model(x), 1)[0].cpu().numpy()
            pred = int(prob.argmax())
            occ = occlusion_block_scores(model, img, pred, device)
            cam_b = block_scores(cam)
            tissue = structure_mask(img).reshape(GRID, BLOCK, GRID, BLOCK).mean(axis=(1, 3)).ravel()
            recs.append({
                "class": row["class"],
                "auc_cam": block_deletion_auc(model, img, np.argsort(-cam_b), pred, device),
                "auc_occ": block_deletion_auc(model, img, np.argsort(-occ), pred, device),
                "auc_invcam": block_deletion_auc(model, img, np.argsort(cam_b), pred, device),
                "auc_random": float(np.mean([
                    block_deletion_auc(model, img, rng.permutation(GRID * GRID), pred, device)
                    for _ in range(3)
                ])),
                "cam_occ_rho": float(np.corrcoef(
                    pd.Series(cam_b).rank(), pd.Series(occ).rank()
                )[0, 1]),
                "cam_mass_in_tissue": float(cam_b[tissue >= 0.15].sum() / max(cam_b.sum(), 1e-8)),
            })
        frame_out = pd.DataFrame(recs)
        frame_out.to_csv(RESULTS / f"03e_block_{name}.csv", index=False)
        summary = {c: {"mean": float(frame_out[c].mean()), "std": float(frame_out[c].std())}
                   for c in frame_out.columns if c != "class"}
        reports[name] = summary
        print(name, json.dumps(summary, indent=1))
    (RESULTS / "03e_block_deletion.json").write_text(json.dumps(reports, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
