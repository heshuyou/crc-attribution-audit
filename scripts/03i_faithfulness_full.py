"""Expanded faithfulness benchmark: deletion, insertion and pointing game.

Improvements over the 36-image pilot:
  * both cohorts are covered with 9 classes x 20 patches,
  * every fold model is evaluated, so the benchmark inherits the five-fold CI,
  * two fill strategies for deletion and a blurred base for insertion,
  * a random-block ordering for every metric as the chance level,
  * pointing game against the nuclei mask, which ties the saliency map back to
    the measurable concepts introduced in step 2.

Per-image rows are stored; aggregation is done by 03j_aggregate_faithfulness.py.
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import CLASSES, IMAGE_SIZE, RESULTS, SPLITS
from concepts import concept_masks
from three_helpers import GradCAM, PatchDataset, build_model, load_external, to_tensor

FOLDS = tuple(int(x) for x in os.environ.get("FOLDS", "1,2,3,4,5").split(",") if x)
PROTOCOLS = tuple(p for p in os.environ.get("PROTOCOLS", "naive,staingroup").split(",") if p)
PER_CLASS = int(os.environ.get("PER_CLASS", 20))
OUT_SUBDIR = os.environ.get("OUT_SUBDIR", "faithfulness")
STEPS = 20
BLOCK = 16
GRID = IMAGE_SIZE // BLOCK
MEAN_RGB = np.array([150, 140, 160], dtype=np.uint8)
BLUR_SIGMA = 12


def load_weights(path, device):
    model = build_model(len(CLASSES))
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model


def read_image(path: str) -> np.ndarray:
    img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if img.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return img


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
    with torch.no_grad():
        return float(torch.softmax(model(to_tensor(img).unsqueeze(0).to(device)), 1)[0, cls].item())


def curve_auc(model, img: np.ndarray, order: np.ndarray, cls: int, device,
              mode: str, fill: np.ndarray) -> float:
    base_prob = prob_of(model, img, cls, device)
    total = GRID * GRID
    values = []
    for s in range(STEPS + 1):
        frac = s / STEPS
        n = int(round(total * frac))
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
    return float(np.trapz(np.array(values), dx=1.0 / STEPS))


def pointing_game(cam: np.ndarray, nuclei: np.ndarray, tissue: np.ndarray) -> dict:
    peak = np.unravel_index(int(np.argmax(cam)), cam.shape)
    hit_nuclei = bool(nuclei[peak])
    hit_tissue = bool(tissue[peak])
    mass_tissue = float(cam[tissue].sum() / max(cam.sum(), 1e-8)) if tissue.any() else float("nan")
    thr = np.quantile(cam, 1.0 - 0.01)
    top = cam >= thr
    mass_top_nuclei = float(nuclei[top].mean()) if top.any() else float("nan")
    return {
        "pg_nuclei": int(hit_nuclei),
        "pg_tissue": int(hit_tissue),
        "cam_mass_tissue": mass_tissue,
        "top1_mass_nuclei": mass_top_nuclei,
    }


def evaluate_model(model, cohort: pd.DataFrame, device, rng) -> pd.DataFrame:
    cam_fn = GradCAM(model, model.layer4)
    rows = []
    for rec in cohort.to_dict("records"):
        img = read_image(rec["path"])
        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=BLUR_SIGMA)
        tissue, nuclei, _ = concept_masks(img)
        x = to_tensor(img).unsqueeze(0).to(device)
        x.requires_grad_(True)
        cam = cam_fn(x)
        with torch.no_grad():
            prob = torch.softmax(model(x), 1)[0].cpu().numpy()
        pred = int(prob.argmax())
        cam_b = block_scores(cam)
        rand_b = rng.random(GRID * GRID).astype(np.float32)
        order_cam = np.argsort(-cam_b)
        order_rand = np.argsort(-rand_b)
        order_inv = np.argsort(cam_b)
        row = {
            "class": rec["class"], "pred": CLASSES[pred], "correct": int(pred == rec["label"]),
            "del_cam_mean": curve_auc(model, img, order_cam, pred, device, "deletion", MEAN_RGB),
            "del_cam_blur": curve_auc(model, img, order_cam, pred, device, "deletion", blurred),
            "del_rand_mean": curve_auc(model, img, order_rand, pred, device, "deletion", MEAN_RGB),
            "del_rand_blur": curve_auc(model, img, order_rand, pred, device, "deletion", blurred),
            "del_invcam_mean": curve_auc(model, img, order_inv, pred, device, "deletion", MEAN_RGB),
            "ins_cam": curve_auc(model, img, order_cam, pred, device, "insertion", blurred),
            "ins_rand": curve_auc(model, img, order_rand, pred, device, "insertion", blurred),
        }
        row.update(pointing_game(cam, nuclei, tissue))
        rows.append(row)
    return pd.DataFrame(rows)


def internal_cohort(protocol: str, fold: int, per_class: int, seed: int) -> pd.DataFrame:
    split = pd.read_csv(SPLITS / f"{protocol}_fold{fold}.csv")
    val = split[split["role"] == "val"]
    rows = []
    for cls in CLASSES:
        sub = val[val["class"] == cls]
        rows.append(sub.sample(min(len(sub), per_class), random_state=seed))
    return pd.concat(rows).reset_index(drop=True)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    only = os.environ.get("PROTOCOL_FILTER", "")
    out_dir = RESULTS / OUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for protocol in PROTOCOLS:
        if only and protocol != only:
            continue
        for fold in FOLDS:
            path = out_dir / f"{protocol}_fold{fold}.csv"
            if path.exists():
                print(f"skip {path.name}", flush=True)
                continue
            model = load_weights(RESULTS / f"03_{protocol}_fold{fold}.pt", device)
            rng = np.random.default_rng(20261124 + fold)
            frames = []
            for cohort, frame in (
                ("internal", internal_cohort(protocol, fold, PER_CLASS, 42 + fold)),
                ("external", load_external(per_class=PER_CLASS)),
            ):
                part = evaluate_model(model, frame, device, rng)
                part["cohort"] = cohort
                part["protocol"] = protocol
                part["fold"] = fold
                frames.append(part)
            pd.DataFrame(pd.concat(frames, ignore_index=True)).to_csv(path, index=False)
            print(f"saved {path.name} ({len(frames[0]) + len(frames[1])} patches)", flush=True)


if __name__ == "__main__":
    main()
