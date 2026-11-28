"""Run the five-fold protocol for both split strategies and store per-fold metrics.

Each fold trains a fresh ResNet-50 on its own training split, then records:
  * in-domain validation accuracy, macro F1 and ECE,
  * external cohort accuracy, macro F1, ECE and per-class recall,
  * block-level deletion AUC of Grad-CAM, inverse Grad-CAM and matched random
    block removal on a fixed 36-patch external subset (identical across folds,
    so the folds are paired).

Existing checkpoints are reused, existing per-fold JSON files are skipped, so
the script can be interrupted and resumed.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import CLASSES, FIGURES, IMAGE_SIZE, RESULTS, SEED, SPLITS, dump_json, set_deterministic

train_mod = importlib.import_module("03_train_and_explain")
block_mod = importlib.import_module("03e_block_deletion")

FOLD_DIR = RESULTS / "folds"
PROTOCOLS = ("naive", "staingroup")
FOLDS = (1, 2, 3, 4, 5)


def evaluate_in_domain(model, protocol: str, fold: int, device) -> dict:
    split = pd.read_csv(SPLITS / f"{protocol}_fold{fold}.csv")
    val = split[split["role"] == "val"].reset_index(drop=True)
    loader = DataLoader(train_mod.PatchDataset(val, train=False), batch_size=256,
                        shuffle=False, num_workers=train_mod.NUM_WORKERS, pin_memory=True)
    return train_mod.evaluate(model, loader, device)


def evaluate_external(model, device, per_class: int = 20) -> dict:
    ext = train_mod.load_external(per_class=per_class)
    loader = DataLoader(train_mod.PatchDataset(ext, train=False), batch_size=256,
                        shuffle=False, num_workers=train_mod.NUM_WORKERS, pin_memory=True)
    return train_mod.evaluate(model, loader, device)


def deletion_block(model, cam_fn, frame: pd.DataFrame, device) -> dict:
    rng = np.random.default_rng(SEED)
    rows = []
    for rec in frame.to_dict("records"):
        img = block_mod.read_image(rec["path"])
        x = block_mod.to_tensor(img).unsqueeze(0).to(device)
        x.requires_grad_(True)
        cam = cam_fn(x)
        with torch.no_grad():
            prob = torch.softmax(model(x), 1)[0].cpu().numpy()
        pred = int(prob.argmax())
        cam_b = block_mod.block_scores(cam)
        rows.append({
            "class": rec["class"],
            "auc_cam": block_mod.block_deletion_auc(model, img, np.argsort(-cam_b), pred, device),
            "auc_invcam": block_mod.block_deletion_auc(model, img, np.argsort(cam_b), pred, device),
            "auc_random": float(np.mean([
                block_mod.block_deletion_auc(model, img, rng.permutation(block_mod.GRID * block_mod.GRID), pred, device)
                for _ in range(3)
            ])),
        })
    frame_out = pd.DataFrame(rows)
    return {
        "auc_cam": float(frame_out["auc_cam"].mean()),
        "auc_invcam": float(frame_out["auc_invcam"].mean()),
        "auc_random": float(frame_out["auc_random"].mean()),
        "n": int(len(frame_out)),
    }


def run_fold(protocol: str, fold: int, device) -> dict:
    ckpt = RESULTS / f"03_{protocol}_fold{fold}.pt"
    if not ckpt.exists():
        ckpt = train_mod.train_one(protocol, fold)
    model = train_mod.build_model().to(device)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model"])
    model.eval()

    in_domain = evaluate_in_domain(model, protocol, fold, device)
    external = evaluate_external(model, device)

    cam_fn = block_mod.GradCAM(model, model.layer4)
    subset = train_mod.load_external(per_class=4)
    deletion = deletion_block(model, cam_fn, subset, device)

    return {
        "protocol": protocol,
        "fold": fold,
        "epoch": int(state.get("epoch", -1)),
        "in_domain": in_domain,
        "external": external,
        "deletion": deletion,
    }


def main() -> None:
    set_deterministic()
    torch.backends.cudnn.benchmark = True
    FOLD_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    only = os.environ.get("PROTOCOL_FILTER", "")
    for protocol in PROTOCOLS:
        if only and protocol != only:
            continue
        for fold in FOLDS:
            out = FOLD_DIR / f"{protocol}_fold{fold}.json"
            if out.exists():
                print(f"skip {out.name}", flush=True)
                continue
            t0 = time.time()
            record = run_fold(protocol, fold, device)
            dump_json(record, out)
            print(f"[{protocol} fold{fold}] acc_in={record['in_domain']['accuracy']:.4f} "
                  f"acc_ext={record['external']['accuracy']:.4f} "
                  f"del_cam={record['deletion']['auc_cam']:.3f} "
                  f"del_rand={record['deletion']['auc_random']:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
