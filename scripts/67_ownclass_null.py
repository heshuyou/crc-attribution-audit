"""Step 67: a null reference for the own-class swept counterfactual.

The manuscript reads P = 0.016 on the stain-matched tiles as "the ranking is
uninformative", but without a reference distribution a near-zero value cannot
be distinguished from the value a random ranking would give on the same tiles
under the same class convention. This script supplies that reference: for
every block it repeats the own-class sweep with six independent random
orderings (each paired with its own reverse, so the null has the same
construction as P) and compares the observed P with the null distribution of
patch-mean and slide-level values.

Outputs: results/tcga_eval/owncls_null.csv, owncls_null_summary.json
"""
from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, RESULTS  # noqa: E402
from three_helpers import build_model, to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402
from importlib import import_module  # noqa: E402

match_mod = import_module("13e_stain_match")
m17 = import_module("17a_metric_compare")

from common import ROOT  # noqa: E402
TCGA = ROOT / "TCGA-CRC"
OUT = RESULTS / "tcga_eval"
N_TCGA = int(os.environ.get("N_TCGA", "200"))
FOLDS = tuple(int(v) for v in os.environ.get("FOLDS", "1,2,3").split(","))
N_RANDOM = int(os.environ.get("N_RANDOM", "6"))
SEED = 42


def sweeps(model, img, orders, cls, device) -> list[float]:
    images, tags = [], []
    for tag, order in enumerate(orders):
        for s in range(xc.STEPS + 1):
            n = int(round(m17.TOTAL * s / xc.STEPS))
            images.append(img if n == 0 else m17.erase(img, order[m17.TOTAL - n:]))
            tags.append(tag)
    probs = m17.batched_prob(model, images, cls, device)
    out = []
    for tag in range(len(orders)):
        curve = np.array([probs[i] for i, t in enumerate(tags) if t == tag])
        out.append(float(np.trapz(curve, dx=m17.STEP)))
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_mean, ref_std = match_mod.reference_stats()
    tiles = pd.read_csv(TCGA / "tiles_manifest.csv")
    rng = np.random.default_rng(SEED)
    per_slide = max(N_TCGA // tiles["case"].nunique(), 1)
    picked = []
    for case, sub in tiles.groupby("case"):
        idx = rng.choice(len(sub), size=min(per_slide, len(sub)), replace=False)
        picked.append(sub.iloc[idx])
    frame = pd.concat(picked).reset_index(drop=True)

    rows = []
    for fold in FOLDS:
        state = torch.load(RESULTS / f"03_naive_fold{fold}.pt", map_location="cpu")
        model = build_model(len(CLASSES))
        model.load_state_dict(state["model"])
        model.to(device).eval()
        local = np.random.default_rng(SEED + fold)
        for _, rec in frame.iterrows():
            img = xc.read_image(rec["path"])
            x = to_tensor(img).unsqueeze(0).to(device)
            x.requires_grad_(True)
            with torch.no_grad():
                cls_raw = int(torch.softmax(model(x), 1)[0].argmax())
            cam = xc.gradcam(model, x, cls_raw)
            order_cam = np.argsort(-xc.block_scores(cam))
            order_inv = np.argsort(xc.block_scores(cam))
            image = match_mod.match(img, ref_mean, ref_std)
            xm = to_tensor(image).unsqueeze(0).to(device)
            with torch.no_grad():
                pm = torch.softmax(model(xm), 1)[0].cpu().numpy()
            cls_own = int(pm.argmax())
            rand_orders = []
            for _ in range(N_RANDOM):
                o = local.permutation(m17.TOTAL)
                rand_orders.extend([o, np.argsort(o)])
            vals = sweeps(model, image, [order_cam, order_inv] + rand_orders, cls_own, device)
            p_cam = vals[0] - vals[1]
            pairs = [(vals[2 + 2 * k], vals[2 + 2 * k + 1]) for k in range(N_RANDOM)]
            p_rand = [a - b for a, b in pairs]
            rows.append({"fold": fold, "slide": rec["case"],
                         "pred_own": CLASSES[cls_own],
                         "p_cam": p_cam,
                         "p_rand_mean": float(np.mean(p_rand)),
                         "p_rand_sd": float(np.std(p_rand, ddof=1)),
                         **{f"p_rand{k}": float(v) for k, v in enumerate(p_rand)}})
        print(f"  fold {fold} done", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "owncls_null.csv", index=False)

    per_slide = table.groupby(["fold", "slide"])[["p_cam", "p_rand_mean"]].mean().reset_index()
    slide_cam = per_slide.groupby("slide").p_cam.mean()
    slide_rand = per_slide.groupby("slide").p_rand_mean.mean()
    boots = []
    rng2 = np.random.default_rng(SEED)
    for _ in range(4000):
        idx = rng2.choice(len(per_slide), len(per_slide), replace=True)
        boots.append(per_slide.iloc[idx].p_cam.mean())

    diff = per_slide.p_cam - per_slide.p_rand_mean
    sem = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    result = {
        "p_cam_mean": float(table.p_cam.mean()),
        "p_rand_mean": float(table.p_rand_mean.mean()),
        "p_rand_sd_within_patch": float(table.p_rand_sd.mean()),
        "p_rand_pooled_p05": float(np.nanpercentile(
            np.concatenate([table[f"p_rand{k}"].to_numpy() for k in range(N_RANDOM)]), 5)),
        "p_rand_pooled_p95": float(np.nanpercentile(
            np.concatenate([table[f"p_rand{k}"].to_numpy() for k in range(N_RANDOM)]), 95)),
        "cam_minus_null": float(diff.mean()),
        "cam_minus_null_sem": sem,
        "cam_minus_null_z": float(diff.mean() / sem) if sem > 0 else None,
        "slide_bootstrap_cam": [float(np.percentile(boots, 2.5)),
                                float(np.percentile(boots, 97.5))],
        "slide_null_mean": float(slide_rand.mean()),
        "n": int(len(table)), "n_slides": int(table.slide.nunique()),
        "folds": list(FOLDS), "n_random": N_RANDOM,
    }
    (OUT / "owncls_null_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
