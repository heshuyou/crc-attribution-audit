"""Sensitivity check for the stain counterfactual: audit the matched arm under its own prediction.

The primary counterfactual keeps the class fixed at the raw-tile prediction so that
both arms sweep the same scalar. Matching the stain statistics changes that
prediction on most blocks, so this script repeats the matched arm while pointing
the deletion sweep at the class the model chooses on the matched tile. If the
polarity gap still collapses, the collapse is a property of the ordering and not
of sweeping a class the model has abandoned.

Outputs: results/tcga_eval/stainmatch_owncls.csv, stainmatch_owncls_summary.json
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
import xai_curves as xc  # noqa: E402
from three_helpers import build_model, to_tensor  # noqa: E402

match_mod = importlib.import_module("13e_stain_match")

from common import ROOT  # noqa: E402
TCGA = ROOT / "TCGA-CRC"
OUT = RESULTS / "tcga_eval"
N_TCGA = int(os.environ.get("N_TCGA", "200"))
FOLDS = tuple(int(v) for v in os.environ.get("FOLDS", "1,2,3").split(","))
SEED = 42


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
        for _, rec in frame.iterrows():
            img = xc.read_image(rec["path"])
            x = to_tensor(img).unsqueeze(0).to(device)
            x.requires_grad_(True)
            with torch.no_grad():
                cls_raw = int(torch.softmax(model(x), 1)[0].argmax())
            cam = xc.gradcam(model, x, cls_raw)
            scores = xc.block_scores(cam)
            order_cam = np.argsort(-scores)
            order_inv = np.argsort(scores)

            image = match_mod.match(img, ref_mean, ref_std)
            xm = to_tensor(image).unsqueeze(0).to(device)
            with torch.no_grad():
                pm = torch.softmax(model(xm), 1)[0].cpu().numpy()
            cls_own = int(pm.argmax())

            auc_cam, _ = match_mod.deletion(model, image, order_cam, cls_own, device)
            auc_inv, _ = match_mod.deletion(model, image, order_inv, cls_own, device)
            rows.append({"fold": fold, "slide": rec["case"],
                         "pred_raw": CLASSES[cls_raw], "pred_own": CLASSES[cls_own],
                         "flip": int(cls_own != cls_raw),
                         "conf_own": float(pm[cls_own]),
                         "del_cam": auc_cam, "del_inv": auc_inv,
                         "p": auc_cam - auc_inv})
        print(f"  fold {fold} done", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "stainmatch_owncls.csv", index=False)
    per_slide = table.groupby(["fold", "slide"]).p.mean().reset_index()
    vals = per_slide.groupby("slide").p.mean().to_numpy()
    rng2 = np.random.default_rng(SEED)
    draws = [rng2.choice(vals, len(vals), replace=True).mean() for _ in range(4000)]
    result = {"p_mean": float(table.p.mean()), "p_sd": float(table.p.std()),
              "del_cam": float(table.del_cam.mean()), "del_inv": float(table.del_inv.mean()),
              "conf_own": float(table.conf_own.mean()), "flip_rate": float(table.flip.mean()),
              "slide_bootstrap": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
              "n": int(len(table)), "n_slides": int(table.slide.nunique()),
              "folds": list(FOLDS)}
    (OUT / "stainmatch_owncls_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
