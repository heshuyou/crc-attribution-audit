"""Step 10: controlled stain-shift ladder.

The cohort shift measured in step 3 bundles scanner, stain protocol and
preparation differences that cannot be manipulated. This script turns stain
concentration into a knob.

Every external patch is decomposed into hematoxylin and eosin optical densities,
hematoxylin is scaled by (1 + delta) and eosin by (1 - delta), and the patch is
reconstructed:

    delta < 0   eosin-heavy, nuclei pale
    delta = 0   original patch
    delta > 0   hematoxylin-heavy, cytoplasm pale

delta = 0 sits at the natural origin, both signs are physically plausible slide
errors, and a pilot sweep shows accuracy falls monotonically with |delta|
(0.93 at delta = 0, 0.76/0.64 at +-0.4, 0.44/0.21 at +-0.8). The ladder is
therefore monotone in appearance shift and every checkpoint sees the same
pixels at every level.

Measured at each level: accuracy, deletion AUC for CAM and for the random
ordering, insertion AUC for both orderings, hence the redundancy ratio.

Predictions:
  L1  accuracy falls with |delta|, symmetrically
  L2  redundancy ratio rises with |delta|, symmetrically
  L3  redundancy and accuracy move in opposite directions across the ladder

Outputs: results/stain_ladder/ladder_{protocol}_fold{k}.csv (one row per patch
and level), results/stain_ladder/ladder_summary.csv
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, NCT_DIR, RESULTS, SPLITS, VAL_DIR  # noqa: E402
from three_helpers import build_model  # noqa: E402
import xai_curves as xc  # noqa: E402

LEVELS = tuple(float(x) for x in os.environ.get("LEVELS", "-0.6,-0.3,0,0.3,0.6").split(","))
PER_CLASS = int(os.environ.get("PER_CLASS", 25))
PROTOCOLS = tuple(p for p in os.environ.get("PROTOCOLS", "naive,staingroup").split(","))
FOLDS = tuple(int(x) for x in os.environ.get("FOLDS", "1,2,3,4,5").split(","))
EXCLUDED = ("BACK",)
OUT = RESULTS / os.environ.get("OUT_NAME", "stain_ladder")
BLUR_SIGMA = 12


def external_frame(per_class: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for cls in CLASSES:
        if cls in EXCLUDED:
            continue
        files = sorted((VAL_DIR / cls).glob("*.tif"))
        if not files:
            files = sorted((VAL_DIR / cls).glob("*.tiff"))
        idx = rng.choice(len(files), size=min(per_class, len(files)), replace=False)
        for i in idx:
            rows.append({"path": str(files[i]), "label": CLASSES.index(cls), "class": cls})
    return pd.DataFrame(rows)


def load_weights(path: Path, device):
    model = build_model(len(CLASSES))
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame = external_frame(PER_CLASS)
    print(f"external patches per level: {len(frame)}; levels: {LEVELS}", flush=True)

    rows_all = []
    for protocol in PROTOCOLS:
        for fold in FOLDS:
            out_csv = OUT / f"ladder_{protocol}_fold{fold}.csv"
            if out_csv.exists():
                print(f"skip {out_csv.name}", flush=True)
                rows_all.append(pd.read_csv(out_csv))
                continue
            model = load_weights(RESULTS / f"03_{protocol}_fold{fold}.pt", device)
            part = []
            for alpha in LEVELS:
                rng = np.random.default_rng(20261125 + fold)
                for rec in frame.to_dict("records"):
                    img = xc.hed_shift(xc.read_image(rec["path"]), alpha)
                    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=BLUR_SIGMA)
                    from three_helpers import to_tensor
                    x = to_tensor(img).unsqueeze(0).to(device)
                    with torch.no_grad():
                        prob = torch.softmax(model(x), 1)[0].cpu().numpy()
                    pred = int(prob.argmax())
                    cam = xc.gradcam(model, x, pred)
                    order_cam = np.argsort(-xc.block_scores(cam))
                    order_inv = np.argsort(xc.block_scores(cam))
                    order_rand = np.argsort(-rng.random(xc.GRID * xc.GRID).astype(np.float32))
                    part.append({
                        "alpha": alpha, "class": rec["class"], "pred": CLASSES[pred],
                        "correct": int(pred == rec["label"]),
                        "del_cam": xc.curve_auc(model, img, order_cam, pred, device,
                                               "deletion", xc.MEAN_FILL),
                        "del_rand": xc.curve_auc(model, img, order_rand, pred, device,
                                                "deletion", xc.MEAN_FILL),
                        "del_inv": xc.curve_auc(model, img, order_inv, pred, device,
                                               "deletion", xc.MEAN_FILL),
                        "ins_cam": xc.curve_auc(model, img, order_cam, pred, device,
                                               "insertion", blurred),
                        "ins_rand": xc.curve_auc(model, img, order_rand, pred, device,
                                                "insertion", blurred),
                    })
                print(f"  [{protocol} fold{fold}] alpha={alpha} done", flush=True)
            part = pd.DataFrame(part)
            part["protocol"] = protocol
            part["fold"] = fold
            part.to_csv(out_csv, index=False)
            rows_all.append(part)
            print(f"saved {out_csv.name}", flush=True)

    if not rows_all:
        return
    table = pd.concat(rows_all, ignore_index=True)
    per_level = table.groupby(["protocol", "fold", "alpha"]).agg(
        n=("correct", "size"), acc=("correct", "mean"),
        del_cam=("del_cam", "mean"), del_rand=("del_rand", "mean"),
        del_inv=("del_inv", "mean"),
        ins_cam=("ins_cam", "mean"), ins_rand=("ins_rand", "mean")).reset_index()
    per_level["rr"] = per_level["del_cam"] / per_level["del_rand"].clip(lower=1e-6)
    per_level["sr"] = per_level["ins_cam"] / per_level["ins_rand"].clip(lower=1e-6)
    per_level["polarity"] = per_level["del_cam"] - per_level["del_inv"]
    per_level.to_csv(OUT / "ladder_summary.csv", index=False)
    print(per_level.groupby("alpha")[["acc", "rr", "sr", "del_cam", "del_rand", "del_inv",
                                     "polarity"]].mean().round(3))

    from scipy.stats import spearmanr
    tests = {}
    for key, col in (("L1_acc_vs_alpha", "acc"), ("L2_rr_vs_alpha", "rr"),
                     ("L2b_polarity_vs_absalpha", "polarity")):
        rhos = []
        for keys, sub in per_level.groupby(["protocol", "fold"]):
            if sub[col].nunique() < 3:
                continue
            rhos.append(spearmanr(sub["alpha"].abs(), sub[col]).correlation)
        tests[key] = {"mean_rho": float(np.mean(rhos)) if rhos else float("nan"),
                      "n_settings": len(rhos),
                      "all_same_sign": bool(all(r > 0 for r in rhos) or all(r < 0 for r in rhos))
                      if rhos else None}
    rho, p = spearmanr(per_level["rr"], per_level["acc"])
    tests["L3_rr_vs_acc_across_ladder"] = {"rho": float(rho), "p": float(p), "n": int(len(per_level))}
    rho, p = spearmanr(per_level["polarity"], per_level["acc"])
    tests["L3b_polarity_vs_acc_across_ladder"] = {"rho": float(rho), "p": float(p),
                                                  "n": int(len(per_level))}
    rho2, p2 = spearmanr(per_level["rr"], per_level["del_rand"])
    tests["rr_vs_random_baseline"] = {"rho": float(rho2), "p": float(p2), "n": int(len(per_level))}
    rho3, p3 = spearmanr(per_level["polarity"], per_level["del_inv"])
    tests["polarity_vs_inverse_baseline"] = {"rho": float(rho3), "p": float(p3),
                                             "n": int(len(per_level))}
    with open(OUT / "ladder_tests.json", "w", encoding="utf-8") as fh:
        json.dump(tests, fh, indent=2, default=float)
    print(json.dumps(tests, indent=2, default=float))


if __name__ == "__main__":
    main()
