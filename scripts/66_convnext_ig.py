"""Step 66: integrated gradients on the ConvNeXt, the second missing cell.

The family claim needs the CAM family on a transformer (65) and the
integrated-gradients family on the second convolutional backbone. Same
198-patch cohorts, same five naive folds, same zero baseline and 32
Riemann steps as the other integrated-gradients rows.

Outputs: results/families/convnext_ig_scores.csv, convnext_ig_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, RESULTS  # noqa: E402
from three_helpers import to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402
from importlib import import_module  # noqa: E402

fam = import_module("15a_families")
m17 = import_module("17a_metric_compare")
cnx = import_module("06a_convnext")

FOLDS = (1, 2, 3, 4, 5)
OUT = RESULTS / "families"


def two_sweeps(model, img, scores, cls, device) -> tuple[float, float]:
    order_cam = np.argsort(-scores)
    order_inv = np.argsort(scores)
    images, tags = [], []
    for tag, order in (("cam", order_cam), ("inv", order_inv)):
        for s in range(xc.STEPS + 1):
            n = int(round(m17.TOTAL * s / xc.STEPS))
            images.append(img if n == 0 else m17.erase(img, order[m17.TOTAL - n:]))
            tags.append(tag)
    probs = m17.batched_prob(model, images, cls, device)
    curves = {tag: np.array([probs[i] for i, t in enumerate(tags) if t == tag])
              for tag in ("cam", "inv")}
    return float(np.trapz(curves["cam"], dx=m17.STEP)), float(np.trapz(curves["inv"], dx=m17.STEP))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    ext = fam.sample_external()
    rows = []
    for fold in FOLDS:
        ckpt = RESULTS / f"19_convnext_naive_fold{fold}.pt"
        if not ckpt.exists():
            ckpt = RESULTS / f"06_convnext_naive_fold{fold}.pt"
        model = cnx.build_convnext().to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
        model.eval()
        for cohort, frame in (("internal", fam.sample_internal(fold)), ("external", ext)):
            for rec in frame.to_dict("records"):
                img = xc.read_image(rec["path"])
                x = to_tensor(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs = torch.softmax(model(x), 1)[0].cpu().numpy()
                pred = int(probs.argmax())
                sal = fam.integrated_gradients(model, img, pred, device)
                scores = xc.block_scores(sal)
                d_fwd, d_inv = two_sweeps(model, img, scores, pred, device)
                rows.append({"fold": fold, "cohort": cohort, "family": "convnext_ig",
                             "label": int(rec["label"]), "pred": CLASSES[pred],
                             "correct": int(pred == int(rec["label"])),
                             "prob": float(probs[pred]),
                             "del_fwd": d_fwd, "del_inv": d_inv,
                             "p": d_fwd - d_inv})
            print(f"  [convnext_ig fold{fold}] {cohort} done", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "convnext_ig_scores.csv", index=False)
    per_fold = table.groupby(["cohort", "fold"]).p.mean().unstack("cohort")
    diff = per_fold["external"] - per_fold["internal"]
    tci = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff))
    summary = {"p_internal": float(per_fold["internal"].mean()),
               "p_external": float(per_fold["external"].mean()),
               "diff": float(diff.mean()),
               "ci": [float(tci[0]), float(tci[1])],
               "folds_positive": int((diff > 0).sum()),
               "fold_values": [float(v) for v in diff],
               "n_per_cohort": int(len(table) // 2)}
    (OUT / "convnext_ig_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
