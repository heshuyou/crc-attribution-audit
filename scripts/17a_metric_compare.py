"""Step 17a: put P next to the established faithfulness batteries.

Three quantities are computed on the same patches, from the same Grad-CAM map,
so that a reader can compare P with what the literature already uses:

  P            polarity gap, deletion integral of the CAM ordering minus the
               same integral under the reversed ordering of the same map
  AOPC         mean over the sweep of (drop under random ordering minus drop
               under CAM ordering), i.e. the area between the two curves scaled
               by the number of steps
  Sensitivity-n for random subsets of block sizes in K_SIZES, the Spearman
               correlation between the summed relevance of the subset and the
               probability actually lost when that subset is erased

All perturbations for a patch are stacked into two batched forward passes, so
this runs at GPU throughput rather than one image at a time.

Outputs: results/metric_compare/metric_compare.csv, summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, RESULTS  # noqa: E402
from three_helpers import build_model, to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402
from importlib import import_module  # noqa: E402

fam = import_module("15a_families")

FOLDS = (1, 2, 3, 4, 5)
N_PER_COHORT = 200
K_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 196)
REPEATS = 3
OUT = RESULTS / "metric_compare"
SEED = 33
STEP = 1.0 / xc.STEPS
TOTAL = xc.GRID * xc.GRID


def erase(img: np.ndarray, idx) -> np.ndarray:
    out = img.copy()
    for j in idx:
        r, c = divmod(int(j), xc.GRID)
        out[r * xc.BLOCK:(r + 1) * xc.BLOCK, c * xc.BLOCK:(c + 1) * xc.BLOCK] = xc.MEAN_FILL
    return out


def batched_prob(model, imgs, cls, device) -> np.ndarray:
    x = torch.stack([to_tensor(im) for im in imgs]).to(device)
    with torch.no_grad():
        return torch.softmax(model(x), 1)[:, cls].cpu().numpy()


def curves_and_sensitivity(model, img, scores, cls, device, rng):
    order_cam = np.argsort(-scores)
    order_inv = np.argsort(scores)
    order_rand = rng.permutation(TOTAL)
    images, tags = [], []
    for tag, order in (("cam", order_cam), ("rand", order_rand), ("inv", order_inv)):
        for s in range(xc.STEPS + 1):
            n = int(round(TOTAL * s / xc.STEPS))
            images.append(img if n == 0 else erase(img, order[TOTAL - n:]))
            tags.append((tag, s))
    probs = batched_prob(model, images, cls, device)
    curves = {}
    for tag in ("cam", "rand", "inv"):
        curves[tag] = np.array([probs[i] for i, (t, _) in enumerate(tags) if t == tag])

    sub_images, sub_scores = [], []
    for k in K_SIZES:
        for _ in range(REPEATS):
            idx = rng.choice(TOTAL, size=min(k, TOTAL), replace=False)
            sub_images.append(erase(img, idx))
            sub_scores.append(float(scores[idx].sum()))
    sub_probs = batched_prob(model, sub_images, cls, device)
    rho = spearmanr(np.array(sub_scores), curves["cam"][0] - sub_probs).statistic
    return curves, float(rho)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    ext = fam.sample_external()
    rows = []
    for fold in FOLDS:
        inner = fam.sample_internal(fold)
        state = torch.load(RESULTS / f"03_naive_fold{fold}.pt", map_location="cpu")
        model = build_model(len(CLASSES))
        model.load_state_dict(state["model"])
        model.to(device).eval()
        for cohort, frame in (("internal", inner), ("external", ext)):
            rng = np.random.default_rng(SEED + fold)
            for rec in frame.to_dict("records"):
                img = xc.read_image(rec["path"])
                x = to_tensor(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs = torch.softmax(model(x), 1)[0].cpu().numpy()
                pred = int(probs.argmax())
                scores = xc.block_scores(xc.gradcam(model, x, pred))
                curves, sens = curves_and_sensitivity(model, img, scores, pred, device, rng)
                row = {"fold": fold, "cohort": cohort, "label": int(rec["label"]),
                       "pred": CLASSES[pred], "correct": int(pred == int(rec["label"])),
                       "prob": float(probs[pred]), "sens_n": sens,
                       "aopc": float(np.mean(curves["rand"] - curves["cam"]))}
                for tag in ("cam", "rand", "inv"):
                    row[f"del_{tag}"] = float(np.trapz(curves[tag], dx=STEP))
                row["p"] = row["del_cam"] - row["del_inv"]
                rows.append(row)
            print(f"  [fold{fold}] {cohort} done", flush=True)
        table = pd.DataFrame(rows)
        table.to_csv(OUT / "metric_compare.csv", index=False)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "metric_compare.csv", index=False)
    per = table.groupby(["cohort", "fold"])[
        ["p", "aopc", "sens_n", "del_cam", "del_rand", "del_inv", "correct"]].mean()
    summary = {}
    for metric in ("p", "aopc", "sens_n"):
        wide = per[metric].unstack(0)
        diff = wide["external"] - wide["internal"]
        summary[metric] = {"internal": float(wide["internal"].mean()),
                           "external": float(wide["external"].mean()),
                           "diff": float(diff.mean()),
                           "folds_positive": int((diff > 0).sum()),
                           "fold_values": [float(v) for v in diff]}
    summary["auc"] = {"cam": float(per["del_cam"].groupby("cohort").mean().mean())}
    summary["accuracy"] = {"internal": float(table.loc[table.cohort == "internal", "correct"].mean()),
                           "external": float(table.loc[table.cohort == "external", "correct"].mean())}
    summary["n_per_cohort"] = int(len(table) // 2)
    summary["k_sizes"] = list(K_SIZES)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(per.round(4).to_string())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
