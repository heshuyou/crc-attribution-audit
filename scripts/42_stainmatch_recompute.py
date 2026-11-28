"""Recompute the stain-match arms with a separate forward pass per arm.

The first version of this experiment (13e) computed the predicted class and its
probability once on the raw tile and copied both columns into the matched arm,
so the reported "unchanged confidence" was the raw pass counted twice. This
script repeats the identical protocol but records, per arm, the model's own
prediction, the probability of that class, and the probability of the raw
prediction, and keeps the deletion ordering fixed on the raw class so that P
stays comparable across arms.

Outputs: results/tcga_eval/stainmatch_v2.csv, stainmatch_v2_summary.json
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
FOLDS = tuple(int(v) for v in os.environ.get("FOLDS", "1,2,3,4,5").split(","))
SEED = 42


def arm_record(model, image, cls, device):
    x = to_tensor(image).unsqueeze(0).to(device)
    with torch.no_grad():
        p = torch.softmax(model(x), 1)[0].cpu().numpy()
    pred = int(p.argmax())
    return p, pred


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_mean, ref_std = match_mod.reference_stats()
    print("reference hed stats ready", flush=True)

    tiles = pd.read_csv(TCGA / "tiles_manifest.csv")
    rng = np.random.default_rng(SEED)
    per_slide = max(N_TCGA // tiles["case"].nunique(), 1)
    picked = []
    for case, sub in tiles.groupby("case"):
        idx = rng.choice(len(sub), size=min(per_slide, len(sub)), replace=False)
        picked.append(sub.iloc[idx])
    frame = pd.concat(picked).reset_index(drop=True)
    print(f"tiles: {len(frame)} from {frame['case'].nunique()} slides", flush=True)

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
                cls = int(torch.softmax(model(x), 1)[0].argmax())
            cam = xc.gradcam(model, x, cls)
            scores = xc.block_scores(cam)
            order_cam = np.argsort(-scores)
            order_inv = np.argsort(scores)
            p_raw, pred_raw = arm_record(model, img, None, device)
            for arm in ("raw", "matched"):
                image = img if arm == "raw" else match_mod.match(img, ref_mean, ref_std)
                p_arm, pred_arm = arm_record(model, image, None, device)
                row = {"fold": fold, "slide": rec["case"], "arm": arm,
                       "pred_raw": CLASSES[pred_raw],
                       "pred_arm": CLASSES[pred_arm],
                       "flip": int(pred_arm != pred_raw),
                       "conf_raw_class": float(p_raw[pred_raw]),
                       "conf_own_class": float(p_arm[pred_arm]),
                       "p_raw_class": float(p_arm[pred_raw])}
                for name, order in (("cam", order_cam), ("inv", order_inv)):
                    auc, _ = match_mod.deletion(model, image, order, pred_raw, device)
                    row[f"del_{name}"] = auc
                row["p"] = row["del_cam"] - row["del_inv"]
                rows.append(row)
        print(f"  fold {fold} done", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "stainmatch_v2.csv", index=False)

    summary = table.groupby("arm").agg(
        p=("p", "mean"), p_sd=("p", "std"),
        del_cam=("del_cam", "mean"), del_inv=("del_inv", "mean"),
        conf_own_class=("conf_own_class", "mean"),
        p_raw_class=("p_raw_class", "mean"),
        flip_rate=("flip", "mean"),
        n=("p", "size"),
    ).reset_index()

    per_slide = table.groupby(["fold", "slide", "arm"]).p.mean().reset_index()
    rng2 = np.random.default_rng(SEED)
    boots = {}
    for arm, sub in per_slide.groupby("arm"):
        vals = sub.groupby("slide").p.mean().to_numpy()
        draws = [rng2.choice(vals, len(vals), replace=True).mean() for _ in range(4000)]
        boots[arm] = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]

    from scipy.stats import wilcoxon
    wide = per_slide.pivot_table(index=["fold", "slide"], columns="arm", values="p").dropna()
    p_val = float(wilcoxon(wide["matched"], wide["raw"]).pvalue)

    result = {
        "summary": summary.round(3).to_dict("records"),
        "slide_bootstrap": {k: [round(v, 3) for v in ci] for k, ci in boots.items()},
        "matched_vs_raw_wilcoxon_p": p_val,
        "n_slides": int(per_slide["slide"].nunique()),
        "cls_fixed": list(CLASSES),
    }
    (OUT / "stainmatch_v2_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
