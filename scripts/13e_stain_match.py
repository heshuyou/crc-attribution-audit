"""Step 13e: is the cross-site polarity gap stain-driven?

Stain-statistics matching: each TCGA tile's haematoxylin and eosin optical
densities are rescaled to the mean and standard deviation of the NCT
reference, leaving the morphology untouched. If the polarity gap falls back
towards the internal level, the gap is largely a stain-appearance effect and
not something inherent to the site.

Outputs: results/tcga_eval/stainmatch.csv, stainmatch_summary.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from skimage.color import hed2rgb, rgb2hed

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, RESULTS, VAL_DIR  # noqa: E402
from three_helpers import build_model, to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402

from common import ROOT  # noqa: E402
TCGA = ROOT / "TCGA-CRC"
OUT = RESULTS / "tcga_eval"
N_REF = 200
N_TCGA = int(os.environ.get("N_TCGA", 200))
FOLDS = tuple(int(v) for v in os.environ.get("FOLDS", "1,2,3,4,5").split(","))
SEED = 42


def reference_stats() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    files = []
    for cls in CLASSES:
        if cls == "BACK":
            continue
        sub = sorted((VAL_DIR / cls).glob("*.tif"))
        files.extend(rng.choice(sub, size=min(N_REF // 7, len(sub)), replace=False).tolist())
    ref = []
    for path in files:
        img = xc.read_image(str(path))
        hed = rgb2hed(img.astype(np.float32) / 255.0)
        ref.append(np.stack([hed[..., 0].mean(), hed[..., 0].std(),
                             hed[..., 1].mean(), hed[..., 1].std()]))
    ref = np.array(ref)
    return ref.mean(0), ref.std(0) + 1e-6


def match(img: np.ndarray, ref_mean: np.ndarray, ref_std: np.ndarray) -> np.ndarray:
    hed = rgb2hed(img.astype(np.float32) / 255.0)
    for ch in (0, 1):
        src = hed[..., ch]
        scale = ref_std[2 * ch + 1] / (src.std() + 1e-6)
        shift = ref_mean[2 * ch] - src.mean() * scale
        hed[..., ch] = src * scale + shift
    rgb = np.clip(hed2rgb(hed) * 255.0, 0, 255).astype(np.uint8)
    return rgb


def deletion(model, img, order, cls, device):
    base = xc.prob_of(model, img, cls, device)
    total = xc.GRID * xc.GRID
    raw = []
    for s in range(xc.STEPS + 1):
        n = int(round(total * s / xc.STEPS))
        pert = img.copy()
        if n > 0:
            for idx in order[total - n:]:
                r, c = divmod(int(idx), xc.GRID)
                block = (slice(r * xc.BLOCK, (r + 1) * xc.BLOCK),
                         slice(c * xc.BLOCK, (c + 1) * xc.BLOCK))
                pert[block] = xc.MEAN_FILL
        raw.append(xc.prob_of(model, pert, cls, device))
    raw = np.array(raw)
    return float(np.trapz(raw, dx=1.0 / xc.STEPS)), base


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_mean, ref_std = reference_stats()
    print("nct reference hed: mean", np.round(ref_mean, 3), "std", np.round(ref_std, 3), flush=True)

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
            with torch.no_grad():
                p0 = torch.softmax(model(x), 1)[0].cpu().numpy()
            pred = int(p0.argmax())
            cam = xc.gradcam(model, x, pred)
            scores = xc.block_scores(cam)
            order_cam = np.argsort(-scores)
            order_inv = np.argsort(scores)
            for arm, image in (("raw", img), ("matched", match(img, ref_mean, ref_std))):
                row = {"fold": fold, "slide": rec["case"], "arm": arm,
                       "pred": CLASSES[pred], "prob": float(p0[pred])}
                for name, order in (("cam", order_cam), ("inv", order_inv)):
                    auc, base = deletion(model, image, order, pred, device)
                    row[f"del_{name}"] = auc
                    if name == "cam":
                        row["base_prob"] = base
                row["p"] = row["del_cam"] - row["del_inv"]
                rows.append(row)
        print(f"  [naive fold{fold}] done", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "stainmatch.csv", index=False)
    summary = table.groupby("arm").agg(p=("p", "mean"), p_sd=("p", "std"),
                                       del_cam=("del_cam", "mean"), del_inv=("del_inv", "mean"),
                                       prob=("prob", "mean"), n=("p", "size")).reset_index()
    per_slide = table.groupby(["fold", "slide", "arm"]).p.mean().reset_index()
    arm_mean = per_slide.groupby("arm").p.mean()
    rng2 = np.random.default_rng(SEED)
    boots = {}
    for arm, sub in per_slide.groupby("arm"):
        vals = sub.groupby("slide").p.mean().to_numpy()
        draws = [rng2.choice(vals, len(vals), replace=True).mean() for _ in range(4000)]
        boots[arm] = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]

    from scipy.stats import wilcoxon
    wide = per_slide.pivot_table(index=["fold", "slide"], columns="arm", values="p").dropna()
    p_val = float(wilcoxon(wide["matched"], wide["raw"]).pvalue)

    result = {"summary": summary.round(3).to_dict("records"),
              "slide_bootstrap": {k: [round(v, 3) for v in ci] for k, ci in boots.items()},
              "matched_vs_raw_wilcoxon_p": p_val,
              "n_slides": int(per_slide["slide"].nunique())}
    (OUT / "stainmatch_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
