"""Step 25: which part of the stain match collapses the polarity gap?

The stain matched counterfactual of step 13e rescales both haematoxylin and
eosin channels, so it changes two things at once: the chroma (how much
haematoxylin versus eosin is present, i.e. the hue of the preparation) and the
contrast (how variable the optical density is). A reviewer is entitled to ask
whether the collapse of P is specific to that joint match or whether any
sufficiently strong low level appearance transformation would do it.

This step decomposes the transform in HED space, on the identical tiles, folds
and checkpoints as the original counterfactual:

  raw            untouched
  hed_mean       channel means matched to the source cohort, per channel spread untouched
  hed_std        per channel spread matched to the source cohort, means untouched
  hed_full       means and spreads matched (the original counterfactual)
  hed_over       means matched, spread pushed one more step past the target
  lab_l_std      luminance mean and spread matched in CIELAB, chroma untouched

Reading: if hed_std and lab_l_std collapse P as much as hed_full does, the
mechanism is low level contrast rather than the stain basis. If only the
channel mean arms collapse, it is chroma. If neither collapses alone but the
joint arm does, the effect is specific to the joint stain match.

Outputs: results/appearance_ablation/{scores.csv,summary.json}
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from skimage.color import hed2rgb, rgb2hed, rgb2lab, lab2rgb

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, RESULTS, VAL_DIR  # noqa: E402
from three_helpers import build_model, to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402

from common import ROOT  # noqa: E402
TCGA = ROOT / "TCGA-CRC"
OUT = RESULTS / "appearance_ablation"
N_REF = 200
N_TCGA = int(os.environ.get("N_TCGA", 128))
FOLDS = tuple(int(v) for v in os.environ.get("FOLDS", "1,2,3").split(","))
SEED = 42
ARMS = ("raw", "hed_mean", "hed_std", "hed_full", "hed_over", "lab_l_std")


def source_stats_hed() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    files = []
    for cls in CLASSES:
        if cls == "BACK":
            continue
        sub = sorted((VAL_DIR / cls).glob("*.tif"))
        files.extend(rng.choice(sub, size=min(N_REF // 7, len(sub)), replace=False).tolist())
    rows = []
    for path in files:
        img = xc.read_image(str(path))
        hed = rgb2hed(img.astype(np.float32) / 255.0)
        rows.append([hed[..., 0].mean(), hed[..., 0].std(),
                     hed[..., 1].mean(), hed[..., 1].std()])
    ref = np.array(rows)
    return ref.mean(0), ref.std(0) + 1e-6


def source_stats_lab() -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    files = []
    for cls in CLASSES:
        if cls == "BACK":
            continue
        sub = sorted((VAL_DIR / cls).glob("*.tif"))
        files.extend(rng.choice(sub, size=min(N_REF // 7, len(sub)), replace=False).tolist())
    lum = []
    for path in files:
        img = xc.read_image(str(path)).astype(np.float32) / 255.0
        lum.append(rgb2lab(img)[..., 0])
    lum = np.concatenate([l.ravel() for l in lum])
    return float(lum.mean()), float(lum.std())


def apply_hed(img: np.ndarray, ref_mean, ref_std, do_mean: bool, spread_mode: str) -> np.ndarray:
    hed = rgb2hed(img.astype(np.float32) / 255.0)
    for ch in (0, 1):
        src = hed[..., ch]
        mu = src.mean()
        sd = src.std() + 1e-6
        target_sd = ref_std[2 * ch + 1]
        if spread_mode == "none":
            scale = 1.0
        elif spread_mode == "match":
            scale = target_sd / sd
        elif spread_mode == "over":
            scale = 1.0 + (target_sd / sd - 1.0) * 2.0
        else:
            raise ValueError(spread_mode)
        shift = (ref_mean[2 * ch] - mu * scale) if do_mean else (mu - mu * scale)
        hed[..., ch] = src * scale + shift
    return np.clip(hed2rgb(hed) * 255.0, 0, 255).astype(np.uint8)


def apply_lab_std(img: np.ndarray, ref_mu: float, ref_sd: float) -> np.ndarray:
    lab = rgb2lab(img.astype(np.float32) / 255.0)
    lum = lab[..., 0]
    lab[..., 0] = (lum - lum.mean()) * (ref_sd / (lum.std() + 1e-6)) + ref_mu
    return np.clip(lab2rgb(lab) * 255.0, 0, 255).astype(np.uint8)


def build_arm(img: np.ndarray, arm: str, ref_mean, ref_std, lab_mu, lab_sd) -> np.ndarray:
    if arm == "raw":
        return img
    if arm == "hed_mean":
        return apply_hed(img, ref_mean, ref_std, True, "none")
    if arm == "hed_std":
        return apply_hed(img, ref_mean, ref_std, False, "match")
    if arm == "hed_full":
        return apply_hed(img, ref_mean, ref_std, True, "match")
    if arm == "hed_over":
        return apply_hed(img, ref_mean, ref_std, True, "over")
    if arm == "lab_l_std":
        return apply_lab_std(img, lab_mu, lab_sd)
    raise ValueError(arm)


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
                pert[r * xc.BLOCK:(r + 1) * xc.BLOCK, c * xc.BLOCK:(c + 1) * xc.BLOCK] = xc.MEAN_FILL
        raw.append(xc.prob_of(model, pert, cls, device))
    raw = np.array(raw)
    return float(np.trapz(raw, dx=1.0 / xc.STEPS)), base


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_mean, ref_std = source_stats_hed()
    lab_mu, lab_sd = source_stats_lab()
    print("source hed mean", np.round(ref_mean, 3), "std", np.round(ref_std, 3),
          "lab L", round(lab_mu, 2), round(lab_sd, 2), flush=True)

    tiles = pd.read_csv(TCGA / "tiles_manifest.csv")
    rng = np.random.default_rng(SEED)
    per_slide = max(N_TCGA // tiles["case"].nunique(), 1)
    picked = []
    for case, sub in tiles.groupby("case"):
        idx = rng.choice(len(sub), size=min(per_slide, len(sub)), replace=False)
        picked.append(sub.iloc[idx])
    frame = pd.concat(picked).reset_index(drop=True)
    print(f"tiles {len(frame)} from {frame['case'].nunique()} slides, blocks per slide {per_slide}", flush=True)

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
            for arm in ARMS:
                image = build_arm(img, arm, ref_mean, ref_std, lab_mu, lab_sd)
                row = {"fold": fold, "slide": rec["case"], "arm": arm,
                       "pred": CLASSES[pred], "prob": float(p0[pred])}
                for name, order in (("cam", order_cam), ("inv", order_inv)):
                    row[f"del_{name}"] = deletion(model, image, order, pred, device)[0]
                row["p"] = row["del_cam"] - row["del_inv"]
                rows.append(row)
        print(f"  [naive fold{fold}] done", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "scores.csv", index=False)

    summary = table.groupby("arm").agg(p=("p", "mean"), p_sd=("p", "std"),
                                       del_cam=("del_cam", "mean"), del_inv=("del_inv", "mean"),
                                       n=("p", "size")).reset_index()

    cell = table.groupby(["fold", "slide", "arm"]).p.mean().reset_index()
    rng2 = np.random.default_rng(SEED)
    boots, wil = {}, {}
    from scipy.stats import wilcoxon
    for arm in ARMS:
        vals = cell[cell.arm == arm].groupby("slide").p.mean().to_numpy()
        draws = [rng2.choice(vals, len(vals), replace=True).mean() for _ in range(4000)]
        boots[arm] = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
    wide = cell.pivot_table(index=["fold", "slide"], columns="arm", values="p")
    for arm in ARMS:
        if arm == "raw":
            continue
        pair = wide[["raw", arm]].dropna()
        wil[arm] = float(wilcoxon(pair["raw"], pair[arm]).pvalue)

    result = {
        "n_per_arm": int(len(table) / len(ARMS)),
        "folds": list(FOLDS),
        "blocks_per_slide": int(per_slide),
        "summary": summary.round(4).to_dict("records"),
        "slide_bootstrap": {k: [round(v, 3) for v in ci] for k, ci in boots.items()},
        "wilcoxon_vs_raw": {k: float("%.3e" % v) for k, v in wil.items()},
        "source_stats": {"hed_mean": [round(float(v), 3) for v in ref_mean],
                         "hed_std": [round(float(v), 3) for v in ref_std],
                         "lab_l_mean": round(lab_mu, 2), "lab_l_std": round(lab_sd, 2)},
    }
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
