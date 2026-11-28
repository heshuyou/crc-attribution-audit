"""Step 12a: does the dual-axis asymmetry survive the metric's own knobs?

Deletion and insertion scores depend on two arbitrary choices: how coarse the
perturbation grid is, and what replaces the removed tissue. Both are standard
practice and both are rarely ablated. This script sweeps four block sizes
(50%, 25%, 12.5% and 6.25% of the patch side) and three fills (mean tissue
colour, blurred image, black) on five checkpoints in both cohorts, and reports
the full dual-axis summary for each cell.

Insertion is swept on the two most common fills at the 25% grid, which is
enough to see whether the sufficiency verdict flips.

Outputs: results/metric_ablation/{ablation_patches.csv,ablation_summary.csv,
         ablation_table.md,ablation_tests.json}, figures/12a_metric_ablation.png
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, RESULTS, VAL_DIR  # noqa: E402
from three_helpers import build_model, to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402

OUT = RESULTS / "metric_ablation"
FIG = RESULTS / "figures"
GRIDS_ALL = {2: "rho50", 4: "rho25", 8: "rho125", 16: "rho0625"}
GRIDS = {int(k): GRIDS_ALL[int(k)]
         for k in os.environ.get("GRID_KEYS", "2,4,8,16").split(",")}
FILLS = tuple(os.environ.get("FILLS", "mean,blur,black").split(","))
PER_CLASS = int(os.environ.get("PER_CLASS", 5))
SEED = 42
FOLDS = tuple(int(v) for v in os.environ.get("FOLDS", "1,2,3,4,5").split(","))
STEPS = 21
MEAN_FILL = np.array([150, 140, 160], dtype=np.uint8)
INSERT_GRID = 4
INSERT_FILLS = ("mean", "blur")


def make_fill(img, kind):
    if kind == "black":
        return np.zeros_like(img)
    if kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), sigmaX=12)
    return np.repeat(MEAN_FILL[None, :], img.shape[0] * img.shape[1], axis=0).reshape(img.shape)


def block_scores(sal, grid):
    block = sal.shape[0] // grid
    return sal.reshape(grid, block, grid, block).mean(axis=(1, 3)).ravel()


def deletion(model, img, order, fill, grid, cls, device):
    base = xc.prob_of(model, img, cls, device)
    total = grid * grid
    block = img.shape[0] // grid
    raw = []
    for s in range(STEPS + 1):
        n = int(round(total * s / STEPS))
        pert = img.copy()
        if n > 0:
            for idx in order[total - n:]:
                r, c = divmod(int(idx), grid)
                pert[r * block:(r + 1) * block, c * block:(c + 1) * block] = fill[
                    r * block:(r + 1) * block, c * block:(c + 1) * block]
        raw.append(xc.prob_of(model, pert, cls, device))
    raw = np.array(raw)
    return float(np.trapz(raw / max(base, 1e-6), dx=1.0 / STEPS)), base


def insertion(model, img, order, fill, grid, cls, device):
    total = grid * grid
    block = img.shape[0] // grid
    values = []
    for s in range(STEPS + 1):
        n = int(round(total * s / STEPS))
        pert = fill.copy()
        if n > 0:
            for idx in order[:n]:
                r, c = divmod(int(idx), grid)
                pert[r * block:(r + 1) * block, c * block:(c + 1) * block] = img[
                    r * block:(r + 1) * block, c * block:(c + 1) * block]
        values.append(xc.prob_of(model, pert, cls, device))
    return float(np.trapz(np.array(values), dx=1.0 / STEPS))


def patch_frame() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for cls in CLASSES:
        if cls == "BACK":
            continue
        for cohort, root in (("internal", None), ("external", VAL_DIR)):
            if cohort == "internal":
                continue
            files = sorted((root / cls).glob("*.tif"))
            idx = rng.choice(len(files), size=min(PER_CLASS, len(files)), replace=False)
            for i in idx:
                rows.append({"path": str(files[i]), "class": cls, "cohort": "external"})
    return pd.DataFrame(rows)


def internal_frame(fold: int) -> pd.DataFrame:
    split = pd.read_csv(RESULTS.parent / "splits" / f"naive_fold{fold}.csv")
    split = split[split["role"] == "val"]
    rng = np.random.default_rng(SEED + fold)
    rows = []
    for cls in CLASSES:
        if cls == "BACK":
            continue
        sub = split[split["class"] == cls]
        idx = rng.choice(len(sub), size=min(PER_CLASS, len(sub)), replace=False)
        for _, rec in sub.iloc[idx].iterrows():
            rows.append({"path": rec["path"], "class": cls, "cohort": "internal"})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ext = patch_frame()
    print(f"external patches: {len(ext)}", flush=True)

    records = []
    for fold in FOLDS:
        state = torch.load(RESULTS / f"03_naive_fold{fold}.pt", map_location="cpu")
        model = build_model(len(CLASSES))
        model.load_state_dict(state["model"])
        model.to(device).eval()
        frames = pd.concat([internal_frame(fold), ext], ignore_index=True)
        for _, rec in frames.iterrows():
            img = xc.read_image(rec["path"])
            x = to_tensor(img).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = int(model(x).argmax(1).item())
            cam = xc.gradcam(model, x, pred)
            correct = int(pred == CLASSES.index(rec["class"]))
            for grid, tag in GRIDS.items():
                scores = block_scores(cam, grid)
                order_cam = np.argsort(-scores)
                order_inv = np.argsort(scores)
                rng = np.random.default_rng(abs(hash((rec["path"], grid))) % 2 ** 31)
                order_rand = rng.permutation(grid * grid)
                for fill_kind in FILLS:
                    fill = make_fill(img, fill_kind)
                    row = {"fold": fold, "cohort": rec["cohort"], "class": rec["class"],
                           "grid": tag, "grid_n": grid, "fill": fill_kind, "correct": correct}
                    for name, order in (("cam", order_cam), ("inv", order_inv), ("rand", order_rand)):
                        auc, base = deletion(model, img, order, fill, grid, pred, device)
                        row[f"del_{name}"] = auc
                        if name == "cam":
                            row["base_prob"] = base
                    if grid == INSERT_GRID and fill_kind in INSERT_FILLS:
                        row["ins_cam"] = insertion(model, img, order_cam, fill, INSERT_GRID, pred, device)
                        row["ins_rand"] = insertion(model, img, order_rand, fill, INSERT_GRID, pred, device)
                    records.append(row)
        print(f"  [naive fold{fold}] done", flush=True)

    table = pd.DataFrame(records)
    table["p"] = table["del_cam"] - table["del_inv"]
    table.to_csv(OUT / "ablation_patches.csv", index=False)

    summary = table.groupby(["grid", "fill", "cohort"]).agg(
        acc=("correct", "mean"), del_cam=("del_cam", "mean"), del_inv=("del_inv", "mean"),
        del_rand=("del_rand", "mean"), p=("p", "mean"), base=("base_prob", "mean"),
        ins_cam=("ins_cam", "mean"), ins_rand=("ins_rand", "mean"), n=("correct", "size")).reset_index()
    summary["rr"] = summary["del_cam"] / summary["del_rand"].clip(lower=1e-6)
    summary.to_csv(OUT / "ablation_summary.csv", index=False)

    wide = summary.pivot_table(index=["grid", "fill"], columns="cohort",
                               values=["acc", "del_cam", "del_inv", "p"]).reset_index()
    wide.columns = [f"{a}_{b}" if b else a for a, b in wide.columns]
    wide["p_diff"] = wide["p_external"] - wide["p_internal"]
    wide["del_cam_diff"] = wide["del_cam_external"] - wide["del_cam_internal"]

    tests = {
        "cells": int(len(wide)),
        "p_diff_positive_cells": int((wide["p_diff"] > 0).sum()),
        "p_diff_min": float(wide["p_diff"].min()), "p_diff_max": float(wide["p_diff"].max()),
        "grids": list(GRIDS.values()), "fills": list(FILLS),
    }
    with open(OUT / "ablation_tests.json", "w", encoding="utf-8") as fh:
        json.dump(tests, fh, indent=2)

    lines = ["# Metric ablation: block size and fill", "",
             "Deletion curves are normalised by the unperturbed probability, matching the "
             "main pipeline. Each cell is one checkpoint row per fold, "
             f"{int(summary['n'].max())} patches per cohort per fold.", "",
             "| grid | fill | acc int | acc ext | del_CAM int | del_CAM ext | P int | P ext | P diff |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in wide.iterrows():
        lines.append(f"| {r['grid']} | {r['fill']} | {r['acc_internal']:.3f} | {r['acc_external']:.3f} | "
                     f"{r['del_cam_internal']:.3f} | {r['del_cam_external']:.3f} | "
                     f"{r['p_internal']:.3f} | {r['p_external']:.3f} | {r['p_diff']:+.3f} |")
    lines += ["", f"P difference is positive in {tests['p_diff_positive_cells']}/{tests['cells']} cells "
              f"(range {tests['p_diff_min']:+.3f} to {tests['p_diff_max']:+.3f})."]
    (OUT / "ablation_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    plot(wide, summary)


def plot(wide: pd.DataFrame, summary: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    grids = list(GRIDS.values())
    colors = {"mean": "#4C72B0", "blur": "#55A868", "black": "#C44E52"}
    for fill in FILLS:
        sub = wide[wide["fill"] == fill].set_index("grid").reindex(grids)
        axes[0].plot(grids, sub["p_internal"], marker="o", color=colors[fill], label=f"{fill}, internal")
        axes[0].plot(grids, sub["p_external"], marker="s", ls="--", color=colors[fill],
                     label=f"{fill}, external")
    axes[0].set_ylabel("polarity gap")
    axes[0].set_title("P by block size and fill")
    axes[0].legend(fontsize=7, ncol=2)

    ins = summary.dropna(subset=["ins_cam"]).groupby(["grid", "fill", "cohort"]).mean(numeric_only=True).reset_index()
    for fill in INSERT_FILLS:
        for cohort, ls in (("internal", "-"), ("external", "--")):
            sub = ins[(ins["fill"] == fill) & (ins["cohort"] == cohort)]
            axes[1].plot(["insertion"], [sub["ins_cam"].mean()], marker="o", ls=ls,
                         color=colors[fill], label=f"{fill}, {cohort}")
            axes[1].plot(["insertion"], [sub["ins_rand"].mean()], marker="x", ls=ls,
                         color=colors[fill], alpha=0.5)
    axes[1].set_ylabel("insertion AUC")
    axes[1].set_title("Sufficiency under two fills (circles CAM, x random)")
    axes[1].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "12a_metric_ablation.png", dpi=170)
    plt.close(fig)
    print(f"saved {FIG / '12a_metric_ablation.png'}")


if __name__ == "__main__":
    main()
