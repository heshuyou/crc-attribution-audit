"""Step 62: family contrast at a matched ranking granularity, plus a block budget grid.

Grad-CAM carries a 7x7 native grid, the occlusion map an 8x8 grid upsampled to
224, and integrated gradients a per-pixel map. All three are reduced to the
14x14 block grid before ranking, so the deletion protocol is matched while the
map resolution is not: a fine map can place a small hot spot inside the top-k
that a coarse map cannot, which is a candidate explanation for the sign of the
integrated-gradients contrast.

This script removes that difference by quantising every ranking to a 7x7 grid of
32 pixel superblocks (an exact multiple of the 16 pixel block, and the coarsest
native grid among the three families) while keeping the fine score as the
within-superblock tie-break. Everything else is held fixed: the same patches,
the same folds, the same checkpoints, the same denial fill, the same sweep.

The deletion curve is stored at every step, so the same run also yields the
separation index at 10, 25 and 50 percent block budgets, which is the family by
block budget grid the manuscript lists as open.

Outputs: results/family_granularity/{rows.csv, summary.json, curves.npz}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, IMAGE_SIZE, RESULTS, VAL_DIR  # noqa: E402
from three_helpers import build_model, to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402

from common import ROOT  # noqa: E402
OUT = RESULTS / "family_granularity"
FOLDS = (1, 2, 3, 4, 5)
N_PER_COHORT = 200
IG_STEPS = 32
WIN = 28
SEED = 21
COARSE = 7
BUDGETS = (0.10, 0.25, 0.50)
FAMILIES = ("gradcam", "ig", "occlusion")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def batch_prob(model, imgs: np.ndarray, cls: int) -> np.ndarray:
    x = torch.stack([to_tensor(img) for img in imgs]).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(x), 1)[:, cls]
    return probs.float().cpu().numpy()


def integrated_gradients(model, img: np.ndarray, cls: int, steps: int = IG_STEPS) -> np.ndarray:
    base = np.zeros_like(img, dtype=np.float32)
    alphas = np.linspace(0, 1, steps + 1)[1:]
    scaled = [base + float(a) * (img.astype(np.float32) - base) for a in alphas]
    x = torch.stack([to_tensor(s.astype(np.uint8)) for s in scaled]).to(DEVICE)
    x.requires_grad_(True)
    logits = model(x)[:, cls].sum()
    grads = torch.autograd.grad(logits, x)[0]
    avg = grads.mean(0).detach().cpu().numpy().transpose(1, 2, 0)
    ig = (img.astype(np.float32) - base) * avg
    return np.abs(ig).sum(2)


def occlusion_map(model, img: np.ndarray, cls: int) -> np.ndarray:
    p0 = float(batch_prob(model, img[None], cls)[0])
    coords = [(y, x) for y in range(0, IMAGE_SIZE - WIN + 1, WIN)
              for x in range(0, IMAGE_SIZE - WIN + 1, WIN)]
    pert = []
    for y, x in coords:
        copy = img.copy()
        copy[y:y + WIN, x:x + WIN] = xc.MEAN_FILL
        pert.append(copy)
    probs = []
    for start in range(0, len(pert), 16):
        probs.append(batch_prob(model, np.stack(pert[start:start + 16]), cls))
    probs = np.concatenate(probs)
    drop = (p0 - probs).reshape(IMAGE_SIZE // WIN, IMAGE_SIZE // WIN)
    drop = drop - drop.min()
    full = cv2.resize(drop.astype(np.float32), (IMAGE_SIZE, IMAGE_SIZE),
                      interpolation=cv2.INTER_LINEAR)
    return full


def fine_order(sal: np.ndarray) -> np.ndarray:
    scores = xc.block_scores(sal)
    return np.argsort(-scores, kind="stable")


def coarse_order(sal: np.ndarray) -> np.ndarray:
    """Rank on 7x7 superblocks, breaking ties by the fine score."""
    scores = xc.block_scores(sal).reshape(xc.GRID, xc.GRID)
    step = xc.GRID // COARSE
    pooled = scores.reshape(COARSE, step, COARSE, step).mean(axis=(1, 3))
    spread = np.repeat(np.repeat(pooled, step, axis=0), step, axis=1).ravel()
    fine = scores.ravel()
    fine = (fine - fine.min()) / (fine.max() - fine.min() + 1e-8)
    return np.lexsort((-fine, -spread))


def deletion_curve(model, img: np.ndarray, order: np.ndarray, cls: int,
                   steps: int = xc.STEPS) -> np.ndarray:
    """Delete the lowest ranked blocks first and read the probability at every step.

    The perturbed images of one curve are stacked into a single batch, so a curve
    costs one forward pass instead of twenty one; batch normalisation is in eval
    mode and does not couple the samples.
    """
    total = xc.GRID * xc.GRID
    images = []
    for s in range(steps + 1):
        n = int(round(total * s / steps))
        pert = img.copy()
        if n > 0:
            for idx in order[total - n:]:
                r, c = divmod(int(idx), xc.GRID)
                block = (slice(r * xc.BLOCK, (r + 1) * xc.BLOCK),
                         slice(c * xc.BLOCK, (c + 1) * xc.BLOCK))
                pert[block] = xc.MEAN_FILL
        images.append(pert)
    return np.asarray(batch_prob(model, np.stack(images), cls), dtype=np.float32)


def separation(fwd: np.ndarray, inv: np.ndarray) -> dict[str, float]:
    steps = len(fwd) - 1
    gap = float(np.trapz(fwd, dx=1.0 / steps) - np.trapz(inv, dx=1.0 / steps))
    out = {"p_full": gap}
    for b in BUDGETS:
        k = int(round(steps * b))
        out[f"p_b{int(b * 100)}"] = float(fwd[:k + 1].mean() - inv[:k + 1].mean())
    return out


def sample_internal(fold: int) -> pd.DataFrame:
    split = pd.read_csv(ROOT / "splits" / f"naive_fold{fold}.csv")
    split = split[split["role"] == "val"]
    rng = np.random.default_rng(SEED + fold)
    per_class = N_PER_COHORT // len(CLASSES)
    parts = []
    for cls in CLASSES:
        mask = split["class"] == cls
        parts.append(split[mask].iloc[rng.choice(mask.sum(), size=min(per_class, mask.sum()),
                                                replace=False)])
    frame = pd.concat(parts).reset_index(drop=True)
    return frame.assign(label=frame["class"].map(CLASSES.index))


def sample_external() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    per_class = N_PER_COHORT // len(CLASSES)
    rows = []
    for cls in CLASSES:
        files = sorted((VAL_DIR / cls).glob("*.tif"))
        for i in rng.choice(len(files), size=min(per_class, len(files)), replace=False):
            rows.append({"path": str(files[i]), "class": cls, "label": CLASSES.index(cls)})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    ext = sample_external()
    rows, curves = [], {}
    for fold in FOLDS:
        inner = sample_internal(fold)
        state = torch.load(RESULTS / f"03_naive_fold{fold}.pt", map_location="cpu")
        model = build_model(len(CLASSES))
        model.load_state_dict(state["model"])
        model.to(DEVICE).eval()
        for cohort, frame in (("internal", inner), ("external", ext)):
            for i, rec in enumerate(frame.to_dict("records")):
                img = xc.read_image(rec["path"])
                x = to_tensor(img).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    probs = softmax_np(model(x).cpu().numpy())[0]
                pred = int(probs.argmax())
                maps = {"gradcam": xc.gradcam(model, x, pred),
                        "ig": integrated_gradients(model, img, pred),
                        "occlusion": occlusion_map(model, img, pred)}
                for family, sal in maps.items():
                    for gran, order in (("fine", fine_order(sal)),
                                        ("coarse", coarse_order(sal))):
                        fwd = deletion_curve(model, img, order, pred)
                        inv = deletion_curve(model, img, order[::-1], pred)
                        curves[f"{fold}|{cohort}|{i}|{family}|{gran}"] = np.stack([fwd, inv])
                        row = {"fold": fold, "cohort": cohort, "family": family,
                               "granularity": gran, "label": int(rec["label"]),
                               "pred": CLASSES[pred], "correct": int(pred == int(rec["label"])),
                               "prob": float(probs[pred])}
                        row.update(separation(fwd, inv))
                        rows.append(row)
                if (i + 1) % 50 == 0:
                    print(f"  fold{fold} {cohort} {i + 1}/{len(frame)} "
                          f"({(time.time() - started) / 60:.1f} min)", flush=True)
            print(f"  [fold{fold}] {cohort} done", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "rows.csv", index=False)
    np.savez_compressed(OUT / "curves.npz", **curves)

    summary = {"families": list(FAMILIES), "budgets": [int(b * 100) for b in BUDGETS],
               "coarse_grid": COARSE, "folds": list(FOLDS),
               "patches_per_cohort": int(table.groupby(["fold", "cohort"]).size().iloc[0] / 6),
               "by_fold": {}}

    def gap_stats(sub: pd.DataFrame, metric: str) -> dict[str, float]:
        per_fold = (sub.pivot_table(index="fold", columns="cohort", values=metric)
                    .assign(gap=lambda d: d["external"] - d["internal"]))
        gap = per_fold["gap"].to_numpy()
        return {"internal": float(per_fold["internal"].mean()),
                "external": float(per_fold["external"].mean()),
                "gap": float(gap.mean()),
                "gap_lo": float(np.percentile(gap, 2.5)),
                "gap_hi": float(np.percentile(gap, 97.5)),
                "folds_positive": int((gap > 0).sum())}

    for family in FAMILIES:
        for gran in ("fine", "coarse"):
            sub = table[(table.family == family) & (table.granularity == gran)]
            entry = {m: gap_stats(sub, m) for m in ("p_full", "p_b10", "p_b25", "p_b50")}
            entry["n_patches_per_cohort"] = int(sub.groupby(["fold", "cohort"]).size().mean())
            summary["by_fold"][f"{family}|{gran}"] = entry
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nfamily   gran    P(int)  P(ext)  gap     95% interval   folds+")
    for key, entry in summary["by_fold"].items():
        g = entry["p_full"]
        print(f"{key:22s} {g['internal']:.3f}  {g['external']:.3f}  {g['gap']:+.4f}  "
              f"[{g['gap_lo']:+.3f},{g['gap_hi']:+.3f}]  {g['folds_positive']}/5")
    print("\nbudget grid (25 percent shown; full grid in summary.json)")
    for key, entry in summary["by_fold"].items():
        g = entry["p_b25"]
        print(f"{key:22s} gap at 25% = {g['gap']:+.4f} [{g['gap_lo']:+.3f},{g['gap_hi']:+.3f}] "
              f"{g['folds_positive']}/5")
    print(f"\ntotal {(time.time() - started) / 60:.1f} min -> {OUT}")


if __name__ == "__main__":
    main()
