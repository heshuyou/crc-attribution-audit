"""Step 15a: does the polarity gap depend on the attribution family?

Three families are compared on the same patches with the same perturbation
protocol:

  gradcam    Grad-CAM on the last convolutional stage (the one used everywhere
             else in this project)
  ig         integrated gradients, zero baseline, 32 Riemann steps
  occlusion  sliding 28-pixel window, 28-pixel stride, mean-colour fill

For each family the necessity axis is computed as the deleted-area difference
between the family's own ranking and its inverse ranking, so that model
robustness cancels inside each family.

Outputs: results/families/family_scores.csv, family_summary.json
"""
from __future__ import annotations

import json
import sys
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
OUT = RESULTS / "families"
N_PER_COHORT = 200
FOLDS = (1, 2, 3, 4, 5)
IG_STEPS = 32
WIN = 28
SEED = 21


def softmax_np(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def batch_prob(model, imgs: np.ndarray, cls: int, device) -> np.ndarray:
    x = torch.stack([to_tensor(img) for img in imgs]).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), 1)[:, cls]
    return probs.float().cpu().numpy()


def integrated_gradients(model, img: np.ndarray, cls: int, device, steps: int = IG_STEPS) -> np.ndarray:
    base = np.zeros_like(img, dtype=np.float32)
    alphas = np.linspace(0, 1, steps + 1)[1:]
    scaled = [base + float(a) * (img.astype(np.float32) - base) for a in alphas]
    x = torch.stack([to_tensor(s.astype(np.uint8)) for s in scaled]).to(device)
    x.requires_grad_(True)
    logits = model(x)[:, cls].sum()
    grads = torch.autograd.grad(logits, x)[0]
    avg = grads.mean(0).detach().cpu().numpy().transpose(1, 2, 0)
    ig = (img.astype(np.float32) - base) * avg
    return np.abs(ig).sum(2)


def occlusion_map(model, img: np.ndarray, cls: int, device) -> np.ndarray:
    p0 = float(batch_prob(model, img[None], cls, device)[0])
    coords = [(y, x) for y in range(0, IMAGE_SIZE - WIN + 1, WIN)
              for x in range(0, IMAGE_SIZE - WIN + 1, WIN)]
    pert = []
    for y, x in coords:
        copy = img.copy()
        copy[y:y + WIN, x:x + WIN] = xc.MEAN_FILL
        pert.append(copy)
    probs = []
    for start in range(0, len(pert), 16):
        probs.append(batch_prob(model, np.stack(pert[start:start + 16]), cls, device))
    probs = np.concatenate(probs)
    drop = (p0 - probs).reshape(IMAGE_SIZE // WIN, IMAGE_SIZE // WIN)
    drop = drop - drop.min()
    full = cv2.resize(drop.astype(np.float32), (IMAGE_SIZE, IMAGE_SIZE),
                      interpolation=cv2.INTER_LINEAR)
    return full


def deletion(model, img: np.ndarray, order: np.ndarray, cls: int, device) -> float:
    total = xc.GRID * xc.GRID
    values = []
    for s in range(xc.STEPS + 1):
        n = int(round(total * s / xc.STEPS))
        pert = img.copy()
        if n > 0:
            for idx in order[total - n:]:
                r, c = divmod(int(idx), xc.GRID)
                block = (slice(r * xc.BLOCK, (r + 1) * xc.BLOCK),
                         slice(c * xc.BLOCK, (c + 1) * xc.BLOCK))
                pert[block] = xc.MEAN_FILL
        values.append(float(batch_prob(model, pert[None], cls, device)[0]))
    return float(np.trapz(np.array(values), dx=1.0 / xc.STEPS))


def sample_internal(fold: int) -> pd.DataFrame:
    split = pd.read_csv(ROOT / "splits" / f"naive_fold{fold}.csv")
    split = split[split["role"] == "val"]
    rng = np.random.default_rng(SEED + fold)
    per_class = N_PER_COHORT // len(CLASSES)
    parts = [split[split["class"] == cls].iloc[rng.choice(
        (split["class"] == cls).sum(), size=min(per_class, (split["class"] == cls).sum()),
        replace=False)] for cls in CLASSES]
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ext = sample_external()
    rows = []
    for fold in FOLDS:
        inner = sample_internal(fold)
        state = torch.load(RESULTS / f"03_naive_fold{fold}.pt", map_location="cpu")
        model = build_model(len(CLASSES))
        model.load_state_dict(state["model"])
        model.to(device).eval()
        for cohort, frame in (("internal", inner), ("external", ext)):
            for rec in frame.to_dict("records"):
                img = xc.read_image(rec["path"])
                x = to_tensor(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs = softmax_np(model(x).cpu().numpy())[0]
                pred = int(probs.argmax())
                maps = {
                    "gradcam": xc.gradcam(model, x, pred),
                    "ig": integrated_gradients(model, img, pred, device),
                    "occlusion": occlusion_map(model, img, pred, device),
                }
                for family, sal in maps.items():
                    scores = xc.block_scores(sal)
                    order_fwd = np.argsort(-scores)
                    order_inv = np.argsort(scores)
                    d_fwd = deletion(model, img, order_fwd, pred, device)
                    d_inv = deletion(model, img, order_inv, pred, device)
                    rows.append({"fold": fold, "cohort": cohort, "family": family,
                                 "label": int(rec["label"]), "pred": CLASSES[pred],
                                 "correct": int(pred == int(rec["label"])),
                                 "prob": float(probs[pred]),
                                 "del_fwd": d_fwd, "del_inv": d_inv,
                                 "p": d_fwd - d_inv})
            print(f"  [fold{fold}] {cohort} done", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "family_scores.csv", index=False)

    per_setting = table.groupby(["family", "cohort", "fold"])[["p", "del_fwd", "del_inv"]].mean().reset_index()
    summary = per_setting.groupby(["family", "cohort"]).p.agg(["mean", "std"]).round(4)
    wide = per_setting.pivot_table(index=["fold"], columns=["family", "cohort"], values="p")
    paired = {}
    for family in ("gradcam", "ig", "occlusion"):
        diff = wide[(family, "external")] - wide[(family, "internal")]
        paired[family] = {"external_minus_internal": float(diff.mean()),
                          "ci_low": float(np.percentile(diff, 2.5)),
                          "ci_high": float(np.percentile(diff, 97.5)),
                          "all_positive": bool((diff > 0).all())}
    print(summary.to_string())
    print(json.dumps(paired, indent=2))
    result = {"summary": summary.reset_index().to_dict("records"),
              "contrast": paired,
              "n_per_cohort": int(N_PER_COHORT),
              "folds": list(FOLDS)}
    (OUT / "family_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = ["gradcam", "ig", "occlusion"]
    inner_m = [summary.loc[(f, "internal"), "mean"] for f in labels]
    outer_m = [summary.loc[(f, "external"), "mean"] for f in labels]
    inner_s = [summary.loc[(f, "internal"), "std"] for f in labels]
    outer_s = [summary.loc[(f, "external"), "std"] for f in labels]
    x = np.arange(3)
    axes[0].bar(x - 0.2, inner_m, width=0.38, yerr=inner_s, capsize=4, color="#4C72B0", label="internal")
    axes[0].bar(x + 0.2, outer_m, width=0.38, yerr=outer_s, capsize=4, color="#C44E52", label="external")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("polarity gap")
    axes[0].set_title("Necessity contrast across attribution families")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.25, axis="y")

    for idx, family in enumerate(labels):
        vals = (wide[(family, "external")] - wide[(family, "internal")]).to_numpy()
        axes[1].plot(np.full(len(vals), idx) + np.linspace(-0.15, 0.15, len(vals)), vals,
                     "o", color="#55A868")
        axes[1].axhline(0, color="#444444", lw=0.8)
    axes[1].set_xticks(range(3), labels)
    axes[1].set_ylabel("external minus internal")
    axes[1].set_title("Every family, every fold")
    axes[1].grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "15_families.png", dpi=160)
    print("saved", RESULTS / "figures" / "15_families.png")


if __name__ == "__main__":
    main()
