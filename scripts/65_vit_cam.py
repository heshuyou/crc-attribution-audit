"""Step 65: gradient-weighted CAM on the ViT, closing the family x backbone grid.

Token-space Grad-CAM on the LayerNorm-normalised output of the last block is
numerically flat (see 16b). The residual stream of that block, before the
final normalisation, is not zero-mean per channel, so the same operator
(channel weights from gradients averaged over tokens) is well defined there.
This is the standard pre-norm Grad-CAM for transformers and is used here to
fill the one cell the family claim needs: the CAM family on a transformer
backbone.

Sampling mirrors 15a exactly (198 patches per cohort, five naive folds), so
the new row can be read against Table 2 without any change of protocol.

Outputs: results/families/vit_cam_scores.csv, vit_cam_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, RESULTS  # noqa: E402
from three_helpers import to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402
from importlib import import_module  # noqa: E402

fam = import_module("15a_families")
m17 = import_module("17a_metric_compare")
vit = import_module("16a_vit_train")

FOLDS = (1, 2, 3, 4, 5)
N_PER_COHORT = 200
OUT = RESULTS / "families"
SUPER = 14


def vit_cam(model, x: torch.Tensor, cls: int) -> np.ndarray:
    acts: dict[str, torch.Tensor] = {}

    def hook(_m, _i, out):
        acts["a"] = out

    handle = model.encoder.layers[-1].register_forward_hook(hook)
    model.zero_grad(set_to_none=True)
    logits = model(x)
    handle.remove()
    a = acts["a"]
    g = torch.autograd.grad(logits[0, cls], a, retain_graph=False, allow_unused=True)[0]
    a2 = a[:, 1:, :]
    g2 = g[:, 1:, :]
    w = g2.mean(dim=1, keepdim=True)
    cam = torch.relu((w * a2.detach()).sum(-1)).reshape(1, 1, SUPER, SUPER)
    cam = F.interpolate(cam, size=(xc.GRID * xc.BLOCK, xc.GRID * xc.BLOCK),
                        mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().float().cpu().numpy()
    cam = cam - cam.min()
    return cam / (cam.max() + 1e-8)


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
    d_fwd = float(np.trapz(curves["cam"], dx=m17.STEP))
    d_inv = float(np.trapz(curves["inv"], dx=m17.STEP))
    return d_fwd, d_inv


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    ext = fam.sample_external()
    rows = []
    for fold in FOLDS:
        ckpt = RESULTS / f"19_vit_naive_fold{fold}.pt"
        if not ckpt.exists():
            ckpt = RESULTS / f"16_vit_naive_fold{fold}.pt"
        model = vit.build_vit().to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
        model.eval()
        for cohort, frame in (("internal", fam.sample_internal(fold)), ("external", ext)):
            for rec in frame.to_dict("records"):
                img = xc.read_image(rec["path"])
                x = to_tensor(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs = torch.softmax(model(x), 1)[0].cpu().numpy()
                pred = int(probs.argmax())
                cam = vit_cam(model, x, pred)
                scores = xc.block_scores(cam)
                d_fwd, d_inv = two_sweeps(model, img, scores, pred, device)
                rows.append({"fold": fold, "cohort": cohort, "family": "vit_cam",
                             "label": int(rec["label"]), "pred": CLASSES[pred],
                             "correct": int(pred == int(rec["label"])),
                             "prob": float(probs[pred]),
                             "score_sd": float(scores.std()),
                             "score_range": float(scores.max() - scores.min()),
                             "del_fwd": d_fwd, "del_inv": d_inv,
                             "p": d_fwd - d_inv})
            print(f"  [vit_cam fold{fold}] {cohort} done", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "vit_cam_scores.csv", index=False)

    per_fold = table.groupby(["cohort", "fold"]).p.mean().unstack("cohort")
    diff = per_fold["external"] - per_fold["internal"]
    tci = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff))
    summary = {"p_internal": float(per_fold["internal"].mean()),
               "p_external": float(per_fold["external"].mean()),
               "diff": float(diff.mean()),
               "ci": [float(tci[0]), float(tci[1])],
               "folds_positive": int((diff > 0).sum()),
               "fold_values": [float(v) for v in diff],
               "score_range_median": float(table["score_range"].median()),
               "score_sd_median": float(table["score_sd"].median()),
               "n_per_cohort": int(len(table) // 2),
               "folds": list(FOLDS)}
    (OUT / "vit_cam_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
