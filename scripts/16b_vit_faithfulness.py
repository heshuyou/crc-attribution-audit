"""Step 16b: does the polarity gap survive a change of backbone?

The ViT checkpoint from 16a is explained with the same integrated-gradients
operator used for the convolutional models in 15a (zero baseline, 32 Riemann
steps), so the backbone is the only thing that changes.

Token-space Grad-CAM was implemented first and abandoned: the output of the
last transformer block is LayerNorm-normalised, so its channel mean is zero
per token, and the Grad-CAM channel weights are nearly constant after
averaging over tokens. Their inner product is therefore numerically flat
(order 1e-7, identical scores for the forward and inverse orderings), which
makes the deletion contrast meaningless. Integrated gradients does not use
that inner product and stays well defined.

Outputs: results/families/vit_scores.csv, vit_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, RESULTS  # noqa: E402
from three_helpers import to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402
from importlib import import_module  # noqa: E402

fam = import_module("15a_families")
vit = import_module("16a_vit_train")

FOLDS = (1,)
N_PER_COHORT = 200
OUT = RESULTS / "families"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    ext = fam.sample_external()
    rows = []
    for fold in FOLDS:
        ckpt = RESULTS / f"16_vit_naive_fold{fold}.pt"
        model = vit.build_vit().to(device)
        model.load_state_dict(torch.load(ckpt, map_location="cuda")["model"])
        model.eval()
        inner = fam.sample_internal(fold)
        for cohort, frame in (("internal", inner), ("external", ext)):
            for rec in frame.to_dict("records"):
                img = xc.read_image(rec["path"])
                x = to_tensor(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs = torch.softmax(model(x), 1)[0].cpu().numpy()
                pred = int(probs.argmax())
                sal = fam.integrated_gradients(model, img, pred, device)
                scores = xc.block_scores(sal)
                d_fwd = fam.deletion(model, img, np.argsort(-scores), pred, device)
                d_inv = fam.deletion(model, img, np.argsort(scores), pred, device)
                rows.append({"fold": fold, "cohort": cohort, "family": "vit_ig",
                             "label": int(rec["label"]), "pred": CLASSES[pred],
                             "correct": int(pred == int(rec["label"])),
                             "prob": float(probs[pred]),
                             "del_fwd": d_fwd, "del_inv": d_inv, "p": d_fwd - d_inv})
            print(f"  [vit fold{fold}] {cohort} done", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "vit_scores.csv", index=False)
    per = table.groupby(["cohort", "fold"])[["p", "del_fwd", "del_inv", "prob", "correct"]].mean()
    rng = np.random.default_rng(7)
    int_p = table.loc[table.cohort == "internal", "p"].to_numpy()
    ext_p = table.loc[table.cohort == "external", "p"].to_numpy()
    boots = np.array([rng.choice(ext_p, len(ext_p)).mean() - rng.choice(int_p, len(int_p)).mean()
                      for _ in range(2000)])
    contrast = {"external_minus_internal": float(ext_p.mean() - int_p.mean()),
                "ci_low": float(np.percentile(boots, 2.5)),
                "ci_high": float(np.percentile(boots, 97.5)),
                "all_positive": bool(ext_p.mean() > int_p.mean()),
                "ci_basis": "patch bootstrap, 2000 resamples, independent cohorts"}
    summary = {"per_cohort": {c: {"mean": float(table.loc[table.cohort == c, "p"].mean()),
                                  "n": int((table.cohort == c).sum())}
                              for c in ("internal", "external")},
               "contrast": contrast, "n_per_cohort": int(N_PER_COHORT), "folds": list(FOLDS)}
    (OUT / "vit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(per.round(4).to_string())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
