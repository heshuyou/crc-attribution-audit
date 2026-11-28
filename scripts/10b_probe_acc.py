"""Accuracy-only probe of the stain ladder manipulation.

Runs before the full ladder so a manipulation that damages the images is caught
early: a knob that lowers accuracy even at the "corrected" end is not a shift
knob, it is a corruption knob.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, RESULTS, VAL_DIR  # noqa: E402
from three_helpers import build_model, to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402

LEVELS = (-0.8, -0.4, 0.0, 0.4, 0.8)
PER_CLASS = 20


def main() -> None:
    device = torch.device("cuda")
    files = []
    rng = np.random.default_rng(42)
    for cls in CLASSES:
        if cls == "BACK":
            continue
        sub = sorted((VAL_DIR / cls).glob("*.tif"))
        for i in rng.choice(len(sub), size=PER_CLASS, replace=False):
            files.append((str(sub[i]), CLASSES.index(cls), cls))
    tgt_mean = np.array([160.85, 155.64, 113.08], dtype=np.float32)
    tgt_std = np.array([35.38, 8.61, 5.30], dtype=np.float32)

    rows = []
    for protocol in ("naive", "staingroup"):
        model = build_model(len(CLASSES))
        state = torch.load(RESULTS / f"03_{protocol}_fold1.pt", map_location=device)
        model.load_state_dict(state["model"])
        model.to(device).eval()
        for alpha in LEVELS:
            correct, margin = [], []
            for path, label, cls in files:
                img = xc.read_image(path)
                img = xc.hed_shift(img, alpha)
                x = to_tensor(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    prob = torch.softmax(model(x), 1)[0]
                pred = int(prob.argmax())
                correct.append(int(pred == label))
                margin.append(float(prob[label].item()))
            rows.append({"protocol": protocol, "alpha": alpha, "n": len(correct),
                         "acc": float(np.mean(correct)), "mean_prob_true": float(np.mean(margin))})
            print(f"[{protocol}] alpha={alpha} acc={np.mean(correct):.4f} "
                  f"p_true={np.mean(margin):.4f}", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "stain_ladder" / "probe_acc.csv", index=False)


if __name__ == "__main__":
    main()
