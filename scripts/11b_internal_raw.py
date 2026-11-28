"""Step 11b: internal-cohort polarity gap on the absolute scale.

Companion to 11a. The external ladder showed that the normalised polarity gap
inflates when confidence drops; here the internal cohort is measured with the
same raw-probability definition at delta = 0, so the cohort contrast can be
reported without the normalisation artefact.

Patches are drawn from the validation split of each fold, so no checkpoint is
scored on patches it was trained on.

Output: results/abs_deletion/internal_level.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS, CLASSES  # noqa: E402
from three_helpers import build_model, to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402
from importlib import import_module  # noqa: E402

abs_mod = import_module("11a_abs_deletion")
OUT = RESULTS / "abs_deletion"
PER_CLASS = 6
SEED = 42


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = []
    for protocol in ("naive",):
        for fold in (1, 2, 3, 4, 5):
            split = pd.read_csv(RESULTS.parent / "splits" / f"{protocol}_fold{fold}.csv")
            split = split[split["role"] == "val"]
            rng = np.random.default_rng(SEED + fold)
            rows = []
            for cls in CLASSES:
                if cls == "BACK":
                    continue
                sub = split[split["class"] == cls]
                idx = rng.choice(len(sub), size=min(PER_CLASS, len(sub)), replace=False)
                rows.append(sub.iloc[idx])
            frame = pd.concat(rows)

            state = torch.load(RESULTS / f"03_{protocol}_fold{fold}.pt", map_location="cpu")
            model = build_model(len(CLASSES))
            model.load_state_dict(state["model"])
            model.to(device).eval()

            for _, rec in frame.iterrows():
                img = xc.read_image(rec["path"])
                x = to_tensor(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    pred = int(model(x).argmax(1).item())
                cam = xc.gradcam(model, x, pred)
                order_cam = np.argsort(-xc.block_scores(cam))
                order_inv = np.argsort(xc.block_scores(cam))
                rand = np.random.default_rng(SEED + fold).permutation(xc.GRID * xc.GRID)
                curves, base = abs_mod.deletion_curves(
                    model, img, {"cam": order_cam, "inv": order_inv, "rand": rand}, pred, device)
                records.append({"protocol": protocol, "fold": fold, "cohort": "internal",
                                "class": rec["class"],
                                "correct": int(pred == CLASSES.index(rec["class"])),
                                "base_prob": base,
                                "cam_raw": curves["cam"]["raw"], "inv_raw": curves["inv"]["raw"],
                                "cam_norm": curves["cam"]["norm"], "inv_norm": curves["inv"]["norm"]})
            print(f"  [{protocol} fold{fold}] internal done", flush=True)

    table = pd.DataFrame(records)
    table["p_raw"] = table["cam_raw"] - table["inv_raw"]
    table["p_norm"] = table["cam_norm"] - table["inv_norm"]
    table.to_csv(OUT / "internal_patches.csv", index=False)

    level = table.groupby(["protocol", "fold"]).agg(
        acc=("correct", "mean"), base=("base_prob", "mean"),
        cam_raw=("cam_raw", "mean"), inv_raw=("inv_raw", "mean"),
        p_raw=("p_raw", "mean"), p_norm=("p_norm", "mean")).reset_index()
    level.to_csv(OUT / "internal_level.csv", index=False)
    print(level.round(3).to_string())
    print("\nmeans:", level[["acc", "base", "cam_raw", "inv_raw", "p_raw", "p_norm"]].mean().round(3).to_dict())


if __name__ == "__main__":
    main()
