"""Step 11a: does the polarity gap survive an absolute-scale deletion curve?

The deletion curve in xai_curves normalises each point by the probability of the
unperturbed patch. A difference of two normalised curves, P = del_CAM -
del_invCAM, therefore scales with 1 / p0: whenever the model becomes less
confident, p0 falls and P inflates mechanically. On the stain ladder accuracy
falls away from delta = 0, so the observed P-versus-accuracy relation could be
this artefact rather than a change in redundancy.

This script recomputes the same three orderings on a fixed patch subset with the
raw (unnormalised) probability, and reports both scales side by side.

Outputs: results/abs_deletion/{abs_deletion.csv,abs_summary.json}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS, VAL_DIR, CLASSES  # noqa: E402
from three_helpers import build_model, to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402

OUT = RESULTS / "abs_deletion"
LEVELS = (-0.6, 0.0, 0.6)
PER_CLASS = int(6)
SEED = 42
PROTOCOLS = ("naive",)
FOLDS = (1, 2, 3, 4, 5)


def pick(frame_per_class: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for cls in CLASSES:
        if cls == "BACK":
            continue
        files = sorted((VAL_DIR / cls).glob("*.tif"))
        idx = rng.choice(len(files), size=min(frame_per_class, len(files)), replace=False)
        for i in idx:
            rows.append({"path": str(files[i]), "class": cls})
    return pd.DataFrame(rows)


def deletion_curves(model, img, orders, cls, device):
    base = xc.prob_of(model, img, cls, device)
    total = xc.GRID * xc.GRID
    out = {}
    for name, order in orders.items():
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
        out[name] = {"raw": float(np.trapz(raw, dx=1.0 / xc.STEPS)),
                     "norm": float(np.trapz(raw / max(base, 1e-6), dx=1.0 / xc.STEPS))}
    return out, base


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame = pick(PER_CLASS, SEED)
    print(f"patches per level: {len(frame)}", flush=True)

    records = []
    for protocol in PROTOCOLS:
        for fold in FOLDS:
            state = torch.load(RESULTS / f"03_{protocol}_fold{fold}.pt", map_location="cpu")
            model = build_model(len(CLASSES))
            model.load_state_dict(state["model"])
            model.to(device).eval()
            for delta in LEVELS:
                n_ok = 0
                for _, rec in frame.iterrows():
                    img = xc.read_image(rec["path"]) if delta == 0 else xc.hed_shift(
                        xc.read_image(rec["path"]), delta)
                    x = to_tensor(img).unsqueeze(0).to(device)
                    with torch.no_grad():
                        pred = int(model(x).argmax(1).item())
                    cam = xc.gradcam(model, x, pred)
                    order_cam = np.argsort(-xc.block_scores(cam))
                    order_inv = np.argsort(xc.block_scores(cam))
                    rng = np.random.default_rng(SEED + hash((rec["path"], delta)) % 10_000)
                    order_rand = rng.permutation(xc.GRID * xc.GRID)
                    curves, base = deletion_curves(model, img, {"cam": order_cam, "inv": order_inv,
                                                                "rand": order_rand}, pred, device)
                    correct = int(pred == CLASSES.index(rec["class"]))
                    n_ok += correct
                    records.append({"protocol": protocol, "fold": fold, "alpha": delta,
                                    "class": rec["class"], "correct": correct, "base_prob": base,
                                    "cam_raw": curves["cam"]["raw"], "cam_norm": curves["cam"]["norm"],
                                    "inv_raw": curves["inv"]["raw"], "inv_norm": curves["inv"]["norm"],
                                    "rand_raw": curves["rand"]["raw"], "rand_norm": curves["rand"]["norm"]})
                print(f"  [{protocol} fold{fold}] delta={delta} acc={n_ok / len(frame):.3f}", flush=True)

    table = pd.DataFrame(records)
    table.to_csv(OUT / "abs_deletion.csv", index=False)

    level = table.groupby(["protocol", "fold", "alpha"]).agg(
        acc=("correct", "mean"), base=("base_prob", "mean"),
        cam_raw=("cam_raw", "mean"), inv_raw=("inv_raw", "mean"), rand_raw=("rand_raw", "mean"),
        cam_norm=("cam_norm", "mean"), inv_norm=("inv_norm", "mean"),
        rand_norm=("rand_norm", "mean")).reset_index()
    level["p_raw"] = level["cam_raw"] - level["inv_raw"]
    level["p_norm"] = level["cam_norm"] - level["inv_norm"]
    level.to_csv(OUT / "abs_level.csv", index=False)

    from scipy.stats import spearmanr

    by_alpha = level.groupby("alpha")[["acc", "base", "p_raw", "p_norm", "cam_raw", "inv_raw"]].mean()
    rho_p_raw, p_p_raw = spearmanr(level["p_raw"], level["acc"])
    rho_p_norm, p_p_norm = spearmanr(level["p_norm"], level["acc"])
    rho_p_base, p_p_base = spearmanr(level["p_norm"], 1.0 / level["base"].clip(lower=1e-6))

    summary = {
        "note": "deletion normalised by base probability vs raw probability",
        "by_alpha": by_alpha.round(3).to_dict("index"),
        "p_raw_vs_acc": {"rho": float(rho_p_raw), "p": float(p_p_raw), "n": int(len(level))},
        "p_norm_vs_acc": {"rho": float(rho_p_norm), "p": float(p_p_norm), "n": int(len(level))},
        "p_norm_vs_inv_base": {"rho": float(rho_p_base), "p": float(p_p_base)},
        "n_patches_per_level": int(len(frame)),
        "levels": list(LEVELS),
    }
    with open(OUT / "abs_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "by_alpha"}, indent=2))
    print("\nby alpha:\n")
    print(by_alpha.round(3).to_string())
    print("\nper setting p_raw:\n")
    print(level.pivot_table(index=["protocol", "fold"], columns="alpha", values="p_raw").round(3).to_string())


if __name__ == "__main__":
    main()
