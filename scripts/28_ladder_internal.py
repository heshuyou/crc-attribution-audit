"""Step 28: the stain ladder on the internal cohort.

Step 11c built the five level ladder on the same site external cohort only, so
the dose response existed at one tier. This script repeats the identical design
on the internal validation split, which gives a two tier dose response: the
same ten checkpoints, the same five imbalance levels, the same deletion protocol,
and the same 200 patch budget, with the only change being the cohort.

Outputs: results/ladder_internal/{ladder_internal_patches.csv,
         ladder_internal_summary.csv, ladder_internal_tests.json,
         ladder_internal_table.md}
"""
from __future__ import annotations

import json
import os
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, RESULTS  # noqa: E402
from three_helpers import build_model, to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402

OUT = RESULTS / "ladder_internal"
LEVELS = tuple(float(v) for v in os.environ.get("LEVELS", "-0.6,-0.3,0,0.3,0.6").split(","))
PROTOCOLS = tuple(os.environ.get("PROTOCOLS", "naive,staingroup").split(","))
FOLDS = tuple(int(v) for v in os.environ.get("FOLDS", "1,2,3,4,5").split(","))
PER_CLASS = int(os.environ.get("PER_CLASS", 25))
EXCLUDE_BACK = True
SEED = 28


def internal_frame(fold: int) -> pd.DataFrame:
    split = pd.read_csv(RESULTS.parent / "splits" / f"naive_fold{fold}.csv")
    split = split[split["role"] == "val"].reset_index(drop=True)
    rng = np.random.default_rng(SEED + fold)
    rows = []
    for cls in CLASSES:
        if EXCLUDE_BACK and cls == "BACK":
            continue
        sub = split[split["class"] == cls]
        take = rng.choice(len(sub), size=min(PER_CLASS, len(sub)), replace=False)
        for i in take:
            rows.append({"path": sub.iloc[int(i)]["path"], "class": cls,
                         "label": CLASSES.index(cls)})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ladder = import_module("11c_ladder_raw")
    patch = import_module("10a_stain_ladder")
    records = []

    for protocol in PROTOCOLS:
        for fold in FOLDS:
            frame = internal_frame(fold)
            ckpt = RESULTS / f"03_{protocol}_fold{fold}.pt"
            model = build_model(len(CLASSES))
            model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
            model.to(device).eval()
            print(f"[{protocol} fold{fold}] {len(frame)} patches per level", flush=True)
            for delta in LEVELS:
                for rec in frame.to_dict("records"):
                    img = xc.read_image(rec["path"])
                    if delta != 0:
                        img = xc.hed_shift(img, delta)
                    x = to_tensor(img).unsqueeze(0).to(device)
                    with torch.no_grad():
                        pred = int(model(x).argmax(1).item())
                    cam = xc.gradcam(model, x, pred)
                    scores = xc.block_scores(cam)
                    rng = np.random.default_rng(abs(hash((rec["path"], delta, fold))) % 2 ** 31)
                    row = {"protocol": protocol, "fold": fold, "cohort": "internal",
                           "alpha": delta, "class": rec["class"], "pred": pred,
                           "correct": int(pred == rec["label"])}
                    for name, order in (("cam", np.argsort(-scores)),
                                        ("inv", np.argsort(scores)),
                                        ("rand", rng.permutation(xc.GRID * xc.GRID))):
                        raw, norm, base = ladder.deletion(model, img, order, pred, device)
                        row[f"{name}_raw"] = raw
                        row[f"{name}_norm"] = norm
                        if name == "cam":
                            row["base_prob"] = base
                    records.append(row)
                print(f"  alpha={delta:+.2f} done", flush=True)

    table = pd.DataFrame(records)
    table.to_csv(OUT / "ladder_internal_patches.csv", index=False)

    level = table.groupby(["protocol", "fold", "alpha"]).agg(
        acc=("correct", "mean"), base=("base_prob", "mean"),
        cam_raw=("cam_raw", "mean"), inv_raw=("inv_raw", "mean"), rand_raw=("rand_raw", "mean"),
        cam_norm=("cam_norm", "mean"), inv_norm=("inv_norm", "mean"), rand_norm=("rand_norm", "mean")
    ).reset_index()
    level["p_raw"] = level["cam_raw"] - level["inv_raw"]
    level["p_norm"] = level["cam_norm"] - level["inv_norm"]
    level["rr_norm"] = level["cam_norm"] / level["rand_norm"].clip(lower=1e-6)
    level.to_csv(OUT / "ladder_internal_summary.csv", index=False)

    by_alpha = level.groupby("alpha")[["acc", "base", "cam_raw", "inv_raw",
                                       "p_raw", "p_norm", "rr_norm"]].mean()
    from scipy.stats import spearmanr

    level["absd"] = level["alpha"].abs()
    per_setting = level.groupby(["protocol", "fold"])
    rho_absd_p = np.array([spearmanr(s["p_raw"], s["absd"])[0] for _, s in per_setting])
    rho_absd_acc = np.array([spearmanr(s["acc"], s["absd"])[0] for _, s in per_setting])
    rho_p_acc = np.array([spearmanr(s["p_raw"], s["acc"])[0] for _, s in per_setting])
    tests = {
        "cohort": "internal",
        "n_settings": int(per_setting.ngroups),
        "n_points": int(len(level)),
        "patches_per_level": int(len(table) // (len(LEVELS) * per_setting.ngroups)),
        "p_raw_vs_absd_mean_rho": float(rho_absd_p.mean()),
        "p_raw_vs_absd_share_positive": float(np.mean(rho_absd_p > 0)),
        "acc_vs_absd_mean_rho": float(rho_absd_acc.mean()),
        "p_raw_vs_acc_mean_rho": float(rho_p_acc.mean()),
        "p_raw_range": [float(by_alpha["p_raw"].min()), float(by_alpha["p_raw"].max())],
        "acc_range": [float(by_alpha["acc"].min()), float(by_alpha["acc"].max())],
        "zero_level_p_raw": float(by_alpha.loc[0.0, "p_raw"]),
        "zero_level_acc": float(by_alpha.loc[0.0, "acc"]),
    }
    (OUT / "ladder_internal_tests.json").write_text(json.dumps(tests, indent=2), encoding="utf-8")

    lines = ["# Stain ladder on the internal cohort", "",
             "Same five levels, ten checkpoints, 200 patches per level as the external "
             "ladder of step 11c; only the cohort changes.", "",
             "| delta | accuracy | base p0 | del_CAM | del_inv | P raw | P norm | RR norm |",
             "|---|---|---|---|---|---|---|---|"]
    for alpha, r in by_alpha.iterrows():
        lines.append(f"| {alpha:+.2f} | {r['acc']:.3f} | {r['base']:.3f} | {r['cam_raw']:.3f} | "
                     f"{r['inv_raw']:.3f} | {r['p_raw']:.3f} | {r['p_norm']:.3f} | {r['rr_norm']:.2f} |")
    lines += ["", "## Tests", ""] + [f"- {k}: {v}" for k, v in tests.items()]
    (OUT / "ladder_internal_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # two tier comparison against the frozen external ladder
    ext = pd.read_csv(RESULTS / "stain_ladder_raw" / "ladder_raw_summary.csv")
    ext_alpha = ext.groupby("alpha")[["acc", "base", "p_raw", "p_norm"]].mean()
    tiers = pd.DataFrame({"alpha": by_alpha.index, "internal_P": by_alpha["p_raw"].values,
                          "internal_acc": by_alpha["acc"].values,
                          "external_P": ext_alpha["p_raw"].reindex(by_alpha.index).values,
                          "external_acc": ext_alpha["acc"].reindex(by_alpha.index).values})
    tiers.to_csv(OUT / "two_tier_dose_response.csv", index=False)
    print(tiers.round(3).to_string())


if __name__ == "__main__":
    main()
