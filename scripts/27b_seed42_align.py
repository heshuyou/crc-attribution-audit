"""Step 27b: put the reported seed-42 checkpoint on the seed sample.

Steps 27 trains seeds 1-3 and evaluates them on one fixed block sample per
cohort (198 blocks). The seed-42 numbers were copied from the frozen five-fold
and family files, which use a different block sample, so they cannot share a
mean and sd with the new seeds. This step re-evaluates the two reported
checkpoints on the same sample and recomputes the variance block over four
identical units.

Outputs: results/seeds/{scores.csv,summary.json} updated in place
"""
from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import RESULTS  # noqa: E402

seed_mod = import_module("27_seed_variance")

OUT = RESULTS / "seeds"
FOLD = seed_mod.FOLD
REPORTED = {"resnet": RESULTS / f"03_naive_fold{FOLD}.pt",
            "vit": RESULTS / f"16_vit_naive_fold{FOLD}.pt"}


def variance_block(items: list[dict]) -> dict:
    vals = [it["p_external"] - it["p_internal"] for it in items]
    pin = [it["p_internal"] for it in items]
    pex = [it["p_external"] for it in items]
    return {"n_seeds": len(vals),
            "diff_mean": float(np.mean(vals)),
            "diff_sd": float(np.std(vals, ddof=1)),
            "diff_values": [round(v, 4) for v in vals],
            "p_internal_mean": float(np.mean(pin)),
            "p_internal_sd": float(np.std(pin, ddof=1)),
            "p_external_mean": float(np.mean(pex)),
            "p_external_sd": float(np.std(pex, ddof=1)),
            "seeds_positive": int(sum(v > 0 for v in vals))}


def main() -> None:
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    scores = pd.read_csv(OUT / "scores.csv")

    for backbone, ckpt in REPORTED.items():
        print(f"[{backbone} s42] evaluating {ckpt.name}", flush=True)
        res = seed_mod.evaluate(backbone, 42, ckpt)
        rows = [{**r, "backbone": backbone} for r in res.pop("rows")]

        scores = scores[~((scores.backbone == backbone) & (scores.seed == 42))]
        scores = pd.concat([scores, pd.DataFrame(rows)], ignore_index=True)
        scores = scores.sort_values(["backbone", "seed", "cohort"]).reset_index(drop=True)
        scores.to_csv(OUT / "scores.csv", index=False)

        items = [it for it in summary[backbone] if "seed" in it and it["seed"] != 42]
        items = [{"seed": 42, "ckpt": ckpt.name, **{k: v for k, v in res.items()}}] + items
        items.sort(key=lambda it: it["seed"])
        items.append({"seed_variance": variance_block(items)})
        summary[backbone] = items
        print(f"[{backbone} s42] {json.dumps(res)}", flush=True)

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for backbone in summary:
        print(backbone, json.dumps(summary[backbone][-1]["seed_variance"]), flush=True)


if __name__ == "__main__":
    main()
