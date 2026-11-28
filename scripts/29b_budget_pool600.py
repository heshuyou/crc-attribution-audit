"""Step 29b: does a larger, independent patch pool move the gap?

The budget grid of step 29 resamples one fixed pool, so it measures sampling
error inside a pool, not the effect of pooling different patches. This script
draws a fresh pool of 600 patches per cohort, scores it with the same Grad-CAM
and deletion protocol on all five folds, and then reports P at three budgets
inside that pool together with the gap.

Outputs: results/budget_family/{pool600_fold{k}_{cohort}.csv, pool600_scores.csv,
         pool600_summary.json}
"""
from __future__ import annotations

import json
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

OUT = RESULTS / "budget_family"
N_PER_COHORT = 600
FOLDS = (1, 2, 3, 4, 5)
PER_CLASS = N_PER_COHORT // (len(CLASSES) - 1)
SEED = 129


def internal_frame(fold: int) -> pd.DataFrame:
    split = pd.read_csv(RESULTS.parent / "splits" / f"naive_fold{fold}.csv")
    split = split[split["role"] == "val"].reset_index(drop=True)
    rng = np.random.default_rng(SEED + fold)
    rows = []
    for cls in CLASSES:
        if cls == "BACK":
            continue
        sub = split[split["class"] == cls]
        take = rng.choice(len(sub), size=min(PER_CLASS, len(sub)), replace=False)
        rows += [{"path": sub.iloc[int(i)]["path"], "class": cls, "label": CLASSES.index(cls)}
                 for i in take]
    return pd.DataFrame(rows)


def external_frame() -> pd.DataFrame:
    from common import VAL_DIR
    rng = np.random.default_rng(SEED)
    rows = []
    for cls in CLASSES:
        if cls == "BACK":
            continue
        files = sorted((VAL_DIR / cls).glob("*.tif"))
        for i in rng.choice(len(files), size=min(PER_CLASS, len(files)), replace=False):
            rows.append({"path": str(files[i]), "class": cls, "label": CLASSES.index(cls)})
    return pd.DataFrame(rows)


def deletion(model, img: np.ndarray, order: np.ndarray, cls: int, device) -> float:
    values = []
    total = xc.GRID * xc.GRID
    for s in range(xc.STEPS + 1):
        n = int(round(total * s / xc.STEPS))
        pert = img.copy()
        if n > 0:
            for idx in order[total - n:]:
                r, c = divmod(int(idx), xc.GRID)
                pert[slice(r * xc.BLOCK, (r + 1) * xc.BLOCK),
                     slice(c * xc.BLOCK, (c + 1) * xc.BLOCK)] = xc.MEAN_FILL
        x = to_tensor(pert).unsqueeze(0).to(device)
        with torch.no_grad():
            values.append(float(torch.softmax(model(x), 1)[0, cls]))
    return float(np.trapz(np.array(values), dx=1.0 / xc.STEPS))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ext = external_frame()
    print(f"fresh pool: {PER_CLASS} per class, {len(ext)} per cohort", flush=True)

    for fold in FOLDS:
        inner = internal_frame(fold)
        model = build_model(len(CLASSES))
        model.load_state_dict(torch.load(RESULTS / f"03_naive_fold{fold}.pt",
                                         map_location="cpu")["model"])
        model.to(device).eval()
        for cohort, frame in (("internal", inner), ("external", ext)):
            out_csv = OUT / f"pool600_fold{fold}_{cohort}.csv"
            if out_csv.exists():
                print(f"skip {out_csv.name}", flush=True)
                continue
            rows = []
            for rec in frame.to_dict("records"):
                img = xc.read_image(rec["path"])
                x = to_tensor(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs = torch.softmax(model(x), 1)[0].cpu().numpy()
                pred = int(probs.argmax())
                cam = xc.gradcam(model, x, pred)
                scores = xc.block_scores(cam)
                rows.append({"fold": fold, "cohort": cohort, "class": rec["class"],
                             "label": int(rec["label"]), "pred": CLASSES[pred],
                             "correct": int(pred == int(rec["label"])),
                             "prob": float(probs[pred]),
                             "del_fwd": deletion(model, img, np.argsort(-scores), pred, device),
                             "del_inv": deletion(model, img, np.argsort(scores), pred, device)})
            table = pd.DataFrame(rows)
            table["p"] = table.del_fwd - table.del_inv
            table.to_csv(out_csv, index=False)
            print(f"[fold{fold}] {cohort} done ({len(table)} patches)", flush=True)

    parts = [pd.read_csv(OUT / f"pool600_fold{f}_{c}.csv")
             for f in FOLDS for c in ("internal", "external")]
    table = pd.concat(parts, ignore_index=True)
    table.to_csv(OUT / "pool600_scores.csv", index=False)

    level = table.groupby(["fold", "cohort"]).agg(
        n=("p", "size"), p=("p", "mean"), acc=("correct", "mean"), prob=("prob", "mean")).reset_index()
    gap = (level[level.cohort == "external"].set_index("fold").p
           - level[level.cohort == "internal"].set_index("fold").p)
    frozen = pd.read_csv(RESULTS / "families" / "family_scores.csv")
    frozen = frozen[frozen.family == "gradcam"]
    frozen_level = frozen.groupby(["fold", "cohort"]).p.mean().unstack()
    frozen_gap = frozen_level["external"] - frozen_level["internal"]

    rng = np.random.default_rng(SEED)
    draws = {}
    for budget in (100, 198, 400, 600):
        per_fold = []
        for fold in FOLDS:
            sub_i = table[(table.fold == fold) & (table.cohort == "internal")].p.to_numpy()
            sub_e = table[(table.fold == fold) & (table.cohort == "external")].p.to_numpy()
            reps = 1 if budget >= len(sub_i) else 50
            vals = []
            for _ in range(reps):
                take_i = rng.choice(len(sub_i), size=min(budget, len(sub_i)), replace=False)
                take_e = rng.choice(len(sub_e), size=min(budget, len(sub_e)), replace=False)
                vals.append(float(sub_e[take_e].mean() - sub_i[take_i].mean()))
            per_fold.append(np.array(vals))
        stacked = np.mean(np.stack(per_fold), axis=0)
        draws[budget] = {"n_draws": int(len(stacked)),
                         "gap_mean": float(stacked.mean()),
                         "gap_lo": float(np.percentile(stacked, 2.5)),
                         "gap_hi": float(np.percentile(stacked, 97.5)),
                         "gap_sd": float(stacked.std(ddof=1)) if len(stacked) > 1 else None,
                         "share_positive": float((stacked > 0).mean())}

    summary = {
        "n_per_cohort": int(len(table) // (2 * len(FOLDS))),
        "pool_level": level.round(4).to_dict("records"),
        "gap_pool600": {"mean": float(gap.mean()), "sd": float(gap.std(ddof=1)),
                        "values": [round(float(v), 4) for v in gap.values]},
        "gap_frozen_198": {"mean": float(frozen_gap.mean()), "sd": float(frozen_gap.std(ddof=1)),
                           "values": [round(float(v), 4) for v in frozen_gap.values]},
        "gap_by_budget_inside_fresh_pool": draws,
        "acc": level.groupby("cohort").acc.mean().round(4).to_dict(),
    }
    (OUT / "pool600_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
