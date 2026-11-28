"""Step 64: the stain ladder for the occlusion and integrated gradient families.

The CAM ladder of step 11c runs five levels of haematoxylin and eosin imbalance
on the external cohort with ten checkpoints and 200 patches. This script repeats
that design for the other two families on the identical frame, so the dose
response can be compared across families rather than only for the family that
produced it. The random arm is dropped because only the two deletion arms enter
the separation index.

Outputs: results/family_ladder/{patches.csv, summary.csv, summary.json,
         table_s19.md}
"""
from __future__ import annotations

import json
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, RESULTS  # noqa: E402
from three_helpers import build_model, to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402

from importlib import import_module as _im  # noqa: E402

OUT = RESULTS / "family_ladder"
LEVELS = (-0.6, -0.3, 0.0, 0.3, 0.6)
PER_CLASS = 25
FOLDS = (1, 2, 3, 4, 5)
PROTOCOLS = ("naive", "staingroup")
FAMILIES = ("occlusion", "ig")
IG_STEPS = 32
WIN = 28
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def batch_prob(model, imgs: np.ndarray, cls: int) -> np.ndarray:
    x = torch.stack([to_tensor(img) for img in imgs]).to(DEVICE)
    with torch.no_grad():
        return torch.softmax(model(x), 1)[:, cls].float().cpu().numpy()


def integrated_gradients(model, img: np.ndarray, cls: int, steps: int = IG_STEPS) -> np.ndarray:
    base = np.zeros_like(img, dtype=np.float32)
    alphas = np.linspace(0, 1, steps + 1)[1:]
    x = torch.stack([to_tensor((base + float(a) * (img.astype(np.float32) - base)).astype(np.uint8))
                     for a in alphas]).to(DEVICE)
    x.requires_grad_(True)
    logits = model(x)[:, cls].sum()
    grads = torch.autograd.grad(logits, x)[0]
    avg = grads.mean(0).detach().cpu().numpy().transpose(1, 2, 0)
    return np.abs((img.astype(np.float32) - base) * avg).sum(2)


def occlusion_map(model, img: np.ndarray, cls: int) -> np.ndarray:
    import cv2
    p0 = float(batch_prob(model, img[None], cls)[0])
    grid = (224 - WIN) // WIN + 1
    coords = [(y, x) for y in range(0, 224 - WIN + 1, WIN) for x in range(0, 224 - WIN + 1, WIN)]
    pert = []
    for y, x in coords:
        copy = img.copy()
        copy[y:y + WIN, x:x + WIN] = xc.MEAN_FILL
        pert.append(copy)
    probs = np.concatenate([batch_prob(model, np.stack(pert[s:s + 16]), cls)
                            for s in range(0, len(pert), 16)])
    drop = (p0 - probs).reshape(grid, grid)
    drop = drop - drop.min()
    return cv2.resize(drop.astype(np.float32), (224, 224), interpolation=cv2.INTER_LINEAR)


def curves(model, img: np.ndarray, order: np.ndarray, cls: int) -> tuple[np.ndarray, np.ndarray]:
    total = xc.GRID * xc.GRID
    outs = []
    for seq in (order, order[::-1]):
        images = []
        for s in range(xc.STEPS + 1):
            n = int(round(total * s / xc.STEPS))
            pert = img.copy()
            if n > 0:
                for idx in seq[total - n:]:
                    r, c = divmod(int(idx), xc.GRID)
                    pert[r * xc.BLOCK:(r + 1) * xc.BLOCK, c * xc.BLOCK:(c + 1) * xc.BLOCK] = xc.MEAN_FILL
            images.append(pert)
        outs.append(batch_prob(model, np.stack(images), cls))
    fwd, inv = outs
    return fwd, inv


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    ladder = import_module("10a_stain_ladder")
    frame = ladder.external_frame(PER_CLASS)
    print(f"patches per level: {len(frame)}; levels: {LEVELS}", flush=True)

    rows = []
    for protocol in PROTOCOLS:
        for fold in FOLDS:
            state = torch.load(RESULTS / f"03_{protocol}_fold{fold}.pt", map_location="cpu")
            model = build_model(len(CLASSES))
            model.load_state_dict(state["model"])
            model.to(DEVICE).eval()
            for delta in LEVELS:
                for _, rec in frame.iterrows():
                    img = xc.read_image(rec["path"])
                    if delta != 0:
                        img = xc.hed_shift(img, delta)
                    x = to_tensor(img).unsqueeze(0).to(DEVICE)
                    with torch.no_grad():
                        pred = int(model(x).argmax(1).item())
                    base = float(torch.softmax(model(x), 1)[0, pred].item())
                    maps = {"occlusion": occlusion_map(model, img, pred),
                            "ig": integrated_gradients(model, img, pred)}
                    for family, sal in maps.items():
                        order = np.argsort(-xc.block_scores(sal), kind="stable")
                        fwd, inv = curves(model, img, order, pred)
                        rows.append({"family": family, "protocol": protocol, "fold": fold,
                                     "alpha": delta, "class": rec["class"], "pred": pred,
                                     "correct": int(pred == CLASSES.index(rec["class"])),
                                     "base_prob": base,
                                     "del_fwd": float(np.trapz(fwd, dx=1.0 / xc.STEPS)),
                                     "del_inv": float(np.trapz(inv, dx=1.0 / xc.STEPS))})
                print(f"  [{protocol} fold{fold}] alpha={delta:+.2f} "
                      f"({(time.time() - started) / 60:.1f} min)", flush=True)

    table = pd.DataFrame(rows)
    table["p"] = table["del_fwd"] - table["del_inv"]
    table.to_csv(OUT / "patches.csv", index=False)

    level = table.groupby(["family", "protocol", "fold", "alpha"]).agg(
        acc=("correct", "mean"), base=("base_prob", "mean"),
        del_fwd=("del_fwd", "mean"), del_inv=("del_inv", "mean"), p=("p", "mean")
    ).reset_index()
    level["absd"] = level["alpha"].abs()
    level.to_csv(OUT / "summary.csv", index=False)

    by_alpha = level.groupby(["family", "alpha"])[["acc", "p", "base"]].mean().reset_index()
    tests = {"levels": list(LEVELS), "patches_per_level": int(len(frame)),
             "checkpoints": level.groupby(["protocol", "fold"]).ngroups}
    for family in FAMILIES:
        sub = level[level.family == family]
        rhos = []
        for _, grp in sub.groupby(["protocol", "fold"]):
            rhos.append(spearmanr(grp["absd"], grp["p"])[0])
        rhos = np.asarray(rhos)
        tests[family] = {
            "p_by_level": {f"{a:+.2f}": float(by_alpha[(family, a)]["p"]) for a in LEVELS},
            "rho_p_vs_absdelta": {"mean": float(rhos.mean()), "positive": int((rhos > 0).sum()),
                                  "n": int(len(rhos))},
            "p_range": [float(by_alpha[by_alpha.family == family]["p"].min()),
                        float(by_alpha[by_alpha.family == family]["p"].max())],
            "acc_by_level": {f"{a:+.2f}": float(by_alpha[(family, a)]["acc"]) for a in LEVELS},
        }
    (OUT / "summary.json").write_text(json.dumps(tests, indent=2), encoding="utf-8")

    lines = ["## Table S19. The stain ladder for the occlusion and integrated gradient families",
             "",
             "The design of the CAM ladder (Table S17) repeated on the identical external frame: "
             "five levels of haematoxylin and eosin imbalance, ten checkpoints, 200 patches per level "
             "and the same fill. The random arm is dropped because only the two deletion arms enter "
             "the separation index. Accuracy is common to the two families because it depends on the "
             "classifier and the level, not on the map.",
             "",
             "| Family | delta | accuracy | base probability | deletion, top first | deletion, bottom first | P |",
             "|---|---|---|---|---|---|---|"]
    for family in FAMILIES:
        for a in LEVELS:
            r = by_alpha[(family, a)]
            lines.append(f"| {family} | {a:+.2f} | {r['acc']:.3f} | {r['base']:.3f} | "
                         f"{r['del_fwd']:.3f} | {r['del_inv']:.3f} | {r['p']:.3f} |")
    lines += ["", "Rank correlation of P against absolute imbalance, one value per checkpoint:"]
    for family in FAMILIES:
        t = tests[family]["rho_p_vs_absdelta"]
        lines.append(f"- {family}: mean rho {t['mean']:+.2f}, positive at {t['positive']} of {t['n']}")
    (OUT / "table_s19.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"total {(time.time() - started) / 60:.1f} min -> {OUT}")


if __name__ == "__main__":
    main()
