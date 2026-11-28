"""Step 19: five folds for the two secondary backbones, with per fold polarity.

The manuscript reports ViT-B/16 and ConvNeXt-T on a single fold, which supports a
direction claim but not an effect size. This script closes that gap: both
backbones are trained on all five naive folds under the same protocol used for
their fold one checkpoint, and the polarity gap is recomputed per fold with the
operator that is valid for each architecture (token safe integrated gradients
for ViT, last stage Grad-CAM for ConvNeXt).

Existing fold one checkpoints are reused so that nothing is retrained twice.

Outputs: results/backbones5/fivefold.csv, fivefold.json, checkpoints 19_*_fold{k}.pt
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, RESULTS  # noqa: E402
from three_helpers import GradCAM, build_model  # noqa: E402
from importlib import import_module  # noqa: E402

train_mod = import_module("03_train_and_explain")
fam = import_module("15a_families")
m17 = import_module("17a_metric_compare")
vit_mod = import_module("16a_vit_train")
cnx_mod = import_module("06a_convnext")

OUT = RESULTS / "backbones5"
FOLDS = (1, 2, 3, 4, 5)
N_PER_COHORT = 200
DEVICE = torch.device("cuda")


def build(backbone: str) -> nn.Module:
    if backbone == "vit":
        return vit_mod.build_vit()
    return cnx_mod.build_convnext()


def run_epochs(model, fold: int, backbone: str, train_frame) -> None:
    if backbone == "vit":
        epochs, batch, lr, wd, pct = 6, 96, 3e-4, 0.05, 0.2
    else:
        epochs, batch, lr, wd, pct = 10, 128, 1e-3, cnx_mod.WEIGHT_DECAY, 0.25
    loader = DataLoader(train_mod.PatchDataset(train_frame, train=True), batch_size=batch,
                        shuffle=True, num_workers=10, pin_memory=True, drop_last=True,
                        persistent_workers=True)
    val_frame = None
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr,
                                                    total_steps=epochs * len(loader), pct_start=pct)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for step, (x, y) in enumerate(loader, start=1):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=True):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
            if step % 200 == 0:
                print(f"    {backbone} f{fold} epoch {epoch} step {step}/{len(loader)} "
                      f"loss={running / step:.4f} {time.time() - t0:.0f}s", flush=True)
        print(f"  {backbone} f{fold} epoch {epoch} done ({time.time() - t0:.0f}s)", flush=True)


def train(backbone: str, fold: int) -> Path:
    frame = train_mod.pd.read_csv(train_mod.SPLITS / f"naive_fold{fold}.csv")
    train_frame = frame[frame["role"] == "train"].reset_index(drop=True)
    model = build(backbone).to(DEVICE)
    run_epochs(model, fold, backbone, train_frame)
    ckpt = RESULTS / f"19_{backbone}_naive_fold{fold}.pt"
    torch.save({"model": model.state_dict(), "epoch": -1}, ckpt)
    return ckpt


def two_sweeps(model, img, scores, cls) -> float:
    order_cam = np.argsort(-scores)
    order_inv = np.argsort(scores)
    images, tags = [], []
    for tag, order in (("cam", order_cam), ("inv", order_inv)):
        for s in range(m17.xc.STEPS + 1):
            n = int(round(m17.TOTAL * s / m17.xc.STEPS))
            images.append(img if n == 0 else m17.erase(img, order[m17.TOTAL - n:]))
            tags.append(tag)
    probs = m17.batched_prob(model, images, cls, DEVICE)
    curves = {tag: np.array([probs[i] for i, t in enumerate(tags) if t == tag])
              for tag in ("cam", "inv")}
    return float(np.trapz(curves["cam"], dx=m17.STEP) - np.trapz(curves["inv"], dx=m17.STEP))


def evaluate(backbone: str, fold: int, ckpt: Path) -> dict:
    model = build(backbone).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE)["model"])
    model.eval()

    frame = pd.read_csv(train_mod.SPLITS / f"naive_fold{fold}.csv")
    val = frame[frame["role"] == "val"].reset_index(drop=True)
    loader = DataLoader(train_mod.PatchDataset(val, train=False), batch_size=256,
                        shuffle=False, num_workers=10, pin_memory=True)
    acc_in = float(train_mod.evaluate(model, loader, DEVICE)["accuracy"])
    ext = train_mod.load_external(per_class=20)
    loader = DataLoader(train_mod.PatchDataset(ext, train=False), batch_size=256,
                        shuffle=False, num_workers=10, pin_memory=True)
    acc_ext = float(train_mod.evaluate(model, loader, DEVICE)["accuracy"])

    cam_fn = None
    if backbone == "convnext":
        cam_fn = GradCAM(model, model.features[-1])
    ext_big = fam.sample_external()
    rows = []
    for cohort, sample in (("internal", fam.sample_internal(fold)), ("external", ext_big)):
        for rec in sample.to_dict("records"):
            img = fam.xc.read_image(rec["path"])
            x = fam.to_tensor(img).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                probs = torch.softmax(model(x), 1)[0].cpu().numpy()
            pred = int(probs.argmax())
            if backbone == "vit":
                sal = fam.integrated_gradients(model, img, pred, DEVICE)
            else:
                x.requires_grad_(True)
                sal = cam_fn(x, pred)
            scores = fam.xc.block_scores(sal)
            rows.append({"fold": fold, "cohort": cohort, "p": two_sweeps(model, img, scores, pred)})
        print(f"  {backbone} f{fold} {cohort} faithfulness done", flush=True)
    table = pd.DataFrame(rows)
    return {"fold": fold, "acc_internal": acc_in, "acc_external": acc_ext,
            "p_internal": float(table.loc[table.cohort == "internal", "p"].mean()),
            "p_external": float(table.loc[table.cohort == "external", "p"].mean()),
            "n_per_cohort": int(len(table) // 2), "rows": rows}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    all_rows = []
    for backbone in ("vit", "convnext"):
        for fold in FOLDS:
            legacy = RESULTS / (f"16_vit_naive_fold{fold}.pt" if backbone == "vit"
                                else f"06_convnext_naive_fold{fold}.pt")
            own = RESULTS / f"19_{backbone}_naive_fold{fold}.pt"
            ckpt = own if own.exists() else (legacy if legacy.exists() else None)
            if ckpt is None:
                print(f"[{backbone} fold{fold}] training", flush=True)
                ckpt = train(backbone, fold)
            else:
                print(f"[{backbone} fold{fold}] reusing {ckpt.name}", flush=True)
            result = evaluate(backbone, fold, ckpt)
            all_rows.extend([{**r, "backbone": backbone} for r in result.pop("rows")])
            meta.setdefault(backbone, []).append(result)
            print(f"[{backbone} fold{fold}] {json.dumps({k: v for k, v in result.items()})}", flush=True)
            pd.DataFrame(all_rows).to_csv(OUT / "fivefold.csv", index=False)
            (OUT / "fivefold.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    summary = {}
    for backbone, items in meta.items():
        frame = pd.DataFrame(items)
        diff = frame["p_external"] - frame["p_internal"]
        summary[backbone] = {
            "acc_internal": float(frame["acc_internal"].mean()),
            "acc_external": float(frame["acc_external"].mean()),
            "p_internal": float(frame["p_internal"].mean()),
            "p_external": float(frame["p_external"].mean()),
            "diff": float(diff.mean()),
            "folds_positive": int((diff > 0).sum()),
            "fold_values": [float(v) for v in diff],
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
