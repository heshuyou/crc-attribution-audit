"""Step 27: seed level variance of the polarity gap.

The manuscript reports P over five folds and ten checkpoints, which quantifies
the variability of the training protocol, not of the initialisation. A reviewer
can therefore ask whether a single model, retrained from a different seed,
would reproduce a given P. This step answers that with three additional seeds
for the two headline backbones on fold 1, under the protocol already used for
the reported checkpoints.

The seed 42 checkpoints are the reported ones and are reused, so each backbone
contributes four seed points without retraining anything twice.

Outputs: results/seeds/{scores.csv,summary.json}, checkpoints 27_*_seed*.pt
"""
from __future__ import annotations

import json
import random
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, RESULTS  # noqa: E402
from three_helpers import GradCAM  # noqa: E402

train_mod = import_module("03_train_and_explain")
fam = import_module("15a_families")
m17 = import_module("17a_metric_compare")
m19 = import_module("19a_fivefold_backbones")
vit_mod = import_module("16a_vit_train")

OUT = RESULTS / "seeds"
FOLD = 1
SEEDS = (1, 2, 3)
DEVICE = torch.device("cuda")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build(backbone: str) -> nn.Module:
    if backbone == "vit":
        return vit_mod.build_vit()
    return train_mod.build_model()


def hyper(backbone: str):
    if backbone == "vit":
        return 6, 96, 3e-4, 0.05, 0.2
    return train_mod.EPOCHS, train_mod.BATCH_SIZE, train_mod.LR, train_mod.WEIGHT_DECAY, 0.25


def train(backbone: str, seed: int) -> Path:
    frame = pd.read_csv(train_mod.SPLITS / f"naive_fold{FOLD}.csv")
    train_frame = frame[frame["role"] == "train"].reset_index(drop=True)
    epochs, batch, lr, wd, pct = hyper(backbone)

    model = build(backbone).to(DEVICE)
    loader = DataLoader(train_mod.PatchDataset(train_frame, train=True), batch_size=batch,
                        shuffle=True, num_workers=10, pin_memory=True, drop_last=True,
                        persistent_workers=True)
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
            if step % 400 == 0:
                print(f"    {backbone} s{seed} epoch {epoch} step {step}/{len(loader)} "
                      f"loss={running / step:.4f} {time.time() - t0:.0f}s", flush=True)
        print(f"  {backbone} s{seed} epoch {epoch} done ({time.time() - t0:.0f}s)", flush=True)

    ckpt = RESULTS / f"27_{backbone}_seed{seed}_naive_fold{FOLD}.pt"
    torch.save({"model": model.state_dict(), "epoch": -1, "seed": seed}, ckpt)
    return ckpt


def evaluate(backbone: str, seed: int, ckpt: Path) -> dict:
    model = build(backbone).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE)["model"])
    model.eval()

    frame = pd.read_csv(train_mod.SPLITS / f"naive_fold{FOLD}.csv")
    val = frame[frame["role"] == "val"].reset_index(drop=True)
    loader = DataLoader(train_mod.PatchDataset(val, train=False), batch_size=256,
                        shuffle=False, num_workers=10, pin_memory=True)
    acc_in = float(train_mod.evaluate(model, loader, DEVICE)["accuracy"])
    ext = train_mod.load_external(per_class=20)
    loader = DataLoader(train_mod.PatchDataset(ext, train=False), batch_size=256,
                        shuffle=False, num_workers=10, pin_memory=True)
    acc_ext = float(train_mod.evaluate(model, loader, DEVICE)["accuracy"])

    cam_fn = GradCAM(model, model.layer4[-1]) if backbone == "resnet" else None
    rows = []
    for cohort, sample in (("internal", fam.sample_internal(FOLD)), ("external", fam.sample_external())):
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
            rows.append({"seed": seed, "cohort": cohort,
                         "p": m19.two_sweeps(model, img, scores, pred)})
        print(f"  {backbone} s{seed} {cohort} done", flush=True)
    table = pd.DataFrame(rows)
    return {"seed": seed, "acc_internal": acc_in, "acc_external": acc_ext,
            "p_internal": float(table.loc[table.cohort == "internal", "p"].mean()),
            "p_external": float(table.loc[table.cohort == "external", "p"].mean()),
            "rows": rows}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta, all_rows = {}, []
    for backbone in ("resnet", "vit"):
        reported = RESULTS / (f"03_naive_fold{FOLD}.pt" if backbone == "resnet"
                              else f"16_vit_naive_fold{FOLD}.pt")
        items = [{"seed": 42, "reported": True, "ckpt": reported.name}]
        meta[backbone] = items
        for seed in SEEDS:
            own = RESULTS / f"27_{backbone}_seed{seed}_naive_fold{FOLD}.pt"
            set_seed(seed)
            if own.exists():
                print(f"[{backbone} s{seed}] reusing {own.name}", flush=True)
            else:
                print(f"[{backbone} s{seed}] training", flush=True)
                own = train(backbone, seed)
            res = evaluate(backbone, seed, own)
            all_rows.extend([{**r, "backbone": backbone} for r in res.pop("rows")])
            items.append(res)
            print(f"[{backbone} s{seed}] {json.dumps(res)}", flush=True)
            pd.DataFrame(all_rows).to_csv(OUT / "scores.csv", index=False)
            (OUT / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # attach the reported seed 42 values from the frozen five fold files
    five = pd.read_csv(RESULTS / "backbones5" / "fivefold.csv")
    for backbone, key in (("resnet", None), ("vit", "vit")):
        if backbone == "vit":
            sub = five[(five.backbone == "vit") & (five.fold == FOLD)]
            p_in = float(sub[sub.cohort == "internal"].p.mean())
            p_ext = float(sub[sub.cohort == "external"].p.mean())
            meta["vit"][0].update({"p_internal": p_in, "p_external": p_ext})
    fam_file = pd.read_csv(RESULTS / "families" / "family_scores.csv")
    if {"fold", "cohort", "family"}.issubset(fam_file.columns):
        sub = fam_file[(fam_file.fold == FOLD) & (fam_file.family.str.contains("gradcam", case=False))]
        if len(sub):
            meta["resnet"][0].update({"p_internal": float(sub[sub.cohort == "internal"].p.mean()),
                                     "p_external": float(sub[sub.cohort == "external"].p.mean())})

    for backbone, items in meta.items():
        vals = [it["p_external"] - it["p_internal"] for it in items if "p_external" in it]
        pin = [it["p_internal"] for it in items if "p_internal" in it]
        pex = [it["p_external"] for it in items if "p_external" in it]
        items.append({"seed_variance": {
            "n_seeds": len(vals),
            "diff_mean": float(np.mean(vals)),
            "diff_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
            "diff_values": [round(v, 4) for v in vals],
            "p_internal_mean": float(np.mean(pin)),
            "p_internal_sd": float(np.std(pin, ddof=1)) if len(pin) > 1 else None,
            "p_external_mean": float(np.mean(pex)),
            "p_external_sd": float(np.std(pex, ddof=1)) if len(pex) > 1 else None,
            "seeds_positive": int(sum(v > 0 for v in vals)),
        }})
    (OUT / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
