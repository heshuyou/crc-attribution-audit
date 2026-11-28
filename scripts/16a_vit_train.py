"""Step 16a: a second architecture, trained under the same protocol.

Vision transformer (ViT-B/16, ImageNet pretrained) is fine-tuned on the naive
fold-1 split, so that the explanation results can be checked on a backbone whose
attribution mechanism is completely different from a convolutional pyramid.

The attribution for ViT is a token-space Grad-CAM: gradients of the predicted
logit are taken with respect to the token features of the last transformer
block, averaged over channels, reshaped to the 14 x 14 patch grid and upsampled.
Because the patch grid is 14 x 14, it matches the block grid used everywhere
else exactly.

Outputs: results/16_vit_{protocol}_fold{k}.pt, results/16_vit_metrics.json
"""
from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, RESULTS  # noqa: E402

train_mod = importlib.import_module("03_train_and_explain")

EPOCHS = 6
BATCH = 96
LR = 3e-4
FOLDS = (1,)


def build_vit(num_classes: int = 9) -> nn.Module:
    from torchvision.models import ViT_B_16_Weights, vit_b_16

    model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
    model.heads = nn.Linear(model.heads.head.in_features, num_classes)
    return model


def train_fold(protocol: str, fold: int) -> Path:
    frame = train_mod.pd.read_csv(train_mod.SPLITS / f"{protocol}_fold{fold}.csv")
    train_frame = frame[frame["role"] == "train"].reset_index(drop=True)
    val_frame = frame[frame["role"] == "val"].reset_index(drop=True)
    device = torch.device("cuda")
    train_loader = DataLoader(train_mod.PatchDataset(train_frame, train=True), batch_size=BATCH,
                              shuffle=True, num_workers=10, pin_memory=True, drop_last=True,
                              persistent_workers=True)
    val_loader = DataLoader(train_mod.PatchDataset(val_frame, train=False), batch_size=256,
                            shuffle=False, num_workers=10, pin_memory=True)

    model = build_vit().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, total_steps=EPOCHS * len(train_loader), pct_start=0.2)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=True)

    ckpt = RESULTS / f"16_vit_{protocol}_fold{fold}.pt"
    best = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=True):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
            if step % 200 == 0:
                print(f"  [vit {protocol} f{fold}] epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss={running / step:.4f} {time.time() - t0:.0f}s", flush=True)
        metrics = train_mod.evaluate(model, val_loader, device)
        print(f"  [vit {protocol} f{fold}] epoch {epoch} val_acc={metrics['accuracy']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if metrics["accuracy"] >= best:
            best = metrics["accuracy"]
            torch.save({"model": model.state_dict(), "epoch": epoch}, ckpt)
    print(f"[vit {protocol} f{fold}] best val_acc={best:.4f}", flush=True)
    return ckpt


def main() -> None:
    metrics = {}
    for fold in FOLDS:
        ckpt = RESULTS / f"16_vit_naive_fold{fold}.pt"
        if not ckpt.exists():
            ckpt = train_fold("naive", fold)
        model = build_vit().to("cuda")
        state = torch.load(ckpt, map_location="cuda")
        model.load_state_dict(state["model"])
        model.eval()

        frame = train_mod.pd.read_csv(train_mod.SPLITS / f"naive_fold{fold}.csv")
        val = frame[frame["role"] == "val"].reset_index(drop=True)
        loader = DataLoader(train_mod.PatchDataset(val, train=False), batch_size=256,
                            shuffle=False, num_workers=10, pin_memory=True)
        in_domain = train_mod.evaluate(model, loader, torch.device("cuda"))
        ext = train_mod.load_external(per_class=20)
        loader_ext = DataLoader(train_mod.PatchDataset(ext, train=False), batch_size=256,
                                shuffle=False, num_workers=10, pin_memory=True)
        external = train_mod.evaluate(model, loader_ext, torch.device("cuda"))
        metrics[f"fold{fold}"] = {"epoch": int(state.get("epoch", -1)),
                                  "in_domain": in_domain, "external": external}
        print(f"[vit fold{fold}] in {in_domain['accuracy']:.4f} ext {external['accuracy']:.4f}",
              flush=True)
    (RESULTS / "16_vit_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
