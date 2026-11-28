"""Second backbone: ConvNeXt-T on fold 1 of both split protocols.

The purpose is narrow. If Grad-CAM also loses to random block deletion on a
different architecture family, the faithfulness gap is a property of patch-level
H&E classification rather than of ResNet. Only fold 1 is trained, matching the
single-fold comparisons used elsewhere for ablations.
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
import importlib

from common import CLASSES, IMAGE_SIZE, RESULTS, SPLITS, dump_json, set_deterministic

train_mod = importlib.import_module("03_train_and_explain")
block_mod = importlib.import_module("03e_block_deletion")

EPOCHS = 10
BATCH_SIZE = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 10
FOLD = 1


def build_convnext() -> nn.Module:
    from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, len(CLASSES))
    return model


def train(protocol: str, device) -> Path:
    frame = pd.read_csv(SPLITS / f"{protocol}_fold{FOLD}.csv")
    train_frame = frame[frame["role"] == "train"].reset_index(drop=True)
    val_frame = frame[frame["role"] == "val"].reset_index(drop=True)
    print(f"[convnext {protocol}] train={len(train_frame)} val={len(val_frame)}", flush=True)

    loader = DataLoader(train_mod.PatchDataset(train_frame, train=True), batch_size=BATCH_SIZE,
                        shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
                        persistent_workers=True)
    val_loader = DataLoader(train_mod.PatchDataset(val_frame, train=False), batch_size=256,
                            shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model = build_convnext().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LR,
                                                    total_steps=EPOCHS * len(loader), pct_start=0.25)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=True)

    ckpt = RESULTS / f"06_convnext_{protocol}_fold1.pt"
    best = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for step, (x, y) in enumerate(loader, start=1):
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
                print(f"  [convnext {protocol}] epoch {epoch} step {step}/{len(loader)} "
                      f"loss={running / step:.4f} {time.time() - t0:.0f}s", flush=True)
        metrics = train_mod.evaluate(model, val_loader, device)
        print(f"  [convnext {protocol}] epoch {epoch} val_acc={metrics['accuracy']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if metrics["accuracy"] >= best:
            best = metrics["accuracy"]
            torch.save({"model": model.state_dict(), "epoch": epoch}, ckpt)
    print(f"[convnext {protocol}] best={best:.4f}", flush=True)
    return ckpt


def evaluate(ckpt: Path, protocol: str, device) -> dict:
    model = build_convnext().to(device)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model"])
    model.eval()

    split = pd.read_csv(SPLITS / f"{protocol}_fold{FOLD}.csv")
    val = split[split["role"] == "val"].reset_index(drop=True)
    loader = DataLoader(train_mod.PatchDataset(val, train=False), batch_size=256,
                        shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    in_domain = train_mod.evaluate(model, loader, device)

    ext = train_mod.load_external(per_class=20)
    loader = DataLoader(train_mod.PatchDataset(ext, train=False), batch_size=256,
                        shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    external = train_mod.evaluate(model, loader, device)

    # The last stage of ConvNeXt is the natural counterpart of layer4 in ResNet.
    cam_fn = block_mod.GradCAM(model, model.features[-1])
    subset = train_mod.load_external(per_class=4)
    subset = subset[subset["class"] != "BACK"].reset_index(drop=True)
    rng = np.random.default_rng(42)
    rows = []
    for rec in subset.to_dict("records"):
        img = block_mod.read_image(rec["path"])
        x = block_mod.to_tensor(img).unsqueeze(0).to(device)
        x.requires_grad_(True)
        cam = cam_fn(x)
        with torch.no_grad():
            prob = torch.softmax(model(x), 1)[0].cpu().numpy()
        pred = int(prob.argmax())
        cam_b = block_mod.block_scores(cam)
        rows.append({
            "auc_cam": block_mod.block_deletion_auc(model, img, np.argsort(-cam_b), pred, device),
            "auc_random": float(np.mean([
                block_mod.block_deletion_auc(model, img, rng.permutation(block_mod.GRID * block_mod.GRID),
                                             pred, device) for _ in range(3)
            ])),
            "auc_invcam": block_mod.block_deletion_auc(model, img, np.argsort(cam_b), pred, device),
        })
    frame = pd.DataFrame(rows)
    return {
        "protocol": protocol, "fold": FOLD,
        "in_domain": in_domain, "external": external,
        "deletion": {"auc_cam": float(frame["auc_cam"].mean()),
                     "auc_random": float(frame["auc_random"].mean()),
                     "auc_invcam": float(frame["auc_invcam"].mean()),
                     "n": int(len(frame))},
    }


def main() -> None:
    set_deterministic()
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    out = {}
    for protocol in ("naive", "staingroup"):
        ckpt = RESULTS / f"06_convnext_{protocol}_fold1.pt"
        if not ckpt.exists():
            ckpt = train(protocol, device)
        record = evaluate(ckpt, protocol, device)
        out[protocol] = record
        print(f"[convnext {protocol}] in={record['in_domain']['accuracy']:.4f} "
              f"ext={record['external']['accuracy']:.4f} "
              f"cam={record['deletion']['auc_cam']:.3f} rand={record['deletion']['auc_random']:.3f}", flush=True)
    dump_json(out, RESULTS / "06_convnext_metrics.json")


if __name__ == "__main__":
    main()
