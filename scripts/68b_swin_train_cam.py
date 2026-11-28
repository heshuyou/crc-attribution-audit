"""Step 68b: the CAM family on a hierarchical transformer (Swin-T).

Token-space CAM is not defined on a plain ViT: after the last block only the
class token reaches the head, so the gradient w.r.t. patch tokens is zero (see
65d) and the residual-stream construction collapses to a constant map (65). A
hierarchical transformer keeps a spatial feature map at its last stage, so the
channel-weighted activation operator is defined exactly as it is on a
convolutional trunk and reads the same 7 x 7 grid that 15a reads from layer4.

Protocol is copied from 16a/19a: six epochs, AdamW at 3e-4, weight decay 0.05,
one-cycle schedule, label smoothing 0.05, batch 96, mixed precision, naive
five-fold split, best validation epoch kept.

Outputs: results/68_swin_naive_fold{k}.pt, results/swin/metrics.json,
         results/families/swin_cam_scores.csv, swin_cam_summary.json
"""
from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, RESULTS  # noqa: E402
from three_helpers import to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402

train_mod = importlib.import_module("03_train_and_explain")
fam = importlib.import_module("15a_families")
m17 = importlib.import_module("17a_metric_compare")

EPOCHS = 6
BATCH = 96
LR = 3e-4
FOLDS = (1, 2, 3, 4, 5)
OUT = RESULTS / "families"
SWIN_DIR = RESULTS / "swin"


def build_swin(num_classes: int = 9) -> nn.Module:
    from torchvision.models import Swin_T_Weights, swin_t

    model = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
    model.head = nn.Linear(model.head.in_features, num_classes)
    return model


def train_fold(fold: int) -> Path:
    frame = pd.read_csv(train_mod.SPLITS / f"naive_fold{fold}.csv")
    train_frame = frame[frame["role"] == "train"].reset_index(drop=True)
    val_frame = frame[frame["role"] == "val"].reset_index(drop=True)
    device = torch.device("cuda")
    train_loader = DataLoader(train_mod.PatchDataset(train_frame, train=True), batch_size=BATCH,
                              shuffle=True, num_workers=10, pin_memory=True, drop_last=True,
                              persistent_workers=True)
    val_loader = DataLoader(train_mod.PatchDataset(val_frame, train=False), batch_size=256,
                            shuffle=False, num_workers=10, pin_memory=True)
    model = build_swin().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, total_steps=EPOCHS * len(train_loader), pct_start=0.2)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    ckpt = RESULTS / f"68_swin_naive_fold{fold}.pt"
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
                print(f"  [swin f{fold}] epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss={running / step:.4f} {time.time() - t0:.0f}s", flush=True)
        metrics = train_mod.evaluate(model, val_loader, device)
        print(f"  [swin f{fold}] epoch {epoch} val_acc={metrics['accuracy']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if metrics["accuracy"] >= best:
            best = metrics["accuracy"]
            torch.save({"model": model.state_dict(), "epoch": epoch}, ckpt)
    print(f"[swin f{fold}] best val_acc={best:.4f}", flush=True)
    return ckpt


def swin_cam(model, x: torch.Tensor, cls: int) -> np.ndarray:
    feats: dict[str, torch.Tensor] = {}
    h = model.features[-1].register_forward_hook(lambda m, i, o: feats.__setitem__("f", o))
    model.zero_grad(set_to_none=True)
    logits = model(x)
    h.remove()
    f = feats["f"]
    g = torch.autograd.grad(logits[0, cls], f, retain_graph=False)[0]
    if f.shape[-1] != f.shape[1]:
        a = f.permute(0, 3, 1, 2)
        gg = g.permute(0, 3, 1, 2)
    else:
        a, gg = f, g
    w = gg.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * a.detach()).sum(1))
    cam = F.interpolate(cam.unsqueeze(1), size=(xc.GRID * xc.BLOCK, xc.GRID * xc.BLOCK),
                        mode="bilinear", align_corners=False)
    cam = cam[0, 0].float().cpu().numpy()
    cam = cam - cam.min()
    return cam / (cam.max() + 1e-8)


def two_sweeps(model, img, scores, cls, device) -> tuple[float, float]:
    order_cam = np.argsort(-scores)
    order_inv = np.argsort(scores)
    images, tags = [], []
    for tag, order in (("cam", order_cam), ("inv", order_inv)):
        for s in range(xc.STEPS + 1):
            n = int(round(m17.TOTAL * s / xc.STEPS))
            images.append(img if n == 0 else m17.erase(img, order[m17.TOTAL - n:]))
            tags.append(tag)
    probs = m17.batched_prob(model, images, cls, device)
    curves = {tag: np.array([probs[i] for i, t in enumerate(tags) if t == tag])
              for tag in ("cam", "inv")}
    return float(np.trapz(curves["cam"], dx=m17.STEP)), float(np.trapz(curves["inv"], dx=m17.STEP))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SWIN_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    ext = fam.sample_external()
    rows, metrics = [], {}
    for fold in FOLDS:
        ckpt = RESULTS / f"68_swin_naive_fold{fold}.pt"
        if not ckpt.exists():
            ckpt = train_fold(fold)
        model = build_swin().to(device)
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state["model"])
        model.eval()

        frame = pd.read_csv(train_mod.SPLITS / f"naive_fold{fold}.csv")
        val = frame[frame["role"] == "val"].reset_index(drop=True)
        loader = DataLoader(train_mod.PatchDataset(val, train=False), batch_size=256,
                            shuffle=False, num_workers=10, pin_memory=True)
        in_domain = train_mod.evaluate(model, loader, device)
        ext_frame = train_mod.load_external(per_class=20)
        loader_ext = DataLoader(train_mod.PatchDataset(ext_frame, train=False), batch_size=256,
                                shuffle=False, num_workers=10, pin_memory=True)
        external = train_mod.evaluate(model, loader_ext, device)
        metrics[f"fold{fold}"] = {"epoch": int(state.get("epoch", -1)),
                                  "in_domain": in_domain, "external": external}
        print(f"[swin fold{fold}] in {in_domain['accuracy']:.4f} ext {external['accuracy']:.4f}",
              flush=True)

        for cohort, sample in (("internal", fam.sample_internal(fold)), ("external", ext)):
            for rec in sample.to_dict("records"):
                img = xc.read_image(rec["path"])
                x = to_tensor(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs = torch.softmax(model(x), 1)[0].cpu().numpy()
                pred = int(probs.argmax())
                cam = swin_cam(model, x, pred)
                scores = xc.block_scores(cam)
                d_fwd, d_inv = two_sweeps(model, img, scores, pred, device)
                rows.append({"fold": fold, "cohort": cohort, "family": "swin_cam",
                             "label": int(rec["label"]), "pred": CLASSES[pred],
                             "correct": int(pred == int(rec["label"])),
                             "prob": float(probs[pred]),
                             "score_sd": float(scores.std()),
                             "score_range": float(scores.max() - scores.min()),
                             "del_fwd": d_fwd, "del_inv": d_inv, "p": d_fwd - d_inv})
            print(f"  [swin_cam fold{fold}] {cohort} done", flush=True)

    (SWIN_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "swin_cam_scores.csv", index=False)
    per_fold = table.groupby(["cohort", "fold"]).p.mean().unstack("cohort")
    diff = per_fold["external"] - per_fold["internal"]
    tci = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff))
    summary = {"p_internal": float(per_fold["internal"].mean()),
               "p_external": float(per_fold["external"].mean()),
               "diff": float(diff.mean()),
               "ci": [float(tci[0]), float(tci[1])],
               "folds_positive": int((diff > 0).sum()),
               "fold_values": [float(v) for v in diff],
               "score_range_median": float(table["score_range"].median()),
               "score_sd_median": float(table["score_sd"].median()),
               "n_per_cohort": int(len(table) // 2),
               "folds": list(FOLDS)}
    (OUT / "swin_cam_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
