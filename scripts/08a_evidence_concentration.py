"""Path A: evidence-concentration regularizer and its faithfulness effect.

Motivation. The step-3 benchmark showed that Grad-CAM marks *sufficient* but
*redundant* evidence: deleting the top-ranked blocks hurts far less than the
random baseline predicts, because the classifier spreads its decision over
global texture rather than a compact region. This script tests whether an
explicit training-time constraint can move that property.

Regularizer. At every optimisation step we compute the Grad-CAM of the true
class from the layer4 feature map, keep the top-rho fraction of blocks, replace
the remaining blocks with the ImageNet mean colour, and require the model to
still classify that masked patch correctly:

    L = CE(f(x), y) + lam * CE(f(x_masked), y)

If the constraint is met, the evidence that supports the decision must live
inside the region Grad-CAM highlights, i.e. localisation becomes necessary
rather than merely sufficient.

Interpretation of outcomes.
  success  -> deletion AUC of CAM falls below the random ordering, accuracy held
  failure  -> deletion AUC stays above random, which is itself a reportable
              result: the redundancy is a property of the data, not of training.

Protocols and evaluation mirror steps 03i/03j so results are paired per patch
with the unregularised baseline.

Environment variables: PROTOCOLS, FOLD, RHO, LAM, EPOCHS, TRAIN_LIMIT, BATCH,
TAG, SKIP_TRAIN.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, IMAGENET_MEAN, IMAGE_SIZE, RESULTS, SPLITS, dump_json, set_deterministic  # noqa: E402
from concepts import concept_masks  # noqa: E402
from three_helpers import PatchDataset, build_model, load_external, to_tensor  # noqa: E402

PROTOCOLS = tuple(p for p in os.environ.get("PROTOCOLS", "naive,staingroup").split(",") if p)
FOLD = int(os.environ.get("FOLD", 1))
RHO = float(os.environ.get("RHO", 0.25))
LAM = float(os.environ.get("LAM", 1.0))
EPOCHS = int(os.environ.get("EPOCHS", 10))
TRAIN_LIMIT = int(os.environ.get("TRAIN_LIMIT", 0))
BATCH = int(os.environ.get("BATCH", 128))
TAG = os.environ.get("TAG", f"rho{int(RHO * 100):02d}_lam{str(LAM).replace('.', 'p')}")
SKIP_TRAIN = os.environ.get("SKIP_TRAIN", "") == "1"
MASK_SOURCE = os.environ.get("MASK_SOURCE", "self")

LR = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = int(os.environ.get("WORKERS", 10))
PER_CLASS = int(os.environ.get("PER_CLASS", 20))
STEPS = 20
BLOCK = 16
GRID = IMAGE_SIZE // BLOCK
MEAN_FILL = np.array([150, 140, 160], dtype=np.uint8)
BLUR_SIGMA = 12
OUT_DIR = RESULTS / "concentration" / TAG

MEAN_TENSOR = (torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
               .expand(BATCH, 3, IMAGE_SIZE, IMAGE_SIZE).cuda())


def make_mask(cam: torch.Tensor, rho: float) -> torch.Tensor:
    """Return a hard block mask [B,1,H,W] keeping the top-rho CAM blocks."""
    b = cam.shape[0]
    small = F.interpolate(cam, size=(GRID, GRID), mode="bilinear", align_corners=False)
    flat = small.reshape(b, -1)
    flat = flat - flat.min(dim=1, keepdim=True).values
    flat = flat / (flat.max(dim=1, keepdim=True).values + 1e-8)
    keep = max(1, int(round(rho * flat.shape[1])))
    idx = torch.topk(flat, keep, dim=1).indices
    hard = torch.zeros_like(flat)
    hard.scatter_(1, idx, 1.0)
    hard = hard.view(b, 1, GRID, GRID)
    hard = F.interpolate(hard, size=(IMAGE_SIZE, IMAGE_SIZE), mode="nearest")
    return hard


def stratified_limit(frame: pd.DataFrame, per_class: int, seed: int = 42) -> pd.DataFrame:
    parts = [g.sample(min(len(g), per_class), random_state=seed)
             for _, g in frame.groupby("label", sort=True)]
    return pd.concat(parts).reset_index(drop=True)


def reference_mask(ref_model, x: torch.Tensor, y: torch.Tensor, rho: float) -> torch.Tensor:
    """Mask defined by a frozen reference model, so the student cannot redefine it."""
    acts: list[torch.Tensor] = []

    def hook(_m, _i, out):
        acts.append(out)

    handle = ref_model.layer4.register_forward_hook(hook)
    x_in = x.detach().float().requires_grad_(True)
    with torch.cuda.amp.autocast(enabled=False):
        logits = ref_model(x_in)
    handle.remove()
    a = acts[-1]
    g = torch.autograd.grad(logits.gather(1, y.view(-1, 1)).sum(), a,
                            retain_graph=False, allow_unused=True)[0]
    w = g.float().mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a.detach().float()).sum(dim=1, keepdim=True))
    return make_mask(cam, rho)


def train_regularised(protocol: str, fold: int, device: torch.device) -> Path:
    frame = pd.read_csv(SPLITS / f"{protocol}_fold{fold}.csv")
    train_frame = frame[frame["role"] == "train"].reset_index(drop=True)
    val_frame = frame[frame["role"] == "val"].reset_index(drop=True)
    if TRAIN_LIMIT > 0:
        train_frame = stratified_limit(train_frame, TRAIN_LIMIT // len(CLASSES))
        val_frame = stratified_limit(val_frame, 30)
    print(f"[{protocol}] tag={TAG} train={len(train_frame)} val={len(val_frame)} "
          f"rho={RHO} lam={LAM}", flush=True)

    train_loader = DataLoader(PatchDataset(train_frame, train=True), batch_size=BATCH, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
                              persistent_workers=True)
    val_loader = DataLoader(PatchDataset(val_frame, train=False), batch_size=256, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)

    model = build_model(len(CLASSES)).to(device)
    ref_model = None
    if MASK_SOURCE == "baseline":
        ref_path = RESULTS / f"03_{protocol}_fold{fold}.pt"
        ref_model = build_model(len(CLASSES)).to(device)
        ref_model.load_state_dict(torch.load(ref_path, map_location=device)["model"])
        ref_model.eval()
        for p_ in ref_model.parameters():
            p_.requires_grad_(False)
        print(f"[{protocol}] mask source: frozen baseline {ref_path.name}", flush=True)
    features: list[torch.Tensor] = []

    def hook(_module, _inputs, output):
        features.append(output)

    handle = model.layer4.register_forward_hook(hook)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, total_steps=EPOCHS * len(train_loader), pct_start=0.25)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=True)

    ckpt = OUT_DIR / f"{protocol}_fold{fold}.pt"
    best_acc = 0.0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        running, running_suff, mass_kept = 0.0, 0.0, 0.0
        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            features.clear()
            with torch.cuda.amp.autocast(enabled=True):
                logits = model(x)
            acts = features[-1]
            score = logits.gather(1, y.view(-1, 1)).sum()
            grad = torch.autograd.grad(score, acts, retain_graph=True, create_graph=False)[0]
            weights = grad.float().mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * acts.detach().float()).sum(dim=1, keepdim=True))
            if ref_model is not None:
                mask = reference_mask(ref_model, x, y, RHO)
            else:
                mask = make_mask(cam, RHO)
            mean_fill = MEAN_TENSOR[: x.shape[0]]
            x_masked = x * mask + mean_fill * (1.0 - mask)
            with torch.cuda.amp.autocast(enabled=True):
                logits_masked = model(x_masked)
            loss_ce = criterion(logits.float(), y)
            loss_suff = criterion(logits_masked.float(), y)
            loss = loss_ce + LAM * loss_suff
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            with torch.no_grad():
                cam_b = F.interpolate(cam.detach(), size=(GRID, GRID), mode="bilinear",
                                      align_corners=False).clamp_min(0)
                cam_b = cam_b.reshape(cam_b.shape[0], -1)
                cam_b = cam_b / (cam_b.sum(dim=1, keepdim=True) + 1e-8)
                hard = F.interpolate(mask.detach(), size=(GRID, GRID), mode="nearest")
                hard = hard.reshape(cam_b.shape[0], -1)
                mass = float((cam_b * hard).sum(dim=1).mean().item())
            running += float(loss_ce.item())
            running_suff += float(loss_suff.item())
            mass_kept += mass
            if step % 100 == 0:
                print(f"  [{protocol}] ep {epoch} step {step}/{len(train_loader)} "
                      f"ce={running / step:.4f} suff={running_suff / step:.4f} "
                      f"mass_in_top={mass_kept / step:.4f} {time.time() - t0:.0f}s", flush=True)
        metrics = evaluate_loader(model, val_loader, device)
        history.append({"epoch": epoch, "ce": running / max(1, step), "suff": running_suff / max(1, step),
                        "mass_in_top": mass_kept / max(1, step), "val_acc": metrics["accuracy"],
                        "val_macro_f1": metrics["macro_f1"], "seconds": time.time() - t0})
        print(f"  [{protocol}] epoch {epoch} val_acc={metrics['accuracy']:.4f} "
              f"macroF1={metrics['macro_f1']:.4f} suff={running_suff / step:.4f} "
              f"mass_in_top={mass_kept / step:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if metrics["accuracy"] >= best_acc:
            best_acc = metrics["accuracy"]
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "epoch": epoch, "rho": RHO, "lam": LAM}, ckpt)
    handle.remove()
    dump_json({"protocol": protocol, "fold": fold, "rho": RHO, "lam": LAM,
               "best_val_acc": best_acc, "history": history}, OUT_DIR / f"{protocol}_fold{fold}_train.json")
    print(f"[{protocol}] best val_acc={best_acc:.4f} -> {ckpt}", flush=True)
    return ckpt


@torch.no_grad()
def evaluate_loader(model, loader, device):
    from sklearn.metrics import f1_score

    model.eval()
    probs, targets = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=True):
            logits = model(x)
        probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
        targets.append(y.numpy())
    prob = np.concatenate(probs)
    target = np.concatenate(targets)
    pred = prob.argmax(1)
    return {
        "accuracy": float((pred == target).mean()),
        "macro_f1": float(f1_score(target, pred, average="macro",
                                   labels=list(range(len(CLASSES))))),
        "n": int(len(target)),
    }


def load_weights(path: Path, device):
    model = build_model(len(CLASSES))
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model


def read_image(path: str) -> np.ndarray:
    img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if img.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return img


def gradcam(model, x: torch.Tensor, cls: int) -> np.ndarray:
    acts: list[torch.Tensor] = []

    def hook(_m, _i, out):
        acts.append(out)

    handle = model.layer4.register_forward_hook(hook)
    model.zero_grad(set_to_none=True)
    logits = model(x)
    handle.remove()
    a = acts[-1]
    g = torch.autograd.grad(logits[0, cls], a, retain_graph=False, allow_unused=True)[0]
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * a.detach()).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().float().cpu().numpy()
    cam = cam - cam.min()
    return cam / (cam.max() + 1e-8)


def block_scores(sal: np.ndarray) -> np.ndarray:
    return sal.reshape(GRID, BLOCK, GRID, BLOCK).mean(axis=(1, 3)).ravel()


def paste_blocks(base: np.ndarray, source: np.ndarray, order: np.ndarray, keep_n: int) -> np.ndarray:
    out = base.copy()
    for idx in order[:keep_n]:
        r, c = divmod(int(idx), GRID)
        out[r * BLOCK:(r + 1) * BLOCK, c * BLOCK:(c + 1) * BLOCK] = \
            source[r * BLOCK:(r + 1) * BLOCK, c * BLOCK:(c + 1) * BLOCK]
    return out


def prob_of(model, img: np.ndarray, cls: int, device) -> float:
    with torch.no_grad():
        return float(torch.softmax(model(to_tensor(img).unsqueeze(0).to(device)), 1)[0, cls].item())


def curve_auc(model, img, order, cls, device, mode, fill) -> float:
    base_prob = prob_of(model, img, cls, device)
    total = GRID * GRID
    values = []
    for s in range(STEPS + 1):
        frac = s / STEPS
        n = int(round(total * frac))
        if mode == "deletion":
            pert = img.copy()
            if n > 0:
                for idx in order[total - n:]:
                    r, c = divmod(int(idx), GRID)
                    block = (slice(r * BLOCK, (r + 1) * BLOCK), slice(c * BLOCK, (c + 1) * BLOCK))
                    pert[block] = fill if fill.ndim == 1 else fill[block]
            values.append(prob_of(model, pert, cls, device) / max(base_prob, 1e-6))
        else:
            pert = paste_blocks(fill, img, order, n) if n > 0 else fill.copy()
            values.append(prob_of(model, pert, cls, device))
    return float(np.trapz(np.array(values), dx=1.0 / STEPS))


def evaluate_model(model, cohort: pd.DataFrame, device, rng) -> pd.DataFrame:
    rows = []
    for rec in cohort.to_dict("records"):
        img = read_image(rec["path"])
        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=BLUR_SIGMA)
        tissue, nuclei, _ = concept_masks(img)
        x = to_tensor(img).unsqueeze(0).to(device)
        with torch.no_grad():
            prob = torch.softmax(model(x), 1)[0].cpu().numpy()
        pred = int(prob.argmax())
        cam = gradcam(model, x, pred)
        cam_b = block_scores(cam)
        rand_b = rng.random(GRID * GRID).astype(np.float32)
        order_cam = np.argsort(-cam_b)
        order_rand = np.argsort(-rand_b)
        peak = np.unravel_index(int(np.argmax(cam)), cam.shape)
        thr = np.quantile(cam, 0.99)
        top = cam >= thr
        row = {
            "class": rec["class"], "pred": CLASSES[pred], "correct": int(pred == rec["label"]),
            "del_cam_mean": curve_auc(model, img, order_cam, pred, device, "deletion", MEAN_FILL),
            "del_cam_blur": curve_auc(model, img, order_cam, pred, device, "deletion", blurred),
            "del_rand_mean": curve_auc(model, img, order_rand, pred, device, "deletion", MEAN_FILL),
            "ins_cam": curve_auc(model, img, order_cam, pred, device, "insertion", blurred),
            "ins_rand": curve_auc(model, img, order_rand, pred, device, "insertion", blurred),
            "pg_nuclei": int(bool(nuclei[peak])),
            "pg_tissue": int(bool(tissue[peak])),
        }
        mass_top = float(cam[top].sum() / max(cam.sum(), 1e-8)) if top.any() else float("nan")
        row.update({
            "cam_mass_tissue": float(cam[tissue].sum() / max(cam.sum(), 1e-8)) if tissue.any() else float("nan"),
            "mass_top1": mass_top,
            "top1_nuclei": float(nuclei[top].mean()) if top.any() else float("nan"),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def internal_cohort(protocol: str, fold: int, per_class: int, seed: int) -> pd.DataFrame:
    split = pd.read_csv(SPLITS / f"{protocol}_fold{fold}.csv")
    val = split[split["role"] == "val"]
    parts = [val[val["class"] == cls].sample(min(len(val[val["class"] == cls]), per_class),
                                             random_state=seed) for cls in CLASSES]
    return pd.concat(parts).reset_index(drop=True)


def main() -> None:
    set_deterministic()
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for protocol in PROTOCOLS:
        ckpt = OUT_DIR / f"{protocol}_fold{FOLD}.pt"
        if not SKIP_TRAIN and not ckpt.exists():
            train_regularised(protocol, FOLD, device)
        elif ckpt.exists():
            print(f"[{protocol}] checkpoint found, skip training", flush=True)

        model = load_weights(ckpt, device) if ckpt.exists() else None
        if model is None:
            print(f"[{protocol}] no checkpoint, skip evaluation", flush=True)
            continue
        rng = np.random.default_rng(20261124 + FOLD)
        frames = []
        for cohort, frame in (("internal", internal_cohort(protocol, FOLD, PER_CLASS, 42 + FOLD)),
                              ("external", load_external(per_class=PER_CLASS))):
            part = evaluate_model(model, frame, device, rng)
            part["cohort"] = cohort
            part["protocol"] = protocol
            part["fold"] = FOLD
            frames.append(part)
        table = pd.concat(frames, ignore_index=True)
        table.to_csv(OUT_DIR / f"{protocol}_fold{FOLD}_eval.csv", index=False)
        summary = summarize(table, protocol)
        dump_json(summary, OUT_DIR / f"{protocol}_fold{FOLD}_summary.json")
        print(json.dumps(summary, indent=2), flush=True)


def summarize(table: pd.DataFrame, protocol: str) -> dict:
    """Aggregate plus a paired comparison against the unregularised baseline."""
    out = {"protocol": protocol, "fold": FOLD, "rho": RHO, "lam": LAM, "tag": TAG, "cohorts": {}}
    base_path = RESULTS / "faithfulness" / f"{protocol}_fold{FOLD}.csv"
    base = pd.read_csv(base_path) if base_path.exists() else None
    for cohort, part in table.groupby("cohort"):
        d = {
            "n": int(len(part)),
            "accuracy": float(part["correct"].mean()),
            "del_cam_mean": float(part["del_cam_mean"].mean()),
            "del_rand_mean": float(part["del_rand_mean"].mean()),
            "del_cam_blur": float(part["del_cam_blur"].mean()),
            "ins_cam": float(part["ins_cam"].mean()),
            "ins_rand": float(part["ins_rand"].mean()),
            "mass_top1_nuclei": float(part["top1_nuclei"].mean()),
            "pg_nuclei": float(part["pg_nuclei"].mean()),
            "pg_tissue": float(part["pg_tissue"].mean()),
            "cam_mass_tissue": float(part["cam_mass_tissue"].mean()),
        }
        d["delta_del"] = d["del_cam_mean"] - d["del_rand_mean"]
        d["delta_ins"] = d["ins_cam"] - d["ins_rand"]
        if base is not None:
            b = base[base["cohort"] == cohort]
            if len(b) == len(part):
                d["base_accuracy"] = float(b["correct"].mean())
                d["base_del_cam_mean"] = float(b["del_cam_mean"].mean())
                d["base_del_rand_mean"] = float(b["del_rand_mean"].mean())
                d["base_ins_cam"] = float(b["ins_cam"].mean())
                d["base_ins_rand"] = float(b["ins_rand"].mean())
                d["delta_vs_base_del_cam"] = d["del_cam_mean"] - d["base_del_cam_mean"]
                d["delta_vs_base_ins_cam"] = d["ins_cam"] - d["base_ins_cam"]
                d["delta_vs_base_acc"] = d["accuracy"] - d["base_accuracy"]
        out["cohorts"][cohort] = d
    return out


if __name__ == "__main__":
    main()
