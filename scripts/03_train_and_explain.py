"""Step 3: end-to-end ResNet-50 training, Grad-CAM and deletion-based faithfulness.

Protocols compared:
  naive      patch-level random 80/20 split
  staingroup stain-profile grouped 80/20 split (proxy for slide-level grouping)

Both models are evaluated on the held-out NCT fold and on the independent
CRC-VAL-HE-7K cohort. Grad-CAM is computed on the external cohort and scored
with deletion AUC under two perturbation strategies.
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
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CLASSES,
    FIGURES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGE_SIZE,
    RESULTS,
    SPLITS,
    SEED,
    VAL_DIR,
    dump_json,
    set_deterministic,
)

EPOCHS = int(os.environ.get("EPOCHS", 10))
TRAIN_LIMIT = int(os.environ.get("TRAIN_LIMIT", 0))
BATCH_SIZE = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 10
MEAN_RGB = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255.0


class PatchDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, train: bool) -> None:
        self.paths = frame["path"].tolist()
        self.labels = frame["label"].to_numpy(dtype=np.int64)
        self.train = train

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = cv2.imread(self.paths[idx], cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"unreadable image: {self.paths[idx]}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.train:
            img = random_crop_resize(img, IMAGE_SIZE)
            if np.random.rand() < 0.5:
                img = img[:, ::-1]
            if np.random.rand() < 0.5:
                img = img[::-1, :]
            k = np.random.randint(0, 4)
            if k:
                img = np.rot90(img, k)
            if np.random.rand() < 0.3:
                img = jitter(img)
        else:
            h, w = img.shape[:2]
            if (h, w) != (IMAGE_SIZE, IMAGE_SIZE):
                img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        return to_tensor(img), int(self.labels[idx])


def random_crop_resize(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = np.random.uniform(0.85, 1.0)
    ch, cw = int(h * scale), int(w * scale)
    y0 = np.random.randint(0, h - ch + 1)
    x0 = np.random.randint(0, w - cw + 1)
    crop = img[y0:y0 + ch, x0:x0 + cw]
    interp = cv2.INTER_AREA if ch >= size else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interp)


def jitter(img: np.ndarray) -> np.ndarray:
    alpha = np.random.uniform(0.9, 1.1)
    beta = np.random.uniform(-12, 12)
    out = img.astype(np.float32) * alpha + beta
    return np.clip(out, 0, 255).astype(np.uint8)


def to_tensor(img: np.ndarray) -> torch.Tensor:
    arr = img.astype(np.float32) / 255.0
    arr = (arr - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
    return torch.from_numpy(arr.transpose(2, 0, 1)).contiguous()


def build_model(num_classes: int = 9) -> nn.Module:
    from torchvision.models import ResNet50_Weights, resnet50

    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def stratified_limit(frame: pd.DataFrame, per_class: int) -> pd.DataFrame:
    parts = [g.sample(min(len(g), per_class), random_state=SEED)
             for _, g in frame.groupby("label", sort=True)]
    return pd.concat(parts).reset_index(drop=True)


def train_one(protocol: str, fold: int = 1) -> Path:
    frame = pd.read_csv(SPLITS / f"{protocol}_fold{fold}.csv")
    train_frame = frame[frame["role"] == "train"].reset_index(drop=True)
    val_frame = frame[frame["role"] == "val"].reset_index(drop=True)
    if TRAIN_LIMIT > 0:
        train_frame = stratified_limit(train_frame, TRAIN_LIMIT // 9)
        val_frame = stratified_limit(val_frame, 30)
    print(f"[{protocol}] train={len(train_frame)} val={len(val_frame)}", flush=True)

    device = torch.device("cuda")
    train_loader = DataLoader(
        PatchDataset(train_frame, train=True), batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True, persistent_workers=True,
    )
    val_loader = DataLoader(
        PatchDataset(val_frame, train=False), batch_size=256, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )

    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, total_steps=EPOCHS * len(train_loader), pct_start=0.25
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=True)

    best_acc = 0.0
    ckpt = RESULTS / f"03_{protocol}_fold{fold}.pt"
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
                print(f"  [{protocol}] epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss={running / step:.4f} {time.time() - t0:.0f}s", flush=True)
        val_metrics = evaluate(model, val_loader, device)
        print(f"  [{protocol}] epoch {epoch} val_acc={val_metrics['accuracy']:.4f} "
              f"macroF1={val_metrics['macro_f1']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if val_metrics["accuracy"] >= best_acc:
            best_acc = val_metrics["accuracy"]
            torch.save({"model": model.state_dict(), "epoch": epoch}, ckpt)
    print(f"[{protocol}] best val_acc={best_acc:.4f} saved to {ckpt}", flush=True)
    return ckpt


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    probs, targets = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=True):
            logits = model(x)
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        targets.append(y.numpy())
    prob = np.concatenate(probs)
    target = np.concatenate(targets)
    return classification_metrics(prob, target)


def classification_metrics(prob: np.ndarray, target: np.ndarray) -> dict:
    from sklearn.metrics import f1_score

    pred = prob.argmax(1)
    acc = float((pred == target).mean())
    macro_f1 = float(f1_score(target, pred, average="macro", labels=list(range(len(CLASSES))))
                     if len(set(target)) > 1 else 0.0)
    per_class = {}
    for i, cls in enumerate(CLASSES):
        mask = target == i
        per_class[cls] = float((pred[mask] == i).mean()) if mask.any() else None
    conf = prob.max(1)
    correct = (pred == target)
    ece = expected_calibration_error(conf, correct)
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "ece": ece,
        "per_class_recall": per_class,
        "n": int(len(target)),
    }


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


class GradCAM:
    def __init__(self, model: nn.Module, layer: nn.Module) -> None:
        self.model = model
        self.activations = None
        self.gradients = None
        layer.register_forward_hook(self._forward_hook)
        layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inputs, output) -> None:
        self.activations = output

    def _backward_hook(self, module, grad_in, grad_out) -> None:
        self.gradients = grad_out[0]

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(1))
        score = logits[0, class_idx]
        score.backward(retain_graph=False)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = cam - cam.min()
        denom = cam.max() + 1e-8
        return cam / denom


def load_external(per_class: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for cls in CLASSES:
        files = sorted((VAL_DIR / cls).glob("*.tif"))
        if not files:
            files = sorted((VAL_DIR / cls).glob("*.tiff"))
        idx = rng.choice(len(files), size=min(per_class, len(files)), replace=False)
        for i in idx:
            rows.append({"path": str(files[i]), "label": CLASSES.index(cls), "class": cls})
    return pd.DataFrame(rows)


def deletion_auc(model: nn.Module, cam_fn: GradCAM, frame: pd.DataFrame, device: torch.device,
                 steps: int = 16) -> pd.DataFrame:
    records = []
    mean_tensor = (torch.tensor(MEAN_RGB / 255.0, dtype=torch.float32).view(1, 3, 1, 1)
                   .expand(1, 3, IMAGE_SIZE, IMAGE_SIZE))
    for rec in frame.to_dict("records"):
        img = cv2.imread(rec["path"], cv2.IMREAD_COLOR)
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
            rgb = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        x = to_tensor(rgb).unsqueeze(0).to(device)
        model.eval()
        x.requires_grad_(True)
        cam = cam_fn(x)
        with torch.no_grad():
            prob = torch.softmax(model(x), dim=1)[0].cpu().numpy()
        pred = int(prob.argmax())
        base = float(prob[pred])

        curves = {}
        for strategy in ("mean", "blur"):
            scores = []
            if strategy == "blur":
                blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=12)
            for s in range(steps + 1):
                frac = s / steps
                thr = np.quantile(cam, max(0.0, 1.0 - frac))
                mask = cam >= thr
                if frac <= 0:
                    perturbed = rgb.copy()
                elif strategy == "mean":
                    perturbed = rgb.copy()
                    perturbed[mask] = MEAN_RGB.astype(np.uint8)
                else:
                    perturbed = rgb.copy()
                    perturbed[mask] = blurred[mask]
                xt = to_tensor(perturbed).unsqueeze(0).to(device)
                with torch.no_grad():
                    p = torch.softmax(model(xt), dim=1)[0, pred].item()
                scores.append(p / max(base, 1e-6))
            curve = np.array(scores, dtype=np.float32)
            curves[strategy] = float(np.trapz(curve, dx=1.0 / steps))
        records.append({
            "path": rec["path"], "class": rec["class"], "pred": CLASSES[pred],
            "correct": int(pred == rec["label"]),
            "deletion_mean": curves["mean"], "deletion_blur": curves["blur"],
        })
    return pd.DataFrame(records)


def main() -> None:
    set_deterministic()
    torch.backends.cudnn.benchmark = True
    results: dict = {}

    for protocol in ("naive", "staingroup"):
        ckpt = train_one(protocol)

        device = torch.device("cuda")
        model = build_model().to(device)
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state["model"])
        model.eval()

        split = pd.read_csv(SPLITS / f"{protocol}_fold1.csv")
        val_frame = split[split["role"] == "val"].reset_index(drop=True)
        val_loader = DataLoader(PatchDataset(val_frame, train=False), batch_size=256,
                                shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
        in_domain = evaluate(model, val_loader, device)

        ext = load_external(per_class=20)
        ext_loader = DataLoader(PatchDataset(ext, train=False), batch_size=256,
                                shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
        external = evaluate(model, ext_loader, device)

        cam_fn = GradCAM(model, model.layer4[2].conv3)
        cam_frame = load_external(per_class=18)
        del_frame = deletion_auc(model, cam_fn, cam_frame, device)
        del_frame["protocol"] = protocol
        del_frame.to_csv(RESULTS / f"03_deletion_{protocol}.csv", index=False)

        results[protocol] = {
            "in_domain": in_domain,
            "external": external,
            "deletion_mean_auc": float(del_frame["deletion_mean"].mean()),
            "deletion_blur_auc": float(del_frame["deletion_blur"].mean()),
            "cam_accuracy": float(del_frame["correct"].mean()),
        }
        print(f"[{protocol}] in_domain={in_domain['accuracy']:.4f} "
              f"external={external['accuracy']:.4f} "
              f"del_mean={results[protocol]['deletion_mean_auc']:.4f} "
              f"del_blur={results[protocol]['deletion_blur_auc']:.4f}", flush=True)

        make_cam_figure(model, cam_fn, load_external(per_class=1), device, protocol)

    dump_json(results, RESULTS / "03_metrics.json")
    make_deletion_figure(results)


def make_cam_figure(model, cam_fn, frame: pd.DataFrame, device, protocol: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(frame)
    fig, axes = plt.subplots(3, n, figsize=(2.4 * n, 7.2))
    for i, rec in enumerate(frame.to_dict("records")):
        img = cv2.imread(rec["path"], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
            rgb = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        x = to_tensor(rgb).unsqueeze(0).to(device)
        x.requires_grad_(True)
        cam = cam_fn(x)
        with torch.no_grad():
            pred = CLASSES[int(torch.softmax(model(x), 1).argmax())]
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        mix = (0.55 * rgb + 0.45 * heat).astype(np.uint8)
        axes[0, i].imshow(rgb)
        axes[0, i].set_title(f"{rec['class']}", fontsize=8)
        axes[1, i].imshow(heat)
        axes[1, i].set_title(f"pred {pred}", fontsize=8)
        axes[2, i].imshow(mix)
        for j in range(3):
            axes[j, i].set_xticks([])
            axes[j, i].set_yticks([])
    fig.tight_layout()
    path = FIGURES / f"03_gradcam_{protocol}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved figure {path}", flush=True)


def make_deletion_figure(results: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    protocols = list(results.keys())
    for ax, key in zip(axes, ("deletion_mean_auc", "deletion_blur_auc")):
        vals = [results[p][key] for p in protocols]
        bars = ax.bar(protocols, vals, color=["#4C72B0", "#DD8452"][: len(protocols)])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
        ax.set_ylim(0, max(vals) * 1.25 + 1e-6)
        ax.set_ylabel("deletion AUC (lower = more faithful)")
        ax.set_title(key.replace("_", " "))
    fig.tight_layout()
    path = FIGURES / "03_deletion_auc.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"saved figure {path}", flush=True)


if __name__ == "__main__":
    main()
