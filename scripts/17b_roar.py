"""Step 17b: a ROAR-style retraining check on a fixed budget.

ROAR asks a model-level question: if the blocks that an attribution ranks highest
are erased from the training set and the model is retrained, does accuracy fall
more than when random blocks of the same budget are erased? If yes, the ranking
does identify evidence the model actually uses.

Cost control: single fold, 30,000 training patches (stratified), two epochs from
the same ImageNet initialisation as the main protocol, 25 percent of the block
grid erased. Both arms see identical images, identical order of batches and
identical budgets, so the only difference is which blocks are erased.

Outputs: results/roar/masks_fold1.npz, results/roar/roar_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, RESULTS, SPLITS, IMAGE_SIZE  # noqa: E402
from three_helpers import build_model, to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402
from importlib import import_module  # noqa: E402

train_mod = import_module("03_train_and_explain")

OUT = RESULTS / "roar"
FOLD = 1
N_TRAIN = 30000
KEEP_FRACTION = 0.25
EPOCHS = 2
BATCH = 64
LR = 1e-3
SEED = 44


class MaskedPatches(Dataset):
    def __init__(self, paths, labels, masks, train: bool):
        self.paths = paths
        self.labels = labels
        self.masks = masks
        self.train = train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = xc.read_image(self.paths[i]).copy()
        for idx in self.masks[i]:
            r, c = divmod(int(idx), xc.GRID)
            img[r * xc.BLOCK:(r + 1) * xc.BLOCK, c * xc.BLOCK:(c + 1) * xc.BLOCK] = xc.MEAN_FILL
        if self.train and np.random.rand() < 0.5:
            img = img[:, ::-1]
        return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float() / 255.0, int(self.labels[i])


def build_masks(model, frame, device) -> np.ndarray:
    n_keep = int(round(KEEP_FRACTION * xc.GRID * xc.GRID))
    cam_masks, rand_masks = [], []
    rng = np.random.default_rng(SEED)
    for rec in frame.to_dict("records"):
        img = xc.read_image(rec["path"])
        x = to_tensor(img).unsqueeze(0).to(device)
        scores = xc.block_scores(xc.gradcam(model, x, int(CLASSES.index(rec["class"]))))
        cam_masks.append(np.argsort(-scores)[:n_keep].astype(np.int16))
        rand_masks.append(rng.choice(xc.GRID * xc.GRID, size=n_keep, replace=False).astype(np.int16))
    return np.stack(cam_masks), np.stack(rand_masks)


def train_arm(paths, labels, masks, seed) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")
    ds = MaskedPatches(paths, labels, masks, train=True)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=8, drop_last=True,
                        persistent_workers=True)
    model = build_model(len(CLASSES)).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(loader))
    crit = nn.CrossEntropyLoss()
    for epoch in range(EPOCHS):
        model.train()
        for step, (x, y) in enumerate(loader, start=1):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            if step % 200 == 0:
                print(f"    epoch {epoch + 1} step {step}/{len(loader)} loss={loss.item():.4f}", flush=True)
    return model.eval()


def accuracy(model, frame) -> float:
    device = torch.device("cuda")
    loader = DataLoader(train_mod.PatchDataset(frame.reset_index(drop=True), train=False),
                        batch_size=256, shuffle=False, num_workers=8, pin_memory=True)
    return float(train_mod.evaluate(model, loader, device)["accuracy"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    split = pd.read_csv(SPLITS / f"naive_fold{FOLD}.csv")
    train_frame = split[split["role"] == "train"].reset_index(drop=True)
    val_frame = split[split["role"] == "val"].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    per_class = N_TRAIN // len(CLASSES)
    parts = []
    for cls in CLASSES:
        sub = train_frame[train_frame["class"] == cls]
        parts.append(sub.iloc[rng.choice(len(sub), size=min(per_class, len(sub)), replace=False)])
    subset = pd.concat(parts).reset_index(drop=True)

    mask_file = OUT / "masks_fold1.npz"
    if mask_file.exists():
        saved = np.load(mask_file)
        cam_masks, rand_masks = saved["cam"], saved["rand"]
    else:
        base = torch.load(RESULTS / f"03_naive_fold{FOLD}.pt", map_location="cpu")
        model = build_model(len(CLASSES))
        model.load_state_dict(base["model"])
        model.to(device).eval()
        cam_masks, rand_masks = build_masks(model, subset, device)
        np.savez_compressed(mask_file, cam=cam_masks, rand=rand_masks)
    paths = subset["path"].tolist()
    labels = [CLASSES.index(c) for c in subset["class"]]

    ext = train_mod.load_external(per_class=20)
    arms = {}
    for name, masks in (("cam", cam_masks), ("random", rand_masks)):
        print(f"[roar] arm {name}", flush=True)
        model = train_arm(paths, labels, masks, seed=SEED)
        arms[name] = {"internal": accuracy(model, val_frame), "external": accuracy(model, ext)}
        print(f"[roar] arm {name} done {arms[name]}", flush=True)

    summary = {"arms": arms, "n_train": N_TRAIN, "erase_fraction": KEEP_FRACTION,
               "epochs": EPOCHS, "fold": FOLD,
               "delta_cam_minus_random": arms["cam"]["internal"] - arms["random"]["internal"],
               "delta_external": arms["cam"]["external"] - arms["random"]["external"]}
    (OUT / "roar_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
