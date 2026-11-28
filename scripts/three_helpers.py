"""Shared model, dataset and attribution utilities used by the step-3 scripts."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from common import CLASSES, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, SEED, VAL_DIR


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
        logits[0, class_idx].backward(retain_graph=False)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = cam - cam.min()
        return cam / (cam.max() + 1e-8)


def load_external(per_class: int = 20, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for cls in CLASSES:
        files = sorted((VAL_DIR / cls).glob("*.tif"))
        if not files:
            files = sorted((VAL_DIR / cls).glob("*.tiff"))
        idx = rng.choice(len(files), size=min(per_class, len(files)), replace=False)
        for i in idx:
            rows.append({"path": str(files[i]), "label": CLASSES.index(cls), "class": cls})
    return pd.DataFrame(rows)
