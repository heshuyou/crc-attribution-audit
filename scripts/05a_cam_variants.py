"""Ablation: is the weak faithfulness due to the CAM recipe or the layer?

Four attribution variants are compared on the same patches with the same
block-deletion protocol:

  * Grad-CAM on layer4 (the configuration used everywhere else),
  * Grad-CAM on layer3, which doubles the spatial resolution,
  * Grad-CAM++ on layer4, a smoother weighting scheme,
  * XGrad-CAM on layer4, which replaces average gradients by a ratio of
    activation-weighted gradients.

If every variant still loses to random block deletion, the failure is structural
rather than a recipe problem. If a higher-resolution variant wins, the claim
has to be restated as a resolution effect.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd
import torch

from common import CLASSES, IMAGE_SIZE, RESULTS, SPLITS
from three_helpers import build_model, load_external, to_tensor

BLOCK = 16
GRID = IMAGE_SIZE // BLOCK
STEPS = 20
PER_CLASS = 4
MEAN_RGB = np.array([150, 140, 160], dtype=np.uint8)


class CamVariant:
    def __init__(self, model, layer, mode: str) -> None:
        self.model = model
        self.mode = mode
        self.activations = None
        self.gradients = None
        layer.register_forward_hook(self._forward_hook)
        layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inputs, output) -> None:
        self.activations = output

    def _backward_hook(self, module, grad_in, grad_out) -> None:
        self.gradients = grad_out[0]

    def __call__(self, x: torch.Tensor) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        pred = int(logits.argmax(1))
        logits[0, pred].backward(retain_graph=False)
        act = self.activations
        grad = self.gradients
        if self.mode == "gradcam":
            weights = grad.mean(dim=(2, 3), keepdim=True)
        elif self.mode == "gradcampp":
            g2 = grad ** 2
            g3 = grad ** 3
            denom = 2 * g2 + (act * g3).sum(dim=(2, 3), keepdim=True) + 1e-8
            alpha = g2 / denom
            weights = (alpha * torch.relu(grad)).sum(dim=(2, 3), keepdim=True)
        elif self.mode == "xgradcam":
            weights = (act * grad).sum(dim=(2, 3), keepdim=True) / (act.sum(dim=(2, 3), keepdim=True) + 1e-8)
        else:
            raise ValueError(self.mode)
        cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = cam - cam.min()
        return cam / (cam.max() + 1e-8)


def load_weights(path, device):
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


def block_scores(sal: np.ndarray) -> np.ndarray:
    return sal.reshape(GRID, BLOCK, GRID, BLOCK).mean(axis=(1, 3)).ravel()


def deletion_auc(model, img, order, cls, device) -> float:
    with torch.no_grad():
        base = float(torch.softmax(model(to_tensor(img).unsqueeze(0).to(device)), 1)[0, cls].item())
    total = GRID * GRID
    values = []
    for s in range(STEPS + 1):
        n = int(round(total * s / STEPS))
        pert = img.copy()
        if n:
            for idx in order[total - n:]:
                r, c = divmod(int(idx), GRID)
                pert[r * BLOCK:(r + 1) * BLOCK, c * BLOCK:(c + 1) * BLOCK] = MEAN_RGB
        with torch.no_grad():
            p = float(torch.softmax(model(to_tensor(pert).unsqueeze(0).to(device)), 1)[0, cls].item())
        values.append(p / max(base, 1e-6))
    return float(np.trapz(np.array(values), dx=1.0 / STEPS))


def cohorts(protocol: str) -> dict[str, pd.DataFrame]:
    split = pd.read_csv(SPLITS / f"{protocol}_fold1.csv")
    val = split[split["role"] == "val"]
    rows = [val[val["class"] == cls].sample(PER_CLASS, random_state=11)
            for cls in CLASSES if cls != "BACK"]
    external = load_external(PER_CLASS)
    external = external[external["class"] != "BACK"].reset_index(drop=True)
    return {"internal": pd.concat(rows).reset_index(drop=True), "external": external}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variants = [("gradcam", "layer4", "Grad-CAM L4"), ("gradcam", "layer3", "Grad-CAM L3"),
                ("gradcampp", "layer4", "Grad-CAM++ L4"), ("xgradcam", "layer4", "XGrad-CAM L4")]
    rows = []
    for protocol in ("naive", "staingroup"):
        model = load_weights(RESULTS / f"03_{protocol}_fold1.pt", device)
        for cohort_name, frame in cohorts(protocol).items():
            rng = np.random.default_rng(5)
            for mode, layer_name, label in variants:
                layer = model.layer4 if layer_name == "layer4" else model.layer3
                cam_fn = CamVariant(model, layer, mode)
                aucs, rands = [], []
                for rec in frame.to_dict("records"):
                    img = read_image(rec["path"])
                    x = to_tensor(img).unsqueeze(0).to(device)
                    x.requires_grad_(True)
                    cam = cam_fn(x)
                    with torch.no_grad():
                        prob = torch.softmax(model(x), 1)[0].cpu().numpy()
                    cls = int(prob.argmax())
                    scores = block_scores(cam)
                    aucs.append(deletion_auc(model, img, np.argsort(-scores), cls, device))
                    rands.append(deletion_auc(model, img,
                                              np.argsort(-rng.random(GRID * GRID).astype(np.float32)), cls, device))
                rows.append({"protocol": protocol, "cohort": cohort_name, "variant": label,
                             "auc": float(np.mean(aucs)), "auc_random": float(np.mean(rands)),
                             "n": len(aucs)})
                print(f"{protocol:11s} {cohort_name:8s} {label:15s} auc={rows[-1]['auc']:.3f} "
                      f"rand={rows[-1]['auc_random']:.3f}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "05a_cam_variants.csv", index=False)
    (RESULTS / "05a_cam_variants.json").write_text(json.dumps(frame.to_dict("records"), indent=1), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, cohort_name in zip(axes, ("internal", "external")):
        sub = frame[frame["cohort"] == cohort_name]
        labels = [f"{r.variant}\n({r.protocol})" for r in sub.itertuples()]
        x = np.arange(len(sub))
        ax.bar(x - 0.2, sub["auc"], 0.4, label="attribution", color="#4C72B0")
        ax.bar(x + 0.2, sub["auc_random"], 0.4, label="random", color="#8C8C8C")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, fontsize=7, ha="right")
        ax.set_ylabel("deletion AUC (lower = more faithful)")
        ax.set_title(f"{cohort_name} cohort", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Attribution variants vs matched random deletion", fontsize=11)
    fig.tight_layout()
    path = RESULTS / "figures" / "05a_cam_variants.png"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print("saved", path)


if __name__ == "__main__":
    main()
