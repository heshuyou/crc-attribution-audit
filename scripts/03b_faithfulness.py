"""Step 3b: explanation faithfulness on the internal hold-out and the external cohort.

Loads the checkpoints produced by 03_train_and_explain.py, recomputes Grad-CAM
for matched sample sizes on both cohorts, and scores deletion-based faithfulness
against a random attribution baseline. The contrast between the two cohorts is
the core measurement of the study.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, FIGURES, IMAGE_SIZE, RESULTS, SEED, SPLITS, dump_json  # noqa: E402
from three_helpers import GradCAM, build_model, load_external, to_tensor  # noqa: E402

MEAN_RGB = np.array([0.485, 0.456, 0.406], dtype=np.float32) * 255.0
STEPS = 20
PER_CLASS = 12


def internal_sample(fold: int = 1) -> pd.DataFrame:
    frame = pd.read_csv(SPLITS / f"naive_fold{fold}.csv")
    frame = frame[frame["role"] == "val"]
    rows = []
    for cls in CLASSES:
        sub = frame[frame["class"] == cls]
        rows.append(sub.sample(min(len(sub), PER_CLASS), random_state=SEED))
    return pd.concat(rows).reset_index(drop=True)


def deletion_curves(model, cam: np.ndarray, rgb: np.ndarray, pred: int, device) -> dict:
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=12)
    with torch.no_grad():
        base = torch.softmax(model(to_tensor(rgb).unsqueeze(0).to(device)), dim=1)[0, pred].item()

    rng = np.random.default_rng(SEED)
    random_map = rng.random(cam.shape).astype(np.float32)
    curves = {}
    for strategy in ("mean", "blur", "random"):
        sal = random_map if strategy == "random" else cam
        values = []
        for s in range(STEPS + 1):
            frac = s / STEPS
            if frac == 0:
                perturbed = rgb
            else:
                thr = np.quantile(sal, 1.0 - frac)
                mask = sal >= thr
                perturbed = rgb.copy()
                if strategy == "mean":
                    perturbed[mask] = MEAN_RGB.astype(np.uint8)
                else:
                    perturbed[mask] = blurred[mask]
            with torch.no_grad():
                p = torch.softmax(model(to_tensor(perturbed).unsqueeze(0).to(device)), dim=1)[0, pred].item()
            values.append(p / max(base, 1e-6))
        curves[strategy] = values
    return curves


def evaluate_cohort(model, cam_fn, frame: pd.DataFrame, device) -> tuple[dict, list[dict], list[tuple]]:
    aucs, correct, traces, examples = [], [], [], []
    for rec in frame.to_dict("records"):
        img = cv2.cvtColor(cv2.imread(rec["path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if img.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        x = to_tensor(img).unsqueeze(0).to(device)
        x.requires_grad_(True)
        cam = cam_fn(x)
        with torch.no_grad():
            prob = torch.softmax(model(x), dim=1)[0].cpu().numpy()
        pred = int(prob.argmax())
        curves = deletion_curves(model, cam, img, pred, device)
        aucs.append({k: float(np.trapz(np.array(v), dx=1.0 / STEPS)) for k, v in curves.items()})
        correct.append(int(pred == rec["label"]))
        traces.append({"class": rec["class"], **curves})
        if len(examples) < 9 and rec["class"] in {"TUM", "LYM", "STR", "MUC", "MUS", "NORM", "DEB", "ADI", "BACK"}:
            if rec["class"] not in {e[0] for e in examples}:
                examples.append((rec["class"], pred, img, cam))
    metrics = {
        "deletion_mean": float(np.mean([a["mean"] for a in aucs])),
        "deletion_blur": float(np.mean([a["blur"] for a in aucs])),
        "deletion_random": float(np.mean([a["random"] for a in aucs])),
        "accuracy": float(np.mean(correct)),
        "n": len(aucs),
    }
    return metrics, traces, examples


def main() -> None:
    device = torch.device("cuda")
    internal = internal_sample()
    external = load_external(per_class=PER_CLASS)
    out: dict = {}
    all_traces: list[dict] = []

    for protocol in ("naive", "staingroup"):
        ckpt = RESULTS / f"03_{protocol}_fold1.pt"
        if not ckpt.exists():
            print(f"missing checkpoint {ckpt}", flush=True)
            continue
        model = build_model().to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
        model.eval()
        cam_fn = GradCAM(model, model.layer4[2].conv3)

        internal_metrics, internal_traces, _ = evaluate_cohort(model, cam_fn, internal, device)
        external_metrics, external_traces, examples = evaluate_cohort(model, cam_fn, external, device)
        out[protocol] = {"internal": internal_metrics, "external": external_metrics}
        for tr in internal_traces:
            all_traces.append({"protocol": protocol, "cohort": "internal", **tr})
        for tr in external_traces:
            all_traces.append({"protocol": protocol, "cohort": "external", **tr})
        print(protocol, out[protocol], flush=True)
        if protocol == "naive":
            plot_examples(examples)

    dump_json(out, RESULTS / "03b_faithfulness.json")
    plot_curves(all_traces, out)


def plot_curves(all_traces: list[dict], out: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.linspace(0, 1, STEPS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    colors = {"mean": "#4C72B0", "blur": "#DD8452", "random": "#8C8C8C"}
    for ax, cohort in zip(axes, ("internal", "external")):
        subset = [t for t in all_traces if t["cohort"] == cohort]
        for key in ("mean", "blur", "random"):
            vals = np.array([[float(v) for v in t[key]] for t in subset])
            ax.plot(x, vals.mean(0), label=key, color=colors[key], lw=2)
            ax.fill_between(x, vals.mean(0) - vals.std(0), vals.mean(0) + vals.std(0),
                            color=colors[key], alpha=0.12)
        ax.set_title(f"{cohort} cohort (n={len(subset)})", fontsize=10)
        ax.set_xlabel("fraction of pixels deleted")
        ax.legend(fontsize=8)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("relative probability of predicted class")
    fig.tight_layout()
    path = FIGURES / "03b_deletion_curves.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"saved figure {path}", flush=True)


def plot_examples(examples: list[tuple]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(examples)
    fig, axes = plt.subplots(3, n, figsize=(1.55 * n, 5.0))
    for i, (cls, pred, img, cam) in enumerate(examples):
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        mix = (0.55 * img + 0.45 * heat).astype(np.uint8)
        axes[0, i].imshow(img)
        axes[1, i].imshow(mix)
        axes[2, i].imshow(heat)
        axes[0, i].set_title(f"true {cls}", fontsize=7)
        axes[1, i].set_title(f"pred {CLASSES[pred]}", fontsize=7)
        for j in range(3):
            axes[j, i].set_xticks([])
            axes[j, i].set_yticks([])
    fig.tight_layout()
    path = FIGURES / "03c_gradcam_examples.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved figure {path}", flush=True)


if __name__ == "__main__":
    main()
