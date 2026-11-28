"""Temperature scaling for every fold model and corrected ECE.

Label smoothing during training caps the predicted confidence near 0.95, which
gives a floor of roughly 0.047 to the raw ECE even when the model is almost
always correct. The fix is a single scalar temperature fitted on the held-out
in-domain split by minimising the negative log likelihood, then applied to both
cohorts before the ECE is recomputed.

Cached logits are written so later analyses do not need to re-run inference.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import CLASSES, RESULTS, SPLITS, VAL_DIR
from three_helpers import PatchDataset, build_model, load_external, to_tensor

FOLDS = (1, 2, 3, 4, 5)
PROTOCOLS = ("naive", "staingroup")
LOGIT_DIR = RESULTS / "logits"


def load_weights(path, device):
    model = build_model(len(CLASSES))
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model


@torch.no_grad()
def collect_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    logits, targets = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits.append(model(x).float().cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(logits), np.concatenate(targets)


def ece(prob: np.ndarray, target: np.ndarray, bins: int = 15) -> float:
    pred = prob.argmax(1)
    conf = prob.max(1)
    correct = (pred == target).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        total += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(total)


def fit_temperature(logits: np.ndarray, target: np.ndarray) -> float:
    z = torch.from_numpy(logits.astype(np.float64))
    y = torch.from_numpy(target.astype(np.int64))
    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=60)

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(z / torch.exp(log_t), y)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_t).item())


def softmax(z: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    s = z / temperature
    s = s - s.max(1, keepdims=True)
    exp = np.exp(s)
    return exp / exp.sum(1, keepdims=True)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGIT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for protocol in PROTOCOLS:
        for fold in FOLDS:
            cache = LOGIT_DIR / f"{protocol}_fold{fold}.npz"
            if cache.exists():
                data = np.load(cache)
                z_in, y_in, z_ext, y_ext = data["z_in"], data["y_in"], data["z_ext"], data["y_ext"]
            else:
                model = load_weights(RESULTS / f"03_{protocol}_fold{fold}.pt", device)
                split = pd.read_csv(SPLITS / f"{protocol}_fold{fold}.csv")
                val = split[split["role"] == "val"].reset_index(drop=True)
                loader = DataLoader(PatchDataset(val, train=False), batch_size=512,
                                    shuffle=False, num_workers=8, pin_memory=True)
                z_in, y_in = collect_logits(model, loader, device)
                ext = load_external(per_class=20)
                loader = DataLoader(PatchDataset(ext, train=False), batch_size=256,
                                    shuffle=False, num_workers=8, pin_memory=True)
                z_ext, y_ext = collect_logits(model, loader, device)
                np.savez(cache, z_in=z_in, y_in=y_in, z_ext=z_ext, y_ext=y_ext)

            temperature = fit_temperature(z_in, y_in)
            row = {"protocol": protocol, "fold": fold, "temperature": temperature}
            for name, z, y in (("in", z_in, y_in), ("ext", z_ext, y_ext)):
                raw = softmax(z, 1.0)
                cal = softmax(z, temperature)
                row[f"ece_{name}_raw"] = ece(raw, y)
                row[f"ece_{name}_cal"] = ece(cal, y)
                row[f"acc_{name}"] = float((raw.argmax(1) == y).mean())
                row[f"conf_{name}_raw"] = float(raw.max(1).mean())
                row[f"conf_{name}_cal"] = float(cal.max(1).mean())
                row[f"nll_{name}_raw"] = float(-np.log(np.clip(raw[np.arange(len(y)), y], 1e-12, None)).mean())
                row[f"nll_{name}_cal"] = float(-np.log(np.clip(cal[np.arange(len(y)), y], 1e-12, None)).mean())
            rows.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "03h_calibration.csv", index=False)
    summary = {}
    for protocol, sub in frame.groupby("protocol"):
        summary[protocol] = {
            key: {"mean": float(sub[key].mean()), "sd": float(sub[key].std(ddof=1))}
            for key in frame.columns if key not in ("protocol", "fold")
        }
    (RESULTS / "03h_calibration.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(frame.groupby("protocol")[["temperature", "ece_in_raw", "ece_in_cal", "ece_ext_raw", "ece_ext_cal"]].mean())


if __name__ == "__main__":
    main()
