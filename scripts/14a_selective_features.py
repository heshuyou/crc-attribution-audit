"""Step 14a: extract logits and penultimate features for selective prediction.

For every checkpoint (5 folds x 2 protocols) the held-out in-domain split and the
whole CRC-VAL cohort are passed once through the network. Logits and the 2048-d
average-pooled features are stored so that abstention scores can be computed
afterwards without touching the GPU again.

Outputs: results/selective/feat_<protocol>_fold<k>.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES, IMAGE_SIZE, RESULTS, VAL_DIR  # noqa: E402
from three_helpers import build_model, to_tensor  # noqa: E402

from common import ROOT  # noqa: E402
OUT = RESULTS / "selective"
BATCH = 128


class EvalSet(Dataset):
    def __init__(self, paths: list[str]) -> None:
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = cv2.imread(self.paths[idx], cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        return to_tensor(img)


def external_frame() -> pd.DataFrame:
    rows = []
    for cls in CLASSES:
        for path in sorted((VAL_DIR / cls).glob("*.tif")):
            rows.append({"path": str(path), "label": CLASSES.index(cls), "class": cls})
    return pd.DataFrame(rows)


def load_val(protocol: str, fold: int) -> pd.DataFrame:
    split = pd.read_csv(ROOT / "splits" / f"{protocol}_fold{fold}.csv")
    return split[split["role"] == "val"].reset_index(drop=True)


@torch.no_grad()
def extract(model, paths, device):
    loader = DataLoader(EvalSet(paths), batch_size=BATCH, shuffle=False, num_workers=8)
    feats, logits, feats_all = [], [], []
    pool_out = {}

    def hook(_module, _inp, out):
        pool_out["f"] = out.flatten(1)

    handle = model.avgpool.register_forward_hook(hook)
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        logits.append(model(batch).float().cpu().numpy())
        feats_all.append(pool_out["f"].float().cpu().numpy())
    handle.remove()
    return np.concatenate(logits).astype(np.float16), np.concatenate(feats_all).astype(np.float16)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ext = external_frame()
    ext.to_csv(OUT / "external_manifest.csv", index=False)
    print(f"external cohort {len(ext)} patches", flush=True)

    for protocol in ("naive", "staingroup"):
        for fold in range(1, 6):
            target = OUT / f"feat_{protocol}_fold{fold}.npz"
            if target.exists():
                print(f"  [skip] {target.name}", flush=True)
                continue
            val = load_val(protocol, fold)
            state = torch.load(RESULTS / f"03_{protocol}_fold{fold}.pt", map_location="cpu")
            model = build_model(len(CLASSES))
            model.load_state_dict(state["model"])
            model.to(device).eval()

            z_in, f_in = extract(model, val["path"].tolist(), device)
            z_ext, f_ext = extract(model, ext["path"].tolist(), device)
            np.savez_compressed(target, z_in=z_in, f_in=f_in,
                                y_in=val["label"].to_numpy(dtype=np.int64),
                                z_ext=z_ext, f_ext=f_ext,
                                y_ext=ext["label"].to_numpy(dtype=np.int64))
            print(f"  [{protocol} fold{fold}] in {z_in.shape} ext {z_ext.shape}", flush=True)


if __name__ == "__main__":
    main()
