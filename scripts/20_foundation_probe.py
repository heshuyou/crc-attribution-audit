"""Step 20: does the family level result survive a pathology foundation encoder?

The audit so far conditions on a fully fine tuned classifier. A reviewer's
natural objection is that a pathology specific encoder might change the
picture. This step freezes a pathology pretrained ViT-L, trains a linear probe
on fold 1, and repeats the polarity gap measurement with integrated gradients,
which is the only family that stays numerically well defined on a ViT.

Encoder resolution order: a local UNI checkpoint if present, otherwise
Phikon-v2 through the mirror endpoint, otherwise fail loudly. The chosen
encoder is written into the summary so the text cannot claim the wrong one.

Outputs: results/foundation_probe/{scores.csv,summary.json,features.npz}
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASSES  # noqa: E402
from three_helpers import to_tensor  # noqa: E402
import xai_curves as xc  # noqa: E402
from importlib import import_module  # noqa: E402

fam = import_module("15a_families")

from common import ROOT  # noqa: E402
OUT = ROOT / "results" / "foundation_probe"
UNI_LOCAL = ROOT / "models" / "UNI" / "pytorch_model.bin"
FOLD = 1
BATCH = 64


PHIKON_GLOB = "models/hf/models--owkin--phikon-v2/snapshots/*/model.safetensors"


def build_phikon_local(device) -> nn.Module:
    """Load Phikon-v2 (a DINOv2 ViT-L/16) from a local safetensors file.

    The published checkpoint follows the HuggingFace ViT naming with an extra
    layer scale on each block, so keys are remapped onto timm's vit_large.
    """
    import glob

    import timm
    from safetensors.torch import load_file

    path = glob.glob(str(ROOT / PHIKON_GLOB))[0]
    sd = load_file(path)
    model = timm.create_model("vit_large_patch16_224", pretrained=False,
                              num_classes=0, init_values=1e-5)
    out = {}
    out["cls_token"] = sd["embeddings.cls_token"]
    out["pos_embed"] = sd["embeddings.position_embeddings"]
    out["patch_embed.proj.weight"] = sd["embeddings.patch_embeddings.projection.weight"]
    out["patch_embed.proj.bias"] = sd["embeddings.patch_embeddings.projection.bias"]
    for i in range(len(model.blocks)):
        src = f"encoder.layer.{i}."
        dst = f"blocks.{i}."
        q = sd[src + "attention.attention.query.weight"]
        k = sd[src + "attention.attention.key.weight"]
        v = sd[src + "attention.attention.value.weight"]
        out[dst + "attn.qkv.weight"] = torch.cat([q, k, v], dim=0)
        qb = sd[src + "attention.attention.query.bias"]
        kb = sd[src + "attention.attention.key.bias"]
        vb = sd[src + "attention.attention.value.bias"]
        out[dst + "attn.qkv.bias"] = torch.cat([qb, kb, vb], dim=0)
        out[dst + "attn.proj.weight"] = sd[src + "attention.output.dense.weight"]
        out[dst + "attn.proj.bias"] = sd[src + "attention.output.dense.bias"]
        out[dst + "norm1.weight"] = sd[src + "norm1.weight"]
        out[dst + "norm1.bias"] = sd[src + "norm1.bias"]
        out[dst + "norm2.weight"] = sd[src + "norm2.weight"]
        out[dst + "norm2.bias"] = sd[src + "norm2.bias"]
        out[dst + "mlp.fc1.weight"] = sd[src + "mlp.fc1.weight"]
        out[dst + "mlp.fc1.bias"] = sd[src + "mlp.fc1.bias"]
        out[dst + "mlp.fc2.weight"] = sd[src + "mlp.fc2.weight"]
        out[dst + "mlp.fc2.bias"] = sd[src + "mlp.fc2.bias"]
        g1 = sd[src + "layer_scale1.lambda1"].reshape(-1)
        g2 = sd[src + "layer_scale2.lambda1"].reshape(-1)
        if g1.numel() == 1:
            g1 = g1.expand(model.blocks[i].ls1.gamma.shape)
        if g2.numel() == 1:
            g2 = g2.expand(model.blocks[i].ls2.gamma.shape)
        out[dst + "ls1.gamma"] = g1
        out[dst + "ls2.gamma"] = g2
    out["norm.weight"] = sd["layernorm.weight"]
    out["norm.bias"] = sd["layernorm.bias"]
    missing, unexpected = model.load_state_dict(out, strict=False)
    keep_missing = [k for k in missing if "head" not in k and "pre_logits" not in k]
    print(f"phikon load: missing {keep_missing[:6]} unexpected {list(unexpected)[:6]}", flush=True)
    return model


def build_encoder() -> tuple[nn.Module, str, tuple, tuple]:
    if UNI_LOCAL.exists():
        import timm

        model = timm.create_model("vit_large_patch16_224", pretrained=False,
                                  num_classes=0, init_values=1e-5, dynamic_img_size=True)
        state = torch.load(UNI_LOCAL, map_location="cpu")
        state = state.get("model", state) if isinstance(state, dict) else state
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"UNI loaded, missing {len(missing)} unexpected {len(unexpected)}", flush=True)
        return model, "UNI ViT-L/16", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    model = build_phikon_local(None)
    return model, "Phikon-v2 ViT-L/16 (DINOv2)", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class TileSet(Dataset):
    def __init__(self, paths, mean, std):
        self.paths = list(paths)
        self.tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.tf(im.convert("RGB")), i


def extract(paths, encoder, mean, std, device) -> np.ndarray:
    ds = TileSet(paths, mean, std)
    loader = DataLoader(ds, batch_size=BATCH, num_workers=8, shuffle=False)
    feats = None
    done = 0
    t0 = time.time()
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            f = encoder(x).float().cpu().numpy()
            feats = f if feats is None else np.concatenate([feats, f], 0)
            done += len(x)
            if done % 8000 < BATCH:
                print(f"    features {done}/{len(paths)} {time.time()-t0:.0f}s", flush=True)
    return feats


class ProbeClassifier(nn.Module):
    def __init__(self, encoder: nn.Module, head: nn.Linear):
        super().__init__()
        self.encoder = encoder
        self.head = head
        for p in self.encoder.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.head(self.encoder(x))


def tcga_frame() -> pd.DataFrame:
    manifest = pd.read_csv(ROOT / "TCGA-CRC" / "tiles_manifest.csv")
    rng = np.random.default_rng(42)
    picks = []
    for slide, part in manifest.groupby("slide"):
        idx = rng.choice(len(part), size=min(12, len(part)), replace=False)
        picks.append(part.iloc[idx])
    frame = pd.concat(picks).reset_index(drop=True)
    return frame.assign(label=-1, **{"class": "NA"})[["path", "label", "class", "slide"]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    encoder, name, mean, std = build_encoder()
    encoder.to(device).eval()
    print(f"encoder: {name}", flush=True)

    split = pd.read_csv(ROOT / "splits" / f"naive_fold{FOLD}.csv")
    train = split[split["role"] == "train"].reset_index(drop=True)
    slug = "".join(ch if ch.isalnum() else "_" for ch in name).strip("_").lower()
    cache = OUT / f"features_{slug}.npz"
    legacy = OUT / "features.npz"
    if legacy.exists() and not cache.exists() and slug.startswith("phikon"):
        legacy.rename(cache)
    if cache.exists():
        data = np.load(cache, allow_pickle=True)
        feats, labels = data["feats"], data["labels"]
    else:
        feats = extract(train["path"].tolist(), encoder, mean, std, device)
        labels = train["class"].map(CLASSES.index).to_numpy()
        np.savez_compressed(cache, feats=feats, labels=labels)
    print(f"features {feats.shape}", flush=True)

    probe = LogisticRegression(max_iter=3000, C=1.0, n_jobs=-1)
    probe.fit(feats, labels)
    head = nn.Linear(feats.shape[1], len(CLASSES))
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(probe.coef_).float())
        head.bias.copy_(torch.from_numpy(probe.intercept_).float())
    model = ProbeClassifier(encoder, head).to(device).eval()

    frames = [("internal", fam.sample_internal(FOLD), True),
              ("external", fam.sample_external(), True),
              ("tcga", tcga_frame(), False)]
    rows = []
    for cohort, frame, labelled in frames:
        raws = [xc.read_image(p) for p in frame["path"]]
        probs = []
        with torch.no_grad():
            for start in range(0, len(raws), 16):
                batch = torch.stack([to_tensor(im) for im in raws[start:start + 16]]).to(device)
                probs.append(torch.softmax(model(batch), 1).cpu().numpy())
        probs = np.concatenate(probs)
        preds = probs.argmax(1)
        for i, rec in enumerate(frame.to_dict("records")):
            pred = int(preds[i])
            sal = fam.integrated_gradients(model, raws[i], pred, device)
            scores = xc.block_scores(sal)
            d_fwd = fam.deletion(model, raws[i], np.argsort(-scores), pred, device)
            d_inv = fam.deletion(model, raws[i], np.argsort(scores), pred, device)
            rows.append({"cohort": cohort, "slide": rec.get("slide", ""),
                         "label": rec["label"], "pred": CLASSES[pred],
                         "correct": int(1 if (labelled and pred == int(rec["label"])) else 0),
                         "prob": float(probs[i, pred]),
                         "del_fwd": d_fwd, "del_inv": d_inv, "p": d_fwd - d_inv})
        print(f"  [{cohort}] {len(frame)} patches done", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "scores.csv", index=False)

    table = pd.DataFrame(rows)
    rng = np.random.default_rng(11)
    summary = {"encoder": name, "fold": FOLD, "family": "integrated_gradients",
               "probe": {"internal_val_acc": None, "external_acc": None}}
    for cohort in ("internal", "external", "tcga"):
        sub = table[table.cohort == cohort]
        acc = float(sub["correct"].mean()) if cohort != "tcga" else None
        summary[cohort] = {"n": int(len(sub)), "p": float(sub["p"].mean()),
                           "del_fwd": float(sub["del_fwd"].mean()),
                           "del_inv": float(sub["del_inv"].mean()),
                           "prob": float(sub["prob"].mean()), "acc": acc}
        if cohort == "internal":
            summary["probe"]["internal_val_acc"] = acc
        elif cohort == "external":
            summary["probe"]["external_acc"] = acc

    ints = table.loc[table.cohort == "internal", "p"].to_numpy()
    exts = table.loc[table.cohort == "external", "p"].to_numpy()
    boots = np.array([rng.choice(exts, len(exts)).mean() - rng.choice(ints, len(ints)).mean()
                      for _ in range(2000)])
    summary["contrast_ext_minus_int"] = {"value": float(exts.mean() - ints.mean()),
                                         "ci_low": float(np.percentile(boots, 2.5)),
                                         "ci_high": float(np.percentile(boots, 97.5))}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
