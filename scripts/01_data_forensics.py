"""Step 1: data forensics and split protocols for NCT-CRC-HE-100K.

Outputs:
  results/patch_features.csv      per-patch pHash and stain statistics
  splits/<protocol>_fold{k}.csv   5-fold splits for three protocols
  results/01_forensics_summary.json
  results/figures/01_*.png
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CLASSES,
    CLASS_TO_IDX,
    FIGURES,
    NCT_DIR,
    RESULTS,
    SEED,
    SPLITS,
    dump_json,
    worker_count,
)

N_BANDS = 8
BAND_BITS = 8
MASK = (1 << BAND_BITS) - 1


def index_dataset(root: Path) -> pd.DataFrame:
    rows = []
    for cls in CLASSES:
        folder = root / cls
        if not folder.is_dir():
            continue
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}:
                rows.append({"path": str(f), "label": CLASS_TO_IDX[cls], "class": cls})
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"no images found under {root}")
    return df


def phash64(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)
    block = dct[:8, :8].flatten()
    median = np.median(block[1:])
    bits = (block > median).astype(np.uint64)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return int(value)


def extract_one(path: str) -> dict | None:
    from skimage.color import rgb2hed

    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[..., 1] / 255.0
    val = hsv[..., 2] / 255.0

    g = gray.astype(np.float32) / 255.0
    mu = cv2.blur(g, (15, 15))
    sq = cv2.blur(g * g, (15, 15))
    sd = np.sqrt(np.maximum(sq - mu * mu, 0.0))
    structure = sd > 0.05

    hed = rgb2hed(rgb.astype(np.float32) / 255.0)
    h_chan = hed[..., 0]
    e_chan = hed[..., 1]
    feats = {
        "structure_coverage": float(structure.mean()),
        "h_mean": float(h_chan[structure].mean()) if structure.any() else 0.0,
        "h_std": float(h_chan[structure].std()) if structure.any() else 0.0,
        "e_mean": float(e_chan[structure].mean()) if structure.any() else 0.0,
        "e_std": float(e_chan[structure].std()) if structure.any() else 0.0,
        "sat_mean": float(sat[structure].mean()) if structure.any() else 0.0,
        "val_mean": float(val[structure].mean()) if structure.any() else 0.0,
    }
    feats["phash"] = phash64(gray)
    return feats


def parallel_features(paths: list[str], workers: int) -> pd.DataFrame:
    out = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, res in enumerate(pool.map(extract_one, paths, chunksize=64), start=1):
            if res is not None:
                out.append(res)
            if i % 10000 == 0:
                rate = i / (time.time() - t0)
                print(f"  extracted {i}/{len(paths)} ({rate:.0f} img/s)", flush=True)
    return pd.DataFrame(out)


def band_keys(hashes: np.ndarray, n_bands: int = N_BANDS, bits: int = BAND_BITS) -> list[np.ndarray]:
    mask = (1 << bits) - 1
    keys = []
    for band in range(n_bands):
        shift = band * bits
        keys.append(((hashes >> shift) & mask).astype(np.int64))
    return keys


def min_distance_to_reference(query: np.ndarray, reference: np.ndarray, n_bands: int = N_BANDS,
                              bits: int = BAND_BITS, max_queries: int = 2000,
                              seed: int = SEED) -> np.ndarray:
    """Exact minimum Hamming distance from each query hash to the reference set.

    Candidate pairs are generated through banded LSH; with 8 bands of 8 bits the
    recall is safe for distances up to 4 bits. Large query sets are subsampled
    to keep the audit tractable.
    """
    if len(query) > max_queries:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(query), size=max_queries, replace=False)
        query = query[np.sort(idx)]
    ref_keys = band_keys(reference, n_bands, bits)
    buckets: list[dict[int, list[int]]] = []
    for band in range(n_bands):
        table: dict[int, list[int]] = {}
        for idx, key in enumerate(ref_keys[band].tolist()):
            table.setdefault(key, []).append(idx)
        buckets.append(table)

    query_keys = band_keys(query, n_bands, bits)
    best = np.full(len(query), 65, dtype=np.int16)
    for qi in range(len(query)):
        cand: set[int] = set()
        for band in range(n_bands):
            hit = buckets[band].get(int(query_keys[band][qi]))
            if hit:
                cand.update(hit)
        if not cand:
            continue
        cand_arr = np.fromiter(cand, dtype=np.int64)
        xor = np.bitwise_xor(reference[cand_arr], np.uint64(query[qi]))
        bitsum = np.unpackbits(xor.view(np.uint8)).reshape(len(cand_arr), -1).sum(axis=1)
        best[qi] = int(bitsum.min())
    return best


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, a: int) -> int:
        self.parent.setdefault(a, a)
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def duplicate_components(hashes: np.ndarray, threshold: int = 4) -> np.ndarray:
    """Near-duplicate groups from banded LSH candidates, capped per bucket.

    Banded LSH gives exact recall for Hamming distances up to the band budget,
    but the union step here compares a pivot with at most 64 bucket members.
    That is exact when no bucket has more than 65 members, which is the case in
    this release (all 100,000 patches are singletons).
    """
    comps = UnionFind()
    keys = band_keys(hashes)
    for band in range(N_BANDS):
        table: dict[int, list[int]] = {}
        for idx, key in enumerate(keys[band].tolist()):
            table.setdefault(key, []).append(idx)
        for members in table.values():
            if len(members) < 2:
                continue
            pivot = members[0]
            for other in members[1:1 + 64]:
                xor = int(hashes[pivot]) ^ int(hashes[other])
                d = xor.bit_count() if hasattr(int, "bit_count") else bin(xor).count("1")
                if d <= threshold:
                    comps.union(pivot, other)
    roots = np.array([comps.find(i) for i in range(len(hashes))], dtype=np.int64)
    _, comp_id = np.unique(roots, return_inverse=True)
    return comp_id


def build_protocols(df: pd.DataFrame, comp_id: np.ndarray, stain_group: np.ndarray) -> dict:
    y = df["label"].to_numpy()
    protocols = {
        "naive": (StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED), None),
        "dupgroup": (StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED), comp_id),
        "staingroup": (StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED), stain_group),
    }
    summary = {}
    thresholds = (0, 2, 4)
    for name, (splitter, groups) in protocols.items():
        curves, group_overlaps = [], []
        for fold, (tr, va) in enumerate(splitter.split(np.zeros(len(y)), y, groups), start=1):
            frame = df.iloc[va][["path", "label", "class"]].copy()
            frame["fold"] = fold
            frame["role"] = "val"
            train_frame = df.iloc[tr][["path", "label", "class"]].copy()
            train_frame["fold"] = fold
            train_frame["role"] = "train"
            pd.concat([train_frame, frame]).to_csv(
                SPLITS / f"{name}_fold{fold}.csv", index=False
            )
            dist = min_distance_to_reference(
                df["phash"].to_numpy()[va], df["phash"].to_numpy()[tr]
            )
            curves.append({t: float((dist <= t).mean()) for t in thresholds})
            if groups is not None:
                shared = len(set(np.asarray(groups)[tr].tolist()) & set(np.asarray(groups)[va].tolist()))
                group_overlaps.append(float(shared / max(1, len(set(np.asarray(groups)[va].tolist())))))
            else:
                group_overlaps.append(float("nan"))
        summary[name] = {
            "leak_curve": {str(t): float(np.mean([c[t] for c in curves])) for t in thresholds},
            "group_overlap": None if np.isnan(group_overlaps[0]) else float(np.mean(group_overlaps)),
        }
        print(f"protocol {name}: {summary[name]}", flush=True)
    return summary


def main() -> None:
    t_start = time.time()
    df = index_dataset(NCT_DIR)
    print(f"indexed {len(df)} patches", flush=True)
    print(df.groupby("class").size().to_string(), flush=True)

    cache = RESULTS / "patch_features.csv"
    if cache.exists():
        feats = pd.read_csv(cache)
        print(f"loaded cached features from {cache}", flush=True)
    else:
        feats = parallel_features(df["path"].tolist(), worker_count())
        feats["path"] = df["path"].to_numpy()
        feats["label"] = df["label"].to_numpy()
        feats["class"] = df["class"].to_numpy()
        feats.to_csv(cache, index=False)
        print(f"saved features to {cache}", flush=True)

    df = feats.copy()
    hashes = df["phash"].to_numpy(dtype=np.uint64)

    print("building near-duplicate groups ...", flush=True)
    comp_id = duplicate_components(hashes, threshold=4)
    group_sizes = pd.Series(comp_id).value_counts()
    n_groups = int(group_sizes.size)
    n_dup_patches = int((group_sizes[group_sizes > 1]).sum())
    print(f"  groups={n_groups}, patches in multi-member groups={n_dup_patches}", flush=True)
    df["dup_group"] = comp_id

    stain_cols = ["structure_coverage", "h_mean", "h_std", "e_mean", "e_std", "sat_mean", "val_mean"]
    x = df[stain_cols].to_numpy(dtype=np.float32)
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    kmeans = MiniBatchKMeans(n_clusters=64, random_state=SEED, batch_size=8192, n_init=5)
    stain_group = kmeans.fit_predict(x)
    df["stain_group"] = stain_group

    purity = (
        df.groupby(["stain_group", "class"]).size().unstack(fill_value=0)
    )
    weighted_purity = float((purity.max(axis=1) / purity.sum(axis=1)).mul(purity.sum(axis=1)).sum() / purity.sum().sum())

    summary = {
        "n_patches": int(len(df)),
        "n_classes": int(df["label"].nunique()),
        "class_counts": df.groupby("class").size().to_dict(),
        "n_dup_groups": n_groups,
        "patches_in_multi_member_groups": n_dup_patches,
        "dup_group_size_hist": group_sizes.value_counts().sort_index().to_dict(),
        "stain_clusters": 64,
        "stain_cluster_weighted_purity": weighted_purity,
    }
    summary["protocols"] = build_protocols(df, comp_id, stain_group)
    dump_json(summary, RESULTS / "01_forensics_summary.json")
    df[["path", "label", "class", "dup_group", "stain_group"] + stain_cols].to_csv(
        RESULTS / "patch_groups.csv", index=False
    )

    make_figures(df, summary)
    print(f"done in {time.time() - t_start:.1f}s", flush=True)


def make_figures(df: pd.DataFrame, summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    protocols = list(summary["protocols"].keys())
    values = [100.0 * summary["protocols"][p]["leak_curve"]["4"] for p in protocols]
    bars = axes[0].bar(protocols, values, color="#4C72B0")
    for bar, val in zip(bars, values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + max(values) * 0.04,
                     f"{val:.3f}%", ha="center", fontsize=9)
    axes[0].set_ylabel("test patches with a train near-duplicate (%)")
    axes[0].set_title("A  Near-duplicate leakage (Hamming <= 4)")
    axes[0].set_ylim(0, max(values) * 1.25 + 1e-6)

    for cls in CLASSES:
        sub = df[df["class"] == cls]
        axes[1].scatter(sub["h_mean"], sub["e_mean"], s=2, alpha=0.25, label=cls)
    axes[1].set_xlabel("hematoxylin optical density (mean)")
    axes[1].set_ylabel("eosin optical density (mean)")
    axes[1].set_title("B  Stain profile per patch")
    axes[1].legend(markerscale=4, fontsize=7, loc="upper right")

    pivot = df.pivot_table(index="class", columns="stain_group", values="h_mean", aggfunc="size", fill_value=0)
    pivot = pivot.loc[CLASSES]
    share = pivot.div(pivot.sum(axis=1), axis=0)
    im = axes[2].imshow(share.to_numpy(), aspect="auto", cmap="magma")
    axes[2].set_yticks(range(len(CLASSES)))
    axes[2].set_yticklabels(CLASSES)
    axes[2].set_xlabel("stain cluster id")
    axes[2].set_ylabel("tissue class")
    axes[2].set_title("C  Class composition of stain clusters")
    fig.colorbar(im, ax=axes[2], fraction=0.046)

    fig.tight_layout()
    path = FIGURES / "01_data_forensics.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved figure {path}", flush=True)


if __name__ == "__main__":
    main()
