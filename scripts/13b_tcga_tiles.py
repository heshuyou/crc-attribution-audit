"""Step 13b: sample tissue tiles from the TCGA slides at 0.5 um/pixel.

TCGA SVS pyramids here jump 1 -> 4 -> 16, so no level sits near 0.5 um/pixel.
Tiles are therefore read at level 0 at a wider crop and downsampled to 224 px,
which lands at roughly 0.47 um/pixel, close to the NCT resolution.

Outputs: TCGA-CRC/tiles/<case>/<case>_<i>.png, TCGA-CRC/tiles_manifest.csv
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.color import rgb2hed
from skimage.filters import threshold_otsu
from tiffslide import TiffSlide

from common import ROOT  # noqa: E402
TCGA = ROOT / "TCGA-CRC"
SLIDES = TCGA / "slides"
TILES = TCGA / "tiles"
TILE = 224
TARGET_MPP = 0.5
PER_SLIDE = 70
SEED = 42
FIELD_UM = TILE * TARGET_MPP


def tissue_mask(slide: TiffSlide) -> tuple[np.ndarray, float, float]:
    thumb = slide.get_thumbnail((1600, 1600))
    rgb = np.asarray(thumb.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    try:
        thr = threshold_otsu(gray)
    except ValueError:
        thr = 220
    tissue = (gray < thr).astype(np.uint8)
    tissue = cv2.morphologyEx(tissue, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    tissue = cv2.morphologyEx(tissue, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return tissue, rgb.shape[1] / slide.dimensions[0], rgb.shape[0] / slide.dimensions[1]


def main() -> None:
    TILES.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(TCGA / "manifest.csv")
    rows = []
    for _, rec in manifest.iterrows():
        path = SLIDES / (rec["file_name"].split(".")[0] + ".svs")
        if not path.exists() or path.stat().st_size < 0.9 * rec["size_gb"] * 1e9:
            print(f"  [skip] {path.name} not complete", flush=True)
            continue
        try:
            slide = TiffSlide(str(path))
            mpp0 = float(slide.properties.get("tiffslide.mpp-x",
                                              slide.properties.get("openslide.mpp-x", 1.0)))
        except Exception as exc:  # noqa: BLE001
            print(f"  [fail] {path.name}: {type(exc).__name__} {str(exc)[:120]}", flush=True)
            continue
        mask, sx, sy = tissue_mask(slide)
        thumb_mpp = mpp0 * slide.dimensions[0] / mask.shape[1]
        tile_thumb = max(int(FIELD_UM / thumb_mpp), 4)
        side_px = int(round(TILE * TARGET_MPP / mpp0))
        h, w = mask.shape
        candidates = []
        for y in range(0, h - tile_thumb, tile_thumb):
            for x in range(0, w - tile_thumb, tile_thumb):
                if mask[y:y + tile_thumb, x:x + tile_thumb].mean() >= 0.7:
                    candidates.append((x, y))
        rng = np.random.default_rng(
            SEED + int.from_bytes(hashlib.sha1(rec["case"].encode("utf-8")).digest()[:4], "big") % 1000
        )
        if len(candidates) > PER_SLIDE:
            idx = rng.choice(len(candidates), size=PER_SLIDE, replace=False)
            candidates = [candidates[i] for i in sorted(idx)]
        out_dir = TILES / rec["case"]
        out_dir.mkdir(parents=True, exist_ok=True)
        kept = 0
        for x, y in candidates:
            fx, fy = int(x / sx), int(y / sy)
            try:
                region = slide.read_region((fx, fy), 0, (side_px, side_px)).convert("RGB")
            except Exception:  # noqa: BLE001
                continue
            arr = np.asarray(region, dtype=np.uint8)
            if arr.shape[:2] != (side_px, side_px):
                continue
            arr = cv2.resize(arr, (TILE, TILE), interpolation=cv2.INTER_AREA)
            mean = float(arr.mean())
            if mean < 45 or mean > 225 or float(arr.std()) < 12:
                continue
            hed = rgb2hed(arr.astype(np.float32) / 255.0)
            hp = float(np.clip(hed[..., 0], 0, None).mean())
            ep = float(np.clip(hed[..., 1], 0, None).mean())
            dst = out_dir / f"{rec['case']}_{kept:03d}.png"
            cv2.imwrite(str(dst), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
            rows.append({"path": str(dst), "slide": path.name, "case": rec["case"],
                         "project": rec["project"], "mpp": TARGET_MPP,
                         "x": fx, "y": fy, "gray_mean": mean,
                         "hematoxylin": hp, "eosin": ep})
            kept += 1
        print(f"  [{rec['case']}] mpp0={mpp0:.2f} crop={side_px} tiles={kept}", flush=True)
        slide.close()

    frame = pd.DataFrame(rows)
    frame.to_csv(TCGA / "tiles_manifest.csv", index=False)
    print(f"total tiles {len(frame)} from {frame['case'].nunique()} slides", flush=True)
    if len(frame) < 300:
        sys.exit(1)


if __name__ == "__main__":
    main()
