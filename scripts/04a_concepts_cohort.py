"""Extract the eight measurable concepts for the two evaluation cohorts.

The cohorts here are the ones used by the faithfulness benchmark, so the concept
analysis and the explanation analysis describe the same patches: 20 tiles per
class from the in-domain validation split and 20 per class from the independent
CRC-VAL cohort.
"""
from __future__ import annotations

import multiprocessing as mp

import cv2
import numpy as np
import pandas as pd

from common import CLASSES, RESULTS, SPLITS
from concepts import extract_concepts

PER_CLASS = 20
WORKERS = 8
DOMAINS = ("internal", "external")


def read(path: str) -> np.ndarray:
    img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return img


def work(item: tuple[str, int, str]) -> dict:
    path, label, cls = item
    img = read(path)
    feats = extract_concepts(img)
    feats.update({"path": path, "label": label, "class": cls})
    return feats


def internal_cohort() -> pd.DataFrame:
    split = pd.read_csv(SPLITS / "naive_fold1.csv")
    val = split[split["role"] == "val"]
    rows = []
    for cls in CLASSES:
        sub = val[val["class"] == cls]
        rows.append(sub.sample(PER_CLASS, random_state=99))
    return pd.concat(rows).reset_index(drop=True)


def main() -> None:
    from three_helpers import load_external

    cohorts = {"internal": internal_cohort(), "external": load_external(per_class=PER_CLASS)}
    for name, frame in cohorts.items():
        items = [(str(row["path"]), int(row["label"]), str(row["class"])) for row in frame.to_dict("records")]
        with mp.Pool(WORKERS) as pool:
            rows = pool.map(work, items, chunksize=4)
        out = pd.DataFrame(rows)
        out.to_csv(RESULTS / f"concepts_{name}.csv", index=False)
        print(name, len(out), "classes", out["class"].nunique(), flush=True)


if __name__ == "__main__":
    main()
