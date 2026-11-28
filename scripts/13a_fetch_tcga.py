"""Step 13a: fetch a small TCGA-COAD/READ diagnostic-slide sample.

Selection rule: eight slides per project, one per patient, taken from the lower
half of the size distribution (0.15-0.9 GB) so that the download stays
manageable while still covering different submitting sites. Downloads use curl
with normal TLS verification. On networks that reset the handshake, set
CRC_XAI_INSECURE_TLS=1 to disable revocation checking explicitly.

Outputs: TCGA-CRC/manifest.csv, TCGA-CRC/slides/*.svs
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import requests

from common import ROOT  # noqa: E402
TCGA = ROOT / "TCGA-CRC"
SLIDES = TCGA / "slides"
PER_PROJECT = 8
MIN_GB = 0.15
MAX_GB = 0.9

CURL = shutil.which("curl") or "curl"
TLS_FLAGS = ["--ssl-no-revoke"] if os.environ.get("CRC_XAI_INSECURE_TLS") == "1" and os.name == "nt" else []


def _curl_json(payload: dict, tries: int = 5) -> dict:
    """POST through curl; the metadata endpoint resets Python's TLS handshake."""
    tmp = TCGA / "query.json"
    TCGA.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    for attempt in range(tries):
        cmd = [CURL, "-sS", *TLS_FLAGS, "-X", "POST",
               "-H", "Content-Type: application/json", "--data-binary", "@" + str(tmp),
               "https://api.gdc.cancer.gov/files"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0 and result.stdout.strip().startswith("{"):
            return json.loads(result.stdout)
        print(f"  query attempt {attempt + 1} failed: {result.stderr.strip()[:120]}", flush=True)
        time.sleep(3)
    raise RuntimeError("GDC metadata query failed")


def query() -> pd.DataFrame:
    payload = {
        "filters": {"op": "and", "content": [
            {"op": "in", "content": {"field": "cases.project.project_id",
                                     "value": ["TCGA-COAD", "TCGA-READ"]}},
            {"op": "in", "content": {"field": "data_type", "value": ["Slide Image"]}},
            {"op": "in", "content": {"field": "experimental_strategy",
                                     "value": ["Diagnostic Slide"]}}]},
        "fields": "file_id,file_name,file_size,cases.submitter_id,cases.project.project_id,"
                  "cases.disease_type",
        "size": "2000", "format": "JSON"}
    hits = _curl_json(payload)["data"]["hits"]
    rows = []
    for hit in hits:
        case = hit["cases"][0]
        rows.append({"file_id": hit["file_id"], "file_name": hit["file_name"],
                     "size_gb": hit["file_size"] / 1e9,
                     "case": case["submitter_id"],
                     "project": case["project"]["project_id"]})
    return pd.DataFrame(rows)


def select(frame: pd.DataFrame) -> pd.DataFrame:
    picked = []
    for project, group in frame.groupby("project"):
        group = group[(group["size_gb"] >= MIN_GB) & (group["size_gb"] <= MAX_GB)]
        group = group.drop_duplicates(subset="case").sort_values("size_gb")
        if len(group) > PER_PROJECT:
            idx = [round(i * (len(group) - 1) / (PER_PROJECT - 1)) for i in range(PER_PROJECT)]
            group = group.iloc[sorted(set(idx))]
        picked.append(group)
    return pd.concat(picked).reset_index(drop=True)


def download(row: pd.Series) -> bool:
    target = SLIDES / (row["file_name"].split(".")[0] + ".svs")
    if target.exists() and abs(target.stat().st_size - row["size_gb"] * 1e9) < 5e6:
        print(f"  [skip] {target.name} already complete", flush=True)
        return True
    url = f"https://api.gdc.cancer.gov/data/{row['file_id']}"
    cmd = [CURL, "-sS", "-L", *TLS_FLAGS, "--retry", "3", "--retry-delay", "5",
           "-C", "-", "-o", str(target), url]
    print(f"  [get ] {target.name} ({row['size_gb']:.2f} GB)", flush=True)
    result = subprocess.run(cmd, capture_output=True, text=True)
    ok = result.returncode == 0 and target.exists()
    if not ok:
        print(f"    curl rc={result.returncode} {result.stderr.strip()[:200]}", flush=True)
    return ok


def main() -> None:
    TCGA.mkdir(parents=True, exist_ok=True)
    SLIDES.mkdir(parents=True, exist_ok=True)
    frame = query()
    print(f"candidates: {len(frame)} slides, {frame['case'].nunique()} cases", flush=True)
    manifest = select(frame)
    manifest.to_csv(TCGA / "manifest.csv", index=False)
    print(manifest[["case", "project", "size_gb"]].to_string(index=False), flush=True)
    print(f"total download: {manifest['size_gb'].sum():.2f} GB", flush=True)
    failures = []
    for _, row in manifest.iterrows():
        if not download(row):
            failures.append(row["case"])
    print(f"done. failures: {failures}", flush=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
