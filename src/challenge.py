"""Explicit download and optional private scoring for challenge 1.27."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
NAME = "afm_height"
SPACE = "adityaraghavan98/mic-hackathon-1.27-scoring"


def client():
    from gradio_client import Client

    return Client(SPACE, verbose=False)


def download():
    DATA.mkdir(exist_ok=True)
    path = client().predict(NAME, api_name="/get_data")
    with ZipFile(path) as archive:
        for name in (NAME + ".npz", NAME + "_manifest.json"):
            (DATA / name).write_bytes(archive.read(name))


def load():
    rows = json.loads((DATA / (NAME + "_manifest.json")).read_text())
    if len(rows) != 21 or len({r["id"] for r in rows}) != 21:
        raise ValueError("Expected 21 unique AFM scans")
    expected = {"lakes", "cutoff", "blobs", "scan_lines", "random_lines", "dropped_pixels"}
    if {row["mask_kind"] for row in rows} != expected:
        raise ValueError("Unexpected AFM mask types")
    with np.load(DATA / (NAME + ".npz")) as z:
        for row in rows:
            key = row["id"]
            image = z[key + "__masked"].astype(float)
            mask = z[key + "__mask"].astype(bool)
            if image.shape != (256, 256) or mask.shape != image.shape:
                raise ValueError(f"Unexpected dimensions for {key}")
            if not np.array_equal(mask, np.isnan(image)) or not 0 < mask.mean() < 1:
                raise ValueError(f"Mask does not match missing heights in {key}")
            if not np.isfinite(image[~mask]).all() or np.ptp(image[~mask]) == 0:
                raise ValueError(f"Nonfinite or zero height range for {key}")
            yield key, row["mask_kind"], image


if __name__ == "__main__":
    from collections import Counter

    if not all((DATA / (NAME + s)).exists() for s in (".npz", "_manifest.json")):
        download()
    print(Counter(kind for _, kind, _ in load()))
