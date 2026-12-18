"""Optional private scoring. Only the explicitly selected method is sent."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from gradio_client import handle_file

from challenge import DATA, NAME, ROOT, client, load
from reconstruct import METHODS


def pack(method):
    """Validate full predictions, then retain missing pixels only."""
    payload = {}
    with np.load(DATA / (method + ".npz")) as predictions:
        for key, _, image in load():
            mask = np.isnan(image)
            for field in ("mean", "std"):
                name = key + "__" + field
                values = predictions[name]
                if values.shape != image.shape or not np.isfinite(values).all():
                    raise ValueError(f"Invalid shape or values in {name}")
                if field == "std":
                    if (values[mask] <= 0).any() or (values[~mask] != 0).any():
                        raise ValueError(f"Invalid uncertainty in {name}")
                elif not np.array_equal(values[~mask], image[~mask]):
                    raise ValueError(f"{name} changed observed pixels")
                payload[name] = values[mask].astype(np.float32)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--output", type=Path, help="A new JSON path for a repeat score")
    args = parser.parse_args()
    target = args.output or ROOT / "results" / f"{args.method}_official.json"
    if target.exists():
        parser.error("Score file exists. Use --output with a new filename for a fresh evaluation.")
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "predictions.npz"
        np.savez_compressed(path, **pack(args.method))
        scores = client().predict(handle_file(str(path)), NAME, 0, api_name="/score")
    if isinstance(scores, str):
        scores = json.loads(scores)
    if "error" in scores:
        raise RuntimeError(scores["error"])
    report = {key: scores[key] for key in ("overall", "by_group")}
    if report["overall"]["n"] != 21 or len(report["by_group"]) != 6:
        raise ValueError("Unexpected number of images or groups")
    with target.open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(args.method, report["overall"])


if __name__ == "__main__":
    main()
