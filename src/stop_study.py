"""Compare boundary persistence weights using only complete rows of cutoff scans."""

import json

import numpy as np

from challenge import load
from directional import blend_boundary, estimate
from reconstruct import RESULTS, evaluate


def main():
    trials = []
    weights = (0.0, 0.25, 0.50, 0.75, 1.0)
    for key, kind, image in load():
        if kind != "cutoff":
            continue
        observed = image[np.isfinite(image).all(axis=1)]
        for height in (24, 42, 54, 67, 77):
            for reverse in (False, True):
                truth = observed[::-1] if reverse else observed
                partial = truth.copy()
                partial[-height:] = np.nan
                mu, sd = estimate(partial, wide=True)
                scores = {}
                for w in weights:
                    pair = blend_boundary(partial, mu, sd, w)
                    scores[str(w)] = evaluate(truth, np.isnan(partial), pair)
                trials.append({"scan": key, "rows": height, "reversed": reverse, "scores": scores})
    means = {
        str(w): {
            metric: float(np.mean([t["scores"][str(w)][metric] for t in trials]))
            for metric in ("nrmse", "crps", "coverage_90", "calib_error")
        }
        for w in weights
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "stop_study.json").write_text(
        json.dumps({"means": means, "trials": trials}, indent=2) + "\n"
    )
    print(means)


if __name__ == "__main__":
    main()
