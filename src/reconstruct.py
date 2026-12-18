"""Local Gaussian process inpainting with a per-image empirical variogram."""

import json

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.special import ndtr, ndtri

from calibration import calibrate
from challenge import DATA, ROOT, load
from directional import blend_boundary, estimate

RESULTS = ROOT / "results"
METHODS = ("nearest", "gp", "directional", "blend")


def fit_kernel(a):
    # Estimate normalized semivariance from observed horizontal and vertical pairs.
    lags = np.array([1, 2, 3, 5, 8, 12, 18, 27, 40, 60])
    empirical = []
    for d in lags:
        diffs = np.concatenate([(a[d:] - a[:-d]).ravel(), (a[:, d:] - a[:, :-d]).ravel()])
        empirical.append(np.nanmean(diffs**2) / 2)

    def residual(params):
        length, power, noise = params
        model = 1 - (1 - noise) * np.exp(-((lags / length) ** power))
        return np.log(model + 0.001) - np.log(np.array(empirical) + 0.001)

    return least_squares(residual, [8, 1, 0.03], bounds=([0.4, 0.4, 0.0001], [150, 2, 0.8])).x


def predict(image):
    missing = np.isnan(image)
    center = np.nanmean(image)
    scale = max(float(np.nanstd(image)), 1e-10)
    a = (image - center) / scale
    idx = distance_transform_edt(missing, return_distances=False, return_indices=True)
    baseline = image[tuple(idx)], missing.astype(float) * scale
    length, power, noise = fit_kernel(a)

    def cov(squared):
        return (1 - noise) * np.exp(-((squared / length**2) ** (power / 2)))

    coords = np.argwhere(~missing)
    tree = cKDTree(coords)
    mu, sd = image.copy(), np.zeros_like(image)
    targets = np.argwhere(missing)
    for start in range(0, len(targets), 2048):
        query = targets[start : start + 2048]
        dist, ids = tree.query(query, k=12)
        points = coords[ids]
        delta = points[:, :, None, :] - points[:, None, :, :]
        mat = cov((delta**2).sum(axis=-1)) + noise * np.eye(12)
        cross = cov(dist**2)
        weights = np.linalg.solve(mat, cross[..., None])[..., 0]
        mu[tuple(query.T)] = center + scale * (weights * a[~missing][ids]).sum(axis=1)
        sd[tuple(query.T)] = scale * np.sqrt(np.maximum(1 - (weights * cross).sum(axis=1), 1e-10))
    assert np.isfinite(mu).all() and np.isfinite(sd).all() and (sd[missing] > 0).all()
    assert np.array_equal(mu[~missing], image[~missing])
    return {"nearest": baseline, "gp": (mu, sd)}


def holdout(image, kind, alternate=False):
    mask = np.isnan(image)
    if alternate:
        rng = np.random.default_rng(609)
        extra = np.zeros_like(mask)
        if kind == "cutoff":
            extra[:42] = True
        elif kind == "scan_lines":
            rows = np.flatnonzero(~mask.all(axis=1))
            extra[rng.choice(rows, 24, replace=False)] = True
        elif kind == "dropped_pixels":
            extra = rng.random(image.shape) < 0.2
        else:
            extra = np.roll(mask, (-57, -39), axis=(0, 1))
        return extra & ~mask
    if kind == "scan_lines":
        extra = np.zeros_like(mask)
        extra[np.flatnonzero(~mask.all(axis=1))[1::2]] = True
    elif kind == "cutoff":
        extra = np.zeros_like(mask)
        extra[np.flatnonzero(~mask.all(axis=1))[-54:]] = True
    else:
        extra = np.roll(mask, (91, 67), axis=(0, 1))
    return extra & ~mask


def evaluate(image, test, pred):
    mu, sd = (p[test] for p in pred)
    err = mu - image[test]
    z = err / sd
    span = np.nanmax(image) - np.nanmin(image)
    crps = sd * (
        z * (2 * ndtr(z) - 1) + np.sqrt(2 / np.pi) * np.exp(-z * z / 2) - 1 / np.sqrt(np.pi)
    )
    levels = np.array([0.50, 0.80, 0.90, 0.95])
    coverage = (np.abs(z[:, None]) <= ndtri((1 + levels) / 2)).mean(axis=0)
    return {
        "nrmse": np.sqrt(np.mean(err**2)) / span,
        "crps": crps.mean() / span,
        "coverage_90": coverage[2],
        "calib_error": np.mean(np.abs(coverage - levels)),
    }


def aggregate(rows):
    groups = {}
    for kind in sorted({r["kind"] for r in rows}):
        subset = [r for r in rows if r["kind"] == kind]
        groups[kind] = {
            metric: float(np.mean([r[metric] for r in subset]))
            for metric in ("nrmse", "crps", "coverage_90", "calib_error")
        }
    overall = {
        m: float(np.mean([g[m] for g in groups.values()])) for m in next(iter(groups.values()))
    }
    return {"overall": overall, "by_group": groups}


def models(image, kind, include_raw=False):
    methods = predict(image)
    mu, raw = estimate(image, wide=kind in ("lakes", "cutoff"))
    if include_raw:
        methods["uncalibrated"] = (mu, raw)
    methods["directional"] = (mu, calibrate(image, kind, raw, estimate))
    methods["blend"] = (
        blend_boundary(image, mu, raw) if kind == "cutoff" else methods["directional"]
    )
    return methods


def validation_predictions(image, kind, test):
    if not test.any() or not np.isfinite(image[test]).all():
        raise ValueError("Holdout must contain measured pixels only")
    return models(np.where(test, np.nan, image), kind, include_raw=True)


def validate(alternate=False):
    rows = {}
    for key, kind, image in load():
        test = holdout(image, kind, alternate)
        for method, pair in validation_predictions(image, kind, test).items():
            rows.setdefault(method, []).append(
                dict(id=key, kind=kind, **evaluate(image, test, pair))
            )
    report = {method: aggregate(values) for method, values in rows.items()}
    suffix = "_alternate" if alternate else ""
    (RESULTS / f"local{suffix}.json").write_text(json.dumps(report, indent=2) + "\n")
    (RESULTS / f"per_image{suffix}.json").write_text(json.dumps(rows, indent=2) + "\n")
    print({m: r["overall"] for m, r in report.items()})


def main():
    RESULTS.mkdir(exist_ok=True)
    validate()
    validate(alternate=True)
    full = {}
    for key, kind, image in load():
        for method, pair in models(image, kind).items():
            for field, values in zip(("mean", "std"), pair):
                full.setdefault(method, {})[key + "__" + field] = values
    for method, arrays in full.items():
        np.savez_compressed(DATA / (method + ".npz"), **arrays)


if __name__ == "__main__":
    main()
