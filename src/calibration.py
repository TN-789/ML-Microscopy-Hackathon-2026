"""Per-scan uncertainty calibration with extra, nested masks."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtri


def _extra_mask(image, kind):
    """Hide some of the remaining observations using similar geometry."""
    rng = np.random.default_rng(107)
    observed = np.isfinite(image)
    extra = np.zeros_like(observed)
    if kind in ("scan_lines", "random_lines"):
        rows = np.flatnonzero(observed.any(axis=1))
        extra[rng.choice(rows, min(18, len(rows) // 4), replace=False)] = True
        if kind == "random_lines":
            cols = np.flatnonzero(observed.any(axis=0))
            extra[:, rng.choice(cols, min(12, len(cols) // 4), replace=False)] = True
    elif kind == "blobs":
        extra = np.roll(~observed, (24, 43), axis=(0, 1))
    elif kind == "dropped_pixels":
        extra = rng.random(image.shape) < 0.12
    return extra & observed


def _roughness(image):
    """Scale by square root of relative local mean absolute height difference."""
    count = np.zeros_like(image, dtype=float)
    total = np.zeros_like(count)
    for axis in (0, 1):
        delta = np.abs(np.diff(image, axis=axis, prepend=np.nan))
        for shift in (0, -1):
            aligned = np.roll(delta, shift, axis)
            total += np.nan_to_num(aligned)
            count += np.isfinite(aligned)
    value = gaussian_filter(total, 4) / np.maximum(gaussian_filter(count, 4), 1e-8)
    return np.sqrt(np.clip(value / max(np.median(value), 1e-12), 0.15, 6))


def calibrate(image, kind, sd, predictor):
    """Rescale uncertainty only. Fit on a disjoint subset of observed pixels."""
    # Few independent large holes and only one cutoff per scan: avoid refitting
    # these groups using thin-gap residuals that cannot represent their errors.
    extra = _extra_mask(image, kind)
    if extra.sum() < 100:
        return sd
    inner = np.where(extra, np.nan, image)
    mu, raw = predictor(inner, targets=extra)
    pilot = raw[extra] * _roughness(inner)[extra]
    scores = np.abs(mu[extra] - image[extra]) / np.maximum(pilot, 1e-15)
    factor = np.quantile(scores, 0.90) / ndtri(0.95)
    return sd * _roughness(image) * np.clip(factor, 0.05, 4.0)
