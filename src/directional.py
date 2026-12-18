"""Gaussian process with a directional covariance and gap-dependent sampling."""

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


def fit_directional(a):
    """Learn correlation lengths, shear, smoothness and noise from measured pairs."""
    records = []
    for d in (1, 2, 3, 5, 8, 13, 21, 34, 55):
        for y, x in ((d, 0), (0, d), (d, d), (d, -d)):
            if y >= a.shape[0] or abs(x) >= a.shape[1]:
                continue
            shifted = a[y:, max(0, x) : a.shape[1] + min(0, x)]
            origin = a[: a.shape[0] - y, max(0, -x) : a.shape[1] - max(0, x)]
            delta = shifted - origin
            if np.isfinite(delta).any():
                records.append((y, x, np.nanmean(delta**2) / 2))
    y, x, observed = np.array(records).T

    def residual(params):
        ly, lx, shear, power, noise = params
        distance = np.hypot(y / ly, (x - y * shear) / lx)
        modeled = 1 - (1 - noise) * np.exp(-(distance**power))
        return np.log(modeled + 0.001) - np.log(observed + 0.001)

    bounds = ([0.4, 0.4, -1.5, 0.4, 0.0001], [300, 300, 1.5, 2, 0.8])
    return least_squares(residual, [10, 10, 0, 1, 0.01], bounds=bounds).x


def _wide_neighbors(missing):
    """Project center and ring probes onto measured pixels across a wide gap."""
    distance, nearest = distance_transform_edt(missing, return_indices=True)
    angles = np.arange(12) * (2 * np.pi / 12)
    ring = np.column_stack((np.cos(angles), np.sin(angles)))
    directions = np.vstack((np.zeros((1, 2)), 0.7 * ring, 2.4 * ring))

    def lookup(query):
        radius = distance[tuple(query.T)]
        probes = np.rint(query[:, None, :] + directions * radius[:, None, None]).astype(int)
        probes = np.clip(probes, 0, np.array(missing.shape) - 1)
        return np.moveaxis(nearest[:, probes[..., 0], probes[..., 1]], 0, -1)

    return lookup


def estimate(image, *, wide=False, targets=None):
    """Estimate only requested gaps. Other gaps are left NaN for inner fits."""
    missing = np.isnan(image)
    center = np.nanmean(image)
    scale = max(1e-10, np.nanstd(image))
    a = (image - center) / scale
    ly, lx, shear, power, noise = fit_directional(a)

    def transform(offsets):
        y, x = offsets[..., 0], offsets[..., 1]
        return np.stack((y / ly, (x - y * shear) / lx), axis=-1)

    def covariance(offsets):
        distance = np.linalg.norm(transform(offsets), axis=-1)
        return (1 - noise) * np.exp(-(distance**power))

    if wide:
        neighbors = _wide_neighbors(missing)
    else:
        coords = np.argwhere(~missing)
        tree = cKDTree(transform(coords))

        def neighbors(query):
            _, ids = tree.query(transform(query), k=12)
            return coords[ids]

    points = np.argwhere(missing if targets is None else targets)
    mu, sd = image.copy(), np.zeros_like(image)
    for start in range(0, len(points), 1024):
        query = points[start : start + 1024]
        sites = neighbors(query)
        delta = sites[:, :, None, :] - sites[:, None, :, :]
        cross = covariance(sites - query[:, None, :])
        matrix = covariance(delta)
        if wide:
            # Several probes may hit the same measurement. Ignore all but the first.
            duplicate = np.tril((delta == 0).all(axis=-1), -1).any(axis=-1)
            cross[duplicate] = 0
            matrix[duplicate[:, :, None] | duplicate[:, None, :]] = 0
        diag = np.arange(sites.shape[1])
        matrix[:, diag, diag] = 1
        weights = np.linalg.solve(matrix, cross[..., None])[..., 0]
        values = a[sites[..., 0], sites[..., 1]]
        mu[tuple(query.T)] = center + scale * (weights * values).sum(axis=1)
        variance = 1 - (weights * cross).sum(axis=1)
        sd[tuple(query.T)] = scale * np.sqrt(np.maximum(variance, 1.0e-8))
    return mu, sd


def blend_boundary(image, mu, sd, weight=0.25):
    """Combine a persistent boundary and GP for a missing prefix or suffix."""
    valid = np.flatnonzero(np.isfinite(image).all(axis=1))
    if not valid.size:
        raise ValueError("An early stop needs at least one complete row")
    rows = np.arange(len(image))
    nearest = image[np.clip(rows, valid[0], valid[-1])]
    mask = np.isnan(image)
    if not np.isfinite(nearest[mask]).all():
        raise ValueError("Expected continuous scan rows with no interior holes")
    delta = nearest[mask] - mu[mask]
    mean, spread = mu.copy(), sd.copy()
    mean[mask] += weight * delta
    # Moment match two Gaussian components with equal within-component variance.
    spread[mask] = np.sqrt(sd[mask] ** 2 + weight * (1 - weight) * delta**2)
    return mean, spread
