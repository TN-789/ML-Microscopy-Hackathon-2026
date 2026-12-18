"""Render offline figures from the recorded scores and reconstructed scans."""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from challenge import DATA, ROOT, load

OUT = ROOT / "results"
NAVY = "#142f45"
TEAL = "#00796f"
SLATE = "#778da2"
RUST = "#a44121"
NAMES = {
    "cutoff": "Early stop",
    "lakes": "Large gaps",
    "random_lines": "Random lines",
    "blobs": "Small holes",
    "scan_lines": "Skipped lines",
    "dropped_pixels": "Dropped pixels",
}
plt.rcParams.update(
    {
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "axes.titlecolor": NAVY,
        "xtick.color": "#415872",
        "ytick.color": NAVY,
        "font.size": 13,
    }
)


def panels(key, scan, base, final):
    """Return plot inputs with heights matched within each scan."""
    lo, hi = np.nanpercentile(scan, [1, 99])
    palette = plt.get_cmap("magma").with_extremes(bad="#b4c5d0")
    height = {"cmap": palette, "vmin": lo, "vmax": hi, "interpolation": "nearest"}
    return [
        ("Masked scan", scan, height),
        ("Nearest pixel", base[key + "__mean"], height),
        ("Final model", final[key + "__mean"], height),
        (
            "Relative uncertainty",
            final[key + "__std"] / np.nanstd(scan),
            {"cmap": "viridis", "vmin": 0, "vmax": 1, "interpolation": "nearest"},
        ),
    ]


def gallery(ids=("0002", "0005")):
    scans = {key[-4:]: (key, kind, scan) for key, kind, scan in load()}
    fig, axes = plt.subplots(
        len(ids), 4, figsize=(12, 3 * len(ids)), squeeze=False, layout="constrained"
    )
    with np.load(DATA / "blend.npz") as final, np.load(DATA / "nearest.npz") as base:
        for i, scan_id in enumerate(ids):
            key, kind, a = scans[scan_id]
            for j, (title, image, style) in enumerate(panels(key, a, base, final)):
                ax = axes[i, j]
                ax.imshow(image, **style)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.spines[:].set_visible(False)
                if i == 0:
                    ax.set_title(title)
                if j == 0:
                    ax.set_ylabel(f"{NAMES[kind]}  /  {scan_id}", fontsize=11)
    return fig


def comparison(data, source):
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    y = np.arange(len(NAMES))
    baseline, final = [
        np.array([data[m]["by_group"][k]["nrmse"] for k in NAMES]) for m in ("nearest", "blend")
    ]
    peak = max(baseline.max(), final.max())
    for i, (values, label, color) in enumerate(
        [(baseline, "Nearest pixel", SLATE), (final, "Final model", TEAL)]
    ):
        bars = ax.barh(y + (i - 0.5) * 0.36, values, 0.30, color=color, label=label)
        ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=11)
    for pos, change in zip(y, final / baseline - 1):
        ax.text(
            1.32 * peak,
            pos,
            f"{change:+.1%}",
            color=TEAL if change < 0 else RUST,
            ha="right",
            va="center",
            weight="bold",
            fontsize=12,
        )
    ax.text(1.32 * peak, -0.67, "Change", ha="right", weight="bold", fontsize=11)
    ax.set_yticks(y, labels=list(NAMES.values()))
    ax.set_ylim(len(y) - 0.5, -1.0)
    ax.set_xlim(0, peak * 1.35)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_xlabel(f"{source} normalized RMSE   /   lower is better", labelpad=8)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.65, 0.05))
    return fig


def coverage(data):
    fig, ax = plt.subplots(figsize=(11, 4.7), layout="constrained")
    y = np.arange(len(NAMES))
    ax.axvline(0.9, color=NAVY, linestyle="--", label="90% target")
    for method, marker, label, color in (
        ("nearest", "s", "Nearest pixel", SLATE),
        ("blend", "o", "Final model", TEAL),
    ):
        values = [data[method]["by_group"][k]["coverage_90"] for k in NAMES]
        ax.scatter(values, y, marker=marker, c=color, s=90, label=label, zorder=3)
        for pos, val in enumerate(values):
            ax.text(val + 0.002, pos, f"{val:.1%}", va="center", fontsize=11, color=NAVY)
    ax.set_yticks(y, labels=list(NAMES.values()))
    ax.set_ylim(len(y) - 0.5, -0.5)
    ax.set_xlim(0.85, 1.015)
    ax.set_xticks([0.85, 0.9, 0.95, 1.0])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_xlabel("Official coverage of 90% prediction intervals", labelpad=8)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3)
    return fig


def save(fig, filename):
    fig.savefig(OUT / filename, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    save(gallery(), "fills.png")
    save(comparison(json.loads((OUT / "local.json").read_text()), "Local holdout"), "errors.png")
    files = {m: OUT / f"{m}_official.json" for m in ("nearest", "blend")}
    if all(path.is_file() for path in files.values()):
        official = {m: json.loads(path.read_text()) for m, path in files.items()}
        save(comparison(official, "Official"), "official_errors.png")
        save(coverage(official), "coverage.png")
