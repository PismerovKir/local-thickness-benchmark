"""Figure: error of the local thickness (LT - d) against the true thickness d, by kind of shape.

(a) Shapes aligned with the grid (thin_sweep.py: plates along an axis, at 45 degrees and along (1,2,3),
    rods along x and at 45 degrees, spheres; integer d), averaged over the orientations of each kind.
(b) Random orientation and sub-voxel position (correction_fit.py, both random sets), mean over the
    shapes in d bins of width 1.
Method: pi2 separable + cleanup, no "-1".

Example:
    .venv/bin/python bench/plot_thin.py --thin bench/out/thin_sweep_2026-11-06/results.csv \
        --random bench/out/correction_fit_2026-11-12 --out bench/out/figures_2026-11-12
Output: <out>/thin_error.png and .pdf
"""
import argparse
import csv
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KINDS = {"plate": ("Plates", "#2a78d6", "o"), "rod": ("Rods", "#eb6834", "s"),
         "sphere": ("Spheres", "#1baf7a", "^")}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def aligned(path, method):
    rows = [r for r in csv.DictReader(open(path)) if r["method"] == method]
    out = {}
    for kind in KINDS:
        ds = sorted({int(r["d"]) for r in rows})
        err = [np.mean([float(r["mean_error"]) for r in rows
                        if r["shape"].startswith(kind) and int(r["d"]) == d]) for d in ds]
        out[kind] = (np.array(ds), np.array(err))
    return out


def random_sets(folder):
    out = {k: ([], []) for k in KINDS}
    for path in sorted(glob.glob(os.path.join(folder, "samples_*.npz"))):
        S = np.load(path)
        sh, cnt = S["shape"], np.bincount(S["shape"])
        d = np.bincount(sh, weights=S["d"]) / cnt
        kind = np.round(np.bincount(sh, weights=S["kind"]) / cnt).astype(int)
        err = np.bincount(sh, weights=S["lt"] - S["d"]) / cnt
        for k, name in enumerate(KINDS):
            out[name][0].extend(d[kind == k])
            out[name][1].extend(err[kind == k])
    binned = {}
    for name, (d, e) in out.items():
        d, e = np.array(d), np.array(e)
        lo = np.floor(d)
        centres = np.unique(lo)
        binned[name] = (centres + 0.5, np.array([e[lo == c].mean() for c in centres]))
    return binned


def panel(ax, data, title, step):
    ax.axhline(0, color=MUTED, lw=1)
    for kind, (x, y) in data.items():
        label, color, marker = KINDS[kind]
        ax.plot(x, y, color=color, lw=1.6, marker=marker, ms=4.5, mec="white", mew=0.8,
                drawstyle="default", label=label)
        ax.annotate(label, (x[-1], y[-1]), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel("true thickness d, voxels", fontsize=8, color=MUTED)
    ax.set_xlim(0, 23.5)
    ax.set_xticks(range(0, 21, step))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.tick_params(labelsize=8, colors=MUTED, length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--thin", required=True, help="results.csv of thin_sweep.py")
    p.add_argument("--random", required=True, help="output folder of correction_fit.py")
    p.add_argument("--method", default="pi2_separable+clean")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    panel(axes[0], aligned(a.thin, a.method), "(a) aligned with the grid", 2)
    panel(axes[1], random_sets(a.random), "(b) random orientation and position", 2)
    axes[0].set_ylabel("LT − d, voxels", fontsize=8, color=MUTED)
    axes[0].set_ylim(-1.8, 1.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    os.makedirs(a.out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"thin_error.{ext}"), dpi=200)
    print("saved", os.path.join(a.out, "thin_error.png"))


if __name__ == "__main__":
    main()
