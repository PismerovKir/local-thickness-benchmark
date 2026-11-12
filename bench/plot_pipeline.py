"""Figure: the ImageJ Local Thickness pipeline and the proposed one (pi2 separable + surface cleanup),
with the slab-wise cleanup used for images larger than RAM.

Example:
    .venv/bin/python bench/plot_pipeline.py --out bench/out/figures_2026-11-12
Output: <out>/pipeline.png and .pdf
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["hatch.color"] = "#a9c9f2"
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

INK, MUTED, LINE = "#0b0b0b", "#52514e", "#8a8984"
OURS, OURS_FILL, FILL = "#2a78d6", "#e3eefb", "#f2f1ee"


def box(ax, x, y, w, h, text, ours=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=OURS_FILL if ours else FILL, ec=OURS if ours else LINE, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5, color=INK, linespacing=1.3)


def arrow(ax, x0, x1, y):
    ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1, shrinkA=0, shrinkB=0))


def row(ax, y, label, steps, h=0.62, gap=0.28):
    ax.text(0, y + h + 0.12, label, fontsize=8.5, color=INK, va="bottom", weight="bold")
    x = 0.0
    for i, (text, w, ours) in enumerate(steps):
        box(ax, x, y, w, h, text, ours)
        if i < len(steps) - 1:
            arrow(ax, x + w, x + w + gap, y + h / 2)
        x += w + gap


def slabs(ax, x0, y0):
    """z-slabs of the result file; each read with 2 extra slices on each side."""
    w, n, s = 1.5, 12, 0.11                      # width, slices shown, slice height
    ax.text(x0, y0 + n * s + 0.12, "(c) Slab-wise cleanup", fontsize=8.5, color=INK, va="bottom",
            weight="bold")
    for i in range(n):
        core = 4 <= i < 8
        halo = i in (2, 3, 8, 9)
        ax.add_patch(Rectangle((x0, y0 + i * s), w, s, fc="#a9c9f2" if core else (OURS_FILL if halo else FILL),
                               ec="white", lw=0.8, hatch="////" if halo else None))
    ax.annotate("", (x0 + w + 0.12, y0 + 4 * s), (x0 + w + 0.12, y0 + 8 * s),
                arrowprops=dict(arrowstyle="<->", color=OURS, lw=1, shrinkA=0, shrinkB=0))
    ax.text(x0 + w + 0.2, y0 + 6 * s, "slab written", fontsize=7, color=INK, va="center")
    ax.text(x0 + w + 0.2, y0 + 9 * s, "+2 slices read", fontsize=7, color=MUTED, va="center")
    ax.text(x0 + w + 0.2, y0 + 3 * s, "+2 slices read", fontsize=7, color=MUTED, va="center")
    ax.text(x0 - 0.12, y0 + n * s / 2, "z", fontsize=8, color=MUTED, va="center", ha="right")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    fig, ax = plt.subplots(figsize=(7.0, 2.2))
    row(ax, 1.55, "(a) ImageJ Local Thickness",
        [("Distance\nmap", 0.95, False), ("Distance\nridge", 0.95, False), ("Ball\npainting", 0.95, False),
         ("Surface\ncleanup", 0.95, False), ("Mask", 0.7, False)])
    row(ax, 0.3, "(b) Proposed",
        [("pi2 tmap, separable\nin memory or block-wise\n(memory budget)", 2.18, False),
         ("Surface cleanup\nas in ImageJ\n(in memory or by slabs)", 2.18, True), ("Mask", 0.7, False)])
    slabs(ax, 6.55, 0.1)
    ax.set_xlim(-0.05, 8.75)
    ax.set_ylim(0.05, 2.45)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    os.makedirs(a.out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"pipeline.{ext}"), dpi=200)
    print("saved", os.path.join(a.out, "pipeline.png"))


if __name__ == "__main__":
    main()
