"""Figure (Russian labels): mean |error| without correction, with "-1" everywhere and with "-1" only
where the structure is 1 voxel thick, on the layer cakes and rod forests of minus_one_thin.py.

Example:
    .venv/bin/python bench/plot_minus_one_thin.py --cake bench/out/minus_one_thin_2026-11-13/cake.csv \
        --out bench/out/figures_2026-11-13
Output: <out>/minus_one_thin.png and .pdf
"""
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
VARIANTS = {"none": ("без поправки", "#2a78d6"), "minus1": ("−1 везде", "#eb6834"),
            "thin": ("коррекция 1-воксельных структур", "#1baf7a")}
KINDS = {"plates_thin_aligned": "тонкие пластины 1–3,\nпо сетке",
         "plates_thin_tilted": "тонкие пластины 1–3,\nнаклонные",
         "plates_mixed_aligned": "пластины 1–12,\nпо сетке",
         "plates_mixed_tilted": "пластины 1–12,\nнаклонные",
         "rods_thin_tilted": "тонкие стержни 1–3,\nнаклонные",
         "rods_mixed_tilted": "стержни 1–12,\nнаклонные"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cake", required=True, help="cake.csv of minus_one_thin.py")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = list(csv.DictReader(open(a.cake)))
    val = {(r["kind"], r["variant"]): float(r["mae_all"]) for r in rows}

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    h = 0.26
    y0 = np.arange(len(KINDS))[::-1] * 1.0
    for j, (v, (label, color)) in enumerate(VARIANTS.items()):
        y = y0 + (1 - j) * (h + 0.02)
        x = [val[(k, v)] for k in KINDS]
        ax.barh(y, x, h, color=color, label=label)
        for yy, xx in zip(y, x):
            ax.text(xx + 0.02, yy, f"{xx:.2f}", va="center", fontsize=7, color=INK)
    ax.set_yticks(y0)
    ax.set_yticklabels(KINDS.values(), fontsize=8, color=INK)
    ax.set_xlim(0, 1.3)
    ax.set_xlabel("средняя ошибка, вокселей (посчитанная толщина минус заданная, без знака)",
                  fontsize=8, color=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8, colors=MUTED, length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.axhline(y0[3] - 0.5, color=GRID, lw=1)                      # plates above, rods below
    fig.legend(*ax.get_legend_handles_labels(), fontsize=8, frameon=False, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(a.out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"minus_one_thin.{ext}"), dpi=360 if ext == "png" else 200)
    print("saved", os.path.join(a.out, "minus_one_thin.png"))


if __name__ == "__main__":
    main()
