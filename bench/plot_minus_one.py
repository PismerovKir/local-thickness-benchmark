"""Figure: what "-1" does to the error of the local thickness (pi2 separable + cleanup).

(a) Mean |error| against the true thickness: random plates, rods and spheres (correction_fit.py,
    both random sets), shapes averaged in thickness bins of width 1.
(b) Mean |error| on the shapes with exact local thickness (analytic.py, 64^3, no noise), from
    one_voxel_check.py's analytic.csv.
Labels are in Russian (for the letter to the supervisor).

Example:
    .venv/bin/python bench/plot_minus_one.py --random bench/out/correction_fit_2026-11-12 \
        --analytic bench/out/one_voxel_check_2026-11-12/analytic.csv --out bench/out/figures_2026-11-12
Output: <out>/minus_one.png and .pdf
"""
import argparse
import csv
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NONE_C, MINUS_C = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SHAPES = {"sphere": "шар", "cube": "куб", "cylinder_x": "цилиндр вдоль оси", "cylinder_45": "цилиндр под 45°",
          "cone_x": "конус вдоль оси", "cone_45": "конус под 45°"}


def by_thickness(folder):
    d_all, none_all, minus_all = [], [], []
    for path in sorted(glob.glob(os.path.join(folder, "samples_*.npz"))):
        S = np.load(path)
        sh, cnt = S["shape"], np.bincount(S["shape"])
        d_all.append(np.bincount(sh, weights=S["d"]) / cnt)
        none_all.append(np.bincount(sh, weights=np.abs(S["lt"] - S["d"])) / cnt)
        minus_all.append(np.bincount(sh, weights=np.abs(S["lt"] - 1 - S["d"])) / cnt)
    d, e0, e1 = (np.concatenate(v) for v in (d_all, none_all, minus_all))
    lo = np.floor(d)
    bins = np.unique(lo)
    return bins + 0.5, np.array([e0[lo == b].mean() for b in bins]), np.array([e1[lo == b].mean() for b in bins])


def style(ax):
    ax.tick_params(labelsize=8, colors=MUTED, length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--random", required=True, help="output folder of correction_fit.py")
    p.add_argument("--analytic", required=True, help="analytic.csv of one_voxel_check.py")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(width_ratios=[1.15, 1]))

    x, e0, e1 = by_thickness(a.random)
    ax1.text(12.5, 0.83, "с −1 ошибка\nпримерно в 2 раза больше", fontsize=7.5, color=MUTED,
             ha="center", va="center")
    ax1.plot(x, e0, color=NONE_C, lw=1.8, marker="o", ms=4, mec="white", mew=0.7, label="без поправки")
    ax1.plot(x, e1, color=MINUS_C, lw=1.8, marker="s", ms=4, mec="white", mew=0.7, label="с −1")
    ax1.annotate("с −1", (x[-1], e1[-1]), xytext=(5, 0), textcoords="offset points", va="center",
                 fontsize=8, color=INK)
    ax1.annotate("без поправки", (x[-1], e0[-1]), xytext=(5, 0), textcoords="offset points", va="center",
                 fontsize=8, color=INK)
    ax1.set_xlim(0.5, 25.5)
    ax1.set_xticks([1, 5, 10, 15, 20])
    ax1.set_ylim(0, 1.6)
    ax1.set_xlabel("настоящая толщина, вокселей", fontsize=8, color=MUTED)
    ax1.set_ylabel("средняя ошибка, вокселей", fontsize=8, color=MUTED)
    ax1.set_title("(а) пластины, стержни и шары\nразной толщины", fontsize=9, color=INK, loc="left")
    ax1.grid(axis="y", color=GRID, lw=0.6)
    style(ax1)

    rows = [r for r in csv.DictReader(open(a.analytic)) if float(r["noise"]) == 0 and r["shape"] in SHAPES]
    rows.sort(key=lambda r: list(SHAPES).index(r["shape"]))
    y = np.arange(len(rows))[::-1]
    h = 0.36
    v0 = [float(r["all_mae_none"]) for r in rows]
    v1 = [float(r["all_mae_minus1"]) for r in rows]
    ax2.barh(y + h / 2 + 0.02, v0, h, color=NONE_C, label="без поправки")
    ax2.barh(y - h / 2 - 0.02, v1, h, color=MINUS_C, label="с −1")
    for yy, a0, a1 in zip(y, v0, v1):
        ax2.text(a0 + 0.05, yy + h / 2 + 0.02, f"{a0:.1f}", va="center", fontsize=7, color=INK)
        ax2.text(a1 + 0.05, yy - h / 2 - 0.02, f"{a1:.1f}", va="center", fontsize=7, color=INK)
    ax2.set_yticks(y)
    ax2.set_yticklabels([SHAPES[r["shape"]] for r in rows], fontsize=8, color=INK)
    ax2.set_xlim(0, 3.2)
    ax2.set_xlabel("средняя ошибка, вокселей", fontsize=8, color=MUTED)
    ax2.set_title("(б) толстые фигуры с точно\nизвестной толщиной", fontsize=9, color=INK, loc="left")
    ax2.grid(axis="x", color=GRID, lw=0.6)
    ax2.set_axisbelow(True)
    style(ax2)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(a.out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"minus_one.{ext}"), dpi=200)
    print("saved", os.path.join(a.out, "minus_one.png"))


if __name__ == "__main__":
    main()
