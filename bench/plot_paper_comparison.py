"""Rebuild figures 4, 6 and 7 from the saved benchmark inputs and measurements."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from methods import pi2_tmap

DATA = Path(__file__).resolve().parent / "out"
FIGURES = DATA / "figures_paper_2026-11-23"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SHAPES = {"plate": "пластины", "rod": "стержни", "sphere": "шары"}
METHODS = {
    "pi2_hildebrand": "pi2, Хильдебранд", "pi2_separable": "pi2, сепарабельный",
    "fiji_localthickness": "ImageJ", "ltedt": "ltedt", "porespy_dt25": "PoreSpy, 25 радиусов",
    "porespy_bf": "PoreSpy, перебор", "dahl_fast": "localthickness, fast", "ormir_noskel": "ORMIR_XCT",
}


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=440, facecolor="white")
    plt.close(fig)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e4e3df", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8, length=0)


def thin():
    with (DATA / "thin_sweep_2026-11-06/results.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == "pi2_separable+clean"]
    # First give each sampled shape equal weight regardless of its number of voxels.
    random_shapes = {k: [] for k in SHAPES}
    for path in sorted((DATA / "correction_fit_2026-11-12").glob("samples_*.npz")):
        with np.load(path) as samples:
            _, ids, counts = np.unique(samples["shape"], return_inverse=True, return_counts=True)
            diameters = np.bincount(ids, weights=samples["d"]) / counts
            errors = np.bincount(ids, weights=samples["lt"] - samples["d"]) / counts
            kinds = np.rint(np.bincount(ids, weights=samples["kind"]) / counts).astype(int)
            for j, kind in enumerate(SHAPES):
                random_shapes[kind].extend(zip(diameters[kinds == j], errors[kinds == j]))

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for j, (kind, label) in enumerate(SHAPES.items()):
        aligned = [r for r in rows if r["shape"].startswith(kind)]
        ds = sorted({int(r["d"]) for r in aligned})
        means = [np.mean([float(r["mean_error"]) for r in aligned if int(r["d"]) == d]) for d in ds]
        diameters, errors = np.asarray(random_shapes[kind]).T
        bins = np.floor(diameters)
        edges = np.unique(bins)
        binned = [errors[bins == edge].mean() for edge in edges]
        for ax, x, y in ((axes[0], ds, means), (axes[1], edges + 0.5, binned)):
            ax.plot(x, y, color=COLORS[j], marker=("o", "s", "^")[j], ms=4,
                    lw=1.6, mec="white", mew=0.7, label=label)
    for ax, title in zip(axes, ("а) фигуры по сетке", "б) случайный поворот и сдвиг")):
        ax.axhline(0, color="#52514e", lw=0.8, zorder=0)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("истинная толщина d, вокселей")
        ax.set_xticks(range(0, 21, 4))
        style(ax)
    axes[0].set_ylabel("τ − d, вокселей")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save(fig, "thin_error.png")


def sandstone():
    pore_mask = np.load(DATA / "volumes_sandstone/vol_250.npy")
    thickness, _ = pi2_tmap(pore_mask)
    mid = pore_mask.shape[0] // 2
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), layout="constrained")
    axes[0].imshow(~pore_mask[mid], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_title("Срез изображения (поры — чёрные)")
    section = np.ma.array(thickness[mid], mask=~pore_mask[mid])
    im = axes[1].imshow(section, cmap="viridis", interpolation="nearest")
    axes[1].set_title("Локальная толщина пор, вокселей")
    fig.colorbar(im, ax=axes[1], fraction=0.048, pad=0.03)
    for ax in axes:
        ax.set_axis_off()
    save(fig, "ct_slice.png")


def scaling():
    with (DATA / "scaling_sandstone_v4_idle_2026-11-05/results.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for color, (method, label) in zip(COLORS, METHODS.items()):
        series = sorted((r for r in rows if r["method"] == method), key=lambda r: int(r["n"]))
        sizes = [int(r["n"]) for r in series]
        times = [float(r["t_median"]) for r in series]
        rss_gb = [(float(r["rss_peak_sampled_mb"]) - float(r["rss_before_mb"])) * 2**20 / 1e9 for r in series]
        for ax, values in zip(axes, (times, rss_gb)):
            ax.plot(sizes, values, color=color, lw=1.5, marker="o", ms=3.5,
                    mec="white", mew=0.6, label=label)
    for ax, ylabel, title in zip(axes, ("Время, с", "Прирост RSS, ГБ"),
                                 ("а) время работы", "б) пиковая память")):
        ax.set(xscale="log", yscale="log", xlabel="размер изображения", ylabel=ylabel)
        ax.set_xticks([125, 250, 500, 1000], labels=["125³", "250³", "500³", "1000³"])
        ax.minorticks_off()
        ax.set_title(title, fontsize=9, loc="left")
        style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=7.5, frameon=False, loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    save(fig, "scaling.png")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8})
    thin()
    sandstone()
    scaling()
