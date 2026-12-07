"""Draw the paper's comparison of size, object fraction and sphere diameter."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

OUT = Path(__file__).resolve().parent / "out"
SOURCE = OUT / "content_2026-11-13" / "results.csv"
FIGURE = OUT / "figures_paper_2026-11-23" / "content_time_ru.png"
METHODS = [
    ("fiji_localthickness", "ImageJ", "#242424", "o"),
    ("pi2_hildebrand", "pi2, раскраска шарами", "#b04b12", "s"),
    ("pi2_separable", "pi2, сепарабельный", "#2269a6", "^"),
]
PANELS = [
    ("size", "а) Размер массива", "Сторона массива, вокс.", [128, 192, 256, 384, 512]),
    ("fraction", "б) Доля объекта", "Доля вокселей объекта, %", [0, 10, 20, 30]),
    ("thickness", "в) Размер шаров", "Диаметр шара, вокс.", [4, 8, 16, 32, 64]),
]


def main():
    with SOURCE.open() as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8})
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True)
    for ax, (series, title, xlabel, ticks) in zip(axes, PANELS):
        for method, label, color, marker in METHODS:
            points = sorted((r for r in rows if r["series"] == series and r["method"] == method),
                            key=lambda r: int(r["value"]))
            x = [100 * float(r["object_fraction"]) if series == "fraction" else int(r["value"]) for r in points]
            times = [float(r["t_median"]) for r in points]
            samples = [list(map(float, r["t_all"].split())) for r in points]
            errors = [[t - min(s) for t, s in zip(times, samples)], [max(s) - t for t, s in zip(times, samples)]]
            ax.errorbar(x, times, yerr=errors, label=label, color=color, marker=marker, markersize=3.4,
                        linewidth=1.15, capsize=2, elinewidth=0.65)
        if series == "thickness":
            ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, labels=[str(tick) for tick in ticks])
        ax.set_yscale("log")
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel(xlabel)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", linewidth=0.45, alpha=0.4)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("Время, с")
    axes[0].yaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.3, 1, 3, 10]))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}".replace(".", ",")))
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", frameon=False, ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(FIGURE, dpi=440)
    plt.close(fig)


if __name__ == "__main__":
    main()
