"""Figures and tables for bench/analytic_eval.py results.

Writes into bench/out/analytic_n<N>[_noise<p>]/:
  summary_mae.png        heatmap: mean |error| per method and shape (all voxels / interior / surface)
  summary_bias.png       heatmap: mean signed error (bias)
  errors_<shape>.png     error maps (middle z-slice) of every method, plus the analytic LT
  profile_cone_x.png     LT along the cone axis: analytic vs selected methods (steps, offsets)
  profile_sphere.png     LT along a sphere diameter
  metrics.xlsx           tables (all / interior / surface / inner, boundary test)

Example:  .venv/bin/python bench/analytic_plots.py [--n 64] [--noise 0.3]
"""
import argparse
import csv
import os

import numpy as np

from methods import is_on, label

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPES = ["sphere", "cube", "cylinder_x", "cylinder_45", "cone_x", "cone_45",
          "single_voxel", "plate_1", "line_1", "empty", "full"]
SHAPE_NAME = {"sphere": "sphere", "cube": "cube", "cylinder_x": "cylinder ‖x", "cylinder_45": "cylinder 45°",
              "cone_x": "cone ‖x", "cone_45": "cone 45°", "single_voxel": "one voxel",
              "plate_1": "plate 1 vx", "line_1": "line 1 vx", "empty": "empty", "full": "full image"}
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
PROFILE_METHODS = ["fiji_localthickness", "colleague_lt", "pi2_separable", "dahl_conventional",
                   "dahl_fast", "porespy_dt25", "ltedt"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--noise", type=float, default=0.0, help="the same value as in analytic_eval.py")
    p.add_argument("--out", help="folder written by analytic_eval.py")
    a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = os.path.abspath(a.out) if a.out else os.path.join(
        HERE, "out", f"analytic_n{a.n}" + (f"_noise{a.noise:g}" if a.noise > 0 else ""))
    allrows = list(csv.DictReader(open(os.path.join(d, "metrics.csv"))))
    rows = [r for r in allrows if r.get("status", "ok") == "ok"]
    failed = {(r["method"], r["shape"]): r["status"] for r in allrows if r.get("status", "ok") != "ok"}
    shapes = [s for s in SHAPES if any(r["shape"] == s for r in rows)]
    meths = []
    for r in allrows:
        if r["method"] not in meths and is_on(r["method"]):   # only methods switched on
            meths.append(r["method"])
    val = {(r["method"], r["shape"]): r for r in rows}

    def grid(key):
        return np.array([[float(val[(m, s)][key]) if (m, s) in val else np.nan for s in shapes] for m in meths])

    # ---------- heatmaps ----------------------------------------------------------------
    def heat(keys, titles, fname, cmap, vmin, vmax, fmt):
        fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys) + 1.5, 0.42 * len(meths) + 2), squeeze=False)
        for ax, key, title in zip(axes[0], keys, titles):
            G = grid(key)
            im = ax.imshow(G, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
            ax.set_xticks(range(len(shapes)))
            ax.set_xticklabels([SHAPE_NAME[s] for s in shapes], rotation=35, ha="right")
            ax.set_yticks(range(len(meths)))
            ax.set_yticklabels([label(m) for m in meths] if ax is axes[0][0] else [""] * len(meths))
            for i in range(len(meths)):
                for j in range(len(shapes)):
                    if np.isfinite(G[i, j]):
                        light = abs(G[i, j] - (vmin + vmax) / 2) > 0.3 * (vmax - vmin)
                        ax.text(j, i, fmt.format(G[i, j]), ha="center", va="center", fontsize=7,
                                color="white" if light else "#222222")
                    elif (meths[i], shapes[j]) in failed:
                        ax.text(j, i, {"oom": "memory", "timeout": "time"}.get(failed[(meths[i], shapes[j])], "error"),
                                ha="center", va="center", fontsize=6, color="#b00000")
            ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02, pad=0.01)
        fig.savefig(os.path.join(d, fname), dpi=130, bbox_inches="tight")
        plt.close(fig)

    heat(["all_mae", "interior_mae", "surface_mae", "all_max_abs"],
         ["mean |error|, all voxels", "mean |error|, interior (deeper than 2.5)",
          "mean |error|, surface", "max |error|"],
         "summary_mae.png", "Blues", 0, 4, "{:.2f}")
    heat(["all_bias", "interior_bias", "surface_bias"],
         ["mean signed error, all", "signed, interior", "signed, surface"],
         "summary_bias.png", "RdBu_r", -3, 3, "{:+.2f}")

    # ---------- error maps per shape --------------------------------------------------------
    for s in shapes:
        R = np.load(os.path.join(d, f"results_{s}.npz"))
        B, T = R["B"], R["analytic"]
        z = a.n // 2
        if not B[z].any():          # empty image, or nothing in the middle slice
            continue
        ms = [m for m in meths if m in R.files]
        k = len(ms) + 1
        cols = 5
        rows_ = int(np.ceil(k / cols))
        fig, axes = plt.subplots(rows_, cols, figsize=(3.1 * cols, 3.0 * rows_))
        axes = axes.ravel()
        im0 = axes[0].imshow(np.where(B[z], T[z], np.nan), cmap="Blues", vmin=0, vmax=T.max())
        axes[0].set_title("analytic (LT)", fontsize=9)
        fig.colorbar(im0, ax=axes[0], fraction=0.046)
        for ax, m in zip(axes[1:], ms):
            E = np.where(B[z], R[m][z] - T[z], np.nan)
            im = ax.imshow(E, cmap="RdBu_r", vmin=-3, vmax=3)
            e = (R[m] - T)[B]
            ax.set_title(f"{label(m)}\nmean |e| {np.abs(e).mean():.2f}, max {np.abs(e).max():.1f}", fontsize=8)
        for ax in axes:
            ax.set_xticks([]); ax.set_yticks([])
        for ax in axes[k:]:
            ax.axis("off")
        fig.colorbar(im, ax=axes.tolist(), fraction=0.015, pad=0.01, label="method − analytic, voxels")
        fig.suptitle(f"{SHAPE_NAME[s]}: deviation from the analytic LT, slice z = {z} "
                     "(red: method overestimates, blue: underestimates)", fontsize=11)
        fig.savefig(os.path.join(d, f"errors_{s}.png"), dpi=110, bbox_inches="tight")
        plt.close(fig)

    # ---------- profiles --------------------------------------------------------------------
    def profile(s, title, fname):
        if s not in shapes:
            return
        R = np.load(os.path.join(d, f"results_{s}.npz"))
        z = y = a.n // 2
        B = R["B"][z, y]
        x = np.arange(a.n)[B]
        fig, ax = plt.subplots(figsize=(9, 4.6))
        ax.plot(x, R["analytic"][z, y][B], color="#222222", linewidth=2.5, label="analytic")
        for j, m in enumerate([m for m in PROFILE_METHODS if m in R.files]):
            ax.plot(x, R[m][z, y][B], color=CAT[j], linewidth=1.6, marker="o", markersize=3, label=label(m))
        ax.set_xlabel("x, voxel (line through the object centre)")
        ax.set_ylabel("LT (diameter), voxels")
        ax.set_title(title)
        ax.grid(True, color="#e5e5e5")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=8, frameon=False, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(d, fname), dpi=130)
        plt.close(fig)

    profile("cone_x", "Cone along x: LT along the axis (base left, apex right)", "profile_cone_x.png")
    profile("sphere", "Sphere: LT along a diameter (analytic value is constant)", "profile_sphere.png")

    # ---------- xlsx --------------------------------------------------------------------
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    wb = Workbook(); wb.remove(wb.active)
    for key, title in [("all_mae", "mean |e| all"), ("all_max_abs", "max |e| all"), ("all_bias", "bias all"),
                       ("interior_mae", "mean |e| interior"), ("surface_mae", "mean |e| surface"),
                       ("inner_mae", "mean |e| away from edges"), ("time_s", "time, s")]:
        ws = wb.create_sheet(title)
        ws.append(["Method"] + [SHAPE_NAME[s] for s in shapes])
        for c in ws[1]:
            c.font = Font(name="Arial", bold=True); c.fill = PatternFill("solid", fgColor="DDE6F0")
        G = grid(key)
        for m, g in zip(meths, G):
            cells = []
            for s_, v in zip(shapes, g):
                if key.startswith("inner_") and not s_.startswith("cylinder"):
                    cells.append(None)          # only through cylinders touch the image border
                else:
                    cells.append(None if not np.isfinite(v) else round(float(v), 3))
            ws.append([label(m)] + cells)
        if key.startswith("inner_"):
            ws.append([])
            ws.append(["Only for the through cylinders: they touch the image border. The sphere, cube and cones lie "
                       "entirely inside the image, so this value is not needed for them."])
        ws.column_dimensions["A"].width = 30
        ws.append([])
        ws.append([f"Values are diameters in voxels; e = method − analytic. Source: {os.path.relpath(d, os.path.dirname(HERE))}/metrics.csv"])
    # surface noise: share of surface voxels whose LT is below half of the analytic value
    from scipy.ndimage import binary_erosion
    ws = wb.create_sheet("surface noise, %")
    ws.append(["Method"] + [SHAPE_NAME[s_] for s_ in shapes])
    for c in ws[1]:
        c.font = Font(name="Arial", bold=True); c.fill = PatternFill("solid", fgColor="DDE6F0")
    noise = {}
    for s_ in shapes:
        R = np.load(os.path.join(d, f"results_{s_}.npz"))
        Bm, Tt = R["B"], R["analytic"]
        surf = Bm & ~binary_erosion(np.pad(Bm, 1), structure=np.ones((3, 3, 3)))[1:-1, 1:-1, 1:-1]
        for m in meths:
            if m in R.files:
                noise[(m, s_)] = (round(100.0 * float(((R[m] < 0.5 * Tt) & surf).sum()) / float(surf.sum()), 2)
                                  if surf.any() else None)
    for m in meths:
        ws.append([label(m)] + [noise.get((m, s_)) for s_ in shapes])
    ws.column_dimensions["A"].width = 30
    ws.append([])
    ws.append(["Share of the shape's surface voxels whose thickness is below half of the true value "
               "(\"noise\" of small values on the boundary), %."])
    bpath = os.path.join(d, "boundary.csv")
    if os.path.exists(bpath):
        ws = wb.create_sheet("image border")
        b = list(csv.DictReader(open(bpath)))
        ws.append(["Method", "true diameter", "median on border slices", "minimum on border slices",
                   "median in the middle"])
        for r in b:
            ws.append([r["method"]] + [round(float(r[k]), 2) for k in list(r.keys())[1:]])
        ws.column_dimensions["A"].width = 30
    wb.save(os.path.join(d, "metrics.xlsx"))
    print("saved figures and metrics.xlsx in", d)


if __name__ == "__main__":
    main()
