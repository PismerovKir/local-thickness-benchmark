"""Plot run time vs image size (log-log) from bench/scaling.py results.

The slope of a straight line on a log-log plot is the exponent k in t ~ n^k,
i.e. the measured complexity in the volume side n (Dahl & Dahl, Fig. 10).
Slopes are fitted on points with t >= --min-time, where fixed overheads
no longer dominate.

Examples:
    .venv/bin/python bench/plot_scaling.py                          # bench/out/scaling_scaled
    .venv/bin/python bench/plot_scaling.py bench/out/scaling_fixed

Output (in the results folder): scaling.png, slopes.csv
"""
import argparse
import csv
import os

import numpy as np

from methods import is_on, label

HERE = os.path.dirname(os.path.abspath(__file__))

# panels keep <= 8 series each; colours are fixed per method, never re-assigned
PANELS = [
    ("ImageJ / Fiji and colleague's code", ["fiji_localthickness", "fiji_localthickness_nomask", "bonej_thickness",
                                    "fast_thickmap", "colleague_lt", "colleague_lt_solid"]),
    ("Exact: Python / C++", ["pi2_separable", "pi2_hildebrand", "nguyen_bruteforce", "porespy_bf",
                             "porespy_imj", "ormir_noskel", "ormir", "dahl_conventional"]),
    ("Approximate", ["dahl_fast", "dahl_scaled0.5", "porespy_dt25", "ltedt"]),
]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", nargs="?", default=os.path.join(HERE, "out", "scaling_scaled"))
    p.add_argument("--min-time", type=float, default=0.05)
    p.add_argument("--mem-folder", help="take memory numbers from this results folder (default: same)")
    p.add_argument("--fit-min-n", type=int, default=96,
                   help="fit the slope only on sizes >= this (small sizes are dominated by overheads)")
    a = p.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in csv.DictReader(open(os.path.join(a.folder, "results.csv"))) if r["status"] == "ok"]
    data = {}
    for r in rows:
        data.setdefault(r["method"], []).append((int(r["n"]), float(r["t_median"]), float(r["rss_peak_mb"] or 0)))
    for m in data:
        data[m].sort()
    mode = rows[0]["mode"] if rows else "?"

    slopes = []
    # only methods switched on in methods.METHODS
    panels = [(t, [m for m in ms if m in data and is_on(m)]) for t, ms in PANELS]
    other = [m for m in data if is_on(m) and not any(m in ms for _, ms in PANELS)]
    if other:
        panels.append(("Other", other[:8]))
    panels = [pp for pp in panels if pp[1]]

    ns_all = sorted({n for v in data.values() for n, _, _ in v})
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5.6), sharey=True, squeeze=False)
    for ax, (title, ms) in zip(axes[0], panels):
        for j, m in enumerate(ms):
            n = np.array([x[0] for x in data[m]], float)
            t = np.array([x[1] for x in data[m]], float)
            sel = (t >= a.min_time) & (n >= a.fit_min_n)
            k = np.polyfit(np.log(n[sel]), np.log(t[sel]), 1)[0] if sel.sum() >= 2 else np.nan
            k_last = (np.log(t[-1] / t[-2]) / np.log(n[-1] / n[-2])) if len(n) >= 2 else np.nan
            slopes.append((m, k, int(sel.sum()), int(n.max()), k_last, int(n[-2]) if len(n) >= 2 else 0))
            ax.plot(n, t, color=COLORS[j], marker=MARKERS[j], markersize=7, linewidth=2, label=label(m))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ns_all)
        ax.set_xticklabels([str(v) for v in ns_all])
        ax.minorticks_off()
        ax.grid(True, which="major", color="#dddddd", linewidth=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("cube side n, voxels (volume n³)")
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    axes[0][0].set_ylabel("time, s (median of repeats)")
    what = {"scaled": "structure grows with the volume (thickness ~ n)",
            "fixed": "fixed structure size",
            "sandstone": "sandstone sample 1000³ and its downscaled copies"}.get(mode, mode)
    fig.suptitle(f"Run time vs image size; {what}", fontsize=12)
    fig.tight_layout()
    out = os.path.join(a.folder, "scaling.png")
    fig.savefig(out, dpi=130)

    with open(os.path.join(a.folder, "slopes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", f"slope_k_n_ge_{a.fit_min_n}", "points_used", "max_n", "slope_last_pair", "last_pair"])
        for m, k, c, nmax, kl, nprev in sorted(slopes, key=lambda x: (np.nan_to_num(x[1], nan=99))):
            w.writerow([m, round(float(k), 3) if np.isfinite(k) else "", c, nmax,
                        round(float(kl), 3) if np.isfinite(kl) else "", f"{nprev}->{nmax}"])
    print(f"saved {out}")
    print(f"saved {os.path.join(a.folder, 'slopes.csv')}")
    for m, k, c, nmax, kl, nprev in sorted(slopes, key=lambda x: np.nan_to_num(x[1], nan=99)):
        ks = f"{k:5.2f}" if np.isfinite(k) else "  n/a"
        print(f"  {m:28s} k = {ks}  ({c} points, n>={a.fit_min_n}, up to {nmax}^3);  last pair {nprev}->{nmax}: {kl:5.2f}")

    # ---- memory: extra peak RSS over the state just before the computation ----------
    mem = {}
    mem_rows = rows
    if a.mem_folder:
        mem_rows = [r for r in csv.DictReader(open(os.path.join(a.mem_folder, "results.csv"))) if r["status"] == "ok"]
    for r in mem_rows:
        try:
            if r.get("rss_peak_sampled_mb"):
                # RSS sampled during the timed calls; the C++ brute force runs as a child process
                extra = float(r["rss_peak_sampled_mb"]) - float(r["rss_before_mb"])
                if r["method"] == "nguyen_bruteforce":
                    extra += float(r["child_rss_peak_mb"] or 0)
            else:
                extra = float(r["rss_peak_mb"]) - float(r["rss_before_mb"])
        except (TypeError, ValueError, KeyError):
            continue
        # maximum memory of the process during the computation (the C++ brute force: + its child)
        total = float(r.get("rss_peak_sampled_mb") or r["rss_peak_mb"])
        if r["method"] == "nguyen_bruteforce":
            total += float(r.get("child_rss_peak_mb") or 0)
        mem.setdefault(r["method"], []).append((int(r["n"]), extra, total))
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5.2), sharey=True, squeeze=False)
    for ax, (title, ms) in zip(axes[0], panels):
        for j, m in enumerate(ms):
            if m not in mem:
                continue
            v = sorted(mem[m])
            n = np.array([x[0] for x in v], float)
            gb = np.array([x[2] for x in v]) / 1024                # maximum memory of the process, GB
            ax.plot(n, gb, color=COLORS[j], marker=MARKERS[j], markersize=7, linewidth=2, label=label(m))
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks(ns_all); ax.set_xticklabels([str(v) for v in ns_all]); ax.minorticks_off()
        ax.grid(True, which="major", color="#dddddd", linewidth=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("cube side n, voxels")
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    axes[0][0].set_ylabel("peak memory, GB")
    fig.suptitle(f"Peak RAM of the process during the computation; {what}", fontsize=12)
    fig.tight_layout()
    out2 = os.path.join(a.folder, "memory.png")
    fig.savefig(out2, dpi=130)
    with open(os.path.join(a.folder, "memory.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "n", "extra_peak_mb", "bytes_per_voxel", "rss_peak_mb"])
        for m in sorted(mem):
            for n_, e, pk in sorted(mem[m]):
                w.writerow([m, n_, round(e, 1), round(e * 2**20 / n_**3, 2), round(pk, 1)])
    print(f"saved {out2}")


if __name__ == "__main__":
    main()
