"""Run time vs image content: what drives the cost - image size, object volume or thickness?

Objects are lattices of non-overlapping balls of diameter d (local thickness = d). Three series:
  fraction   256^3, d = 12, object fraction 2 ... 30 %           -> number of object voxels grows
  thickness  256^3, object fraction ~20 %, d = 4 ... 64          -> thickness grows, object volume ~fixed
  size       the same 128^3 block (d = 12, ~20 %) in an empty image of side 128 ... 512 -> only n grows
The pi2 paper (Miettinen et al. 2025) predicts time ~ n + |object| * <r> for the separable algorithm
and ~ n + (ridge points) * <r^3> for Hildebrand's.

Every (method, volume) runs in its own process (the worker of scaling.py: warm-up, up to 3 repeats,
sampled peak RAM) under the memory watchdog. A method that took longer than --max-time on one value
of a series is not run on the following (more expensive) values of that series.

Examples:
    .venv/bin/python bench/content.py --ij
    .venv/bin/python bench/content.py --only pi2_separable pi2_hildebrand
    .venv/bin/python bench/content.py --plot-only
Output: bench/out/content/ (or --out)  results.csv, content_time.png, content_memory.png;
the volumes stay in bench/out/content/volumes
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out", "content")
VOLS = os.path.join(OUT, "volumes")             # the volumes are made once and shared by every --out

# exact and fast enough on 256^3 objects up to d = 64; brute force / conventional ones would take hours
DEFAULT = ["fiji_localthickness", "colleague_lt", "pi2_separable", "pi2_hildebrand", "ormir_noskel",
           "dahl_fast", "porespy_dt25", "ltedt"]

SERIES = {   # name: (x-axis label, [(value, n, d, object fraction in the box, box side)])
    "fraction": ("object fraction, %", [(f, 256, 12, f / 100, 256) for f in (2, 5, 10, 20, 30)]),
    "thickness": ("ball diameter d = local thickness, voxels", [(d, 256, d, 0.2, 256) for d in (4, 8, 16, 32, 64)]),
    "size": ("image side n, voxels (same 128³ object inside)", [(n, n, 12, 0.2, 128) for n in (128, 192, 256, 384, 512)]),
}
FIELDS = ["series", "value", "method", "n", "object_voxels", "object_fraction", "max_thickness",
          "t_min", "t_median", "t_all", "rss_peak_sampled_mb", "status"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def lattice(n, d, fraction, box):
    """Balls of diameter d on a cubic lattice filling a centred box of side `box`; the spacing gives
    the wanted object fraction inside the box (pi d^3 / 6 per spacing^3, at most ~52 %)."""
    k = max(1, round(box / (d * (np.pi / (6 * fraction)) ** (1 / 3))))   # balls per axis
    while k > 1 and box / k <= d:                           # keep the balls apart
        k -= 1
    spacing = box / k
    first = (n - box) / 2 + spacing / 2                     # lattice centred in the box
    c = np.arange(n) + 0.5
    nearest = np.clip(np.round((c - first) / spacing), 0, k - 1) * spacing + first
    d2 = ((c - nearest) ** 2).astype(np.float32)
    return (d2[:, None, None] + d2[None, :, None] + d2[None, None, :]) <= (d / 2) ** 2


def volumes():
    """Write every volume once (and a small warm-up volume); return {(series, value): (path, n)}."""
    vdir = VOLS
    os.makedirs(vdir, exist_ok=True)
    warm = os.path.join(vdir, "warm.npy")
    if not os.path.exists(warm):
        np.save(warm, lattice(32, 20, 0.3, 32))
    paths = {}
    for s, (_, items) in SERIES.items():
        for value, n, d, frac, box in items:
            p = os.path.join(vdir, f"{s}_{value}.npy")
            if not os.path.exists(p):
                B = lattice(n, d, frac, box)
                np.save(p, B)
                log(f"volume {s} = {value}: {n}^3, d = {d}, object fraction {B.mean():.3f}")
            paths[(s, value)] = (p, n)
    return paths, warm


def run(a):
    import methods
    from procguard import run_guarded
    names = a.only or [m for m in DEFAULT if (a.ij or not methods.needs_fiji(m)) and methods.is_on(m)]
    names = [m for m in names if m not in a.skip]
    paths, warm = volumes()
    csv_path = os.path.join(OUT, "results.csv")
    done = {}
    if os.path.exists(csv_path):
        done = {(r["series"], r["value"], r["method"]): r for r in csv.DictReader(open(csv_path))}
    log(f"{len(names)} methods x {len(paths)} volumes, memory limit {a.mem_limit_gb} GB -> {OUT}")
    for s, (_, items) in SERIES.items():
        for m in names:
            too_slow = False
            for value, *_ in items:
                key = (s, str(value), m)
                if key in done:
                    r = done[key]
                    too_slow = too_slow or r["status"] != "ok" or float(r["t_median"]) > a.max_time
                    continue
                if too_slow:
                    log(f"  {s} = {value}: {m} skipped (previous value too slow or failed)")
                    continue
                vol, n = paths[(s, value)]
                log(f"  {s} = {value}: {m}")
                res = {}

                def on_line(line):
                    if line.startswith("RESULT "):
                        res.update(json.loads(line[7:]))
                cmd = [sys.executable, os.path.join(HERE, "scaling.py"), "--worker", m, str(n), "--mode", "content",
                       "--volume", vol, "--warm-volume", warm, "--repeat-cutoff", "60"] + (["--ij"] if a.ij else [])
                status, rc, peak, wall = run_guarded(cmd, a.timeout, a.mem_limit_gb, on_line)
                if status == "ok" and not res:
                    status = "error"
                row = {"series": s, "value": value, "method": m, "n": n, "status": status}
                if res:
                    row.update({k: res[k] for k in ("object_fraction", "max_thickness", "t_min", "t_median",
                                                    "t_all", "rss_peak_sampled_mb")})
                    row["object_voxels"] = int(round(res["object_fraction"] * n ** 3))
                log(f"      {status}: {res.get('t_median', float('nan'))} s, peak RAM {peak:.1f} GB")
                new = not os.path.exists(csv_path)
                with open(csv_path, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=FIELDS)
                    if new:
                        w.writeheader()
                    w.writerow({k: row.get(k, "") for k in FIELDS})
                too_slow = status != "ok" or res.get("t_median", 0) > a.max_time


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from methods import label
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    rows = [r for r in csv.DictReader(open(os.path.join(OUT, "results.csv"))) if r["status"] == "ok"]
    meths = [m for m in DEFAULT if any(r["method"] == m for r in rows)]
    meths += sorted({r["method"] for r in rows} - set(meths))
    for key, fname, ylab, conv in [("t_median", "content_time.png", "time, s (median of repeats)", 1),
                                   ("rss_peak_sampled_mb", "content_memory.png", "peak memory, GB", 1 / 1024)]:
        fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
        for ax, (s, (xlab, items)) in zip(axes, SERIES.items()):
            for j, m in enumerate(meths):
                pts = sorted((float(r["value"]), float(r[key]) * conv) for r in rows if r["series"] == s and r["method"] == m)
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=colors[j % 8], marker=markers[j % 8],
                            markersize=7, linewidth=2, label=label(m))
            xs = [v for v, *_ in items]
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xticks(xs); ax.set_xticklabels([str(v) for v in xs]); ax.minorticks_off()
            ax.set_xlabel(xlab)
            ax.set_title({"fraction": "more object voxels (256³, d = 12)",
                          "thickness": "thicker structures (256³, ~20 % object)",
                          "size": "larger empty image (same object)"}[s], fontsize=11)
            ax.grid(True, color="#e4e3df", linewidth=0.8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[0].set_ylabel(ylab)
        axes[0].legend(fontsize=8, frameon=False, loc="upper left")
        fig.suptitle("What drives the cost: object volume, thickness or image size", fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, fname), dpi=130)
        plt.close(fig)
        log(f"saved {os.path.join(OUT, fname)}")


def main():
    global OUT
    from procguard import available_ram_gb
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ij", action="store_true", help="also ImageJ/Fiji plugins")
    p.add_argument("--only", nargs="+", help=f"methods to run (default: {' '.join(DEFAULT)})")
    p.add_argument("--skip", nargs="+", default=[])
    p.add_argument("--max-time", type=float, default=120, help="s; slower methods skip the rest of a series")
    p.add_argument("--timeout", type=float, default=900, help="kill a single run after this (s)")
    p.add_argument("--mem-limit-gb", type=float, default=round(0.85 * available_ram_gb(), 1))
    p.add_argument("--plot-only", action="store_true")
    p.add_argument("--out", default=OUT, help="output folder (default bench/out/content)")
    a = p.parse_args()
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    if not a.plot_only:
        run(a)
    plot()


if __name__ == "__main__":
    main()
