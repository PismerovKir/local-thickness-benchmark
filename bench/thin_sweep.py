"""Local thickness of thin and thick objects: plates, rods and spheres of thickness d = 1..20 voxels.

How far from d is the result for a structure d voxels thick, and does the error fall as d grows?
The exact local thickness is d everywhere inside each continuous shape. Shapes: plates along an axis,
at 45 degrees and along (1, 2, 3); rods along x and at 45 degrees; spheres. The centre is put at a
voxel centre for odd d and at a voxel corner for even d, so the axis-aligned shapes are exactly d
voxels across. Statistics over object voxels; for the shapes that go through the whole image, only
voxels farther than --margin from its faces (the image border cuts them).

Examples:
    .venv/bin/python bench/thin_sweep.py
    .venv/bin/python bench/thin_sweep.py --max-d 10 --methods pi2_separable+clean pi2_separable+clean-1
Output: bench/out/thin_sweep/results.csv (or --out): per shape, d and method the mean, median,
10th and 90th percentile of the local thickness and the mean error (mean - d).
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out", "thin_sweep")
PLATES = {"plate_x": (0, 0, 1), "plate_45": (0, 1, 1), "plate_123": (1, 2, 3)}     # normals (z, y, x)
RODS = {"rod_x": (0, 0, 1), "rod_45": (0, 1, 1)}                                   # axes (z, y, x)


def shape(name, d, n):
    c = n / 2 + (0.5 if d % 2 else 0.0)
    v = np.arange(n) + 0.5 - c
    P = np.stack(np.meshgrid(v, v, v, indexing="ij"), axis=-1)
    if name in PLATES:
        u = np.asarray(PLATES[name], float)
        return np.abs(P @ (u / np.linalg.norm(u))) < d / 2
    if name in RODS:
        u = np.asarray(RODS[name], float)
        t = P @ (u / np.linalg.norm(u))
        return (P ** 2).sum(-1) - t ** 2 <= (d / 2) ** 2
    return (P ** 2).sum(-1) <= (d / 2) ** 2                                       # sphere


def main():
    import methods
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=64, help="volume side")
    p.add_argument("--max-d", type=int, default=20)
    p.add_argument("--margin", type=int, default=16, help="voxels left out near the image faces")
    p.add_argument("--methods", nargs="+", default=["pi2_separable", "pi2_separable+clean", "pi2_separable+clean-1"])
    p.add_argument("--out", default=OUT, help="output folder (default bench/out/thin_sweep)")
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    m = a.margin
    inner = np.zeros((a.n,) * 3, bool)
    inner[m:-m, m:-m, m:-m] = True
    rows = []
    for name in list(PLATES) + list(RODS) + ["sphere"]:
        for d in range(1, a.max_d + 1):
            B = shape(name, d, a.n)
            sel = B if name == "sphere" else B & inner
            for method in a.methods:
                T, _ = methods.function(method)(B)
                v = np.asarray(T)[sel]
                rows.append(dict(shape=name, d=d, method=method, voxels=int(sel.sum()),
                                 mean=round(float(v.mean()), 3), median=round(float(np.median(v)), 3),
                                 p10=round(float(np.percentile(v, 10)), 3),
                                 p90=round(float(np.percentile(v, 90)), 3),
                                 mean_error=round(float(v.mean()) - d, 3)))
            print(f"{name:9s} d={d:2d}  " + "  ".join(f"{r['method']} {r['mean']}" for r in rows[-len(a.methods):]),
                  flush=True)
    with open(os.path.join(a.out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
