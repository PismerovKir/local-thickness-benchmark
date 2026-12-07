"""Is "-1" useful when applied only where the structure is 1 voxel thick?

LT cannot tell a structure 1 voxel thick from one 2 voxels thick: both get 2. The neighbours can:
an object voxel whose two neighbours along x, y or z are both background is 1 voxel thick there
(outside the image counts as the object continuing). Variants of pi2 separable + cleanup:
  none      as is
  minus1    -1 everywhere (the colleague's convention)
  thin      -1 on the voxels 1 voxel thick
  thin_lt2  -1 on the voxels 1 voxel thick whose LT is 2 (the smallest value); the cleaned surface
            of thick objects (single voxels sticking out of it) is left alone
Checked (pi2 separable + cleanup) on the aligned shapes of thin_sweep.py (d = 1..20), random plates, rods and spheres
(d uniform in [1, 20], random orientation and sub-voxel position, as correction_fit.py), the analytic
suite (clean and with noise 0.3, edge cases), and sandstone volumes (--sandstone-method, default
pi2 Hildebrand + cleanup: it fits 1000^3 in memory): the share of object voxels each variant changes
(the true thickness is unknown there).

Example:
    .venv/bin/python bench/one_voxel_check.py --sandstone 500
Output: bench/out/one_voxel_check/ (or --out): thin.csv, random.csv, analytic.csv, sandstone.csv
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out", "one_voxel_check")
NAMES = ("none", "minus1", "thin", "thin_lt2")


def one_voxel(B):
    """Object voxels with background on both sides along x, y or z."""
    P = np.pad(B, 1, mode="edge")
    thin = (~P[:-2, 1:-1, 1:-1] & ~P[2:, 1:-1, 1:-1]) | (~P[1:-1, :-2, 1:-1] & ~P[1:-1, 2:, 1:-1]) \
        | (~P[1:-1, 1:-1, :-2] & ~P[1:-1, 1:-1, 2:])
    return thin & B


def variants(T, B, sel):
    """Corrected values on the selected voxels, per variant."""
    t = T[sel].astype(np.float64)
    thin = one_voxel(B)[sel]
    lt2 = thin & (t < 2.001)
    return {"none": t, "minus1": t - 1, "thin": t - thin, "thin_lt2": t - lt2}


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def aligned(lt):
    from thin_sweep import shape, PLATES, RODS
    n, m = 64, 16
    inner = np.zeros((n,) * 3, bool)
    inner[m:-m, m:-m, m:-m] = True
    rows = []
    for name in list(PLATES) + list(RODS) + ["sphere"]:
        for d in range(1, 21):
            B = shape(name, d, n)
            V = variants(lt(B), B, B if name == "sphere" else B & inner)
            rows.append(dict(shape=name, d=d, **{f"mean_{k}": round(float(v.mean()), 3) for k, v in V.items()},
                             **{f"mae_{k}": round(float(np.abs(v - d).mean()), 3) for k, v in V.items()}))
    return rows


def random_set(lt, count, n, seed):
    from correction_fit import random_shape, KINDS
    rng = np.random.default_rng(seed)
    per_shape = []
    for kind in KINDS:
        for _ in range(count):
            d = rng.uniform(1, 20)
            B = random_shape(kind, d, n, rng)
            if kind != "sphere":
                m = int(np.ceil(d)) + 2
                inner = np.zeros_like(B)
                inner[m:-m, m:-m, m:-m] = True
                sel = B & inner
            else:
                sel = B
            if sel.any():
                V = variants(lt(B), B, sel)
                per_shape.append((d, {k: float(np.abs(v - d).mean()) for k, v in V.items()}))
        print(f"  random: {count} {kind}s", flush=True)
    rows = []
    for lo, hi in ((1, 2), (2, 3), (3, 4), (4, 8), (8, 20)):
        group = [e for d, e in per_shape if lo <= d < hi]
        rows.append(dict(d_from=lo, d_to=hi, shapes=len(group),
                         **{f"mae_{k}": round(float(np.mean([e[k] for e in group])), 3) for k in NAMES}))
    return rows


def analytic_suite(lt):
    import analytic
    from analytic_eval import regions
    rows = []
    for noise in (0.0, 0.3):
        for name, (B, T, info) in analytic.suite(64, edge=noise == 0, noise=noise).items():
            if name in ("empty", "full"):
                continue
            L = lt(B)
            reg = regions(B, 64, info.get("true_diameter", info.get("true_max", 0)), name)
            ok = B & info.get("clean", B)
            row = dict(shape=name, noise=noise)
            for part in ("all", "surface"):
                sel = reg[part] & ok
                if sel.any():
                    for k, v in variants(L, B, sel).items():
                        row[f"{part}_mae_{k}"] = round(float(np.abs(v - T[sel]).mean()), 3)
            rows.append(row)
    return rows


def sandstone(lt, n, volumes_dir):
    import gc
    B = np.load(os.path.join(volumes_dir, f"vol_{n}.npy")).astype(bool, copy=False)
    T = lt(B)
    gc.collect()
    obj = int(B.sum())
    thin = one_voxel(B)
    lt2 = thin & (T < 2.001)
    row = dict(n=n, object_voxels=obj, share_lt2=round(float(((T < 2.001) & B).sum()) / obj, 5),
               share_changed_thin=round(float(thin.sum()) / obj, 5),
               share_changed_thin_lt2=round(float(lt2.sum()) / obj, 5),
               mean_lt_none=round(float(T[B].mean()), 4),
               mean_lt_thin_lt2=round(float((T[B].astype(np.float64) - lt2[B]).mean()), 4))
    return [row]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--count", type=int, default=150, help="random shapes of each kind")
    p.add_argument("--n", type=int, default=80, help="volume side for the random shapes")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--sandstone", type=int, nargs="*", default=[], help="sizes of prepared volumes")
    p.add_argument("--sandstone-method", default="pi2_hildebrand+clean",
                   help="method for the volumes (pi2 separable needs ~20 GB at 1000^3)")
    p.add_argument("--volumes-dir", default=os.path.join(HERE, "out", "volumes_sandstone"))
    p.add_argument("--out", default=OUT, help="output folder (default bench/out/one_voxel_check)")
    a = p.parse_args()

    import methods
    run = methods.function("pi2_separable+clean")
    lt = lambda B: np.asarray(run(B)[0])
    os.makedirs(a.out, exist_ok=True)

    rows = aligned(lt)
    write(os.path.join(a.out, "thin.csv"), rows)
    print("aligned shapes, mean |error| (averaged over shapes):")
    for lo, hi in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 20)):
        g = [r for r in rows if lo <= r["d"] <= hi]
        print(f"  d {lo}-{hi}: " + "  ".join(f"{k} {np.mean([r['mae_' + k] for r in g]):.2f}" for k in NAMES))

    rows = random_set(lt, a.count, a.n, a.seed)
    write(os.path.join(a.out, "random.csv"), rows)
    print("random shapes, mean |error|:")
    for r in rows:
        print(f"  d {r['d_from']}-{r['d_to']}: " + "  ".join(f"{k} {r['mae_' + k]:.2f}" for k in NAMES))

    rows = analytic_suite(lt)
    write(os.path.join(a.out, "analytic.csv"), rows)
    print("analytic suite, mean |error| over all voxels:")
    for r in rows:
        print(f"  {r['shape']:13s} noise {r['noise']:.1f}: " +
              "  ".join(f"{k} {r.get('all_mae_' + k, float('nan')):.2f}" for k in NAMES))

    run_s = methods.function(a.sandstone_method)
    rows = [dict(r, method=a.sandstone_method) for n in a.sandstone
            for r in sandstone(lambda B: np.asarray(run_s(B)[0]), n, a.volumes_dir)]
    if rows:
        write(os.path.join(a.out, "sandstone.csv"), rows)
        for r in rows:
            print("sandstone:", r)


if __name__ == "__main__":
    main()
