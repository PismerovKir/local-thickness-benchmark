"""Can a smooth correction f(LT) replace the colleague's "-1"? Fit one and check it.

On a voxel grid the ImageJ local thickness takes only the values 2*sqrt(k) >= 2, so a structure
1 voxel thick gets 2; "-1" fixes that but makes thick round shapes 1 voxel too small. The candidate

    f(t) = t - c_inf - (c_2 - c_inf) * exp(-(t - 2) / s),     f(2) = 2 - c_2,  f(t) -> t - c_inf,

subtracts c_2 at the smallest value and fades to c_inf for thick structures (increasing if c_2 > c_inf).

1. Random shapes: plates, rods (infinite cylinders) and spheres of thickness d uniform in
   [--d-min, --d-max] voxels, with random orientation and a random sub-voxel position, in --n^3
   volumes. The exact local thickness is d at every voxel inside. LT: pi2 separable + cleanup.
   Up to --per-shape voxels per shape are kept (at random); for plates and rods only voxels farther
   than d + 2 from the image faces (what lies beyond the image does not matter there).
2. f is fitted by least squares on the first set (--seed), every shape weighted equally; for
   comparison also a constant shift and f with c_inf = 0.
   The error LT - d by d and by kind of shape is reported too: it shows what f(LT) cannot remove.
3. Checked on a second random set (--seed + 1), on the aligned shapes of thin_sweep.py (d = 1..20)
   and on the analytic suite 64^3 (analytic.py, clean and with boundary noise 0.3): bias and mean
   |error| without correction, with -1, with the constant shift and with f.

Example:
    .venv/bin/python bench/correction_fit.py
Output: bench/out/correction_fit/ (or --out): params.json, random.csv (errors by d), kinds.csv (LT - d
by d and kind), thin.csv, analytic.csv, samples_<seed>.npz (sampled voxels: LT, d, shape index, kind).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out", "correction_fit")
KINDS = ("plate", "rod", "sphere")


def f(t, c2, cinf, s):
    t = np.asarray(t)
    return t - cinf - (c2 - cinf) * np.exp(-np.maximum(t - 2, 0) / s)


def random_shape(kind, d, n, rng):
    u = rng.normal(size=3)
    u /= np.linalg.norm(u)
    c = n / 2 + rng.random(3)                           # random sub-voxel position of the centre
    v = np.arange(n, dtype=np.float64) + 0.5
    Z, Y, X = np.meshgrid(v - c[0], v - c[1], v - c[2], indexing="ij")
    if kind == "plate":
        return np.abs(Z * u[0] + Y * u[1] + X * u[2]) < d / 2
    r2 = Z ** 2 + Y ** 2 + X ** 2
    if kind == "rod":
        return r2 - (Z * u[0] + Y * u[1] + X * u[2]) ** 2 <= (d / 2) ** 2
    return r2 <= (d / 2) ** 2


def sample(seed, count, n, d_min, d_max, per_shape, lt):
    """count shapes of each kind -> sampled voxels (LT, d, shape index, kind index)."""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("lt", "d", "shape", "kind")}
    i = 0
    for k, kind in enumerate(KINDS):
        for _ in range(count):
            d = rng.uniform(d_min, d_max)
            B = random_shape(kind, d, n, rng)
            if kind != "sphere":
                m = int(np.ceil(d)) + 2
                inner = np.zeros_like(B)
                inner[m:-m, m:-m, m:-m] = True
                sel = B & inner
            else:
                sel = B
            if not sel.any():
                continue
            v = lt(B)[sel]
            if v.size > per_shape:
                v = rng.choice(v, per_shape, replace=False)
            out["lt"].append(v.astype(np.float64))
            out["d"].append(np.full(v.size, d))
            out["shape"].append(np.full(v.size, i))
            out["kind"].append(np.full(v.size, k))
            i += 1
        print(f"  seed {seed}: {count} {kind}s", flush=True)
    return {k: np.concatenate(v) for k, v in out.items()}


def weights(shape):
    """Every shape weighs the same, whatever its number of voxels."""
    counts = np.bincount(shape)
    return 1.0 / counts[shape]


def fit(S):
    from scipy.optimize import least_squares
    t, d, w = S["lt"], S["d"], weights(S["shape"])
    sw = np.sqrt(w)
    full = least_squares(lambda p: sw * (f(t, *p) - d), x0=(1.0, 0.0, 1.0),
                         bounds=([0, -1, 0.05], [1.9, 1, 50])).x
    zero = least_squares(lambda p: sw * (f(t, p[0], 0.0, p[1]) - d), x0=(1.0, 1.0),
                         bounds=([0, 0.05], [1.9, 50])).x
    const = float(np.sum(w * (t - d)) / np.sum(w))
    return dict(f=dict(c2=full[0], cinf=full[1], s=full[2]),
                f_cinf0=dict(c2=zero[0], cinf=0.0, s=zero[1]),
                const=const)


def variants(P):
    return {"none": lambda t: t,
            "minus1": lambda t: t - 1,
            "const": lambda t: t - P["const"],
            "f_cinf0": lambda t: f(t, **P["f_cinf0"]),
            "f": lambda t: f(t, **P["f"])}


def by_kind(S, d_min, d_max):
    """Mean LT - d per shape (no correction), averaged over the shapes of each kind in d bins."""
    shape, cnt = S["shape"], np.bincount(S["shape"])
    d_of = np.bincount(shape, weights=S["d"]) / cnt
    kind_of = np.bincount(shape, weights=S["kind"]) / cnt
    err = np.bincount(shape, weights=S["lt"] - S["d"]) / cnt
    edges = [b for b in (1, 2, 3, 4, 6, 8, 12, 16, 20) if d_min <= b <= d_max]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        row = dict(d_from=lo, d_to=hi)
        for k, kind in enumerate(KINDS):
            s = (d_of >= lo) & (d_of < hi) & (kind_of == k)
            row[kind] = round(float(err[s].mean()), 3) if s.any() else ""
        rows.append(row)
    return rows


def by_bins(S, V, d_min, d_max):
    """Mean error and mean |error| per shape, averaged over the shapes in each d bin of width 1."""
    rows = []
    shape, d = S["shape"], S["d"]
    d_of = np.bincount(shape, weights=d) / np.bincount(shape)
    edges = np.arange(np.floor(d_min), np.ceil(d_max) + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        shapes = np.flatnonzero((d_of >= lo) & (d_of < hi))
        if shapes.size == 0:
            continue
        row = dict(d_from=lo, d_to=hi, shapes=shapes.size)
        for name, g in V.items():
            e = g(S["lt"]) - d
            cnt = np.bincount(shape)
            bias = np.bincount(shape, weights=e) / cnt
            mae = np.bincount(shape, weights=np.abs(e)) / cnt
            row[f"bias_{name}"] = round(float(bias[shapes].mean()), 3)
            row[f"mae_{name}"] = round(float(mae[shapes].mean()), 3)
        rows.append(row)
    return rows


def thin(V, lt):
    from thin_sweep import shape, PLATES, RODS
    n, m = 64, 16
    inner = np.zeros((n,) * 3, bool)
    inner[m:-m, m:-m, m:-m] = True
    rows = []
    for name in list(PLATES) + list(RODS) + ["sphere"]:
        for d in range(1, 21):
            B = shape(name, d, n)
            v = lt(B)[B if name == "sphere" else B & inner].astype(np.float64)
            row = dict(shape=name, d=d)
            for k, g in V.items():
                row[f"mean_{k}"] = round(float(g(v).mean()), 3)
                row[f"mae_{k}"] = round(float(np.abs(g(v) - d).mean()), 3)
            rows.append(row)
    return rows


def analytic_suite(V, lt):
    import analytic
    from analytic_eval import regions
    rows = []
    for noise in (0.0, 0.3):
        for name, (B, T, info) in analytic.suite(64, edge=noise == 0, noise=noise).items():
            if name in ("empty", "full"):
                continue
            L = lt(B).astype(np.float64)
            clean = info.get("clean", B)
            ok = B & clean                                  # with noise: voxels of both shapes
            diam = info.get("true_diameter", info.get("true_max", 0))
            reg = regions(B, 64, diam, name)
            row = dict(shape=name, noise=noise)
            for part in ("all", "interior", "surface"):
                sel = reg[part] & ok
                if not sel.any():
                    continue
                for k, g in V.items():
                    e = g(L[sel]) - T[sel]
                    row[f"{part}_bias_{k}"] = round(float(e.mean()), 3)
                    row[f"{part}_mae_{k}"] = round(float(np.abs(e).mean()), 3)
            rows.append(row)
    return rows


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=80, help="volume side for the random shapes")
    p.add_argument("--count", type=int, default=200, help="random shapes of each kind per set")
    p.add_argument("--d-min", type=float, default=1.0)
    p.add_argument("--d-max", type=float, default=20.0)
    p.add_argument("--per-shape", type=int, default=3000, help="voxels kept per random shape")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--method", default="pi2_separable+clean")
    p.add_argument("--out", default=OUT, help="output folder (default bench/out/correction_fit)")
    a = p.parse_args()

    import methods
    run = methods.function(a.method)
    lt = lambda B: np.asarray(run(B)[0])
    os.makedirs(a.out, exist_ok=True)

    sets = {}
    for seed in (a.seed, a.seed + 1):
        path = os.path.join(a.out, f"samples_{seed}.npz")
        if os.path.exists(path):
            sets[seed] = dict(np.load(path))
        else:
            sets[seed] = sample(seed, a.count, a.n, a.d_min, a.d_max, a.per_shape, lt)
            np.savez_compressed(path, **sets[seed])

    P = fit(sets[a.seed])
    with open(os.path.join(a.out, "params.json"), "w") as f:
        json.dump(dict(P, method=a.method, n=a.n, count=a.count, d_min=a.d_min, d_max=a.d_max,
                       seed=a.seed), f, indent=2)
    print("fitted:", json.dumps(P), flush=True)
    V = variants(P)

    rows = by_bins(sets[a.seed + 1], V, a.d_min, a.d_max)
    write(os.path.join(a.out, "random.csv"), rows)
    print("\nsecond random set, mean |error| by d:", flush=True)
    print("  d      " + "  ".join(f"{k:>8s}" for k in V))
    for r in rows:
        print(f"  {r['d_from']:4.0f}-{r['d_to']:<3.0f}" + "  ".join(f"{r['mae_' + k]:8.3f}" for k in V))
    rows = by_kind(sets[a.seed + 1], a.d_min, a.d_max)
    write(os.path.join(a.out, "kinds.csv"), rows)
    print("\nsecond random set, LT - d without correction, by kind:", flush=True)
    for r in rows:
        print(f"  d {r['d_from']:2d}-{r['d_to']:<2d}" + "".join(f"  {k} {r[k]:+.2f}" for k in KINDS))
    write(os.path.join(a.out, "thin.csv"), thin(V, lt))
    rows = analytic_suite(V, lt)
    write(os.path.join(a.out, "analytic.csv"), rows)
    print("\nanalytic suite, mean |error| over all voxels:", flush=True)
    for r in rows:
        print(f"  {r['shape']:13s} noise {r['noise']:.1f}" +
              "  ".join(f"{r.get('all_mae_' + k, float('nan')):8.3f}" for k in V))


if __name__ == "__main__":
    main()
