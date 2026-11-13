""""-1 only where the structure is 1 voxel thick" (cleanup.minus_one_thin): accuracy on layered
shapes with many thin places, and speed on the sandstone.

--cake: structures with many thin places, n^3, --count of each kind. The exact local thickness of
every voxel is the thickness of its plate or rod (both infinite; voxels closer than --margin to the
image faces are left out).
  plates_thin_aligned   "layer cake": plates 1, 2, 3, 1, 2, 3, ... voxels along x, gaps 2 voxels
  plates_thin_tilted    the same, random orientation and sub-voxel position
  plates_mixed_aligned  integer thicknesses 1..12 at random, gaps 2..4
  plates_mixed_tilted   thicknesses uniform in [1, 12], gaps uniform in [2, 4], random orientation
  rods_thin_tilted      "forest": parallel rods of diameter 1, 1.5, 2, 2.5, 3 on a grid with step 6,
                        random direction and position
  rods_mixed_tilted     rod diameters uniform in [1, 12], grid step 15
LT: pi2 separable + cleanup. Variants: none, -1 everywhere, -1 only where 1 voxel thick. Reported:
mean |error| by layer thickness, over all voxels, and the error of the mean thickness of the sample
(what Tb.Th-like statistics would report). The numba version is checked against the numpy one of
one_voxel_check.py on every cake.

--speed N ...: sandstone volumes (pi2 Hildebrand map, not timed), each size in its own process:
time (median of 3, each on a fresh copy) and extra peak memory of the cleanup, "-1" everywhere and
"-1" only where 1 voxel thick, and the share of object voxels the last one changes.

Examples:
    .venv/bin/python bench/minus_one_thin.py --cake --out bench/out/minus_one_thin
    .venv/bin/python bench/minus_one_thin.py --speed 500 667 1000 --out bench/out/minus_one_thin
Output: <out>/cake.csv, <out>/speed.csv
"""
import argparse
import csv
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BINS = ((1, 2), (2, 3), (3, 4), (4, 7), (7, 13))


def cake(n, thick, gaps, normal, offset):
    """Layers along `normal`: thick[i] object, gaps[i] background, repeated over the image."""
    u = np.asarray(normal, float)
    u /= np.linalg.norm(u)
    v = np.arange(n, dtype=np.float64) + 0.5
    Z, Y, X = np.meshgrid(v, v, v, indexing="ij")
    p = (Z - n / 2) * u[0] + (Y - n / 2) * u[1] + (X - n / 2) * u[2] - offset
    edges, values, s, i = [], [], -n, 0                  # p spans less than [-n, n]
    while s < n:
        t, g = thick[i % len(thick)], gaps[i % len(gaps)]
        edges += [s, s + t]
        values += [t, 0.0]
        s += t + g
        i += 1
    k = np.searchsorted(np.asarray(edges), p, side="right") - 1
    T = np.asarray(values)[k]
    return T > 0, T


def forest(n, diameters, pitch, axis, offset):
    """Parallel infinite rods along `axis` on a square grid with step `pitch`; rod (i, j) has
    diameter diameters[(i * 7 + j) % len]."""
    u = np.asarray(axis, float)
    u /= np.linalg.norm(u)
    e1 = np.cross(u, (1.0, 0.0, 0.0) if abs(u[0]) < 0.9 else (0.0, 1.0, 0.0))
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    v = np.arange(n, dtype=np.float64) + 0.5
    Z, Y, X = np.meshgrid(v - n / 2, v - n / 2, v - n / 2, indexing="ij")
    a = Z * e1[0] + Y * e1[1] + X * e1[2] - offset[0]
    b = Z * e2[0] + Y * e2[1] + X * e2[2] - offset[1]
    i, j = np.round(a / pitch), np.round(b / pitch)
    D = np.asarray(diameters, float)[((i * 7 + j) % len(diameters)).astype(int)]
    B = (a - i * pitch) ** 2 + (b - j * pitch) ** 2 <= (D / 2) ** 2
    return B, np.where(B, D, 0.0)


def kinds(n, count, rng):
    """Layer cakes (plates) and forests (rods); thin ones are 1-3 voxels, mixed ones 1-12."""
    for _ in range(count):
        yield "plates_thin_aligned", cake(n, [1, 2, 3], [2], (0, 0, 1), float(rng.integers(0, 15)))
    for _ in range(count):
        yield "plates_thin_tilted", cake(n, [1, 2, 3], [2], rng.normal(size=3), rng.random() * 15)
    for _ in range(count):
        yield "plates_mixed_aligned", cake(n, list(rng.integers(1, 13, 40)), list(rng.integers(2, 5, 40)),
                                           (0, 0, 1), float(rng.integers(0, 15)))
    for _ in range(count):
        yield "plates_mixed_tilted", cake(n, list(rng.uniform(1, 12, 40)), list(rng.uniform(2, 4, 40)),
                                          rng.normal(size=3), rng.random() * 15)
    for _ in range(count):
        yield "rods_thin_tilted", forest(n, [1, 2, 3, 1.5, 2.5], 6, rng.normal(size=3), rng.random(2) * 6)
    for _ in range(count):
        yield "rods_mixed_tilted", forest(n, list(rng.uniform(1, 12, 49)), 15, rng.normal(size=3),
                                          rng.random(2) * 15)


def run_cake(a):
    import methods
    from cleanup import minus_one_thin
    from one_voxel_check import variants as numpy_variants
    run = methods.function("pi2_separable+clean")
    rng = np.random.default_rng(a.seed)
    acc = {}
    m = a.margin
    inner = np.zeros((a.n,) * 3, bool)
    inner[m:-m, m:-m, m:-m] = True
    for kind, (B, Ttrue) in kinds(a.n, a.count, rng):
        T = np.ascontiguousarray(run(B)[0], np.float32)
        sel = B & inner
        thin = minus_one_thin(T.copy())
        ref = numpy_variants(T, B, B)["thin_lt2"]        # numpy version on all object voxels
        if not np.array_equal(thin[B].astype(np.float64), ref):
            sys.exit(f"numba and numpy '-1 where thin' differ on {kind}")
        V = {"none": T[sel].astype(np.float64), "minus1": T[sel] - 1.0, "thin": thin[sel].astype(np.float64)}
        d = Ttrue[sel]
        st = acc.setdefault(kind, {"d": [], **{k: [] for k in V}})
        st["d"].append(d)
        for k, x in V.items():
            st[k].append(x)
        print(f"  {kind}", flush=True)
    rows = []
    for kind, st in acc.items():
        d = np.concatenate(st["d"])
        for k in ("none", "minus1", "thin"):
            x = np.concatenate(st[k])
            row = dict(kind=kind, variant=k, voxels=d.size,
                       mae_all=round(float(np.abs(x - d).mean()), 3),
                       mean_lt=round(float(x.mean()), 3), mean_true=round(float(d.mean()), 3),
                       mean_error=round(float(x.mean() - d.mean()), 3))
            for lo, hi in BINS:
                s = (d >= lo) & (d < hi)
                row[f"mae_d{lo}-{hi}"] = round(float(np.abs(x[s] - d[s]).mean()), 3) if s.any() else ""
            rows.append(row)
    write(os.path.join(a.out, "cake.csv"), rows)
    print("\nmean |error| by layer thickness d; all voxels; error of the mean thickness")
    print(f"  {'kind':14s} {'variant':7s} " + " ".join(f"{f'd {lo}-{hi}':>8s}" for lo, hi in BINS) +
          f" {'all':>7s} {'mean':>7s}")
    for r in rows:
        print(f"  {r['kind']:14s} {r['variant']:7s} " +
              " ".join(f"{r[f'mae_d{lo}-{hi}'] if r[f'mae_d{lo}-{hi}'] != '' else float('nan'):8.2f}"
                       for lo, hi in BINS) + f" {r['mae_all']:7.2f} {r['mean_error']:+7.2f}")


def rss_gb(key):
    for line in open("/proc/self/status"):
        if line.startswith(key):
            return int(line.split()[1]) / 2**20


def timed(fn, src, repeats=3):
    """Median time of fn on fresh copies of src (copy not timed); extra peak memory of the first call."""
    times, mem = [], None
    for k in range(repeats):
        T = src.copy()
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        before = rss_gb("VmRSS:")
        t0 = time.perf_counter()
        out = fn(T)
        times.append(time.perf_counter() - t0)
        if mem is None:
            mem = rss_gb("VmHWM:") - before
        del T
    return sorted(times)[len(times) // 2], mem, out


def speed_worker(n, volumes_dir, out):
    import methods
    from cleanup import surface_cleanup, minus_one_thin
    W = np.load(os.path.join(volumes_dir, "vol_125.npy"))[:32, :32, :32].copy()
    Tw = np.ascontiguousarray(methods.pi2_tmap(W, save_memory=True)[0])
    surface_cleanup(Tw.copy()), minus_one_thin(Tw.copy())           # numba compilation
    B = np.load(os.path.join(volumes_dir, f"vol_{n}.npy")).astype(bool, copy=False)
    Traw = np.ascontiguousarray(methods.pi2_tmap(B, save_memory=True)[0], np.float32)

    def clean_and_mask(T):
        T = surface_cleanup(T)
        np.multiply(T, B, out=T)
        return T

    t_clean, m_clean, Tc = timed(clean_and_mask, Traw)
    del Traw
    t_m1, m_m1, _ = timed(lambda T: np.subtract(T, 1, out=T, where=T > 0), Tc)
    t_thin, m_thin, Tt = timed(minus_one_thin, Tc)
    obj = int(B.sum())
    changed = int(np.count_nonzero(Tt != Tc))
    row = dict(n=n, t_cleanup_s=f"{t_clean:.3f}", t_minus1_s=f"{t_m1:.3f}", t_minus1_thin_s=f"{t_thin:.3f}",
               extra_gb_cleanup=f"{m_clean:.3f}", extra_gb_minus1=f"{m_m1:.3f}", extra_gb_minus1_thin=f"{m_thin:.3f}",
               object_voxels=obj, changed_by_thin=changed, share_changed=f"{changed / obj:.6f}")
    print(f"  {n}^3: cleanup {t_clean:.2f} s (+{m_clean:.2f} GB), -1 {t_m1:.2f} s (+{m_m1:.2f} GB), "
          f"-1 where thin {t_thin:.2f} s (+{m_thin:.2f} GB), changes {changed} voxels ({100 * changed / obj:.3f} %)",
          flush=True)
    append(os.path.join(out, "speed.csv"), row)


def append(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cake", action="store_true")
    p.add_argument("--n", type=int, default=96)
    p.add_argument("--margin", type=int, default=16)
    p.add_argument("--count", type=int, default=10, help="structures of each kind")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--speed", type=int, nargs="*", default=[], help="sandstone sizes to time")
    p.add_argument("--volumes-dir", default=os.path.join(HERE, "out", "volumes_sandstone"))
    p.add_argument("--out", required=True)
    p.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    a = p.parse_args()
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    if a.worker:
        speed_worker(a.worker, a.volumes_dir, a.out)
        return
    if a.cake:
        run_cake(a)
    for n in a.speed:
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", str(n), "--volumes-dir", a.volumes_dir,
               "--out", a.out]
        r = subprocess.run(cmd, capture_output=True, text=True)
        for line in r.stdout.splitlines():
            if line.startswith("  ") and "^3:" in line:
                print(line, flush=True)
        if r.returncode != 0:
            print("\n".join((r.stdout + r.stderr).splitlines()[-15:]))
            sys.exit(f"speed {n}^3 failed")


if __name__ == "__main__":
    main()
