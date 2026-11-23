"""Checks of our solution (pi2 separable + ImageJ's surface cleanup + correction for structures 1 voxel
thick, with the input check), in memory (methods.ours) and out-of-core (pi2_blocks.py --cleanup --thin).

1. Slab-wise cleanup + correction on a file (cleanup.surface_cleanup_file(thin=True)) gives exactly
   the same map as in memory (surface_cleanup, mask, minus_one_thin), for slab sizes down to 1 slice.
   Maps: pi2 results on layer cakes and rod forests 1-3 voxels thick, the standard shapes with boundary
   noise, structures 1 voxel thick and a crop of the real image.
2. methods.ours on the edge cases: an empty image gives zeros (pi2 not called), a full one raises
   ValueError, structures 1 voxel thick get 1.
3. pi2_blocks.py --cleanup --thin end to end on small images: empty -> "empty", full -> "no_background"
   (pi2 not called in both), a normal one -> "ok".

Usage:
    .venv/bin/python bench/verify_solution.py
Runs in about a minute; light on memory (images up to 125^3).
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import analytic                                                   # noqa: E402
import methods                                                    # noqa: E402
from cleanup import minus_one_thin, surface_cleanup, surface_cleanup_file   # noqa: E402
from minus_one_thin import cake, forest                           # noqa: E402

REAL = os.path.join(HERE, "out", "volumes_sandstone", "vol_125.npy")


def test_maps():
    rng = np.random.default_rng(20261123)
    n = 48
    yield "cake, thin, aligned", cake(n, [1, 2, 3], [2], (0, 0, 1), 3.0)[0]
    yield "cake, thin, tilted", cake(n, [1, 2, 3], [2], rng.normal(size=3), 5.0)[0]
    yield "cake along z", cake(n, [1, 1, 2], [2], (1, 0, 0), 1.0)[0]       # thin along the slab axis
    yield "rods, thin, tilted", forest(n, [1, 2, 3, 1.5, 2.5], 6, rng.normal(size=3), rng.random(2) * 6)[0]
    for name, (B, _, _) in list(analytic.suite(64, edge=False, noise=0.3).items())[:3]:
        yield f"{name}, noise 0.3", B
    yield "plate 1 voxel", analytic.plate(n, 1)[0]
    yield "line 1 voxel", analytic.line(n)[0]
    if os.path.exists(REAL):
        yield "real image 125^3", np.load(REAL).astype(bool)


def check_slabs():
    bad = []
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "t.raw")
        for name, B in test_maps():
            T, _ = methods.pi2_tmap(B)                              # pi2 separable, background 0
            ref = surface_cleanup(T.copy())
            np.multiply(ref, B, out=ref)
            cleaned = ref.copy()
            ref = minus_one_thin(ref)
            changed = int(np.count_nonzero(ref != cleaned))
            same = []
            for slab in (1, 2, 5, 16, 64):
                T.tofile(path)
                surface_cleanup_file(path, B.shape, slab=slab, thin=True)
                same.append(np.array_equal(np.fromfile(path, np.float32).reshape(B.shape), ref))
            ok = all(same)
            print(f"  {name:26s} corrected {changed:6d} voxels; slabs 1/2/5/16/64 identical: {same}")
            if not ok:
                bad.append(name)
    return bad


def check_ours():
    bad = []
    n = 32
    B = analytic.empty(n)[0]
    T, _ = methods.ours(B)
    print(f"  empty: zeros {not T.any()}")
    bad += [] if not T.any() else ["empty"]
    try:
        methods.ours(analytic.full(n)[0])
        bad.append("full: no error")
        print("  full: no error raised")
    except ValueError as e:
        print(f"  full: ValueError ({e})")
    for name, B in (("single voxel", analytic.single_voxel(n)[0]), ("plate 1 voxel", analytic.plate(n, 1)[0]),
                    ("line 1 voxel", analytic.line(n)[0])):
        T, _ = methods.ours(B)
        values = np.unique(T[B])
        print(f"  {name}: values {values}")
        if not np.array_equal(values, [1.0]):
            bad.append(name)
    return bad


def check_blocks():
    bad = []
    with tempfile.TemporaryDirectory(dir=os.path.join(HERE, "out")) as tmp:   # pi2 writes its temporary files there
        vols = os.path.join(tmp, "volumes")
        os.makedirs(vols)
        cases = {40: ("empty", analytic.empty(40)[0]), 48: ("no_background", analytic.full(48)[0]),
                 64: ("ok", analytic.suite(64, edge=False, noise=0.3)["sphere"][0])}
        for n, (_, B) in cases.items():
            np.save(os.path.join(vols, f"vol_{n}.npy"), B.astype(np.uint8))
        cmd = [sys.executable, os.path.join(HERE, "pi2_blocks.py"), "--volumes-dir", vols, "--sizes", *map(str, cases),
               "--budgets-mb", "50", "--cleanup", "--thin", "--out", tmp, "--timeout", "300"]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        import csv
        rows = list(csv.DictReader(open(os.path.join(tmp, "results_cleanup.csv"))))
        for r in rows:
            want = cases[int(r["n"])][0]
            print(f"  {r['n']}^3: status {r['status']} (expected {want}), tmap {r['t_tmap_s'] or '-'} s, "
                  f"cleanup + correction {r['t_cleanup_s'] or '-'} s")
            if r["status"] != want:
                bad.append(r["n"])
    return bad


def main():
    print("1. slab-wise cleanup + 1-voxel correction vs in memory")
    bad = check_slabs()
    print("2. methods.ours on edge cases")
    bad += check_ours()
    print("3. pi2_blocks.py --cleanup --thin on small images")
    bad += check_blocks()
    if bad:
        raise SystemExit(f"FAILED: {bad}")
    print("PASS")


if __name__ == "__main__":
    main()
