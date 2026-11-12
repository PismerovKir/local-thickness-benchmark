"""Compare another implementation of ImageJ's surface cleanup with ours (cleanup.py, matches Fiji).

The other implementation: the colleague's numba version (surface_cleanup_local_thickness, in place;
surface voxels are marked by flipping their sign). It is not in the repository: put
_local_thickness.py into implementations/colleague_lt/src/cleanup/.

  1. With --ij: Fiji's own cleanup class vs both, on the maps from verify_cleanup.py.
  2. Synthetic shapes 64^3 from analytic.py (clean, and with boundary noise 0.3): input is the
     pi2 separable thickness map; voxels the cleanup changed, voxels where the two differ, max difference.
  3. With --sizes: prepared volumes (bench/out/volumes_sandstone). The pi2 Hildebrand map is computed
     and saved once per size; then, in a separate process, the same comparison plus the time of each
     cleanup (median of 3 runs in place, after one run that also measures the extra peak memory over
     the input map: peak RSS during the call minus RSS before it). Only one full-size map is held in
     memory at a time; the comparison reads the saved maps in z-slabs.

Examples:
    .venv/bin/python bench/cleanup_compare.py --ij
    .venv/bin/python bench/cleanup_compare.py --sizes 500 667 1000
Output: bench/out/cleanup_compare/ (or --out): compare.csv, speed.csv; maps T_<n>.npy are kept for reruns.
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
OUT = os.path.join(HERE, "out", "cleanup_compare")
OTHER_DIR = os.path.join(os.path.dirname(HERE), "implementations", "colleague_lt", "src", "cleanup")

from cleanup import surface_cleanup


def other(T):
    if OTHER_DIR not in sys.path:
        sys.path.insert(0, OTHER_DIR)
    import _local_thickness                            # a normal import: numba's cache needs it
    _local_thickness.surface_cleanup_local_thickness(T)
    return T


def append(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def differences(name, T0, B, ours, theirs, z_step=32):
    """Masked maps compared slab by slab: no full-size temporaries."""
    changed = differ = 0
    max_abs = max_rel = 0.0
    for z in range(0, B.shape[0], z_step):
        b = B[z:z + z_step]
        o, t, t0 = ours[z:z + z_step] * b, theirs[z:z + z_step] * b, T0[z:z + z_step] * b
        d = np.abs(t - o)
        changed += int(np.count_nonzero(o != t0))
        differ += int(np.count_nonzero(d > 0))
        if d.size:
            max_abs = max(max_abs, float(d.max()))
            max_rel = max(max_rel, float((d / np.where(o > 0, o, 1)).max()))
    row = dict(case=name, changed_by_cleanup=changed, voxels_differ=differ,
               max_abs_diff=f"{max_abs:.3g}", max_rel_diff=f"{max_rel:.3g}")
    print(f"  {name:22s} changed {changed:10d}  differ {differ:10d}  max abs {max_abs:.3g}  max rel {max_rel:.3g}",
          flush=True)
    return row


def rss_gb(key):
    for line in open("/proc/self/status"):
        if line.startswith(key):
            return int(line.split()[1]) / 2**20


def extra_peak(fn, T):
    """Run fn(T) in place; extra peak memory over the call (GB) and its time."""
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")                                    # reset the peak (VmHWM) to the current RSS
    before = rss_gb("VmRSS:")
    t0 = time.perf_counter()
    fn(T)
    t = time.perf_counter() - t0
    return rss_gb("VmHWM:") - before, t


def fiji_maps():
    from verify_cleanup import maps, fiji_cleanup
    print("Fiji's test maps (max |difference|):", flush=True)
    for name, T in maps().items():
        fj = fiji_cleanup(T.copy())
        o, t = surface_cleanup(T.copy()), other(T.copy())
        print(f"  {name:6s} ours-Fiji {np.abs(o - fj).max():.3g}  other-Fiji {np.abs(t - fj).max():.3g}  "
              f"other-ours {np.abs(t - o).max():.3g}", flush=True)


def shapes(out):
    import analytic, methods
    print("Synthetic shapes 64^3, pi2 separable map:", flush=True)
    for noise in (0.0, 0.3):
        for name, (B, _, _) in analytic.suite(64, edge=True, noise=noise).items():
            if name == "full":                          # pi2 needs > 15 GB for a full image
                continue
            T, _ = methods.function("pi2_separable")(B)
            T = np.ascontiguousarray(T, np.float32)
            label = name + ("_noise0.3" if noise else "")
            append(os.path.join(out, "compare.csv"),
                   differences(label, T, B, surface_cleanup(T.copy()), other(T.copy())))


def prep(volume, path):
    import methods
    T, t = methods.function("pi2_hildebrand")(np.load(volume))
    np.save(path, np.ascontiguousarray(T, np.float32))
    print(f"  pi2 map {os.path.basename(path)}: {t:.1f} s", flush=True)


def measure(volume, n, out):
    warm = np.zeros((8, 8, 8), np.float32)
    warm[2:6, 2:6, 2:6] = 3
    surface_cleanup(warm.copy()), other(warm.copy())
    B = np.load(volume).astype(bool, copy=False)
    src, saved = os.path.join(out, f"T_{n}.npy"), os.path.join(out, f"ours_{n}.npy")
    res = {}
    for key, fn in (("ours", surface_cleanup), ("other", other)):
        T = np.load(src)
        mem, _ = extra_peak(fn, T)
        times = []
        for _ in range(3):                              # the same surface every time: the same work
            t0 = time.perf_counter()
            fn(T)
            times.append(time.perf_counter() - t0)
        res[key] = (sorted(times)[1], mem)
        if key == "ours":
            np.save(saved, T)
            del T
    # T is now the other implementation's result
    append(os.path.join(out, "compare.csv"),
           differences(f"volume_{n}", np.load(src, mmap_mode="r"), B, np.load(saved, mmap_mode="r"), T))
    os.remove(saved)
    row = dict(n=n, t_ours_s=f"{res['ours'][0]:.3f}", t_other_s=f"{res['other'][0]:.3f}",
               extra_mem_ours_gb=f"{res['ours'][1]:.3f}", extra_mem_other_gb=f"{res['other'][1]:.3f}",
               map_gb=f"{n ** 3 * 4 / 2**30:.3f}")
    print(f"  {n}^3: ours {row['t_ours_s']} s, +{row['extra_mem_ours_gb']} GB; "
          f"other {row['t_other_s']} s, +{row['extra_mem_other_gb']} GB", flush=True)
    append(os.path.join(out, "speed.csv"), row)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ij", action="store_true", help="also compare with Fiji's own cleanup class")
    p.add_argument("--sizes", type=int, nargs="*", default=[], help="prepared volumes vol_<n>.npy to run on")
    p.add_argument("--volumes-dir", default=os.path.join(HERE, "out", "volumes_sandstone"))
    p.add_argument("--out", default=OUT, help="output folder (default bench/out/cleanup_compare)")
    p.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker:
        mode, n, out = a.worker
        volume = os.path.join(a.volumes_dir, f"vol_{n}.npy")
        if mode == "prep":
            prep(volume, os.path.join(out, f"T_{n}.npy"))
        else:
            measure(volume, int(n), out)
        return

    if not os.path.exists(os.path.join(OTHER_DIR, "_local_thickness.py")):
        sys.exit(f"put the colleague's _local_thickness.py into {OTHER_DIR}")
    os.makedirs(a.out, exist_ok=True)
    if a.ij:
        fiji_maps()
    shapes(a.out)
    if a.sizes:
        print("Volumes:", flush=True)
    for n in a.sizes:                                   # separate processes: clean peak-memory numbers
        for mode in ("prep", "measure"):
            if mode == "prep" and os.path.exists(os.path.join(a.out, f"T_{n}.npy")):
                continue
            cmd = [sys.executable, os.path.abspath(__file__), "--volumes-dir", a.volumes_dir,
                   "--worker", mode, str(n), a.out]
            if subprocess.run(cmd).returncode != 0:
                sys.exit(f"{mode} {n}^3 failed")


if __name__ == "__main__":
    main()
