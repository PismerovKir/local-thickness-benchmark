"""Turn a stack of 2D slices (PNG/TIF) into volumes for the timing benchmark.

Input:  a folder of slices, read in name order (default: data/supervisor_volume_1000,
        the supervisor's 1000^3 sandstone, 0 = pore, 255 = solid).
Output: bench/out/volumes_<name>/vol_<n>.npy - bool, True = object (the phase LT is computed for).

Down-scaling by factor f: the object indicator (float32) is resampled with linear
interpolation (scipy.ndimage.zoom, order=1) and thresholded at 0.5, so the object
fraction is kept. Default factors 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8 give sides
1000, 667, 500, 400, 333, 250, 200, 167, 125 for a 1000^3 volume.

Examples:
    .venv/bin/python bench/prepare_volume.py                                  # sandstone, pores = 0
    .venv/bin/python bench/prepare_volume.py path/to/slices --name bone --object 255
Then:
    .venv/bin/python bench/scaling.py --ij --volumes-dir bench/out/volumes_<name>
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", nargs="?", default=os.path.join(ROOT, "data", "supervisor_volume_1000"))
    p.add_argument("--name", default="sandstone", help="output goes to bench/out/volumes_<name>")
    p.add_argument("--object", type=int, default=0, help="pixel value of the object phase (default 0 = black)")
    p.add_argument("--factors", type=float, nargs="+", default=[1, 1.5, 2, 2.5, 3, 4, 5, 6, 8])
    a = p.parse_args()

    from PIL import Image
    from scipy.ndimage import zoom
    out = os.path.join(ROOT, "bench", "out", f"volumes_{a.name}")
    os.makedirs(out, exist_ok=True)
    files = sorted(f for ext in ("png", "tif", "tiff") for f in glob.glob(os.path.join(a.folder, f"*.{ext}")))
    if not files:
        sys.exit(f"no PNG/TIF slices in {a.folder}")
    full = os.path.join(out, f"vol_{len(files)}.npy")
    if not os.path.exists(full):
        log(f"reading {len(files)} slices ...")
        first = np.array(Image.open(files[0]))
        V = np.empty((len(files),) + first.shape, dtype=bool)
        for k, f in enumerate(files):
            V[k] = np.array(Image.open(f)) == a.object
            if k % 100 == 0:
                log(f"    slice {k}")
        np.save(full, V)
        log(f"saved {full}: {V.shape}, object fraction {V.mean():.3f}")
    V = np.load(full, mmap_mode="r")
    n0 = V.shape[0]
    for f in a.factors:
        if f == 1:
            continue
        n = int(round(n0 / f))
        path = os.path.join(out, f"vol_{n}.npy")
        if os.path.exists(path):
            log(f"factor {f}: {path} exists")
            continue
        t0 = time.perf_counter()
        # zoom slab by slab along z is not exact for linear interpolation across slabs,
        # so do the whole volume at once (float32: 4 GB for 1000^3)
        Z = zoom(np.asarray(V, dtype=np.float32), n / n0, order=1)
        B = Z > 0.5
        del Z
        np.save(path, B)
        log(f"factor {f}: {B.shape}, object fraction {B.mean():.3f}, {time.perf_counter() - t0:.0f}s -> {path}")
    log("done")


if __name__ == "__main__":
    main()
