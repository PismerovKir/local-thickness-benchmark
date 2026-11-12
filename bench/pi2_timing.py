"""Where pi2's time goes: the separable tmap block-wise (distribute LOCAL) and in memory.

pi2 keeps its own timing by class (command timing / savetiming): overhead (parsing, finding commands),
I/O (time when disk is the bottleneck), computation, and in block-wise mode the total time waiting for
the jobs. For each run: the input is written as .raw first (not timed), timing is reset, tmap runs
(block-wise: plus writeraw, which runs the last jobs; in memory: plus reading the result back), and
pi2's timing is saved. Each run is a separate process.

Examples:
    .venv/bin/python bench/pi2_timing.py --memory 500 667 --blocks 500 1000 --budget-mb 4000
Output: bench/out/pi2_timing/ (or --out): timing.csv, pi2's own files timing_<mode>_<n>[_<budget>].txt;
temporary files go to <out>/work_* and are removed after each run.
"""
import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out", "pi2_timing")
CLASSES = {"Overhead": "overhead_s", "I/O": "io_s", "Computation": "computation_s",
           "Total job waiting": "job_waiting_s"}


def worker(volume, mode, budget_mb, out):
    import methods
    sys.path.insert(0, methods.PI2_DIR)
    from pi2py2 import Pi2, Distributor, ImageDataType
    with open(volume, "rb") as src:
        major, _ = np.lib.format.read_magic(src)
        read_header = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
        shape, _, dtype = read_header(src)
        n = shape[0]
        tag = f"{mode}_{n}" + (f"_{budget_mb}" if mode == "blocks" else "")
        work = os.path.join(out, "work_" + tag)
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work)
        raw = os.path.join(work, f"input_{n}x{n}x{n}.raw")
        with open(raw, "wb") as dst:                    # slab by slab: no full-size copy
            for z in range(0, n, 64):
                np.fromfile(src, dtype, min(64, n - z) * n * n).astype(np.uint32).tofile(dst)
    os.chdir(work)                                      # pi2 puts ./tmp_images here
    pi = Pi2(methods.PI2_DIR)
    if mode == "blocks":
        pi.distribute(Distributor.LOCAL)
        pi.maxmemory(budget_mb)
    img = pi.read(raw)
    result = pi.newimage(ImageDataType.FLOAT32, n, n, n)
    if mode == "memory":
        img.to_numpy()                                  # forces the read now, before the timing
    pi.resettiming()
    t0 = time.perf_counter()
    pi.tmap(img, result, 0, False, False)               # background 0, exact radii, separable
    if mode == "blocks":
        pi.writeraw(result, os.path.join(work, "result"))
    else:
        result.to_numpy()                               # forces the computation
    wall = time.perf_counter() - t0
    timing = os.path.join(out, f"timing_{tag}.txt")
    pi.savetiming(timing)
    if mode == "blocks":
        pi.distribute(Distributor.NONE)
    os.chdir(out)
    shutil.rmtree(work, ignore_errors=True)
    row = dict(mode=mode, n=n, budget_mb=budget_mb if mode == "blocks" else "", wall_s=f"{wall:.2f}")
    text = open(timing).read()
    for name, key in CLASSES.items():
        m = re.search(re.escape(name) + r":\s*([0-9.eE+-]+)\s*s", text)
        row[key] = f"{float(m.group(1)):.2f}" if m else ""
    print(f"RESULT {tag}: " + ", ".join(f"{k} {v}" for k, v in row.items() if k.endswith("_s") and v), flush=True)
    path = os.path.join(out, "timing.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--memory", type=int, nargs="*", default=[], help="sizes to run in memory")
    p.add_argument("--blocks", type=int, nargs="*", default=[], help="sizes to run block-wise")
    p.add_argument("--budget-mb", type=int, default=4000, help="pi2 maxmemory for block-wise runs")
    p.add_argument("--volumes-dir", default=os.path.join(HERE, "out", "volumes_sandstone"))
    p.add_argument("--out", default=OUT, help="output folder (default bench/out/pi2_timing)")
    p.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker:
        worker(a.worker[0], a.worker[1], int(a.worker[2]), a.worker[3])
        sys.stdout.flush()
        os._exit(0)

    out = os.path.abspath(a.out)                        # the worker changes its folder
    os.makedirs(out, exist_ok=True)
    for mode, sizes in (("memory", a.memory), ("blocks", a.blocks)):
        for n in sizes:
            cmd = [sys.executable, os.path.abspath(__file__), "--worker",
                   os.path.join(a.volumes_dir, f"vol_{n}.npy"), mode, str(a.budget_mb), out]
            r = subprocess.run(cmd, capture_output=True, text=True)    # pi2 logs every job: keep only RESULT
            lines = (r.stdout + r.stderr).splitlines()
            for line in lines:
                if line.startswith("RESULT "):
                    print("  " + line[7:], flush=True)
            if r.returncode != 0:
                print("\n".join(lines[-15:]))
                sys.exit(f"{mode} {n}^3 failed")


if __name__ == "__main__":
    main()
