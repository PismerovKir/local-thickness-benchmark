"""pi2 local thickness in block-wise (out-of-core) mode vs the usual in-memory mode.

pi2's distributed mode (distribute('LOCAL')) splits the image into blocks that fit into a memory
budget (maxmemory), processes them one by one and keeps the intermediate images on disk
(./tmp_images in the working folder). Only the separable algorithm supports it.

For every size and memory budget this measures: run time of tmap (input already on disk as .raw,
writing it is not timed), peak memory of the whole process tree sampled every 0.1 s - private
(anonymous pages: what the processes really hold) and total (+ pages of the temporary files pi2
maps from disk; the system can drop those) - peak disk space of the temporary files, and the number
of jobs pi2 submitted. Each run is a separate process.

With --cleanup it is our out-of-core solution: pi2 block-wise, then ImageJ's surface cleanup slab by
slab on the result file (cleanup.surface_cleanup_file), optionally with the colleague's -1
(--minus-one). The cleanup time is reported separately.

Examples:
    .venv/bin/python bench/pi2_blocks.py                                   # sandstone 500, 667, 1000
    .venv/bin/python bench/pi2_blocks.py --sizes 500 --budgets-mb 1000 4000
    .venv/bin/python bench/pi2_blocks.py --cleanup --minus-one --budgets-mb 4000
Output: bench/out/pi2_blocks/results.csv (results_cleanup.csv with --cleanup), or --out; temporary
files go to <out>/work and are removed after each run.
"""
import argparse
import csv
import glob
import json
import os
import re
import shutil
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out", "pi2_blocks")
FIELDS = ["n", "budget_mb", "status", "t_tmap_s", "t_cleanup_s", "jobs", "peak_private_gb", "peak_ram_gb",
          "peak_disk_gb", "input_disk_gb", "wall_s"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def group_memory_gb(pgid):
    """(private, total) resident memory of a process group: anonymous pages; + file pages."""
    private = total = 0
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            if os.getpgid(int(pid)) != pgid:
                continue
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith(("RssAnon:", "RssShmem:", "RssFile:")):
                        kb = int(line.split()[1])
                        total += kb
                        private += 0 if line.startswith("RssFile:") else kb
        except OSError:
            continue
    return private / 2**20, total / 2**20


def worker(volume, budget_mb, work, cleanup=False, minus=False):
    """In its own process: write the input .raw, run distributed tmap, print RESULT."""
    import numpy as np
    peak = [0.0, 0.0]
    done = threading.Event()

    def sample():                                       # this process and pi2's jobs (same group)
        while not done.wait(0.1):
            peak[:] = [max(a, b) for a, b in zip(peak, group_memory_gb(os.getpgid(0)))]
    threading.Thread(target=sample, daemon=True).start()
    import methods
    sys.path.insert(0, methods.PI2_DIR)
    from pi2py2 import Pi2, Distributor, ImageDataType
    os.makedirs(work, exist_ok=True)
    os.chdir(work)                                      # pi2 puts ./tmp_images here
    with open(volume, "rb") as src:                     # .npy -> uint32 .raw slab by slab: no full-size copy
        major, _ = np.lib.format.read_magic(src)        # in our process, which would count as pi2's memory
        read_header = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
        shape, _, dtype = read_header(src)
        n = shape[0]
        raw = os.path.join(work, f"input_{n}x{n}x{n}.raw")
        with open(raw, "wb") as dst:                    # tmap needs uint32 (it is reused for the distance map)
            for z in range(0, n, 64):
                np.fromfile(src, dtype, min(64, n - z) * n * n).astype(np.uint32).tofile(dst)
    pi = Pi2(methods.PI2_DIR)
    pi.distribute(Distributor.LOCAL)
    pi.maxmemory(budget_mb)
    img = pi.read(raw)
    out = pi.newimage(ImageDataType.FLOAT32, n, n, n)
    t0 = time.perf_counter()
    pi.tmap(img, out, 0, False, False)                  # background 0, exact radii, separable
    pi.writeraw(out, os.path.join(work, "result"))     # forces the last jobs to run
    t = time.perf_counter() - t0
    pi.distribute(Distributor.NONE)
    res = {"t_tmap_s": round(t, 2)}
    if cleanup:
        from cleanup import surface_cleanup_file
        result = glob.glob(os.path.join(work, "result*.raw"))[0]
        t0 = time.perf_counter()
        surface_cleanup_file(result, (n, n, n), minus_one=minus)
        res["t_cleanup_s"] = round(time.perf_counter() - t0, 2)
    done.set()
    res["peak_private_gb"], res["peak_ram_gb"] = round(peak[0], 2), round(peak[1], 2)
    print("RESULT " + json.dumps(res), flush=True)


def disk_usage_gb(folder):
    total = 0
    for root, _, files in os.walk(folder):
        for f in files:
            try:
                total += os.stat(os.path.join(root, f)).st_blocks * 512
            except OSError:
                pass
    return total / 2**30


def run_one(volume, budget_mb, a):
    from procguard import run_guarded
    work = os.path.join(a.out, "work")
    shutil.rmtree(work, ignore_errors=True)
    state = {"jobs": 0, "result": None, "tail": [], "disk": 0.0, "input": 0.0}

    def on_line(line):
        m = re.match(r"Submitting (\d+) jobs", line)
        if m:
            state["jobs"] += int(m.group(1))
        if line.startswith("RESULT "):
            state["result"] = json.loads(line[7:])
        state["tail"] = (state["tail"] + [line])[-15:]

    done = threading.Event()

    def sample_disk():                                 # temporary files only, every 2 s
        while not done.wait(2):
            tmp = os.path.join(work, "tmp_images")
            if os.path.isdir(tmp):
                state["disk"] = max(state["disk"], disk_usage_gb(tmp))
    threading.Thread(target=sample_disk, daemon=True).start()
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", volume, str(budget_mb), work]
    cmd += (["--cleanup"] if a.cleanup else []) + (["--minus-one"] if a.minus_one else [])
    status, rc, peak, wall = run_guarded(cmd, a.timeout, a.mem_limit_gb, on_line)
    done.set()
    raw = glob.glob(os.path.join(work, "input_*.raw"))
    state["input"] = os.path.getsize(raw[0]) / 2**30 if raw else 0.0
    shutil.rmtree(work, ignore_errors=True)
    if status == "ok" and not state["result"]:
        status = "error"
        for l in state["tail"]:
            print("      " + l, flush=True)
    res = state["result"] or {}
    return dict(status=status, t_tmap_s=res.get("t_tmap_s", ""), t_cleanup_s=res.get("t_cleanup_s", ""),
                jobs=state["jobs"], peak_private_gb=res.get("peak_private_gb", ""),
                peak_ram_gb=res.get("peak_ram_gb", round(peak, 2)), peak_disk_gb=round(state["disk"], 2),
                input_disk_gb=round(state["input"], 2), wall_s=round(wall, 1))


def main():
    from procguard import available_ram_gb
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--volumes-dir", default=os.path.join(HERE, "out", "volumes_sandstone"))
    p.add_argument("--sizes", type=int, nargs="+", default=[500, 667, 1000])
    p.add_argument("--budgets-mb", type=int, nargs="+", default=[2000, 4000, 8000],
                   help="pi2 maxmemory values (MB) to try")
    p.add_argument("--cleanup", action="store_true", help="surface cleanup slab by slab after pi2 (our solution)")
    p.add_argument("--minus-one", action="store_true", help="with --cleanup: the colleague's -1 convention")
    p.add_argument("--out", default=OUT, help="output folder (default bench/out/pi2_blocks)")
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument("--mem-limit-gb", type=float, default=round(0.85 * available_ram_gb(), 1))
    p.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker:
        worker(a.worker[0], float(a.worker[1]), a.worker[2], a.cleanup, a.minus_one)
        sys.stdout.flush()
        os._exit(0)

    a.out = os.path.abspath(a.out)                      # the worker changes its folder
    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, "results_cleanup.csv" if a.cleanup else "results.csv")
    log(f"sizes {a.sizes}, budgets {a.budgets_mb} MB, RAM limit {a.mem_limit_gb} GB -> {csv_path}")
    for n in a.sizes:
        for b in a.budgets_mb:
            log(f"{n}^3, maxmemory {b} MB")
            row = dict(n=n, budget_mb=b, **run_one(os.path.join(a.volumes_dir, f"vol_{n}.npy"), b, a))
            log(f"    {row['status']}: tmap {row['t_tmap_s']} s, cleanup {row['t_cleanup_s']} s, {row['jobs']} jobs, "
                f"peak RAM {row['peak_private_gb']} GB private, {row['peak_ram_gb']} GB with mapped files, "
                f"peak temp disk {row['peak_disk_gb']} GB")
            new = not os.path.exists(csv_path)
            with open(csv_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new:
                    w.writeheader()
                w.writerow(row)


if __name__ == "__main__":
    main()
