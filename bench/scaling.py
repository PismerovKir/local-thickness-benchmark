"""Run time of every implementation as a function of image size.

Test object: random "bone-like" blob (localthickness.create_test_volume).
  --mode scaled : structure grows with the volume (sigma = n/16), so thickness ~ n.
                  This is the setting of Dahl & Dahl Fig. 10 and of their O(x^4) / O(x^7) analysis.
  --mode fixed  : structure size is constant (sigma = 6), only the volume grows.

Every (method, size) runs in a fresh subprocess:
  1. build the volume (not timed),
  2. warm-up call on a 32^3 volume (numba / Java JIT compilation, not timed),
  3. --repeats timed calls; we keep min and median.
Memory (rss_peak_sampled_mb): RSS sampled while the method computes - the same window as the time,
so our numpy <-> tool conversions are not counted. ru_maxrss of the whole process is kept as
rss_peak_mb (a rough upper bound).

If a method gets too slow, larger sizes are skipped for it: either the measured
median exceeded --max-time, or the time predicted from the last two sizes would.
A run that exceeds --timeout is killed and marked "timeout".

Results are appended to bench/out/scaling_<mode>/results.csv, so an interrupted
run can be continued with the same command (finished points are skipped).

Examples:
    .venv/bin/python bench/scaling.py                                   # Python + C++ methods
    .venv/bin/python bench/scaling.py --ij                              # + Fiji, BoneJ, Fast Thickmap
    .venv/bin/python bench/scaling.py --sizes 32 64 128 256 384 --methods pi2_separable dahl_fast
    .venv/bin/python bench/scaling.py --mode fixed --ij
    .venv/bin/python bench/scaling.py --ij --volumes-dir bench/out/volumes_sandstone   # prepared volumes
Then:
    .venv/bin/python bench/plot_scaling.py

Safety (for large volumes):
  * every run is watched by bench/procguard.py: if the process group exceeds
    --mem-limit-gb (default 85% of the RAM available at start) it is killed and recorded as "oom";
  * before a run, memory is predicted from bytes/voxel measured earlier
    (--mem-table, default bench/out/scaling_scaled/memory.csv); a run predicted
    above the limit is not started ("skip_mem");
  * if the first timed repeat takes longer than --repeat-cutoff s, no more repeats.
"""
import argparse
import csv
import json
import os
import platform
import resource
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

FIELDS = ["method", "n", "mode", "voxels", "object_fraction", "max_thickness",
          "t_min", "t_median", "t_all", "rss_before_mb", "rss_peak_mb", "rss_peak_sampled_mb",
          "child_rss_peak_mb", "status", "finished_at"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_blob(n, mode, seed):
    import localthickness as lt
    sigma = n / 16 if mode == "scaled" else 6.0
    return lt.create_test_volume((n, n, n), sigma=sigma, threshold=0.0, boundary=0.0,
                                 frame=True, seed=seed)


def volume_path(out_dir, n, mode, seed):
    return os.path.join(out_dir, "..", "volumes", f"blob_{mode}_{n}_seed{seed}.npy")


def ensure_volume(out_dir, n, mode, seed):
    import numpy as np
    p = os.path.abspath(volume_path(out_dir, n, mode, seed))
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        # generate in a separate process: on Linux the ru_maxrss high-water mark of
        # the driver would otherwise be inherited by every worker it spawns
        subprocess.run([sys.executable, os.path.abspath(__file__), "--make-volume", str(n), mode, str(seed), p],
                       check=True)
    return p


def current_rss_mb():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


# ----------------------------------------------------------------------------------------
# worker: one method, one size, in its own process
# ----------------------------------------------------------------------------------------

def worker(method, n, mode, repeats, seed, use_ij, volume_file=None, warm_file=None, repeat_cutoff=60.0):
    import threading
    import numpy as np
    import methods as pm

    if pm.needs_fiji(method):   # start the JVM only for ImageJ plugins
        import ij_methods
        t0 = time.perf_counter()
        ij_methods.ij()
        log(f"    Fiji started in {time.perf_counter() - t0:.1f}s")
    fn = pm.function(method)

    # Load a pre-generated volume: generating it here would set the ru_maxrss
    # high-water mark above what light methods need.
    B = np.load(volume_file) if volume_file else make_blob(n, mode, seed)
    log(f"    volume {n}^3 ready, object fraction {B.mean():.2f}")

    t0 = time.perf_counter()
    if warm_file:
        W = np.load(warm_file, mmap_mode="r")[:32, :32, :32].copy()
    elif volume_file:
        W = np.load(volume_file.replace(f"_{n}_seed{seed}", f"_32_seed{seed}"))
    else:
        W = make_blob(32, mode, seed + 1)
    fn(W)
    log(f"    warm-up on 32^3 done ({time.perf_counter() - t0:.1f}s)")

    rss_before = current_rss_mb()
    sampled = [rss_before]
    sampling = threading.Event()

    def sampler():                      # current RSS every 5 ms, only while the method computes (as the time)
        while not sampling.wait(0.005):
            if pm.COMPUTING.is_set():
                sampled[0] = max(sampled[0], current_rss_mb())
    threading.Thread(target=sampler, daemon=True).start()
    times, out = [], None
    for k in range(repeats):
        stop = threading.Event()
        start = time.perf_counter()

        def beat():
            while not stop.wait(30):
                log(f"    ... still running {method} {n}^3, repeat {k + 1} "
                    f"({time.perf_counter() - start:.0f}s)")
        threading.Thread(target=beat, daemon=True).start()
        out = None                      # the previous output must not count in this call's memory
        try:
            out, t = fn(B)
        finally:
            stop.set()
        times.append(t)
        log(f"    repeat {k + 1}/{repeats}: {t:.3f}s")
        if t > repeat_cutoff:
            log(f"    {t:.0f}s > {repeat_cutoff:.0f}s: no more repeats for this size")
            break

    sampling.set()
    peak = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 1024
    child_peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    res = dict(method=method, n=n, mode=mode, voxels=n ** 3, object_fraction=round(float(B.mean()), 4),
               max_thickness=round(float(np.max(out[B])), 3),
               t_min=round(min(times), 4), t_median=round(float(np.median(times)), 4),
               t_all=" ".join(f"{t:.4f}" for t in times),
               rss_before_mb=round(rss_before, 1), rss_peak_mb=round(peak, 1),
               rss_peak_sampled_mb=round(sampled[0], 1), child_rss_peak_mb=round(child_peak, 1),
               status="ok")
    print("RESULT " + json.dumps(res), flush=True)


# ----------------------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------------------

def write_meta(out_dir, args):
    import importlib.metadata as md
    meta = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(args),
            "python": sys.version.split()[0], "platform": platform.platform(),
            "cpu_count": os.cpu_count()}
    try:
        meta["cpu"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
                           if l.startswith("model name"))
        meta["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except Exception:
        pass
    pkgs = {}
    for p in ["localthickness", "porespy", "edt", "numpy", "scipy", "scikit-image",
              "ltedt", "ormir-xct", "pyimagej", "scyjava"]:
        try:
            pkgs[p] = md.version(p)
        except Exception:
            pkgs[p] = None
    meta["packages"] = pkgs
    fiji_plugins = os.path.join(os.path.dirname(HERE), "tools", "Fiji", "plugins")
    if os.path.isdir(fiji_plugins):
        meta["fiji_plugins"] = sorted(f for f in os.listdir(fiji_plugins)
                                      if any(s in f.lower() for s in ("thick", "bonej")))
    with open(os.path.join(out_dir, "meta.json"), "w") as f:            # last run
        json.dump(meta, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "meta_runs.jsonl"), "a") as f:     # every run, appended
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")


def load_done(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {(r["method"], int(r["n"])): r for r in csv.DictReader(f)}


def append_row(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def run_one(method, n, args):
    from procguard import run_guarded
    if args.volumes_dir:
        vol = os.path.abspath(os.path.join(args.volumes_dir, f"vol_{n}.npy"))
        warm = os.path.abspath(os.path.join(args.volumes_dir, f"vol_{min(args.available_sizes)}.npy"))
    else:
        vol = ensure_volume(args.out_dir, n, args.mode, args.seed)
        ensure_volume(args.out_dir, 32, args.mode, args.seed)
        warm = None
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", method, str(n),
           "--mode", args.mode, "--repeats", str(args.repeats), "--seed", str(args.seed),
           "--volume", vol, "--repeat-cutoff", str(args.repeat_cutoff)]
    if warm:
        cmd += ["--warm-volume", warm]
    if args.ij:
        cmd.append("--ij")
    state = {"result": None, "tail": []}

    def on_line(line):
        if line.startswith("RESULT "):
            state["result"] = json.loads(line[7:])
        elif line.startswith("[") and "    " in line[:20]:
            print(line, flush=True)                       # worker progress
        else:
            state["tail"] = (state["tail"] + [line])[-15:]  # Java/library noise: only for errors
    status, rc, peak_gb, wall = run_guarded(cmd, args.timeout, args.mem_limit_gb, on_line)
    base = dict(method=method, n=n, mode=args.mode)
    if status in ("oom", "timeout"):
        log(f"    KILLED ({status}): peak RAM {peak_gb:.1f} GB, {wall:.0f}s")
        return dict(base, status=status, rss_peak_mb=round(peak_gb * 1024, 1)), wall
    if state["result"] is None:
        log("    worker failed, last output:")
        for l in state["tail"]:
            print("      " + l, flush=True)
        return dict(base, status="error"), wall
    return state["result"], wall


def predicted_gb(method, n, table):
    """Rough memory need: bytes/voxel measured earlier (max over sizes >= 128) x n^3, +10%, +0.5 GB.
    Only used to avoid starting hopeless runs; the watchdog is the real protection."""
    bpv = table.get(method, 40.0)
    return bpv * n ** 3 * 1.1 / 2**30 + 0.5


def load_mem_table(path):
    t = {}
    if path and os.path.exists(path):
        for r in csv.DictReader(open(path)):
            if int(r["n"]) >= 128:
                t[r["method"]] = max(t.get(r["method"], 0.0), float(r["bytes_per_voxel"]))
    t.setdefault("colleague_lt", 20.0)
    t.setdefault("colleague_lt_solid", 20.0)
    return t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", type=int, nargs="+", default=[32, 48, 64, 96, 128, 192, 256])
    p.add_argument("--mode", default="scaled", help="scaled | fixed (blob volumes); set automatically with --volumes-dir")
    p.add_argument("--methods", nargs="*", help="default: all in methods.METHODS (ImageJ plugins only with --ij)")
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--ij", action="store_true", help="also ImageJ/Fiji plugins")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-time", type=float, default=120,
                   help="stop growing the size for a method once one run takes longer (s)")
    p.add_argument("--timeout", type=float, default=1800, help="kill a single (method, size) run after this (s)")
    p.add_argument("--out", help="output folder (default bench/out/scaling_<mode>)")
    p.add_argument("--volumes-dir", help="use prepared volumes DIR/vol_<n>.npy (True = object) instead of blobs")
    from procguard import available_ram_gb
    p.add_argument("--mem-limit-gb", type=float, default=round(0.85 * available_ram_gb(), 1),
                   help="kill a run above this (default: 85%% of RAM available at start)")
    p.add_argument("--mem-table", default=os.path.join(HERE, "out", "scaling_scaled", "memory.csv"))
    p.add_argument("--repeat-cutoff", type=float, default=60.0)
    p.add_argument("--warm-volume", help=argparse.SUPPRESS)
    p.add_argument("--worker", nargs=2, metavar=("METHOD", "N"), help=argparse.SUPPRESS)
    p.add_argument("--volume", help=argparse.SUPPRESS)
    p.add_argument("--make-volume", nargs=4, metavar=("N", "MODE", "SEED", "PATH"), help=argparse.SUPPRESS)
    a = p.parse_args()

    if a.make_volume:
        import numpy as np
        n_, mode_, seed_, path_ = a.make_volume
        np.save(path_, make_blob(int(n_), mode_, int(seed_)))
        return

    if a.worker:
        code = 0
        try:
            worker(a.worker[0], int(a.worker[1]), a.mode, a.repeats, a.seed, a.ij, a.volume,
                   a.warm_volume, a.repeat_cutoff)
        except BaseException:
            import traceback
            traceback.print_exc()
            code = 1
        sys.stdout.flush()
        os._exit(code)      # the JVM (if any) would otherwise keep the process alive

    import methods as pm
    names = pm.selected(a.ij, a.methods, a.skip)

    if a.volumes_dir:
        import glob
        a.mode = os.path.basename(os.path.normpath(a.volumes_dir)).replace("volumes_", "")
        a.available_sizes = sorted(int(os.path.basename(f)[4:-4]) for f in glob.glob(os.path.join(a.volumes_dir, "vol_*.npy")))
        if not a.available_sizes:
            sys.exit(f"no vol_<n>.npy in {a.volumes_dir}")
        if a.sizes == [32, 48, 64, 96, 128, 192, 256]:      # default -> all prepared sizes
            a.sizes = a.available_sizes
    mem_table = load_mem_table(a.mem_table)
    out_dir = a.out or os.path.join(HERE, "out", f"scaling_{a.mode}")
    os.makedirs(out_dir, exist_ok=True)
    a.out_dir = out_dir
    csv_path = os.path.join(out_dir, "results.csv")
    write_meta(out_dir, a)
    done = load_done(csv_path)
    sizes = sorted(a.sizes)
    log(f"mode={a.mode}, sizes={sizes}, repeats={a.repeats}, {len(names)} methods, "
        f"memory limit {a.mem_limit_gb} GB -> {csv_path}")

    T0 = time.perf_counter()
    for i, m in enumerate(names, 1):
        log(f"[{i}/{len(names)}] {m}")
        hist = []                                   # (n, t_median) of finished sizes
        for n in sizes:
            prev = done.get((m, n))
            if prev:
                log(f"  {n}^3: already measured ({prev['status']}, {prev.get('t_median')}s), skipping")
                if prev["status"] == "ok":
                    hist.append((n, float(prev["t_median"])))
                    continue
                break
            if hist and hist[-1][1] > a.max_time:
                log(f"  {n}^3: skipped, previous size took {hist[-1][1]:.0f}s > --max-time")
                break
            if len(hist) >= 2:
                import math
                (n1, t1), (n2, t2) = hist[-2], hist[-1]
                k = max(1.0, math.log(max(t2, 1e-3) / max(t1, 1e-3)) / math.log(n2 / n1))
                est = t2 * (n / n2) ** k
                if est > a.max_time * 1.5 or est * (a.repeats + 1) > a.timeout:
                    log(f"  {n}^3: skipped, predicted ~{est:.0f}s per run (slope {k:.1f})")
                    break
            need = predicted_gb(m, n, mem_table)
            if need > a.mem_limit_gb:
                log(f"  {n}^3: skipped, predicted memory ~{need:.0f} GB > limit {a.mem_limit_gb} GB")
                append_row(csv_path, dict(method=m, n=n, mode=a.mode, status="skip_mem",
                                          finished_at=time.strftime("%Y-%m-%d %H:%M:%S")))
                continue                      # a smaller size of the same method may still fit? sizes ascend: stop
            log(f"  {n}^3: start (predicted memory ~{need:.1f} GB)")
            res, wall = run_one(m, n, a)
            res["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            append_row(csv_path, res)
            if res["status"] != "ok":
                log(f"  {n}^3: {res['status'].upper()} after {wall:.0f}s, larger sizes skipped")
                break
            log(f"  {n}^3: median {res['t_median']:.3f}s (min {res['t_min']:.3f}s), "
                f"RAM during compute {res.get('rss_peak_sampled_mb', 0):.0f} MB, wall {wall:.0f}s")
            hist.append((n, res["t_median"]))
    log(f"finished in {(time.perf_counter() - T0) / 60:.1f} min -> {csv_path}")
    log("plot: .venv/bin/python bench/plot_scaling.py")


if __name__ == "__main__":
    main()
