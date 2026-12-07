"""Compare every implementation with the ANALYTIC local thickness on synthetic shapes.

Shapes and formulas: bench/analytic.py (sphere, cube, through cylinder and cone,
cylinder and cone along x and at 45 degrees, plus edge cases: one voxel, plate and
line one voxel thick, empty and full image). All values are diameters in voxels.

--noise p adds random boundary noise (analytic.boundary_noise). The analytic LT of the
clean shape is then a reference, not the exact answer: errors are computed only on
voxels that belong to both the clean and the noisy shape, and the interior errors
are the meaningful ones.

For every (method, shape) the error  e = LT_method - LT_analytic  is computed on
the object voxels and summarised:
  all       - all object voxels
  interior  - object voxels at depth >= 3 voxels (EDT > 2.5): no surface noise
  surface   - object voxels with a background voxel among the 26 neighbours
  inner     - object voxels farther than one diameter from every image face
              (removes the effect of what an implementation assumes beyond the image)
Reported: mean signed error (bias), mean |e|, max |e|, share of voxels with |e| > 1,
and the number of object voxels that got 0 (holes).

Also a boundary test: a through cylinder along x; the LT on the first/last x-slice
shows whether an implementation treats the space beyond the image as object
(value = diameter) or as background (smaller values).

Every (method, shape) runs in its own process under a memory watchdog
(bench/procguard.py): if it exceeds --mem-limit-gb it is killed and recorded as
"oom" instead of freezing the machine. Finished pairs are skipped on restart.

Examples:
    .venv/bin/python bench/analytic_eval.py --ij                    # everything, n = 64
    .venv/bin/python bench/analytic_eval.py --skip dahl_conventional
    .venv/bin/python bench/analytic_eval.py --n 96 --only pi2_separable pi2_hildebrand
    .venv/bin/python bench/analytic_eval.py --ij --noise 0.3          # rough surfaces
Output: bench/out/analytic_n<N>[_noise<p>]/  metrics.csv, boundary.csv, runs.csv, results_<shape>.npz
Figures: .venv/bin/python bench/analytic_plots.py
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analytic  # noqa: E402

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def regions(B, n, diam, shape=None):
    from scipy.ndimage import binary_erosion, distance_transform_edt
    D = distance_transform_edt(np.pad(B, 1))[1:-1, 1:-1, 1:-1]
    surface = B & ~binary_erosion(np.pad(B, 1), structure=np.ones((3, 3, 3)))[1:-1, 1:-1, 1:-1]
    interior = B & (D > 2.5)
    if shape in ("cylinder_x", "cylinder_45"):
        # These cylinders continue outside the field of view. Evaluate only where
        # the entire 2.5-voxel neighbourhood lies inside the recorded volume.
        observed = np.zeros_like(B)
        observed[3:-3, 3:-3, 3:-3] = True
        interior &= observed
        surface &= observed
    m = int(np.ceil(diam))
    inner = np.zeros_like(B)
    if n - 2 * m > 0:
        inner[m:n - m, m:n - m, m:n - m] = True
    return {"all": B, "interior": interior, "surface": surface, "inner": B & inner}


def stats(e, mask, T):
    v = e[mask]
    if v.size == 0:
        return dict(n=0, bias=np.nan, mae=np.nan, max_abs=np.nan, frac_gt1=np.nan, zeros=0)
    return dict(n=int(v.size), bias=float(v.mean()), mae=float(np.abs(v).mean()),
                max_abs=float(np.abs(v).max()), frac_gt1=float((np.abs(v) > 1).mean()),
                zeros=int((T[mask] == 0).sum()))


# ------------------------------------------------------------------------------------------
def out_folder(n, noise):
    return os.path.join(HERE, "out", f"analytic_n{n}" + (f"_noise{noise:g}" if noise > 0 else ""))


def worker(method, shape, n, noise, seed, out_file):
    """Compute one method on one shape, save the LT to out_file (.npy), print time."""
    import methods
    if methods.needs_fiji(method):
        import ij_methods
        ij_methods.ij()
    B, _, _ = analytic.suite(n, noise=noise, seed=seed)[shape]
    stop = [False]

    import threading
    t0 = time.perf_counter()

    def beat():
        while not stop[0]:
            time.sleep(15)
            if not stop[0]:
                log(f"        ... still running {method} on {shape} ({time.perf_counter() - t0:.0f}s)")
    threading.Thread(target=beat, daemon=True).start()
    T, t = methods.function(method)(B)
    stop[0] = True
    np.save(out_file, np.where(B, T, 0).astype(np.float32))
    print("RESULT " + json.dumps({"time_s": t}), flush=True)


# ------------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--noise", type=float, default=0.0, help="probability to flip a boundary voxel (0 = clean)")
    p.add_argument("--seed", type=int, default=0, help="random seed for --noise")
    p.add_argument("--ij", action="store_true")
    p.add_argument("--only", nargs="*")
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--shapes", nargs="*")
    p.add_argument("--timeout", type=float, default=1200, help="per (method, shape), seconds")
    p.add_argument("--out", help="output folder (default: bench/out/analytic_n<N>[_noise<p>])")
    from procguard import total_ram_gb, run_guarded
    p.add_argument("--mem-limit-gb", type=float, default=round(0.5 * total_ram_gb(), 1))
    p.add_argument("--worker", nargs=3, metavar=("METHOD", "SHAPE", "OUT"), help=argparse.SUPPRESS)
    a = p.parse_args()

    if a.worker:
        code = 0
        try:
            worker(a.worker[0], a.worker[1], a.n, a.noise, a.seed, a.worker[2])
        except BaseException:
            import traceback
            traceback.print_exc()
            code = 1
        sys.stdout.flush()
        os._exit(code)

    import methods
    names = methods.selected(a.ij, a.only, a.skip)

    out = os.path.abspath(a.out) if a.out else out_folder(a.n, a.noise)
    tmp = os.path.join(out, "lt")
    os.makedirs(tmp, exist_ok=True)
    runs_path = os.path.join(out, "runs.csv")
    runs = {}
    if os.path.exists(runs_path):
        for r in csv.DictReader(open(runs_path)):
            runs[(r["method"], r["shape"])] = r

    suite = analytic.suite(a.n, noise=a.noise, seed=a.seed)
    if a.shapes:
        suite = {k: v for k, v in suite.items() if k in a.shapes}
    log(f"n={a.n}, {len(names)} methods x {len(suite)} shapes, memory limit {a.mem_limit_gb} GB -> {out}")

    for si, (sname, (B, T_true, info)) in enumerate(suite.items(), 1):
        Bc = B & info.get("clean", B)
        lt_range = f"{T_true[Bc].min():.2f}..{T_true[Bc].max():.2f}" if Bc.any() else "-"
        log(f"[shape {si}/{len(suite)}] {sname}: {int(B.sum())} voxels, analytic LT {lt_range}")
        for mi, m in enumerate(names, 1):
            f = os.path.join(tmp, f"{sname}__{m}.npy")
            prev = runs.get((m, sname))
            if prev and (prev["status"] != "ok" or os.path.exists(f)):
                log(f"    [{mi}/{len(names)}] {m}: already done ({prev['status']}), skipping")
                continue
            log(f"    [{mi}/{len(names)}] {m} on {sname}")
            res = {}

            def on_line(line):
                if line.startswith("RESULT "):
                    res.update(json.loads(line[7:]))
                elif "still running" in line or "Error" in line or "Traceback" in line:
                    print(line, flush=True)
            cmd = [sys.executable, os.path.abspath(__file__), "--n", str(a.n), "--noise", str(a.noise),
                   "--seed", str(a.seed), "--worker", m, sname, f]
            status, rc, peak, wall = run_guarded(cmd, a.timeout, a.mem_limit_gb, on_line)
            if status == "ok" and not res:
                status = "error"
            runs[(m, sname)] = {"method": m, "shape": sname, "status": status,
                                "time_s": round(res.get("time_s", float("nan")), 3),
                                "peak_rss_gb": peak, "wall_s": round(wall, 1)}
            with open(runs_path, "w", newline="") as fo:
                w = csv.DictWriter(fo, fieldnames=list(next(iter(runs.values())).keys()))
                w.writeheader()
                w.writerows(runs.values())
            msg = {"ok": "done", "oom": f"KILLED: memory > {a.mem_limit_gb} GB",
                   "timeout": f"KILLED: timeout {a.timeout:.0f}s", "error": "FAILED"}[status]
            log(f"        {msg}: {res.get('time_s', float('nan')):.2f}s, peak RAM {peak:.2f} GB")

    # ---------------- metrics from the saved LT maps -----------------------------------------
    # for every switched-on method with results in this folder, not only for this run's --only;
    # order: as in methods.METHODS, scaled variants after their method
    order = list(methods.METHODS)
    names = sorted({m for m, _ in runs} | set(names), key=lambda m: (
        order.index(methods._split(m)[0]) if methods.is_on(m) else len(order), -(methods._split(m)[1] or 1),
        methods._split(m)[2], methods._split(m)[3]))
    names = [m for m in names if methods.is_on(m)]
    rows, boundary = [], []
    for sname, (B, T_true, info) in suite.items():
        diam = info.get("true_diameter", info.get("true_max"))
        B_eval = B & info.get("clean", B)        # with noise: voxels of both the clean and the noisy shape
        reg = {k: v & B_eval for k, v in regions(B, a.n, diam, sname).items()}
        results = {"analytic": T_true.astype(np.float32), "B": B_eval}
        for m in names:
            r = runs.get((m, sname))
            f = os.path.join(tmp, f"{sname}__{m}.npy")
            if not r or r["status"] != "ok" or not os.path.exists(f):
                rows.append({"shape": sname, "method": m, "status": r["status"] if r else "missing"})
                continue
            T = np.load(f)
            results[m] = T
            e = np.where(B_eval, T - T_true, 0)
            row = {"shape": sname, "method": m, "status": "ok", "time_s": r["time_s"], "peak_rss_gb": r["peak_rss_gb"]}
            for rn, mask in reg.items():
                for k, v in stats(e, mask, T).items():
                    row[f"{rn}_{k}"] = v
            rows.append(row)
            if sname == "cylinder_x":
                ends = np.concatenate([T[:, :, 0][B[:, :, 0]], T[:, :, -1][B[:, :, -1]]])
                mid = T[:, :, a.n // 2][B[:, :, a.n // 2]]
                boundary.append({"method": m, "true_diameter": diam,
                                 "end_slices_median": float(np.median(ends)), "end_slices_min": float(ends.min()),
                                 "middle_slice_median": float(np.median(mid))})
        np.savez_compressed(os.path.join(out, f"results_{sname}.npz"), **results)

    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(out, "metrics.csv"), "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    if boundary:
        with open(os.path.join(out, "boundary.csv"), "w", newline="") as fo:
            w = csv.DictWriter(fo, fieldnames=list(boundary[0].keys()))
            w.writeheader()
            w.writerows(boundary)
    log(f"saved {out}/metrics.csv, boundary.csv, runs.csv, results_*.npz")
    log("figures: .venv/bin/python bench/analytic_plots.py")


if __name__ == "__main__":
    code = 0
    try:
        main()
    except SystemExit as e:  # --help or a wrong argument
        code = e.code if isinstance(e.code, int) else 0
    except BaseException:
        import traceback
        log("ERROR, traceback below")
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    os._exit(code)
