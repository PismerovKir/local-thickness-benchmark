"""Smoke test: run every implementation on small synthetic shapes with known thickness.

Prints progress with timestamps: which method/test is running, a heartbeat for
long runs, elapsed time and the median thickness inside the object (diameter,
voxels) next to the true value.

Examples:
    .venv/bin/python bench/smoke.py                       # Python + C++ methods, n=48
    .venv/bin/python bench/smoke.py --ij                  # + ImageJ plugins (Fiji)
    .venv/bin/python bench/smoke.py --only pi2_separable ltedt --n 64
    .venv/bin/python bench/smoke.py --skip dahl_conventional
"""
import argparse
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import methods  # noqa: E402
import analytic  # noqa: E402

T0 = time.perf_counter()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


class Heartbeat:
    """Prints 'still running' every `period` seconds while a method runs."""

    def __init__(self, label, period=15):
        self.label, self.period = label, period
        self._stop = threading.Event()

    def __enter__(self):
        self._start = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self):
        while not self._stop.wait(self.period):
            log(f"    ... still running {self.label} ({time.perf_counter() - self._start:.0f}s)")

    def __exit__(self, *exc):
        self._stop.set()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=48, help="volume side (voxels)")
    p.add_argument("--ij", action="store_true", help="also run ImageJ/Fiji plugins")
    p.add_argument("--only", nargs="*", help="run only these methods")
    p.add_argument("--skip", nargs="*", default=[], help="skip these methods")
    a = p.parse_args()

    n = a.n
    # analytic shapes; "true" = median of the exact thickness inside the object
    tests = {name: (B, round(float(np.median(T[B])), 2)) for name, (B, T, _) in analytic.suite(n, edge=False).items()}

    todo = {m: methods.function(m) for m in methods.selected(a.ij, a.only, a.skip)}
    if any(methods.needs_fiji(m) for m in todo):
        log("loading ImageJ/Fiji (first start can take several minutes) ...")
        import ij_methods
        with Heartbeat("Fiji init"):
            ij_methods.ij()
        log("Fiji ready")

    log(f"volume {n}^3, {len(todo)} methods x {len(tests)} tests")
    results = []
    for i, (name, fn) in enumerate(todo.items(), 1):
        log(f"[{i}/{len(todo)}] {name}")
        for tname, (B, true_d) in tests.items():
            log(f"    start {name} on {tname}")
            try:
                with Heartbeat(f"{name} on {tname}"):
                    out, t = fn(B)
                med = float(np.median(out[B]))
                log(f"    done  {name} on {tname}: median {med:.2f} (true {true_d}), {t:.3f}s")
                results.append((name, tname, med, true_d, t))
            except Exception as e:
                log(f"    FAIL  {name} on {tname}: {type(e).__name__}: {str(e)[:200]}")
                results.append((name, tname, float("nan"), true_d, float("nan")))

    log("summary (median diameter inside object / true, time):")
    for name in todo:
        row = [f"{m:6.2f}/{d:<3} {t:7.3f}s" for nm, _, m, d, t in results if nm == name]
        print(f"  {name:28s} " + " | ".join(row), flush=True)
    log("finished")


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
    finally:
        # The JVM started by pyimagej keeps the process alive, and
        # scyjava.shutdown_jvm() hangs waiting for ImageJ/BoneJ threads.
        # Hard-exit the process instead; the in-process JVM dies with it.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
