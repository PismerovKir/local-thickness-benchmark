"""Run a child process with a memory watchdog and a timeout.

Why: a method that suddenly needs more RAM than the machine has (e.g. Dahl's
conventional algorithm on a large sphere) pushes the whole system into swap and
freezes it. The watchdog polls the resident memory of the child and of all its
descendants (same process group) every 0.5 s and kills the group as soon as the
limit is exceeded, so the benchmark records "oom" and moves on.

Usage:
    from procguard import run_guarded
    status, rc, peak_gb, seconds = run_guarded(cmd, timeout=1800, mem_limit_gb=15,
                                               on_line=print)
status is one of "ok", "error" (non-zero exit), "timeout", "oom".
"""
import os
import signal
import subprocess
import threading
import time

PAGE = os.sysconf("SC_PAGE_SIZE")


def total_ram_gb():
    return PAGE * os.sysconf("SC_PHYS_PAGES") / 2**30


def available_ram_gb():
    """MemAvailable from /proc/meminfo: RAM that can be used without swapping."""
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return total_ram_gb() / 2


def _group_rss_gb(pgid):
    total = 0
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            if os.getpgid(int(pid)) != pgid:
                continue
            with open(f"/proc/{pid}/statm") as f:
                total += int(f.read().split()[1]) * PAGE
        except (ProcessLookupError, FileNotFoundError, PermissionError, OSError):
            continue
    return total / 2**30


def run_guarded(cmd, timeout, mem_limit_gb, on_line=None):
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)
    pgid = p.pid
    state = {"status": None, "peak": 0.0}
    done = threading.Event()

    def watchdog():
        while not done.wait(0.5):
            rss = _group_rss_gb(pgid)
            state["peak"] = max(state["peak"], rss)
            if rss > mem_limit_gb:
                state["status"] = "oom"
            elif time.perf_counter() - t0 > timeout:
                state["status"] = "timeout"
            if state["status"]:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                return
    threading.Thread(target=watchdog, daemon=True).start()

    for line in p.stdout:
        if on_line:
            on_line(line.rstrip("\n"))
    rc = p.wait()
    done.set()
    status = state["status"] or ("ok" if rc == 0 else "error")
    return status, rc, round(state["peak"], 2), time.perf_counter() - t0
