"""One entry point for the local thickness benchmark.

    python run.py check                                   is every method installed and running?
    python run.py accuracy                                accuracy against exact local thickness + figures
    python run.py accuracy --noise 0.3                    the same with rough (noisy) shape boundaries
    python run.py speed                                   run time and peak memory vs size, synthetic volumes
    python run.py speed --data data/rock --object 255     the same on your volume (a folder of 2D slices)
    python run.py content                                 what drives the time: object volume, thickness, image size

Add --ij to include the ImageJ/Fiji plugins. Results and figures go to bench/out/.
Every step is a script in bench/ with more options (python bench/<script>.py --help).
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(ROOT, "bench")
OUT = os.path.join(BENCH, "out")


def step(script, *args):
    cmd = [sys.executable, os.path.join(BENCH, script)] + [str(x) for x in args]
    shown = [os.path.relpath(c, ROOT) if c.startswith(ROOT) else c for c in cmd[1:]]
    print(">>", " ".join(shown), flush=True)
    if subprocess.run(cmd).returncode != 0:
        sys.exit(f"{script} failed")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--ij", action="store_true", help="also run the ImageJ/Fiji plugins")
    common.add_argument("--only", nargs="+", help="run only these methods (names from bench/methods.py)")
    common.add_argument("--skip", nargs="+", default=[], help="skip these methods")

    c = sub.add_parser("check", parents=[common], help="quick check that every method runs")
    c.add_argument("--n", type=int, default=48, help="volume side")

    a = sub.add_parser("accuracy", parents=[common], help="accuracy against exact local thickness")
    a.add_argument("--n", type=int, default=64, help="volume side")
    a.add_argument("--noise", type=float, default=0.0, help="probability to flip a boundary voxel (0 = clean)")
    a.add_argument("--seed", type=int, default=0, help="random seed for --noise")

    s = sub.add_parser("speed", parents=[common], help="run time and peak memory vs image size")
    s.add_argument("--data", help="folder of 2D slices (PNG/TIF) of your volume; default: synthetic volumes")
    s.add_argument("--object", type=int, choices=[0, 255],
                   help="with --data: pixel value of the object to measure (255 = white, 0 = black, e.g. pores)")
    s.add_argument("--name", help="with --data: name of the results (default: the folder name)")
    s.add_argument("--sizes", type=int, nargs="+", help="without --data: sides of the synthetic volumes")
    sub.add_parser("content", parents=[common], help="time vs object volume, thickness and image size")
    a_ = p.parse_args()

    ij = ["--ij"] if a_.ij else []
    skip = ["--skip", *a_.skip] if a_.skip else []

    if a_.command == "check":
        step("smoke.py", "--n", a_.n, *ij, *(["--only", *a_.only] if a_.only else []), *skip)

    elif a_.command == "accuracy":
        step("analytic_eval.py", "--n", a_.n, "--noise", a_.noise, "--seed", a_.seed, *ij,
             *(["--only", *a_.only] if a_.only else []), *skip)
        step("analytic_plots.py", "--n", a_.n, "--noise", a_.noise)

    elif a_.command == "speed":
        methods = ["--methods", *a_.only] if a_.only else []
        if a_.data:
            if a_.object is None:
                p.error("--data needs --object 255 (object is white) or --object 0 (object is black)")
            name = a_.name or os.path.basename(os.path.normpath(a_.data))
            step("prepare_volume.py", a_.data, "--name", name, "--object", a_.object)
            step("scaling.py", "--volumes-dir", os.path.join(OUT, f"volumes_{name}"), *ij, *methods, *skip)
            step("plot_scaling.py", os.path.join(OUT, f"scaling_{name}"))
        else:
            sizes = ["--sizes", *a_.sizes] if a_.sizes else []
            step("scaling.py", *sizes, *ij, *methods, *skip)
            step("plot_scaling.py")

    elif a_.command == "content":
        step("content.py", *ij, *(["--only", *a_.only] if a_.only else []), *skip)


if __name__ == "__main__":
    main()
