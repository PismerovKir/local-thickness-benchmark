"""Boundary noise without pretending to know the answer: two numbers per implementation.

With noise the clean shape's local thickness is not the answer for the noisy shape: dents shrink the
largest inscribed balls (by about 3 voxels inside the 64^3 shapes). So instead of an "error":
  1. deviation from the exact LT of the noisy shape itself. Reference: pi2 separable on the noisy
     shape (exact by definition, no cleanup); the same deviation on the clean shapes is given for
     comparison, since implementations differ in convention even without noise;
  2. change caused by the noise: LT(noisy) - LT(clean) of the same implementation, on the voxels
     that belong to both shapes (mean and mean |.|).
Surface voxels (of the noisy shape) and interior voxels (depth > 2.5) separately, averaged over the
six shapes. Reads the maps saved by analytic_eval.py: clean ones from analytic_n64 (cleanup variants
from analytic_n64_cleanup_v2 when there), noisy ones from analytic_n64_noise0.3.

Example:
    .venv/bin/python bench/noise_compare.py --out bench/out/noise_compare
Output: <out>/noise_compare.csv (per implementation, shape and part), summary printed.
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
SHAPES = ["sphere", "cube", "cylinder_x", "cylinder_45", "cone_x", "cone_45"]
REF = "pi2_separable"


def lt(folder, shape, method):
    p = os.path.join(OUT, folder, "lt", f"{shape}__{method}.npy")
    return np.load(p).astype(np.float64) if os.path.exists(p) else None


def clean_map(shape, method):
    if method.endswith("+clean"):
        T = lt("analytic_n64_cleanup_v2", shape, method)
        if T is not None:
            return T
    return lt("analytic_n64", shape, method)


def main():
    import analytic
    from analytic_eval import regions
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--noise", type=float, default=0.3)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    noisy = analytic.suite(64, noise=a.noise)
    clean = analytic.suite(64, edge=False)
    methods = sorted({f.split("__")[1][:-4] for f in os.listdir(os.path.join(OUT, f"analytic_n64_noise{a.noise:g}", "lt"))
                      if "colleague" not in f})
    rows = []
    for m in methods:
        for s in SHAPES:
            Bn, _, info = noisy[s]
            Bc = clean[s][0]
            Tn, Tc = lt(f"analytic_n64_noise{a.noise:g}", s, m), clean_map(s, m)
            Rn, Rc = lt(f"analytic_n64_noise{a.noise:g}", s, REF), clean_map(s, REF)
            if any(x is None for x in (Tn, Tc, Rn, Rc)):
                continue
            reg = regions(Bn, 64, info.get("true_diameter", info.get("true_max", 0)), s)
            regc = regions(Bc, 64, info.get("true_diameter", info.get("true_max", 0)), s)
            both = Bn & Bc
            for part in ("surface", "interior"):
                sel, selc = reg[part] & both, regc[part]
                rows.append(dict(method=m, shape=s, part=part, voxels=int(sel.sum()),
                                 dev_from_exact_noisy=round(float(np.abs(Tn[sel] - Rn[sel]).mean()), 3),
                                 dev_from_exact_clean=round(float(np.abs(Tc[selc] - Rc[selc]).mean()), 3),
                                 noise_change_mean=round(float((Tn[sel] - Tc[sel]).mean()), 3),
                                 noise_change_abs=round(float(np.abs(Tn[sel] - Tc[sel]).mean()), 3)))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "noise_compare.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"averages over {len(SHAPES)} shapes; deviation from {REF} (exact) on the noisy / clean shape; "
          "change caused by the noise (mean, mean |.|)")
    for part in ("surface", "interior"):
        print(f"\n{part}:")
        print(f"  {'method':22s} {'dev noisy':>9s} {'dev clean':>9s} {'change':>8s} {'|change|':>8s}  shapes")
        for m in methods:
            r = [x for x in rows if x["method"] == m and x["part"] == part]
            if r:
                v = {k: np.mean([x[k] for x in r]) for k in ("dev_from_exact_noisy", "dev_from_exact_clean",
                                                            "noise_change_mean", "noise_change_abs")}
                print(f"  {m:22s} {v['dev_from_exact_noisy']:9.2f} {v['dev_from_exact_clean']:9.2f} "
                      f"{v['noise_change_mean']:+8.2f} {v['noise_change_abs']:8.2f}  {len(r)}")


if __name__ == "__main__":
    main()
