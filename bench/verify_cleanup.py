"""Verify bench.cleanup against Fiji's Clean_Up_Local_Thickness plugin.

Runs the Fiji Java class directly on a few deterministic unmasked thickness maps,
including a map that reaches the image edge. It then compares its output with
surface_cleanup() voxel by voxel.

Usage:
    .venv/bin/python bench/verify_cleanup.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from cleanup import surface_cleanup


def maps():
    rng = np.random.default_rng(20261102)

    full = np.full((5, 6, 7), 4.25, dtype=np.float32)

    island = np.zeros((7, 7, 7), dtype=np.float32)
    island[2:5, 2:5, 2:5] = rng.uniform(1, 20, (3, 3, 3)).astype(np.float32)

    edge = np.zeros((7, 7, 7), dtype=np.float32)
    edge[:4, 1:6, 1:6] = rng.uniform(1, 20, (4, 5, 5)).astype(np.float32)

    thin = np.zeros((7, 7, 7), dtype=np.float32)
    thin[1:6, 3, 1:6] = rng.uniform(1, 20, (5, 5)).astype(np.float32)

    return {"full": full, "island": island, "edge": edge, "thin": thin}


def to_imageplus(T):
    from scyjava import jarray, jimport
    ImagePlus = jimport("ij.ImagePlus")
    ImageStack = jimport("ij.ImageStack")
    FloatProcessor = jimport("ij.process.FloatProcessor")

    z, y, x = T.shape
    stack = ImageStack(x, y)
    for plane in T:
        pixels = jarray("f", x * y)
        pixels[:] = plane.ravel()
        stack.addSlice(FloatProcessor(x, y, pixels))
    return ImagePlus("input", stack)


def fiji_cleanup(T):
    import ij_methods
    from scyjava import jimport

    ij_methods.ij()
    Cleaner = jimport("sc.fiji.localThickness.Clean_Up_Local_Thickness")
    cleaner = Cleaner()
    imp = to_imageplus(T)
    cleaner.setup("", imp)
    cleaner.run(None)
    return ij_methods._from_imp(cleaner.getResultImage())


def main():
    limit = 5e-6
    failed = []
    for name, original in maps().items():
        expected = fiji_cleanup(original.copy())
        actual = surface_cleanup(original.copy())
        delta = np.abs(actual - expected)
        maximum = float(delta.max())
        changed = int(np.count_nonzero(actual != original))
        print(f"{name:6s} changed={changed:3d} max_abs_error={maximum:.3g}", flush=True)
        if maximum > limit:
            failed.append((name, maximum))
    if failed:
        raise SystemExit(f"cleanup differs from Fiji: {failed}")
    print("PASS: Python cleanup matches Fiji within 5e-6", flush=True)


if __name__ == "__main__":
    main()
