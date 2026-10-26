"""Unified wrappers around local thickness implementations.

Every wrapper takes a binary 3D numpy array (z, y, x) and returns
local thickness as DIAMETER in voxels (float32), so results are directly
comparable. Radius-based implementations are multiplied by 2 here.

Timing covers only the computation itself (no file I/O, no JVM start-up).
"""
import glob
import os
import subprocess
import tempfile
import time
from functools import partial

import numpy as np

import ij_methods



# ==========================================================================================
# Methods used by the benchmarks, in the order of tables and plots:
#     name: (label for figures, function B -> (diameter map, seconds))
# To switch a method off, comment out its line. ImageJ/Fiji plugins run only with --ij.
# Any method can also be run on a downscaled image (Dahl & Dahl's trick, see scaled()):
# ask for "<name>@<factor>", e.g. --only pi2_separable@0.5
# ==========================================================================================
METHODS = {
    # ---- ImageJ / Fiji plugins ----

    "fiji_localthickness": ("ImageJ Local Thickness", ij_methods.fiji_localthickness),

    # identical to the line above inside the object (only the background is not zeroed)
    # "fiji_localthickness_nomask": ("ImageJ Local Thickness (no mask)",
    #                                partial(ij_methods.fiji_localthickness, mask=False)),

    # BoneJ calls the same Local Thickness plugin
    # "bonej_thickness": ("BoneJ Thickness", ij_methods.bonej_thickness),

    # same algorithm and author as pi2, slower and needs several times more memory
    # "fast_thickmap": ("Fast Thickmap (Miettinen)", ij_methods.fast_thickmap),

    # ---- colleague's code ----

    "colleague_lt": ("lt (colleague)", lambda B: colleague_lt(B)),

    # the other image-border setting
    # "colleague_lt_solid": ("lt (colleague), solid_faces", lambda B: colleague_lt(B, solid_faces=True)),

    # ---- exact ----

    "pi2_separable": ("pi2, separable (Miettinen)", lambda B: pi2_tmap(B)),

    "pi2_hildebrand": ("pi2, Hildebrand", lambda B: pi2_tmap(B, save_memory=True)),

    # with skeleton (library default): ~13% of object voxels left at 0
    # "ormir": ("ORMIR_XCT (skeleton)", lambda B: ormir(B)),

    "ormir_noskel": ("ORMIR_XCT (no skeleton)", lambda B: ormir(B, skeletonize=False)),

    "nguyen_bruteforce": ("Nguyen, brute force", lambda B: nguyen(B)),

    "porespy_bf": ("PoreSpy bf", lambda B: porespy(B, method="bf")),

    "porespy_imj": ("PoreSpy imj", lambda B: porespy(B, method="imj")),

    "dahl_conventional": ("Dahl conventional", lambda B: dahl_conventional(B)),

    # ---- approximate ----

    "dahl_fast": ("Dahl fast", lambda B: dahl_fast(B)),

    # dahl_fast on a downscaled image; scaling can wrap any method (Dahl & Dahl)
    # "dahl_scaled0.5": ("Dahl scaled 0.5", lambda B: dahl_scaled(B)),

    "porespy_dt25": ("PoreSpy dt (25 radii)", lambda B: porespy(B)),

    "ltedt": ("ltedt", lambda B: ltedt(B)),
}


def _split(name):
    """'pi2_separable@0.5' -> ('pi2_separable', 0.5); a plain name -> (name, None)."""
    base, _, factor = name.partition("@")
    return base, (float(factor) if factor else None)


def is_on(name):
    """The method (or the method it scales) is in METHODS, i.e. not commented out."""
    return _split(name)[0] in METHODS


def label(name):
    """Name for figures and tables (methods switched off keep their code name)."""
    base, factor = _split(name)
    text = METHODS[base][0] if base in METHODS else base
    return f"{text}, scaled {factor:g}" if factor else text


def function(name):
    base, factor = _split(name)
    fn = METHODS[base][1]
    return fn if factor is None else (lambda B: scaled(fn, B, factor))


def needs_fiji(name):
    """True for ImageJ/Fiji plugins: they need tools/Fiji and start a JVM."""
    fn = METHODS[_split(name)[0]][1]
    return getattr(fn, "func", fn).__module__ == "ij_methods"


def selected(use_ij, only=None, skip=()):
    """Names to run: all METHODS (ImageJ ones only with use_ij), or exactly `only`, minus `skip`."""
    names = [m for m in METHODS if use_ij or not needs_fiji(m)]
    if only:
        unknown = [m for m in only if not is_on(m)]
        if unknown:
            raise SystemExit(f"unknown or commented-out methods: {unknown}")
        names = list(only)
    return [m for m in names if m not in skip]


# ==========================================================================================
# Where the external tools live (not in the repository, see README: installation)
# ==========================================================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMPL = os.path.join(ROOT, "implementations")

FIJI = next(iter(sorted(glob.glob(os.path.join(ROOT, "tools", "Fiji*")))), None)       # unpacked Fiji
PI2_DIR = os.path.join(IMPL, "pi2", "repo", "bin-linux64", "release-nocl")             # built pi2
NGUYEN_CLI = os.path.join(IMPL, "nguyen_bruteforce", "cli", "lt_cli")                  # built lt_cli.cpp
COLLEAGUE_DIR = os.path.join(IMPL, "colleague_lt", "src", "lt")                        # folder with lt/


def _timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0


def scaled(fn, B, factor):
    """Dahl & Dahl's scaling trick around any method, without touching the method itself:
    downscale the image by `factor` (< 1), compute LT there, scale the result back up.

    1. downscale: linear interpolation of the object indicator, threshold 0.5 (keeps the object fraction);
    2. LT of the small image with the method, divided by `factor` (thickness in original voxels);
    3. background of the small LT takes the value of the nearest object voxel ("flow-over", as in
       Dahl's code), so that upscaling does not blend the thickness with the zeros outside;
    4. upscale with linear interpolation to the original size, keep the original object only.
    The time includes the resampling. Structures thinner than ~1/factor voxels can get lost.
    """
    from scipy.ndimage import distance_transform_edt, zoom
    t0 = time.perf_counter()
    small = zoom(B.astype(np.float32), factor, order=1) > 0.5
    T, _ = fn(small)
    T = np.asarray(T, np.float32) / factor
    if small.any() and not small.all():
        idx = distance_transform_edt(~small, return_distances=False, return_indices=True)
        T = T[tuple(idx)]
    T = zoom(T, [d / m for d, m in zip(B.shape, T.shape)], order=1)
    return np.where(B, T, 0).astype(np.float32), time.perf_counter() - t0


# --- Dahl & Dahl, localthickness (radius) -----------------------------------

def dahl_fast(B):
    import localthickness as lt
    out, t = _timed(lt.local_thickness, B.astype(bool), scale=1)
    return 2 * out.astype(np.float32), t


def dahl_scaled(B, scale=0.5):
    import localthickness as lt
    out, t = _timed(lt.local_thickness, B.astype(bool), scale=scale)
    return 2 * out.astype(np.float32), t


def dahl_conventional(B):
    import localthickness as lt
    out, t = _timed(lt.local_thickness_conventional, B.astype(bool))
    return 2 * out.astype(np.float32), t


# --- PoreSpy (radius) ---------------------------------------------------------

def porespy(B, method="dt", sizes=25):
    import porespy as ps
    out, t = _timed(ps.filters.local_thickness, B.astype(bool), method=method, sizes=sizes)
    return 2 * out.astype(np.float32), t


# --- ltedt, Jeppesen (integer radius) -------------------------------------------

def ltedt(B, parallel=os.cpu_count()):
    from ltedt import local_thickness
    out, t = _timed(local_thickness, B.astype(bool), implementation="edt", parallel=parallel)
    return 2 * out.astype(np.float32), t


# --- ORMIR_XCT, Hildebrand sphere fitting (diameter) ---------------------------

def ormir(B, oversample=False, skeletonize=True):
    from ormir_xct.core.util.hildebrand_thickness import compute_local_thickness_from_mask
    out, t = _timed(compute_local_thickness_from_mask, B.astype(bool), 1.0,
                    oversample=oversample, skeletonize=skeletonize)
    return out.astype(np.float32), t


# --- Nguyen et al. 2022 brute force, C++ CLI (diameter) ----------------------------

def nguyen(B):
    """Wall time reported is TIME_LT + TIME_DM printed by the binary."""
    with tempfile.TemporaryDirectory() as d:
        fin, fout = os.path.join(d, "in.raw"), os.path.join(d, "out.raw")
        np.ascontiguousarray(B, dtype=np.uint8).tofile(fin)
        z, y, x = B.shape
        res = subprocess.run([NGUYEN_CLI, fin, str(z), str(y), str(x), fout],
                             capture_output=True, text=True, check=True)
        times = dict(l.split() for l in res.stdout.splitlines() if l.startswith("TIME_"))
        out = np.fromfile(fout, dtype=np.float32).reshape(B.shape)
    return out, float(times["TIME_DM"]) + float(times["TIME_LT"])


# --- pi2 tmap, Miettinen et al. 2025 (diameter) -------------------------------------

_pi = None


def pi2_tmap(B, save_memory=False, round_dist=False):
    """save_memory=False: separable algorithm; True: Hildebrand algorithm."""
    global _pi
    if _pi is None:
        import sys
        sys.path.insert(0, PI2_DIR)
        from pi2py2 import Pi2
        _pi = Pi2(PI2_DIR)
    from pi2py2 import ImageDataType
    geom = _pi.newimage()
    geom.from_numpy(np.ascontiguousarray(B, dtype=np.uint32))
    tmap = _pi.newimage(ImageDataType.FLOAT32)
    _, t = _timed(_pi.tmap, geom, tmap, 0, round_dist, save_memory)
    return tmap.to_numpy().astype(np.float32), t


# --- colleague's implementation (supervisor's colleague, 2026-10-16) -------------------

def colleague_lt(B, solid_faces=False):
    """ImageJ-like LT: EDT -> ridge spheres in a compiled C++/OpenMP library -> numba surface cleanup.

    The library computes LT of the FALSE voxels (black, value 0), so the object is passed inverted.
    solid_faces=False: outside of the image counts as the same phase as the object (spheres may leave the
    image); True: outside is the other phase (spheres must stay inside the image).
    Output convention: diameter = ImageJ value - 1 (e.g. a 10-voxel plate gives 9).
    """
    import sys
    if COLLEAGUE_DIR not in sys.path:
        sys.path.insert(0, COLLEAGUE_DIR)
    from lt.run import main as colleague_main
    inv = np.ascontiguousarray(~B.astype(bool))
    out, t = _timed(colleague_main, inv, solid_faces)
    return out.astype(np.float32), t
