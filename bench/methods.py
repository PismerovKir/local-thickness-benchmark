"""Unified wrappers around local thickness implementations.

Every wrapper takes a binary 3D numpy array (z, y, x) and returns
local thickness as DIAMETER in voxels (float32), so results are directly
comparable. Radius-based implementations are multiplied by 2 here.

Timing covers only the computation itself (no file I/O, no JVM start-up, no numpy <-> tool
conversion). The benchmarks measure memory over the same window: COMPUTING is set during it.
"""
import glob
import os
import subprocess
import tempfile
import threading
import time
from functools import partial

import numpy as np

import ij_methods



# ==========================================================================================
# Methods used by the benchmarks, in the order of tables and plots:
#     name: (label for figures, function B -> (diameter map, seconds))
# To switch a method off, comment out its line. ImageJ/Fiji plugins run only with --ij.
# Any method can also be run on a downscaled image (Dahl & Dahl's trick, see scaled()):
# ask for "<name>@<factor>", e.g. --only pi2_separable@0.5; add ImageJ's cleanup before masking
# (cleanup.py): "<name>+clean"; the colleague's "1 voxel smaller" convention: "-1";
# combined e.g. pi2_hildebrand+clean-1@0.5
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

    # not public and not claimed in the paper: left out of the comparison (supervisor, 12.11.2026);
    # same pipeline as ImageJ, values 1 voxel smaller (= pi2_separable+clean-1)
    # "colleague_lt": ("lt (colleague)", lambda B: colleague_lt(B)),

    # the other image-border setting
    # "colleague_lt_solid": ("lt (colleague), solid_faces", lambda B: colleague_lt(B, solid_faces=True)),

    # ---- exact ----

    "pi2_separable": ("pi2, separable (Miettinen)", lambda B: pi2_tmap(B)),

    "pi2_hildebrand": ("pi2, Hildebrand", lambda B: pi2_tmap(B, save_memory=True)),

    # our solution in memory: input check -> pi2 separable -> cleanup + mask -> 1-voxel correction
    # (out-of-core: pi2_blocks.py --cleanup --thin)
    "ours": ("pi2 + cleanup + 1-voxel correction (ours)", lambda B: ours(B)),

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
    """'pi2_separable+clean-1@0.5' -> ('pi2_separable', 0.5, True, True);
    a plain name -> (name, None, False, False)."""
    base, _, factor = name.partition("@")
    minus = base.endswith("-1")
    base = base.removesuffix("-1")
    clean = base.endswith("+clean")
    return base.removesuffix("+clean"), (float(factor) if factor else None), clean, minus


def is_on(name):
    """The method (or the method it scales) is in METHODS, i.e. not commented out."""
    return _split(name)[0] in METHODS


def label(name):
    """Name for figures and tables (methods switched off keep their code name)."""
    base, factor, clean, minus = _split(name)
    text = METHODS[base][0] if base in METHODS else base
    text += " + cleanup" if clean else ""
    text += " − 1" if minus else ""
    return f"{text}, scaled {factor:g}" if factor else text


def function(name):
    base, factor, clean, minus = _split(name)
    fn = METHODS[base][1]
    if clean:
        fn = cleaned(fn)
    if minus:
        fn = minus_one(fn)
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


COMPUTING = threading.Event()   # set while a method computes (the timed part); scaling.py samples memory then


def _timed(fn, *args, **kwargs):
    COMPUTING.set()
    t0 = time.perf_counter()
    try:
        out = fn(*args, **kwargs)
    finally:
        t = time.perf_counter() - t0
        COMPUTING.clear()
    return out, t


def cleaned(fn):
    """The method followed by ImageJ's surface cleanup (cleanup.py) and the object mask.
    Time = the method's own time (as for every method, without numpy <-> tool conversion)
    + cleanup + mask."""
    def run(B):
        from cleanup import surface_cleanup
        def clean_and_mask(T):
            T = surface_cleanup(T)
            np.multiply(T, B, out=T)                # in place: no full-size copy
            return T
        T, t = fn(B)
        T, t_clean = _timed(clean_and_mask, T)
        return T, t + t_clean
    return run


def ours(B):
    """Our solution in memory. The input is checked first (cleanup.check_input): an empty image gives
    zeros without calling pi2, a full one (no background, thickness undefined) raises ValueError instead
    of letting pi2 run out of memory. Then pi2's separable algorithm, ImageJ's surface cleanup and the
    object mask (as in "+clean"), and the correction for structures 1 voxel thick (cleanup.minus_one_thin).
    Time = the check + pi2's own time + cleanup, mask and correction."""
    from cleanup import check_input, minus_one_thin, surface_cleanup
    kind, t_check = _timed(check_input, B)
    if kind == "empty":
        return np.zeros(B.shape, np.float32), t_check
    if kind == "full":
        raise ValueError("no background voxel: local thickness is undefined (the object fills the image)")
    T, t = pi2_tmap(B)

    def post(T):
        T = surface_cleanup(T)
        np.multiply(T, B, out=T)                    # in place: no full-size copy
        return minus_one_thin(T)
    T, t_post = _timed(post, T)
    return T, t_check + t + t_post


def minus_one(fn):
    """The colleague's convention: thickness 1 voxel smaller (balls end at the voxel boundary)."""
    def run(B):
        def subtract(T):
            T = np.ascontiguousarray(T, dtype=np.float32)
            np.subtract(T, 1, out=T, where=T > 0)   # in place: no full-size copy
            return T
        T, t = fn(B)
        T, t_minus = _timed(subtract, T)
        return T, t + t_minus
    return run


def scaled(fn, B, factor):
    """Dahl & Dahl's scaling trick around any method, without touching the method itself:
    downscale the image by `factor` (1/factor must be an integer: 0.5, 0.25, ...), compute LT there,
    scale the result back up (rescale.py: block majority down, mask-normalised trilinear up).
    Time = resampling + the method's own time on the small image. Memory: the output array and
    1/k^3 - size small arrays only. Structures thinner than ~1/factor voxels can get lost (value 0).
    """
    import rescale
    k = round(1 / factor)
    if abs(k * factor - 1) > 1e-9:
        raise ValueError(f"scaling factor must be 1/integer, got {factor}")
    small, t_down = _timed(rescale.downscale, B, k)
    T, t_method = fn(small)
    out = np.empty(B.shape, np.float32)
    _, t_up = _timed(lambda: rescale.upscale_into(np.asarray(T, np.float32) * k, small, B, k, out))
    return out, t_down + t_method + t_up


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
        res, _ = _timed(subprocess.run, [NGUYEN_CLI, fin, str(z), str(y), str(x), fout],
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
    del geom                                            # frees pi2's copy of the input
    T = tmap.to_numpy()                                 # Fortran order (pi2's x axis first)
    del tmap
    # C order here, outside the timing like from_numpy above: otherwise +clean and -1 pay for
    # a transposing copy (12-20 s at 1000^3) and the mask for mismatched memory orders
    return np.ascontiguousarray(T, dtype=np.float32), t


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
    return out.astype(np.float32, copy=False), t
