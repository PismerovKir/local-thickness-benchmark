"""ImageJ Local Thickness' surface cleanup step.

ImageJ identifies foreground from nonzero values in the unmasked thickness map. A foreground
voxel touching a zero-valued voxel in its 26-neighborhood is replaced by the mean of its positive,
non-surface neighbors. Voxels beyond the image bounds are ignored, not treated as background.

The wrapper applies the original binary mask only after this step, matching Fiji's order:
thickness map -> cleanup -> mask.
"""
import numpy as np
from numba import njit, prange


@njit(cache=True)
def _touches_background(foreground, z, y, x):
    nz, ny, nx = foreground.shape
    for dz in range(-1, 2):
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                zz, yy, xx = z + dz, y + dy, x + dx
                if (0 <= zz < nz and 0 <= yy < ny and 0 <= xx < nx
                        and not foreground[zz, yy, xx]):
                    return True
    return False


@njit(parallel=True, cache=True)
def _surface(foreground):
    nz, ny, nx = foreground.shape
    surface = np.zeros(foreground.shape, np.bool_)
    for z in prange(nz):
        for y in range(ny):
            for x in range(nx):
                if foreground[z, y, x] and _touches_background(foreground, z, y, x):
                    surface[z, y, x] = True
    return surface


@njit(parallel=True, cache=True)
def _clean(T, surface):
    nz, ny, nx = T.shape
    for z in prange(nz):
        for y in range(ny):
            for x in range(nx):
                if not surface[z, y, x]:
                    continue
                total, count = 0.0, 0
                for dz in range(-1, 2):
                    for dy in range(-1, 2):
                        for dx in range(-1, 2):
                            zz, yy, xx = z + dz, y + dy, x + dx
                            if 0 <= zz < nz and 0 <= yy < ny and 0 <= xx < nx:
                                value = T[zz, yy, xx]
                                if value > 0 and not surface[zz, yy, xx]:
                                    total += value
                                    count += 1
                if count > 0:
                    T[z, y, x] = total / count


@njit(parallel=True, cache=True)
def _minus_one_thin(T, lt_max):
    nz, ny, nx = T.shape
    for z in prange(nz):
        for y in range(ny):
            for x in range(nx):
                v = T[z, y, x]
                if v <= 0 or v > lt_max:
                    continue
                # background (0) on both sides along an axis; beyond the image the object continues.
                # Values only change from >= 2 to >= 1, never to 0, so reading neighbours in place is safe
                if ((0 < z < nz - 1 and T[z - 1, y, x] == 0 and T[z + 1, y, x] == 0)
                        or (0 < y < ny - 1 and T[z, y - 1, x] == 0 and T[z, y + 1, x] == 0)
                        or (0 < x < nx - 1 and T[z, y, x - 1] == 0 and T[z, y, x + 1] == 0)):
                    T[z, y, x] = v - 1


def minus_one_thin(T, lt_max=2.001):
    """"-1" only where the structure is 1 voxel thick: an object voxel (T > 0) with LT <= lt_max
    and background (T == 0) on both sides along x, y or z. In place, one pass, no extra memory.
    T: masked float32 thickness map (z-y-x) where the background is 0."""
    _minus_one_thin(T, lt_max)
    return T


def surface_cleanup(T):
    """Apply Fiji's cleanup to an unmasked float32 thickness map (z-y-x), in place."""
    T = np.ascontiguousarray(T, dtype=np.float32)
    foreground = np.ascontiguousarray(T != 0)
    _clean(T, _surface(foreground))
    return T


def surface_cleanup_file(path, shape, slab=64, minus_one=False):
    """Block-wise (out-of-core) version of surface_cleanup for a float32 .raw file, in place.

    The file is processed in slabs of `slab` z-slices plus 2 extra slices on each side: a voxel's
    new value needs the surface flags of its neighbours, and a flag needs that neighbour's
    neighbours. Only surface voxels change and only non-surface voxels are read, so the slabs can be
    cleaned one after another in place - the result is identical to surface_cleanup().
    minus_one: also subtract 1 from every nonzero voxel (the colleague's convention).
    Memory: about (slab + 4) slices. Plain reads and writes, not np.memmap: mapped pages of the whole
    file would stay in the process memory.
    """
    nz = shape[0]
    plane = shape[1] * shape[2]

    def read(f, a, b):
        f.seek(a * plane * 4)
        return np.fromfile(f, np.float32, (b - a) * plane).reshape((b - a,) + tuple(shape[1:]))

    def write(f, z, part):
        f.seek(z * plane * 4)
        np.ascontiguousarray(part, dtype=np.float32).tofile(f)

    with open(path, "r+b") as f:
        for z0 in range(0, nz, slab):
            z1 = min(z0 + slab, nz)
            a, b = max(z0 - 2, 0), min(z1 + 2, nz)
            chunk = read(f, a, b)
            _clean(chunk, _surface(np.ascontiguousarray(chunk != 0)))
            write(f, z0, chunk[z0 - a:z1 - a])
        if minus_one:          # a second pass: the cleanup above must read unshifted neighbours
            for z0 in range(0, nz, slab):
                part = read(f, z0, min(z0 + slab, nz))
                write(f, z0, np.where(part > 0, part - 1, 0))
