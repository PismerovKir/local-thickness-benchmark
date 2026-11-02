"""Downscale / upscale for the scaling wrapper (methods.scaled), for integer factors 1/f.

downscale(B, k): a small voxel is object if more than half of its k x k x k block of original
    voxels is object (blocks at the image edge use only the voxels inside the image).
upscale_into(T_small, M_small, B, k, out): trilinear interpolation normalised by the small object
    mask - sum(w * T * M) / sum(w * M) over the 8 nearest small voxels - so the thickness is never
    blended with the zeros of the background. Written only into object voxels of B; a voxel with no
    small object voxel among its 8 neighbours gets 0. Small voxel j covers original voxels
    j*k .. j*k+k-1, its centre is at original coordinate j*k + (k-1)/2.
Both run in parallel and need no full-size temporary arrays.
"""
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def _down(B, k, small):
    nz, ny, nx = B.shape
    sz, sy, sx = small.shape
    for zs in prange(sz):
        for ys in range(sy):
            for xs in range(sx):
                inside, total = 0, 0
                for z in range(zs * k, min(zs * k + k, nz)):
                    for y in range(ys * k, min(ys * k + k, ny)):
                        for x in range(xs * k, min(xs * k + k, nx)):
                            total += 1
                            if B[z, y, x]:
                                inside += 1
                small[zs, ys, xs] = 2 * inside > total


def downscale(B, k):
    small = np.zeros(tuple(-(-d // k) for d in B.shape), np.bool_)
    _down(np.ascontiguousarray(B, dtype=np.bool_), k, small)
    return small


def _axis(n, ns, k):
    """For original indices 0..n-1: lower small index, upper small index, weight of the upper one."""
    s = (np.arange(n) - (k - 1) / 2) / k
    lo = np.floor(s).astype(np.int64)
    w = (s - lo).astype(np.float32)
    hi = lo + 1
    w[lo < 0] = 0.0
    lo = np.clip(lo, 0, ns - 1)
    hi = np.clip(hi, 0, ns - 1)
    return lo, hi, w


@njit(parallel=True, cache=True)
def _up(TM, M, B, zl, zh, zw, yl, yh, yw, xl, xh, xw, out):
    nz, ny, nx = B.shape
    for z in prange(nz):
        for y in range(ny):
            for x in range(nx):
                if not B[z, y, x]:
                    out[z, y, x] = 0.0
                    continue
                num, den = 0.0, 0.0
                for a in range(2):
                    zi = zh[z] if a else zl[z]
                    wa = zw[z] if a else 1.0 - zw[z]
                    for b in range(2):
                        yi = yh[y] if b else yl[y]
                        wb = wa * (yw[y] if b else 1.0 - yw[y])
                        for c in range(2):
                            xi = xh[x] if c else xl[x]
                            w = wb * (xw[x] if c else 1.0 - xw[x])
                            num += w * TM[zi, yi, xi]
                            den += w * M[zi, yi, xi]
                out[z, y, x] = num / den if den > 1e-6 else 0.0


def upscale_into(T_small, M_small, B, k, out):
    M = M_small.astype(np.float32)
    TM = np.asarray(T_small, np.float32) * M
    axes = [_axis(n, ns, k) for n, ns in zip(B.shape, M.shape)]
    _up(TM, M, np.ascontiguousarray(B, dtype=np.bool_), *axes[0], *axes[1], *axes[2], out)
    return out
