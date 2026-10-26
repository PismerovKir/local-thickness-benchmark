"""Synthetic test objects with ANALYTIC local thickness.

Coordinates: voxel (i, j, k) of an n^3 volume (axes z, y, x) is the unit cube whose
centre is at (i + 0.5, j + 0.5, k + 0.5) in a continuous frame [0, n]^3. A voxel
belongs to the object if its centre lies inside the continuous shape S.
The analytic answer is the local thickness of the CONTINUOUS shape S evaluated at
voxel centres (Hildebrand & Rüegsegger 1997): the diameter of the largest ball
that lies inside S and contains the point.

Shapes (all in voxels, diameters):
  sphere      ball of radius R                         LT = 2R everywhere inside
  cylinder    infinite (through) cylinder of radius R  LT = 2R everywhere inside
  cube        axis-aligned cube with side a            closed form, see cube_lt()
  cone        right circular cone (base radius Rb,     2D reduction + bisection,
              height H), full inside the volume         see cone_lt()

Cylinder and cone can be oriented along the x axis ("x") or at 45 degrees in the
x-y plane ("45").

Edge cases (where implementations often fail or disagree):
  single_voxel  one voxel (a unit cube)                LT = 1
  plate_1       slab one voxel thick, through image    LT = 1
  line_1        line one voxel thick, through image    LT = 1
  empty         no object at all                       nothing to compute, must not crash
  full          the whole image is the object          cube of side n (outside = background)

Boundary noise (suite(noise=p)): voxels next to the boundary flip at random, see
boundary_noise(). The analytic LT of the clean shape is then only a reference.

Every function returns (B, T, info):  B - bool object mask (z, y, x),
T - analytic LT (diameter, voxels) at voxel centres (0 outside), info - dict.
"""
import numpy as np


def _centres(n):
    c = np.arange(n, dtype=np.float64) + 0.5
    return np.meshgrid(c, c, c, indexing="ij")          # z, y, x


def _axis_frame(z, y, x, centre, direction):
    """Coordinates (t along axis, rho distance from axis) for a line through centre."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    P = np.stack([z - centre[0], y - centre[1], x - centre[2]], axis=-1)
    t = P @ d
    rho = np.sqrt(np.maximum((P ** 2).sum(-1) - t ** 2, 0.0))
    return t, rho


DIRECTIONS = {"x": (0.0, 0.0, 1.0), "45": (0.0, 1.0, 1.0)}    # (z, y, x) components


# ---------------------------------------------------------------------------------------
def sphere(n, R):
    z, y, x = _centres(n)
    c = n / 2
    B = (z - c) ** 2 + (y - c) ** 2 + (x - c) ** 2 <= R ** 2
    T = np.where(B, 2.0 * R, 0.0)
    return B, T, {"shape": "sphere", "R": R, "true_diameter": 2 * R}


def cylinder(n, R, orient="x"):
    """Infinite cylinder through the whole volume; LT = 2R inside (if the image border
    is treated as 'the object continues')."""
    z, y, x = _centres(n)
    c = n / 2
    _, rho = _axis_frame(z, y, x, (c, c, c), DIRECTIONS[orient])
    B = rho <= R
    T = np.where(B, 2.0 * R, 0.0)
    return B, T, {"shape": f"cylinder_{orient}", "R": R, "true_diameter": 2 * R}


# ---------------------------------------------------------------------------------------
def cube_lt_from_u(u, a):
    """Analytic LT (diameter) inside a cube of side a.

    u: (..., 3) distances from the point to the nearest face along each axis (0 <= u <= a/2).
    A ball of radius r lies in the cube iff its centre lies in the inner cube [r, a-r]^3;
    it contains p iff dist(p, inner cube) <= r, i.e. sum over axes of max(0, r - u_i)^2 <= r^2.
    With u1 <= u2 <= u3:
      two active axes:  (r-u1)^2 + (r-u2)^2 <= r^2  ->  r <= u1 + u2 + sqrt(2 u1 u2)
      three active:     2r^2 - 2rS + Q <= 0          ->  r <= (S + sqrt(S^2 - 2Q)) / 2
    (one active axis never binds). r is also limited by a/2 (the inscribed ball).
    """
    u = np.sort(u, axis=-1)
    u1, u2, u3 = u[..., 0], u[..., 1], u[..., 2]
    r2 = u1 + u2 + np.sqrt(2 * u1 * u2)
    S = u1 + u2 + u3
    Q = u1 ** 2 + u2 ** 2 + u3 ** 2
    r3 = (S + np.sqrt(np.maximum(S ** 2 - 2 * Q, 0.0))) / 2
    r = np.where(r2 <= u3, r2, r3)
    return 2 * np.minimum(r, a / 2)


def cube(n, a):
    """Axis-aligned cube [c-a/2, c+a/2]^3 with c = n/2; a integer and n-a even -> faces on voxel faces."""
    z, y, x = _centres(n)
    lo, hi = (n - a) / 2, (n + a) / 2
    B = (z > lo) & (z < hi) & (y > lo) & (y < hi) & (x > lo) & (x < hi)
    u = np.stack([np.minimum(v - lo, hi - v) for v in (z, y, x)], axis=-1)
    T = np.where(B, cube_lt_from_u(np.clip(u, 0, None), a), 0.0)
    return B, T, {"shape": "cube", "a": a, "true_max": a}


# ---------------------------------------------------------------------------------------
def _point_triangle_dist(px, py, tri):
    """Distance from points (px, py) to a filled triangle tri = [(x0,y0),(x1,y1),(x2,y2)]."""
    (x0, y0), (x1, y1), (x2, y2) = tri
    def seg(ax, ay, bx, by):
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy
        t = np.clip(((px - ax) * vx + (py - ay) * vy) / L2, 0, 1)
        return np.hypot(px - (ax + t * vx), py - (ay + t * vy))
    d = np.minimum(np.minimum(seg(x0, y0, x1, y1), seg(x1, y1, x2, y2)), seg(x2, y2, x0, y0))
    def side(ax, ay, bx, by):
        return (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    s0, s1, s2 = side(x0, y0, x1, y1), side(x1, y1, x2, y2), side(x2, y2, x0, y0)
    inside = ((s0 >= 0) & (s1 >= 0) & (s2 >= 0)) | ((s0 <= 0) & (s1 <= 0) & (s2 <= 0))
    return np.where(inside, 0.0, d)


def cone_lt(t, rho, Rb, H, iters=50):
    """Analytic LT (diameter) inside a right circular cone.

    t: coordinate along the axis measured from the base plane (0..H, apex at H); rho: distance from axis.
    By rotational symmetry a ball lies in the cone iff its meridional disk lies in the axial triangle
    with vertices (-Rb,0), (Rb,0), (0,H). The inward offset of a triangle by r is the triangle scaled
    about its incentre by (1 - r/r_in), r_in = Rb*H / (Rb + sqrt(Rb^2+H^2)). A point (rho, t) is covered
    by a ball of radius r iff its distance to the offset triangle is <= r; this is monotone in r, so
    the largest r is found by bisection.
    """
    r_in = Rb * H / (Rb + np.hypot(Rb, H))
    I = np.array([0.0, r_in])
    tri0 = np.array([[-Rb, 0.0], [Rb, 0.0], [0.0, H]])
    lo = np.zeros_like(t)
    hi = np.full_like(t, r_in)
    for _ in range(iters):
        r = (lo + hi) / 2
        s = 1 - r / r_in
        # offset triangle vertices depend on r (per point): vertices = I + s*(tri0 - I)
        vx = I[0] + s[..., None] * (tri0[:, 0] - I[0])
        vy = I[1] + s[..., None] * (tri0[:, 1] - I[1])
        tri = [(vx[..., k], vy[..., k]) for k in range(3)]
        ok = _point_triangle_dist(rho, t, tri) <= r
        lo = np.where(ok, r, lo)
        hi = np.where(ok, hi, r)
    return 2 * lo


def cone(n, Rb, H, orient="x"):
    """Cone with its axis through the volume centre; base at -H/2, apex at +H/2 along the axis."""
    z, y, x = _centres(n)
    c = n / 2
    t, rho = _axis_frame(z, y, x, (c, c, c), DIRECTIONS[orient])
    t = t + H / 2                                    # 0 at the base, H at the apex
    B = (t >= 0) & (t <= H) & (rho <= Rb * (1 - t / H))
    T = np.zeros(B.shape)
    T[B] = cone_lt(t[B], rho[B], Rb, H)
    r_in = Rb * H / (Rb + np.hypot(Rb, H))
    return B, T, {"shape": f"cone_{orient}", "Rb": Rb, "H": H, "true_max": 2 * r_in}


# ---------------------------------------------------------------------------------------
def single_voxel(n):
    B = np.zeros((n, n, n), bool)
    B[n // 2, n // 2, n // 2] = True
    return B, np.where(B, 1.0, 0.0), {"shape": "single_voxel", "true_diameter": 1}


def plate(n, t):
    """Slab x0 < x < x0 + t through the whole image (integer t)."""
    z, y, x = _centres(n)
    x0 = (n - t) // 2
    B = (x > x0) & (x < x0 + t)
    return B, np.where(B, float(t), 0.0), {"shape": f"plate_{t}", "true_diameter": t}


def line(n):
    """Line one voxel thick along x through the whole image."""
    B = np.zeros((n, n, n), bool)
    B[n // 2, n // 2, :] = True
    return B, np.where(B, 1.0, 0.0), {"shape": "line_1", "true_diameter": 1}


def empty(n):
    B = np.zeros((n, n, n), bool)
    return B, np.zeros(B.shape), {"shape": "empty", "true_diameter": 0}


def full(n):
    """Every voxel is object; with background outside the image this is a cube of side n."""
    z, y, x = _centres(n)
    u = np.stack([np.minimum(v, n - v) for v in (z, y, x)], axis=-1)
    B = np.ones((n, n, n), bool)
    return B, cube_lt_from_u(u, n), {"shape": "full", "true_max": n}


def boundary_noise(B, p, seed=0):
    """Rough surface: every voxel next to the boundary (an object voxel with a background
    26-neighbour or a background voxel with an object 26-neighbour) flips with probability p.
    The image border does not count as boundary."""
    from scipy.ndimage import binary_dilation, binary_erosion
    k = np.ones((3, 3, 3), bool)
    band = binary_dilation(B, k) & ~binary_erosion(B, k, border_value=1)
    flip = band & (np.random.default_rng(seed).random(B.shape) < p)
    return B ^ flip


# ---------------------------------------------------------------------------------------
def suite(n=64, edge=True, noise=0.0, seed=0):
    """The test set used in analytic_eval.py (n = 64): standard shapes, then edge cases.
    With noise > 0 the object masks get boundary noise; info["clean"] keeps the clean mask.
    Edge cases are left out with noise: it would turn them into random blobs."""
    s = n / 64
    shapes = {
        "sphere": sphere(n, 24 * s),
        "cube": cube(n, int(round(40 * s))),
        "cylinder_x": cylinder(n, 12 * s, "x"),
        "cylinder_45": cylinder(n, 12 * s, "45"),
        "cone_x": cone(n, 20 * s, 48 * s, "x"),
        "cone_45": cone(n, 16 * s, 40 * s, "45"),
    }
    if edge and noise <= 0:
        shapes.update({"single_voxel": single_voxel(n), "plate_1": plate(n, 1), "line_1": line(n),
                       "empty": empty(n), "full": full(n)})
    if noise > 0:
        shapes = {k: (boundary_noise(B, noise, seed), T, dict(info, clean=B))
                  for k, (B, T, info) in shapes.items()}
    return shapes
