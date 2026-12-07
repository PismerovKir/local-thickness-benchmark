"""Figures for Section 2 of the paper (Russian labels): how local thickness algorithms work, on 2D examples.

  hr_pipeline   - Hildebrand-Ruegsegger / ImageJ pipeline: object, distance map, distance ridge, ball painting,
                  surface cleanup and what the cleanup changed;
  separable     - separable ball drawing (pi2): pass along x stores the squared extent of each ball in the next
                  axis, pass along y draws it; with two balls a pixel can keep two (R^2, r^2) pairs;
  approximate   - approximate methods against the exact result on a wedge whose thickness grows linearly:
                  Dahl fast (iterative dilation), PoreSpy dt with 25 radii, ltedt (integer radii);
  solution      - the ImageJ pipeline and ours (input check, pi2, cleanup, mask, 1-voxel correction),
                  and the slabs for images larger than RAM.

2D is used only to make the figures readable; the algorithms are the same in 3D.

Example:
    .venv/bin/python bench/plot_algorithms.py --out bench/out/figures_paper_2026-11-23
Output: <out>/{hr_pipeline,separable,approximate,solution}.{png,pdf}
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy import ndimage as ndi

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8})
INK, MUTED, LINE = "#0b0b0b", "#52514e", "#8a8984"
OURS, OURS_FILL, FILL = "#2a78d6", "#e3eefb", "#f2f1ee"
RED, BLUE = "#c8453b", "#2a78d6"
N8 = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]


# --- 2D reference algorithms ---------------------------------------------------------------------------------

def _disc(r2):
    k = int(np.ceil(np.sqrt(r2)))
    return [(dy, dx) for dy in range(-k, k + 1) for dx in range(-k, k + 1) if dy * dy + dx * dx < r2]


def distance_ridge(D):
    """Centres of maximal discs. As in the ImageJ plugin, the test is on grid points: p is dropped when every
    pixel of its disc {x : |x - p|^2 < D(p)^2} also lies in the disc of an 8-neighbour q."""
    D2 = np.rint(D * D).astype(int)
    H, W = D.shape
    cache = {}

    def inside(r2p, r2q, dy, dx):
        key = (r2p, r2q, dy, dx)
        if key not in cache:
            cache[key] = all((oy - dy) ** 2 + (ox - dx) ** 2 < r2q for oy, ox in _disc(r2p))
        return cache[key]

    R = np.zeros(D.shape, bool)
    for y, x in zip(*np.nonzero(D2)):
        R[y, x] = not any(0 <= y + dy < H and 0 <= x + dx < W and D2[y + dy, x + dx] >= D2[y, x]
                          and inside(D2[y, x], D2[y + dy, x + dx], dy, dx) for dy, dx in N8)
    return R


def paint(D, centres, *, include_boundary=False):
    """Paint open grid discs for Eq. (2), or closed discs for ImageJ."""
    H, W = D.shape
    T = np.zeros_like(D)
    yy, xx = np.mgrid[0:H, 0:W]
    for y, x in zip(*np.nonzero(centres)):
        r = D[y, x]
        k = int(np.ceil(r))
        y0, y1, x0, x1 = max(y - k, 0), min(y + k + 1, H), max(x - k, 0), min(x + k + 1, W)
        distance_sq = (yy[y0:y1, x0:x1] - y) ** 2 + (xx[y0:y1, x0:x1] - x) ** 2
        radius_sq = round(r * r)
        inside = distance_sq <= radius_sq if include_boundary else distance_sq < radius_sq
        T[y0:y1, x0:x1] = np.where(inside, np.maximum(T[y0:y1, x0:x1], 2 * r), T[y0:y1, x0:x1])
    return T


def cleanup2d(T, B):
    """ImageJ surface cleanup in 2D: a surface pixel (an object pixel with a background pixel among its
    8 neighbours; outside the image is not background) gets the mean of its non-surface object neighbours."""
    H, W = B.shape
    P = np.pad(B, 1, constant_values=True)
    surf = B & ~ndi.binary_erosion(P, np.ones((3, 3)), border_value=1)[1:-1, 1:-1]
    out = T.copy()
    for y, x in zip(*np.nonzero(surf)):
        vals = [T[y + dy, x + dx] for dy, dx in N8
                if 0 <= y + dy < H and 0 <= x + dx < W and B[y + dy, x + dx] and not surf[y + dy, x + dx]]
        if vals:
            out[y, x] = np.mean(vals)
    return out * B, surf


# --- figure 1: the Hildebrand-Ruegsegger pipeline ---------------------------------------------------------------

def test_object(seed=3):
    """A thick disc, a bar 5 px thick and a small disc; the boundary is made rough as in a real segmented image
    (each pixel of the one-pixel band on either side of the boundary flips with probability 0.2)."""
    H, W = 34, 62
    yy, xx = np.mgrid[0:H, 0:W]
    B = (yy - 17) ** 2 + (xx - 15) ** 2 < 12.4 ** 2
    B |= (abs(yy - 17) <= 2) & (xx >= 15) & (xx <= 50)
    B |= (yy - 17) ** 2 + (xx - 51) ** 2 < 6.3 ** 2
    band = ndi.binary_dilation(B) & ~ndi.binary_erosion(B)
    band &= ~((abs(yy - 17) <= 2) & (xx >= 27) & (xx <= 45))              # keep the bar intact
    flip = band & (np.random.default_rng(seed).random(B.shape) < 0.2)
    return B ^ flip


def grid(ax, img, cmap, vmin=None, vmax=None, norm=None):
    m = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, norm=norm, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(LINE); s.set_linewidth(0.6)
    return m


def fig_hr_pipeline(out):
    B = test_object()
    D = ndi.distance_transform_edt(B)
    R = distance_ridge(D)
    T = paint(D, R, include_boundary=True)
    C, surf = cleanup2d(T, T > 0)
    vmax = T.max()
    lt_cmap = plt.get_cmap("viridis").copy(); lt_cmap.set_bad("white")
    mask = lambda a: np.ma.masked_where(~B, a)

    fig, axs = plt.subplots(2, 3, figsize=(7.2, 3.4), constrained_layout=True)
    a = axs.ravel()
    grid(a[0], B, ListedColormap(["white", "#bdbab3"]))
    a[0].set_title("а) объект", loc="left")

    m = grid(a[1], mask(D), lt_cmap, 0, D.max())
    a[1].set_title("б) карта расстояний", loc="left")
    fig.colorbar(m, ax=a[1], shrink=0.8, pad=0.02).ax.tick_params(labelsize=7)

    grid(a[2], B, ListedColormap(["white", "#e4e2dc"]))
    ys, xs = np.nonzero(R)
    a[2].scatter(xs, ys, s=5, c=D[R], cmap="viridis", vmin=0, vmax=D.max(), linewidths=0)
    for (y, x) in [(17, 15), (17, 51), (17, 36)]:                         # a few maximal discs
        a[2].add_patch(plt.Circle((x, y), D[y, x], fill=False, ec=RED, lw=0.8))
    a[2].set_title("в) гребень, максимальные шары", loc="left")

    grid(a[3], mask(T), lt_cmap, 0, vmax)
    a[3].set_title("г) раскраска шарами", loc="left")
    m = grid(a[4], mask(C), lt_cmap, 0, vmax)
    a[4].set_title("д) после чистки", loc="left")
    fig.colorbar(m, ax=[a[3], a[4]], shrink=0.8, pad=0.02).ax.tick_params(labelsize=7)

    diff = np.ma.masked_where(~B, C - T)
    lim = max(abs(diff.min()), abs(diff.max()), 1e-6)
    m = grid(a[5], diff, plt.get_cmap("RdBu_r"), norm=TwoSlopeNorm(0, -lim, lim))
    a[5].set_title("е) изменение при чистке", loc="left")
    fig.colorbar(m, ax=a[5], shrink=0.8, pad=0.02).ax.tick_params(labelsize=7)

    save(fig, out, "hr_pipeline")
    changed = (np.abs(C - T) > 1e-6) & B
    print(f"hr_pipeline: object {B.sum()} px, ridge {R.sum()} px, surface {surf.sum()} px, "
          f"changed by cleanup {changed.sum()} px, mean change on surface {np.mean((C - T)[surf]):+.2f}")


# --- figure 2: separable drawing ------------------------------------------------------------------------------------

def fig_separable(out):
    H, W, cy = 9, 13, 4
    balls = [(5, 13, RED), (8, 5, BLUE)]                                 # (x centre, R^2, colour)

    def cells(ax, title):
        ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for k in range(W + 1):
            ax.axvline(k - 0.5, color=LINE, lw=0.4)
        for k in range(H + 1):
            ax.axhline(k - 0.5, color=LINE, lw=0.4)
        ax.set_title(title, loc="left", fontsize=8)

    def fill(ax, x, y, color, alpha=1.0):
        ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, fc=color, alpha=alpha, lw=0))

    # pass 1 (along x, row of the centres): each pixel gets the list of (R^2, r_y^2 = R^2 - dx^2 > 0)
    lists = {x: [(R2, R2 - (x - cx) ** 2, c) for cx, R2, c in balls if R2 - (x - cx) ** 2 > 0] for x in range(W)}
    # redundant pairs: R_i <= R_j and r_i^2 <= r_j^2
    for x, L in lists.items():
        lists[x] = [p for p in L if not any(q is not p and q[0] >= p[0] and q[1] >= p[1] for q in L)]

    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.15), constrained_layout=True)

    cells(axs[0], "а) один шар, проход вдоль x")
    cx, R2, c = balls[0]
    fill(axs[0], cx, cy, c, 0.55)
    for x in range(W):
        r2 = R2 - (x - cx) ** 2
        if r2 > 0:
            if x != cx:
                fill(axs[0], x, cy, c, 0.25)
            axs[0].text(x, cy, str(r2), ha="center", va="center", fontsize=7, color=INK)
    axs[0].text(cx, cy + 1.6, "$R^2=13$", ha="center", fontsize=7, color=c)
    axs[0].annotate("", (cx + 3.4, cy - 1.3), (cx - 3.4, cy - 1.3),
                    arrowprops=dict(arrowstyle="<|-|>", color=MUTED, lw=0.8))
    axs[0].text(cx, cy - 1.7, "$r_y^2 = R^2 - (x-c_x)^2$", ha="center", fontsize=7, color=MUTED)

    cells(axs[1], "б) два шара, проход вдоль x")
    for cx, R2, c in balls:
        fill(axs[1], cx, cy, c, 0.3)
    for x, L in lists.items():
        for k, (R2, r2, c) in enumerate(sorted(L, reverse=True)):
            axs[1].text(x, cy - 0.22 + 0.44 * k if len(L) > 1 else cy, str(r2), ha="center", va="center",
                        fontsize=6.5 if len(L) > 1 else 7, color=c, weight="bold")
        if len(L) > 1:
            axs[1].add_patch(plt.Rectangle((x - 0.5, cy - 0.5), 1, 1, fill=False, ec=INK, lw=1.0))
    axs[1].text(0, cy + 2.0, "числа: $r_y^2$; красные от шара $R^2=13$,\nсиние от $R^2=5$; в рамке две пары",
                fontsize=6.5, color=MUTED, va="top")

    cells(axs[2], "в) проход вдоль y: результат")
    res = np.zeros((H, W)); col = {}
    for x, L in lists.items():
        for R2, r2, c in L:
            for y in range(H):
                if (y - cy) ** 2 < r2 and R2 > res[y, x]:
                    res[y, x] = R2; col[(y, x)] = c
    for (y, x), c in col.items():
        fill(axs[2], x, y, c, 0.55)
    axs[2].text(0, H - 0.9, "$2\\sqrt{13}$", fontsize=7.5, color=RED)
    axs[2].text(2.2, H - 0.9, "$2\\sqrt{5}$", fontsize=7.5, color=BLUE)
    save(fig, out, "separable")


# --- figure 3: approximate methods on a wedge --------------------------------------------------------------------

def wedge():
    H, W = 70, 260
    yy, xx = np.mgrid[0:H, 0:W]
    half = 1.0 + (xx - 5) * 0.12                                          # thickness 2 + 0.24 (x - 5)
    return (np.abs(yy - (H - 1) / 2) < half) & (xx >= 5) & (xx <= W - 6)


XMAX = 205                                                               # the flat end of the wedge is not shown


def fig_approximate(out):
    import localthickness
    import porespy as ps
    from ltedt import local_thickness as ltedt_lt

    B = wedge()
    D = ndi.distance_transform_edt(B)
    ref = paint(D, B)                                                     # every pixel is a centre: exact on the grid
    methods = [
        ("Dahl, быстрый (дилатация)", 2 * localthickness.local_thickness(B, scale=1)),
        ("PoreSpy dt, 25 радиусов", 2 * ps.filters.local_thickness(B, method="dt", sizes=25)),
        ("ltedt (целые радиусы)", 2 * ltedt_lt(B, implementation="edt").astype(float)),
    ]
    cy = (B.shape[0] - 1) // 2

    fig = plt.figure(figsize=(7.2, 3.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.25])
    lim = 6
    for k, (name, lt) in enumerate(methods):
        ax = fig.add_subplot(gs[0, k])
        e = np.ma.masked_where(~B, lt - ref)[:, :XMAX]
        m = grid(ax, e, plt.get_cmap("RdBu_r"), norm=TwoSlopeNorm(0, -lim, lim))
        ax.set_title(f"{'абв'[k]}) {name}", loc="left", fontsize=7.5)
        print(f"approximate: {name}: mean err {np.mean((lt - ref)[B]):+.2f}, mean |err| {np.mean(np.abs(lt - ref)[B]):.2f}, "
              f"max |err| {np.max(np.abs(lt - ref)[B]):.2f}, zeros left {int(((lt == 0) & B).sum())}")
    cb = fig.colorbar(m, ax=fig.axes[:3], shrink=0.9, pad=0.01)
    cb.set_label("ошибка, пикс.", fontsize=7); cb.ax.tick_params(labelsize=7)

    ax = fig.add_subplot(gs[1, :])
    x = np.arange(B.shape[1])
    on = B[cy] & (x < XMAX)
    ax.plot(x[on], ref[cy, on], color=INK, lw=1.4, label="точный (Хильдебранд–Рюэгсеггер)")
    for (name, lt), c in zip(methods, [OURS, RED, "#7a6a2e"]):
        ax.plot(x[on], lt[cy, on], color=c, lw=0.9, drawstyle="steps-mid", label=name)
    ax.set_xlabel("координата вдоль клина, пикс.")
    ax.set_ylabel("локальная толщина на оси, пикс.")
    ax.set_title("г) профиль вдоль оси клина", loc="left", fontsize=7.5)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color="#e4e2dc", lw=0.5)
    save(fig, out, "approximate")


# --- figure 4 (Section 4): the solution ------------------------------------------------------------------------------

def _box(ax, x, y, w, h, text, ours=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=OURS_FILL if ours else FILL, ec=OURS if ours else LINE, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.5, color=INK, linespacing=1.2)


def _row(ax, y, label, steps, h=0.62, gap=0.22):
    ax.text(0, y + h + 0.1, label, fontsize=8, color=INK, va="bottom", weight="bold")
    x = 0.0
    for i, (text, w, ours) in enumerate(steps):
        _box(ax, x, y, w, h, text, ours)
        if i < len(steps) - 1:
            ax.annotate("", (x + w + gap, y + h / 2), (x + w, y + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9, shrinkA=0, shrinkB=0))
        x += w + gap


def fig_solution(out):
    plt.rcParams["hatch.color"] = "#a9c9f2"
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    _row(ax, 1.6, "а) плагин ImageJ", [("Карта\nрасстояний", 1.0, False), ("Гребень", 1.0, False),
                                       ("Раскраска\nшарами", 1.0, False), ("Чистка\nповерхности", 1.0, False),
                                       ("Маска", 0.7, False)])
    _row(ax, 0.35, "б) предлагаемое решение",
         [("Проверка:\nпустое → нули,\nнет фона → отказ", 1.5, True),
          ("pi2, сепарабельный\nалгоритм: в памяти\nили по блокам", 1.6, False),
          ("Чистка\nповерхности,\nкак в ImageJ", 1.15, True), ("Маска", 0.6, False),
          ("Коррекция\n1-воксельных\nструктур", 1.2, True)])
    x0, y0, w, n, s = 7.45, 0.15, 1.1, 14, 0.12
    ax.text(x0, y0 + n * s + 0.1, "в) по слоям", fontsize=8, color=INK, va="bottom", weight="bold")
    for i in range(n):
        core, halo2, halo1 = 5 <= i < 9, i in (3, 4, 9, 10), i in (4, 9)
        ax.add_patch(Rectangle((x0, y0 + i * s), w, s, fc="#a9c9f2" if core else (OURS_FILL if halo2 else FILL),
                               ec="white", lw=0.8, hatch="////" if halo2 else None))
    ax.annotate("", (x0 + w + 0.1, y0 + 5 * s), (x0 + w + 0.1, y0 + 9 * s),
                arrowprops=dict(arrowstyle="<->", color=OURS, lw=0.9, shrinkA=0, shrinkB=0))
    ax.text(x0 + w + 0.17, y0 + 7 * s, "записывается", fontsize=6.5, color=INK, va="center")
    ax.text(x0 + w + 0.17, y0 + 10 * s, "+2 среза для чистки,\n+1 для коррекции", fontsize=6, color=MUTED, va="center")
    ax.text(x0 + w + 0.17, y0 + 4 * s, "+2 / +1", fontsize=6, color=MUTED, va="center")
    ax.text(x0 - 0.1, y0 + n * s / 2, "z", fontsize=8, color=MUTED, va="center", ha="right")
    ax.set_xlim(-0.05, 10.0); ax.set_ylim(0.05, 2.5); ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout(pad=0.2)
    save(fig, out, "solution")


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=520 if ext == "png" else 220)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_hr_pipeline(a.out)
    fig_separable(a.out)
    fig_approximate(a.out)
    fig_solution(a.out)
