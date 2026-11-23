# Local thickness benchmark

A test bench that compares implementations of **local thickness** of 3D binary images
(Hildebrand & Rüegsegger, 1997: the thickness at a point is the diameter of the largest ball
that contains the point and fits inside the object).

It measures:

- **accuracy** against shapes whose local thickness is known exactly (sphere, cube, cylinders and
  cones along an axis and at 45°) and edge cases (one voxel, plate and line one voxel thick, empty and
  full image); optionally with random noise on the shape boundaries, closer to real images;
- **run time and peak memory** as functions of the image size, on synthetic volumes or on a real
  volume (a stack of slices) downscaled to several sizes.

All methods are called through one interface: a binary numpy array `(z, y, x)` with `True` = object
goes in, local thickness as a **diameter in voxels** (`float32`) comes out. Implementations that return
a radius are multiplied by 2.

## Methods

| Name in code | Implementation | Language | Algorithm | License | Cite (`references.bib`) |
|---|---|---|---|---|---|
| `fiji_localthickness` | [Local Thickness](https://github.com/fiji/LocalThickness) plugin 5.0.0 in Fiji | Java | distance map → distance ridge → ball painting → surface cleanup → mask | GPL-3.0+ | `dougherty2007`, `schindelin2012fiji` |
| `pi2_separable` | [pi2](https://github.com/arttumiettinen/pi2) `tmap` (commit cb69f0a) | C++ | separable local thickness | GPL-3.0 | `miettinen2025separable` |
| `pi2_hildebrand` | pi2 `tmap`, `save memory` mode | C++ | Hildebrand–Rüegsegger | GPL-3.0 | `miettinen2025separable`, `hildebrand1997` |
| `ours` | our solution: input check (empty → zeros, no background → error, pi2 not called), `pi2_separable`, ImageJ's surface cleanup and mask, correction for structures 1 voxel thick (`cleanup.minus_one_thin`) | Python + C++ | separable + cleanup | — | — |
| `ormir_noskel` | [ORMIR_XCT](https://github.com/ORMIR-XCT/ORMIR-XCT) 1.1.0, without skeleton | Python (numba) | Hildebrand sphere fitting | GPL-3.0 | `kuczynski2024ormir` |
| `nguyen_bruteforce` | [reference implementation](https://doi.org/10.6084/m9.figshare.17209319) of Nguyen et al. | C++ (OpenMP) | brute force; a point is in a ball if `dist² ≤ (r + 0.5)²` | MIT | `nguyen2022reference` |
| `porespy_bf`, `porespy_imj` | [PoreSpy](https://github.com/PMEAL/porespy) 3.1.1 `local_thickness` | Python | brute force / ImageJ-like | MIT | `gostick2019porespy` |
| `dahl_conventional` | [localthickness](https://github.com/vedranaa/local-thickness) 0.1.3 | Python | conventional (dilation with balls) | GPL-3.0 | `dahl2023fast` |
| `dahl_fast` | localthickness 0.1.3 | Python | iterative dilation with small elements (approximate) | GPL-3.0 | `dahl2023fast` |
| `porespy_dt25` | PoreSpy 3.1.1 | Python | 25 discrete radii (approximate) | MIT | `gostick2019porespy` |
| `ltedt` | [ltedt](https://github.com/Skielex/ltedt) (commit 49b9653) | Python | one distance transform per integer radius | MIT | `ltedt` |

Switched off by default (their lines are commented out in `bench/methods.py`, each with the reason):
ImageJ without the final mask (identical inside the object), BoneJ Thickness (calls the same plugin),
Fast Thickmap ImageJ plugin (same algorithm and author as pi2, slower and needs more memory), the
colleague's implementation of the ImageJ pipeline (`colleague_lt`, not public; values 1 voxel smaller
than ImageJ, i.e. equal to `pi2_separable+clean-1`; left out of the comparison since 12.11.2026) and
its `solid_faces=True` setting, ORMIR_XCT with skeleton (leaves ~13 % of object voxels at 0),
Dahl scaled (Dahl fast on a downscaled image; scaling can wrap any method).

Considered but not benchmarked: qim3d (wraps localthickness), ITKThickness3D (thickness only on the
medial axis — a different quantity), PMMoTo (25 discrete radii, like `porespy_dt25`), and commercial
packages (Avizo/Amira, Dragonfly, VGSTUDIO MAX, CTAn, Scanco IPL, GeoDict, Simpleware, Materialise).

## Layout

```
run.py               one entry point: check, accuracy, speed, content
bench/
  methods.py         list of methods (switch one off by commenting out its line), paths to tools, wrappers
  ij_methods.py      wrappers for ImageJ/Fiji plugins (via pyimagej)
  smoke.py           quick check that every method is installed and runs
  analytic.py        shapes with exact local thickness
  analytic_eval.py   accuracy: every method on every shape -> bench/out/analytic_n<N>/metrics.csv
  analytic_plots.py  figures and metrics.xlsx from metrics.csv
  scaling.py         run time and peak memory vs image size -> bench/out/scaling_<name>/results.csv
  plot_scaling.py    figures from results.csv
  prepare_volume.py  stack of slices -> volumes of several sizes for scaling.py
  procguard.py       memory watchdog used by analytic_eval.py and scaling.py
  content.py         run time vs object volume, thickness and image size (run.py content)
  cleanup.py         ImageJ's surface cleanup in numba, in memory and block-wise on a file
  verify_cleanup.py  checks cleanup.py against Fiji's own cleanup class, voxel by voxel
  rescale.py         downscale / upscale used by the "@factor" method variants
  pi2_blocks.py      pi2 block-wise (out-of-core) and our block-wise pi2 + cleanup
  pi2_timing.py      where pi2's time goes (computation, disk, overhead), block-wise and in memory
  cleanup_compare.py another implementation of the cleanup vs ours and Fiji: equality, time, memory
  thin_sweep.py      LT of plates, rods and spheres 1..20 voxels thick: error vs thickness
  correction_fit.py  can a smooth f(LT) replace "-1"? fitted and checked on random shapes
  plot_thin.py       figure: LT error vs thickness by kind of shape (thin_sweep + correction_fit)
  one_voxel_check.py "-1" only where the structure is 1 voxel thick (found by the neighbours)
  plot_minus_one.py  figure (Russian labels): error with and without "-1", by thickness and on exact shapes
  noise_compare.py   boundary noise: deviation from the noisy shape's exact LT and change caused by noise
  minus_one_thin.py  "-1" only where 1 voxel thick: layer cakes and rod forests, speed on the sandstone
  plot_minus_one_thin.py  figure (Russian labels): the three variants on cakes and forests
  verify_solution.py our solution: slab-wise cleanup + 1-voxel correction equal to in memory, edge cases
  plot_algorithms.py figures for Section 2 of the paper (Russian labels, 2D examples) and the solution scheme
  plot_pipeline.py   figure: ImageJ pipeline vs pi2 + cleanup, slab-wise cleanup (a scheme, no data)
data/                your volumes as folders of slices (not in the repository)
implementations/     third-party code that is not installed with pip (not in the repository)
tools/               Fiji (not in the repository)
references.bib       what to cite
requirements.txt     Python packages
```

Each (method, shape) and (method, size) runs in its own process under a memory watchdog: a method
that needs more RAM than allowed is killed and recorded as `oom` instead of freezing the machine.

## Installation

Tested on Ubuntu 24.04, Python 3.12.

**1. Python packages**

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**2. Fiji** (for `fiji_localthickness`). Download Fiji *with* bundled Java from
https://imagej.net/software/fiji/downloads and unpack it into `tools/`, so that `tools/Fiji*/` contains
`plugins/` and `java/`. Local Thickness is already included. BoneJ and Fast Thickmap (switched off by
default) are installed through the Fiji update sites `BoneJ` and `AMiettinen`.

**3. pi2.** Ready builds exist only for Windows, so on Linux build it from source:

```bash
sudo apt install build-essential libfftw3-dev libpng-dev libtiff-dev libjpeg-dev libblosc-dev
git clone https://github.com/arttumiettinen/pi2 implementations/pi2/repo
cd implementations/pi2/repo && make NO_OPENCL=1
```

The library and the Python wrapper end up in `implementations/pi2/repo/bin-linux64/release-nocl/`.

**4. Nguyen et al. brute force.** Download the code from https://doi.org/10.6084/m9.figshare.17209319
into `implementations/nguyen_bruteforce/code/` (it has to contain `LocalThicknessMap/`), then build
our command-line wrapper:

```bash
cd implementations/nguyen_bruteforce
g++ -O3 -march=native -fopenmp -std=c++11 cli/lt_cli.cpp -o cli/lt_cli
```

**5. Colleague's code** (optional, not public, switched off). To run it, put the folder that contains
the `lt/` package into `implementations/colleague_lt/src/lt/` and uncomment `colleague_lt` in
`bench/methods.py`.

All these paths are set in one block in `bench/methods.py`; change them there if the tools live
elsewhere. A method whose tool is missing shows up as `FAIL` in `smoke.py`.

## Usage

Everything runs through `run.py` from the repository root. `--ij` adds the ImageJ/Fiji plugins
(they start a Java VM); without it only the Python/C++ methods run.

```bash
.venv/bin/python run.py check --ij                  # is every method installed and running? (~1 min)
.venv/bin/python run.py accuracy --ij               # accuracy against exact LT  -> bench/out/analytic_n64/
.venv/bin/python run.py accuracy --ij --noise 0.3   # rough boundaries           -> bench/out/analytic_n64_noise0.3/
.venv/bin/python run.py speed --ij                  # time and memory vs size    -> bench/out/scaling_scaled/
.venv/bin/python run.py speed --ij --data data/rock --object 0   # your own volume -> bench/out/scaling_rock/
```

Options for every command: `--only <names>` runs just these methods, `--skip <names>` leaves them out
(names as in `bench/methods.py`). `python run.py <command> --help` lists the rest.

Each command runs one or more scripts from `bench/` and prints them (`>> bench/...`); the scripts
have more options, e.g. `--mem-limit-gb` for the watchdog or `--timeout` per run.

To keep a trial separate from the standard accuracy results, pass an explicit output folder to the
underlying scripts, e.g. `bench/analytic_eval.py --out bench/out/my_trial` followed by
`bench/analytic_plots.py --out bench/out/my_trial`.

What comes out:

- `accuracy`: `metrics.csv` and `metrics.xlsx` (mean / max / signed error for all, interior and surface
  voxels), heatmaps `summary_mae.png`, `summary_bias.png`, error maps per shape, LT profiles.
- `speed`: `results.csv`, `scaling.png` (time, log-log), `memory.png` (peak RAM), `slopes.csv`
  (exponent k in t ~ n^k). Time and memory cover the same window: the method's own computation,
  without our numpy <-> tool conversions (`methods._timed`).

## Your own data

Put the volume as a stack of 2D slices (PNG or TIF, one file per slice, sorted by name) into a folder,
e.g. `data/rock/` (`data/` is not in the repository), and run

```bash
.venv/bin/python run.py speed --ij --data data/rock --object 0
```

`--object` says which phase to measure: `255` if the object is white, `0` if it is black (e.g. pores).
The volume is downscaled by factors 1, 1.5, 2, …, 8 (`bench/prepare_volume.py`, the object fraction is
kept), and every method is timed on every size. A size is skipped for a method when the previous size
took longer than 2 minutes or when the predicted memory exceeds the limit. Results go to
`bench/out/scaling_<folder name>/` (`--name` to choose another name).

## Volumes larger than RAM: pi2 block-wise

pi2 can process an image block by block, keeping intermediate images on disk (`distribute('LOCAL')`,
separable algorithm only). `bench/pi2_blocks.py` measures this on prepared volumes, and with
`--cleanup --thin` runs our out-of-core solution: the input check while the input is written to disk
(an empty image gives status `empty`, a full one `no_background`; pi2 is not called), pi2 block-wise,
then the surface cleanup and the correction for structures 1 voxel thick slab by slab on the result
file (`cleanup.surface_cleanup_file`). The result equals the in-memory `ours`
(`bench/verify_solution.py`). `--cleanup --minus-one` gives the colleague's `-1` everywhere instead.

```bash
.venv/bin/python bench/pi2_blocks.py --sizes 500 1000 --budgets-mb 4000          # pi2 alone
.venv/bin/python bench/pi2_blocks.py --cleanup --thin --budgets-mb 4000 8000        # our solution
```

`--budgets-mb` is pi2's memory budget: pi2 picks the block size so that its estimate of one job's
memory fits, nothing is enforced while it runs (in our runs it always fitted). Reported per run: time
of pi2 and of the cleanup, peak RAM of the whole process tree (own memory, and with the pages of the
temporary files pi2 maps from disk), peak size of the temporary files (about 7.5× the input in 32-bit
voxels) and the number of jobs. Default volumes: `bench/out/volumes_sandstone` (made by
`run.py speed --data <slices> --name sandstone`); results: `bench/out/pi2_blocks/` (`--out` to change).

## Other checks

```bash
.venv/bin/python bench/pi2_timing.py --memory 500 667 --blocks 500 1000 --budget-mb 4000
.venv/bin/python bench/cleanup_compare.py --ij --sizes 500 667 1000
.venv/bin/python bench/thin_sweep.py
.venv/bin/python bench/correction_fit.py
.venv/bin/python bench/plot_thin.py --thin bench/out/thin_sweep/results.csv \
    --random bench/out/correction_fit --out bench/out/figures
```

- `pi2_timing.py`: pi2's own timing (`savetiming`) split into computation, disk I/O and overhead, for
  the separable algorithm block-wise and in memory. Output: `bench/out/pi2_timing/timing.csv`.
- `cleanup_compare.py`: compares the colleague's numba cleanup (not in the repository, expected in
  `implementations/colleague_lt/src/cleanup/_local_thickness.py`) with `cleanup.py` and, with `--ij`,
  with Fiji's own class: on synthetic shapes and, with `--sizes`, on prepared volumes, where it also
  times both and measures their extra memory. Output: `bench/out/cleanup_compare/`.
- `thin_sweep.py`: plates (along an axis and tilted), rods and spheres 1..20 voxels thick; the mean
  local thickness against the true one, without `-1`. Output: `bench/out/thin_sweep/results.csv`.
- `correction_fit.py`: random plates, rods and spheres (thickness 1..20, random orientation and
  sub-voxel position); fits a smooth correction f(LT) and compares it with no correction, `-1` and a
  constant shift on a second random set, on the thin_sweep shapes and on the analytic suite. Also
  reports the error by kind of shape. Output: `bench/out/correction_fit/`.
- `plot_thin.py`: the figure from the two above (error against thickness, aligned and random).
- `one_voxel_check.py --sandstone 500 1000`: `-1` applied only to voxels with background on both
  sides along x, y or z (and LT = 2), compared with no correction and `-1` everywhere on the same
  shapes; on sandstone volumes, the share of voxels it changes. Output: `bench/out/one_voxel_check/`.
- `minus_one_thin.py --cake --speed 500 667 1000 --out <folder>`: `cleanup.minus_one_thin` (`-1` only on
  voxels with background on both sides along an axis and LT = 2; in place, no extra memory) against no
  correction and `-1` everywhere on structures with many thin places (stacks of plates, forests of
  parallel rods, 1..12 voxels thick, aligned and tilted), plus its time and memory on sandstone volumes.
- `noise_compare.py --out <folder>`: with boundary noise the clean shape's LT is not the answer for
  the noisy shape, so instead of an error it reports, per implementation, the deviation from the exact
  LT of the noisy shape (pi2 without cleanup) and how much the noise changes the result, on surface and
  interior voxels. Reads the maps saved by `run.py accuracy` and `run.py accuracy --noise 0.3`.

## Adding or switching off a method

All methods are listed at the top of `bench/methods.py`:

```python
METHODS = {
    "fiji_localthickness": ("ImageJ Local Thickness", ij_methods.fiji_localthickness),

    # BoneJ calls the same Local Thickness plugin
    # "bonej_thickness": ("BoneJ Thickness", ij_methods.bonej_thickness),
    ...
}
```

- **Switch off:** comment out the line (and write why above it). The method disappears from every
  command, table and figure. **Switch on:** uncomment it.
- **Variants of any method** are chosen by suffixes on the method name (in `--only`, `--methods`);
  they work for every method in `METHODS`, without touching its code:

  | Suffix | Example | What it does |
  |---|---|---|
  | `+clean` | `pi2_hildebrand+clean` | ImageJ's surface cleanup after the method (`bench/cleanup.py`): every surface voxel gets the mean of its non-surface neighbours; then the object mask. Matches Fiji's cleanup class exactly (`bench/verify_cleanup.py`). Fiji's own method already includes it |
  | `-1` | `pi2_hildebrand+clean-1` | thickness 1 voxel smaller (balls end at the voxel boundary, as in the colleague's code); gives 1 for structures one voxel thick |
  | `@k` | `pi2_hildebrand@0.5` | Dahl & Dahl's downscaling: the image is downscaled by `k` (block majority), the method runs on the small image, the result is scaled back (trilinear, normalised by the object mask, `bench/rescale.py`). `k` must be 1/integer (0.5, 0.25, …). Faster and lighter, but the error grows about as 1/k and structures thinner than ~1/k voxels can get 0 |

  Suffixes combine in this order: `pi2_hildebrand+clean-1@0.5`. The reported time is the method's own
  time plus the cleanup / resampling.
- **Add:** write a function that takes a binary numpy array `B` (z, y, x; `True` = object) and returns
  `(thickness, seconds)` — the local thickness as a **diameter in voxels** (`float32`, 0 outside the
  object) and the time of the computation itself (without loading or conversion). Then add one line
  to `METHODS`: `"my_method": ("Label for figures", lambda B: my_method(B)),`. For example:

  ```python
  def my_method(B):
      import mypackage
      out, t = _timed(mypackage.local_thickness, B)    # _timed measures the call
      return 2 * out.astype(np.float32), t              # x2 if the package returns a radius
  ```

  If the method needs an external program, add its path to the block of paths in `methods.py`.
  An ImageJ plugin goes to `bench/ij_methods.py` (see `fiji_localthickness` there) and runs with `--ij`.
- Check the new method with `python run.py check --only my_method`.

## Things to keep in mind when comparing

- ImageJ paints balls up to the centres of the neighbouring background voxels and then zeroes the
  background with a mask; the colleague's code stops balls at the voxel boundary, so its values are
  1 voxel smaller almost everywhere.
- Nguyen et al. count a point inside a ball when `dist² ≤ (r + 0.5)²`, which also shifts the values.
- ImageJ cleans the surface voxels (replaces them by the mean of inner neighbours) before masking,
  so methods differ most on the surface layer; compare interior and surface errors separately.
- PoreSpy's API changed between versions; results here are for 3.1.1.
- With `--noise p` every voxel next to the boundary flips with probability p. The exact answer for the
  noisy shape is unknown, so errors are measured against the clean shape on the voxels the two share;
  near the surface this is only a reference, the interior errors are the meaningful ones.
