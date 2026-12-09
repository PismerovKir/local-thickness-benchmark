# Local thickness benchmark

This repository compares 11 ways to compute local thickness in seven open-source packages. At a point inside a 3D object, local thickness is the diameter of the largest inscribed ball that contains that point. The benchmark takes a binary NumPy array in `(z, y, x)` order, with `True` for the object, and reports diameters in voxels as `float32`. Adapters convert radii to diameters where necessary.

The experiments cover accuracy on shapes of known thickness, sensitivity to boundary noise, thin structures, and time and memory use on volumes up to 1000³. The repository also contains an implementation called `ours` that combines separable pi2 with surface cleanup and a local correction for one-voxel structures. The synthetic experiments generate their own inputs. The original sandstone scan and the saved measurements used for the manuscript figures are kept separately.

## Quick start

The benchmark was run on Ubuntu 24.04 with Python 3.12. From the repository root, install the Python packages and run one method on six synthetic shapes:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py check --only dahl_fast
```

The summary prints the median diameter inside each shape alongside the reference value. For voxel-level errors and figures, try a sphere and a cube:

```bash
.venv/bin/python bench/analytic_eval.py --only dahl_fast --shapes sphere cube --out bench/out/example_accuracy
.venv/bin/python bench/analytic_plots.py --out bench/out/example_accuracy
```

Open `bench/out/example_accuracy/metrics.csv` for the signed and absolute errors, or `summary_mae.png` for the comparison by shape. The same directory contains cross-sections of the error maps and an Excel workbook.

## Compared implementations

Use the identifiers in the last column with `--only`. Package versions and commits identify the implementations used in the study.

| Package | Version or revision | Method identifiers |
|---|---|---|
| [Fiji Local Thickness](https://github.com/fiji/LocalThickness) | 5.0.0 | `fiji_localthickness` |
| [pi2](https://github.com/arttumiettinen/pi2) | `cb69f0a`, after v4.5 | `pi2_separable`, `pi2_hildebrand` (memory-saving sphere painting) |
| [ORMIR_XCT](https://github.com/ORMIR-XCT/ORMIR-XCT) | 1.1.0 | `ormir_noskel` (skeletonization and oversampling disabled) |
| [Nguyen et al.](https://doi.org/10.6084/m9.figshare.17209319) | Figshare reference implementation | `nguyen_bruteforce` |
| [PoreSpy](https://github.com/PMEAL/porespy) | 3.1.1 | `porespy_bf`, `porespy_imj`, `porespy_dt25` (25 radii) |
| [localthickness](https://github.com/vedranaa/local-thickness) | 0.1.3 | `dahl_conventional` (dilation with balls), `dahl_fast` (iterative dilation) |
| [ltedt](https://github.com/Skielex/ltedt) | `49b9653` | `ltedt` (integer radii) |

The adapters and method registry are in [bench/methods.py](bench/methods.py). The papers and software references are in [references.bib](references.bib).

## Install the external implementations

Pip installs the four Python packages in the table. For comparisons involving Fiji, pi2 or the Nguyen reference implementation, set up the corresponding tool below. Run each command block from the repository root.

**Fiji.** Download the distribution with bundled Java and extract it under `tools/` so that `tools/Fiji*/` contains both `plugins/` and `java/`. The tested distribution included the Local Thickness plugin. Check the installation with `.venv/bin/python run.py check --ij --only fiji_localthickness`. [Fiji downloads](https://imagej.net/software/fiji/downloads)

**pi2.** Build the revision used for the measurements. The adapter loads the library and Python bindings from `implementations/pi2/repo/bin-linux64/release-nocl/`.

```bash
sudo apt install build-essential libfftw3-dev libpng-dev libtiff-dev libjpeg-dev libblosc-dev
git clone https://github.com/arttumiettinen/pi2.git implementations/pi2/repo
git -C implementations/pi2/repo checkout --detach cb69f0a85a9d59033ac518a88a287c71a1106bfb
make -C implementations/pi2/repo NO_OPENCL=1
.venv/bin/python run.py check --only pi2_separable pi2_hildebrand
```

**Nguyen reference implementation.** Download the authors' C++ sources and place the `LocalThicknessMap/` directory under `implementations/nguyen_bruteforce/code/`. The repository supplies the command-line wrapper that reads the binary volume and times the calculation. [Source archive](https://doi.org/10.6084/m9.figshare.17209319)

```bash
g++ -O3 -march=native -fopenmp -std=c++11 implementations/nguyen_bruteforce/cli/lt_cli.cpp -o implementations/nguyen_bruteforce/cli/lt_cli
.venv/bin/python run.py check --only nguyen_bruteforce
```

## Run the experiments

[run.py](run.py) provides four entry points. Use `--only` to select installed methods, `--skip` to omit individual methods, and `--ij` to include Fiji in the default selection. Results are written under `bench/out/`.

Activate the environment with `source .venv/bin/activate` before running these examples.

| Question | Example command | Output |
|---|---|---|
| Does an implementation run? | `python run.py check --only dahl_fast` | Per-shape summary in the terminal |
| How accurate is it on known shapes? | `python run.py accuracy --only dahl_fast ltedt` | `analytic_n64/metrics.csv`, error maps and profiles |
| How does runtime scale with volume size? | `python run.py speed --sizes 32 48 64 --only dahl_fast` | `scaling_scaled/results.csv` and plots |
| How do image size, object fraction and sphere diameter affect runtime? | `python run.py content --ij --only fiji_localthickness pi2_hildebrand pi2_separable` | `content/results.csv`, including individual times and medians |

The accuracy suite includes empty and fully foreground volumes. In the example above, `dahl_fast` raises an `OverflowError` for the fully foreground volume. The benchmark records the failure in `runs.csv` and generates the figures for the completed cases.

**Boundary noise.** Run the accuracy experiment twice with the same methods, once on clean masks and once with `--noise 0.3`. Then run `bench/noise_compare.py` with the environment's Python. Include `pi2_separable` in both runs because the analysis also uses its maps as a reference. For the change due to noise, each method is compared with itself at voxels that belong to both masks. Surface and interior are evaluated separately. For through-going cylinders the evaluation excludes the three-voxel band along the image faces.

**Thin structures.** [thin_sweep.py](bench/thin_sweep.py) varies the thickness of plates, rods and balls. [correction_fit.py](bench/correction_fit.py) samples orientations and subvoxel positions. [minus_one_thin.py](bench/minus_one_thin.py) compares the uncorrected map, subtraction of one voxel throughout the object and correction confined to one-voxel structures.

**A scan of your own.** Supply a binary stack of PNG or TIFF slices sorted by filename. Select the phase with `--object 0` for black or `--object 255` for white. For example, to measure black pores:

```bash
.venv/bin/python run.py speed --data data/rock --object 0 --name rock --only pi2_hildebrand pi2_separable
```

Prepared volumes are saved in `bench/out/volumes_rock/` and timing results in `bench/out/scaling_rock/`. Use a distinct `--name` for a different stack or phase because the preparation step reuses existing volumes. In the scaling CSV, `t_median` is in seconds. To obtain the additional resident memory in decimal GB used in the paper, calculate `(rss_peak_sampled_mb - rss_before_mb) * 2**20 / 1e9` for a successful run. Sampling covers the computation window.

## Surface cleanup and block-wise processing

The `ours` method checks the input, runs separable pi2, cleans the surface in parallel, applies the binary mask and corrects thin structures. An empty input returns zeros. An input with no background raises an error. The local correction subtracts one at positive thickness values up to 2.001 voxels when the two immediate neighbours along at least one axis are both background. [Implementation](bench/cleanup.py)

To compare the in-memory solution with the underlying pi2 method, run `.venv/bin/python run.py check --only ours pi2_separable`. For volumes larger than available RAM, pi2 computes the map in blocks using temporary files. Cleanup then reads overlapping slabs with two extra slices on each side. The correction needs one extra slice per side.

For example, with a prepared `bench/out/volumes_rock/vol_500.npy`:

```bash
.venv/bin/python bench/pi2_blocks.py --volumes-dir bench/out/volumes_rock --sizes 500 --budgets-mb 4000 --cleanup --thin --out bench/out/blocks_rock
```

This benchmark writes time, process-tree memory and temporary disk usage to `results_cleanup.csv` in the output directory and removes its temporary volumes. The pi2 budget controls block selection. Run `.venv/bin/python bench/verify_solution.py` to check the special cases and compare slab-wise postprocessing with the in-memory result voxel by voxel.

## Figures

[plot_algorithms.py](bench/plot_algorithms.py) generates the algorithm diagrams and worked examples directly. The measurement plots take experiment outputs as inputs. [plot_thin.py](bench/plot_thin.py) accepts the thin-sweep CSV and random-shape results. [plot_paper_comparison.py](bench/plot_paper_comparison.py) and [plot_paper_content.py](bench/plot_paper_content.py) use the dated experiment directories specified at the top of each script or in its data-loading functions.

```bash
.venv/bin/python bench/plot_algorithms.py --out bench/out/figures
```
