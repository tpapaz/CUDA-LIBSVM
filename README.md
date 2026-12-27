# CUDA-LIBSVM v2

With CUDA-LIBSVM, you can train a classifier from labelled numerical examples and predict labels for new data. Supply one row of measurements per example; a single command tests settings, trains the winning model and saves it.

Under the hood, CUDA-LIBSVM v2 is a C++17 and CUDA library and CLI that accelerates **RBF C-SVC hyperparameter grid search** on top of [LIBSVM 3.37](https://www.csie.ntu.edu.tw/~cjlin/libsvm/). An NVIDIA GPU computes double-precision pairwise distances and RBF kernels and reuses them across `(C, gamma)` settings; LIBSVM solves the SVMs in parallel on the CPU and saves a standard LIBSVM model that runs anywhere without CUDA or Python.

**Release candidate 2.0.0-rc.1** · [Downloads](https://github.com/tpapaz/CUDA-LIBSVM/releases) · [Package guide](docs/package.md) · [Training & API guide](docs/training.md) · [Figures](docs/figures.md) · [Changelog](CHANGELOG.md) · [Legacy v1.2](https://github.com/tpapaz/CUDA-LIBSVM/tree/v1.2)

## What changed from v1.2 to v2

CUDA-LIBSVM started with our [2011 WIAMIS study](https://repository.tudelft.nl/record/uuid:6716875f-5b40-4e7b-9f9d-24a85c02ee3b), where we trained 20 RBF SVM classifiers over 50 hours of video (up to 6,000 measurements per shot) using early CUDA hardware with 512 MB of memory. In 2013, [CUDA-LIBSVM v1.2](https://github.com/tpapaz/CUDA-LIBSVM/tree/v1.2) brought that approach to LIBSVM 3.17 and CUDA 5.5 as a modified `svm-train-gpu` executable.

Today, GPU libraries such as [cuML](https://docs.nvidia.com/cuml/latest/api/generated/cuml.svm.SVC/) can train SVMs directly on the GPU. Revisiting our 2011–2013 codebase raised a different question: how much work can we reuse across settings while still exporting standard LIBSVM models? Version 2 is a ground-up modernization. Rather than patching an old LIBSVM fork and spawning one GPU process per grid point, v2 computes distances once inside a single process for fixed inputs, reuses kernels across `C` (and across folds when input features stay fixed), fixes precision edge cases, and packages both a CLI and a C++17 library with automated tests.

| Area | v1.2 (2013) | v2 (2026) |
| --- | --- | --- |
| **Upstream LIBSVM** | Modified LIBSVM 3.17 fork | Unmodified solver from LIBSVM 3.37 (checksum-verified via CMake `FetchContent`) |
| **CUDA & build system** | CUDA 5.5, hardcoded include paths, VS2010 / Makefile, prebuilt binaries in git | CUDA 13.5.1 (primary) & 12.9, CMake 3.24+, C++17 static library + CLI, GitHub Releases |
| **GPU math & precision** | FP32 `cublasSgemv` row loop + CPU `exp(...)` | FP64 `cublasDgemm` + GPU `squared`/`rbf` kernels + direct-subtraction fallback for nearly equal vectors + 17-digit export and scaling precision |
| **Grid-search reuse** | External [`grid.py`](https://github.com/tpapaz/CUDA-LIBSVM/blob/v1.2/binaries/linux/tools/grid.py) launched 110 separate `svm-train-gpu` processes | Single process (`cuda-libsvm train` or C++ API) computes distances once for fixed inputs, reuses kernels across `C` (and across folds when input features stay fixed), runs CV fits in parallel via OpenMP, overlaps CUDA startup with file reading, and reuses a precomputed kernel for the final refit |
| **Feature scaling** | External `easy.py` scaled the full dataset before CV (leakage risk) | Built-in leakage-free per-fold `--scale minmax`, with separate final scaling ranges |
| **Interface** | `svm-train-gpu` (LIBSVM drop-in CLI) | `cuda-libsvm train` CLI (`--preset original` restores the 110-pair grid) + `cuda_libsvm::train` C++17 API; v1.2 remains at tag [`v1.2`](https://github.com/tpapaz/CUDA-LIBSVM/tree/v1.2) |

For the step-by-step migration from `svm-train-gpu` and `grid.py`, see [Migrating from v1.2](docs/training.md#migrating-from-v12).

## How training works

The RBF kernel converts the squared distance between two rows of measurements into a similarity score. You tune two hyperparameters:

- **`gamma`** controls how quickly similarity falls with distance.
- **`C`** controls how strongly the model penalizes training errors.

v2 avoids redundant work at two levels:

1. **Distances once per fixed input.** The GPU computes the pairwise squared-distance matrix with FP64 `cublasDgemm` and reuses it across every `gamma` (and across all folds when inputs are already scaled).
2. **Kernels reused across `C` and folds.** For each `gamma`, the GPU computes the RBF similarity table and streams rows to host RAM. LIBSVM 3.37 on the CPU reuses that table across every `C` (and across all folds when input features stay fixed), running independent fits in parallel with OpenMP.

The [default search](docs/training.md#how-the-search-works) evaluates nine `(C, gamma)` pairs using stratified five-fold cross-validation, then refits the winning pair on all training rows (reusing the precomputed kernel when possible) and saves a standard LIBSVM RBF model. With `--scale minmax`, each fold learns its own ranges from its training rows only, so distances are recomputed once per fold plus once for the final model.

![The CPU reads the data while CUDA starts. The GPU computes distances and similarities. The CPU compares settings and saves the final model.](docs/figures/workflow.svg)

## Quick start

### Train and predict (CLI)

Try the full workflow with the bundled [12-row sample](examples/train.svm). Line 1 is `-1 1:-5 2:-1`: class label `-1`, feature 1 = `-5`, feature 2 = `-1`.

Download a [Windows or Linux release archive](https://github.com/tpapaz/CUDA-LIBSVM/releases) for CUDA 13.5.1 or 12.9 and follow the [package setup instructions](docs/package.md#requirements), or [build from source](docs/training.md#build-and-install). Run from the package or project root with an unused output path. On Windows, use **PowerShell 7.4 or newer** (Windows PowerShell 5.1 writes UTF-16 on `>` redirection, which breaks `svm-predict`).

```sh
cuda-libsvm --version
cuda-libsvm train examples/train.svm --scale minmax --folds 5 --seed 42 --output toy.model
svm-scale -r toy.model.range examples/test.svm > scaled.svm
svm-predict scaled.svm toy.model predictions.txt
```

Expect `correct=8/12` during tuning and two predicted labels in `predictions.txt`: `1`, then `-1`. For unknown labels, use `0` as a placeholder and pass `-q` to `svm-predict`.

**Standard LIBSVM compatibility:** Both `toy.model` and `toy.model.range` use standard LIBSVM 3.37 file formats. Any existing LIBSVM application can load `toy.model` directly; if you trained with `--scale minmax`, apply `toy.model.range` to new inputs (via `svm-scale -r` or equivalent) before calling `svm-predict`. We bundle `svm-scale` only because upstream `svm-scale` prints six significant digits per feature, whereas the bundled copy prints up to 17 so points very close to a decision boundary stay distinct when reloaded.

### C++17 API (repeated jobs)

For multiple independent training runs in one process, link `cuda_libsvm::cuda_libsvm` and call `cuda_libsvm::train` sequentially—subsequent calls reuse the initialized CUDA context while each returned `Result` owns its model and supports `predict()` and `save()`. See [examples/train.cpp](examples/train.cpp) and [C++ usage](docs/training.md#c-usage).

## When to use it

CUDA-LIBSVM v2 fits best when you need to **tune an RBF SVM over thousands of dense, labelled examples** and want a standard LIBSVM model for CPU deployment:

- **Image or video embeddings:** Classify features extracted from a pretrained network—try new categories or updated labels without retraining the backbone.
- **Sensor and tabular classification:** Screen high-dimensional readings (e.g. normal vs. faulty) across many `(C, gamma)` settings before exporting a lightweight CPU predictor.
- **Reproducible tuning with CPU deployment:** Run leakage-free cross-validation on a GPU workstation, then deploy `.model` into an existing LIBSVM service with no CUDA or Python dependency.

| Your goal | Recommended tool |
| --- | --- |
| Tune an RBF C-SVC and export a standard LIBSVM model | [CUDA-LIBSVM v2 CLI](#train-and-predict-cli) or [C++17 library](docs/training.md#c-usage) |
| Small datasets or already-known `(C, gamma)` | [LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvm/) on the CPU avoids GPU startup |
| End-to-end GPU training and prediction | [cuML](https://docs.nvidia.com/cuml/latest/api/generated/cuml.svm.SVC/) (Python) or [ThunderSVM](https://github.com/Xtra-Computing/thundersvm) (LIBSVM-style CLI) |
| Very large row counts with limited RAM/VRAM | [Linear models or approximate kernels](https://scikit-learn.org/stable/modules/kernel_approximation.html); doubling rows quadruples the [pairwise tables](docs/training.md#capacity-and-errors) |

## Where CUDA helps

We benchmarked v2 on [Gisette](https://archive.ics.uci.edu/dataset/170/gisette) (handwritten **4s vs. 9s**, 5,000 features per row), timing everything from reading the training file to saving the winning model. Every run evaluated the same nine `(C, gamma)` pairs on the same five folds using one RTX A6000 and up to eight Intel Core i9-14900K cores.

- **Prepared:** all feature values divided by 1,000 ahead of time (one distance table per search).
- **Automatic scaling:** `--scale minmax` learns separate ranges per fold (five distance tables plus one for the final fit).
- **Optimized CPU:** an **internal OpenBLAS benchmark baseline** given the exact same reuse strategy and LIBSVM solver as v2 (not a shipped mode in `cuda-libsvm`).

### Total time vs. direct LIBSVM

On 6,000 prepared rows, direct LIBSVM 3.37 took **267.23 s** and CUDA-LIBSVM v2 took **2.07 s**. With automatic scaling, the same rows took **611.04 s** and **8.29 s**. Each point is the median of three fresh processes on a logarithmic time axis.

![CUDA-LIBSVM v2 finished ahead of direct LIBSVM at all eight measured sizes from 500 to 6,000 rows, with and without automatic scaling.](docs/figures/overall.svg)

### What the GPU adds on top of reuse

Most of the total gain comes from reusing distances and kernels. Giving the internal OpenBLAS CPU baseline the same reuse cut 6,000-row runtimes down to **2.89 s** (prepared) and **13.59 s** (automatic scaling). On small jobs, CUDA startup outweighs the compute saved; the first tested size where CUDA beat the optimized CPU was **1,500 prepared rows** or **1,000 automatically scaled rows**.

![With reuse on both sides, the first measured CUDA lead came at 1,500 prepared rows and 1,000 automatically scaled rows.](docs/figures/runtime.svg)

Across all eight sizes and both scaling modes, all three methods predicted identical labels on the 1,000 test digits. Every CUDA model matched direct LIBSVM byte for byte; one optimized CPU model differed slightly in its coefficients due to a single-precision solver-cache rounding difference. See the [scaling study](benchmarks/results/scaling/README.md) for all 144 timings and diagnostics.

### Five-way comparison

In a separate comparison on 4,000 prepared rows and 6,000 automatically scaled rows, CUDA-LIBSVM beat the optimized CPU in **12 of 12 pairs** on each workload, with median paired speedups of **1.34×** and **1.62×**.

![Time to a saved model on 4,000 prepared and 6,000 automatically scaled rows. CUDA-LIBSVM took 1.114 and 8.397 seconds, compared with 1.493 and 13.603 seconds for the optimized CPU.](docs/figures/comparison.svg)

All five tools produced identical predictions on the 1,000 unseen digits within each workload (**977/1,000** prepared, **981/1,000** automatically scaled; both row count and scaling changed). The cuML and ThunderSVM scripts fit a fresh model per setting and fold and use different solvers, precision and export formats. See the [five-way study](benchmarks/results/five-way/README.md) for full timings and protocol.

## Repository layout

The shipped library and CLI are pure **C++17 and CUDA** with no Python runtime dependency. Python is used only for tests, packaging and offline benchmark scripts (which is why GitHub's language bar shows mostly Python).

| Path | Contents |
| --- | --- |
| `include/` | Public C++17 header (`cuda_libsvm.hpp`) |
| `src/v2/` | Core CUDA/cuBLAS kernels, search engine, scaling, CLI and model export |
| `examples/` | Minimal C++ consumer (`train.cpp`) and sample datasets (`train.svm`, `test.svm`) |
| `tests/` | API, CLI, pilot and scaling regression tests (CTest) |
| `docs/` | End-user guides ([training](docs/training.md), [package](docs/package.md), [figures](docs/figures.md), [release](docs/release.md)) and SVG figures |
| `benchmarks/` | Current `2.0.0-rc.1` studies (`results/`), reproduction scripts and [archived development experiments](benchmarks/archive/README.md) |

Testing the release candidate? [Report an issue](https://github.com/tpapaz/CUDA-LIBSVM/issues/new) with your OS, GPU model, `cuda-libsvm --version` output and a small reproducible example (remove private data and local paths first).

## Research, license and acknowledgements

Please cite [A. Athanasopoulos, A. Dimou, V. Mezaris and I. Kompatsiaris, *GPU Acceleration for Support Vector Machines*](https://repository.tudelft.nl/record/uuid:6716875f-5b40-4e7b-9f9d-24a85c02ee3b), WIAMIS 2011, Delft, and identify the software version used.

Original v2 code, documentation and figures use the [BSD 3-Clause License](LICENSE). The [v1.2 tag](https://github.com/tpapaz/CUDA-LIBSVM/tree/v1.2) preserves the original source code, instructions and disclaimer.

[Citation metadata](CITATION.cff) · [Changelog](CHANGELOG.md) · [Software and data notices](NOTICE.md) · [Release guide](docs/release.md)

### Acknowledgements

From the [original CUDA-LIBSVM project](https://github.com/tpapaz/CUDA-LIBSVM/blob/v1.2/README.md#acknowledgements):

> This work was supported by the EU FP7 projects GLOCAL (FP7-248984) and WeKnowIt (FP7-215453)
