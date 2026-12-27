# CUDA-LIBSVM v2 benchmarks

We timed how long it took to choose settings and save an RBF SVM model that distinguishes handwritten 4s from 9s ([UCI Gisette](https://archive.ics.uci.edu/dataset/170/gisette), 5,000 features per digit), checking predictions on 1,000 digits kept out of training. Start with the [figure gallery](../docs/figures.md) for a visual summary.

## Current `2.0.0-rc.1` studies

| Study | What it measures |
| --- | --- |
| [Three-method scaling study](results/scaling/README.md) | Direct LIBSVM 3.37, optimized CPU (OpenBLAS baseline) and CUDA-LIBSVM v2 (CUDA 13.5.1) across eight training sizes from 500 to 6,000 rows (144 fresh-process runs). |
| [Five-way comparison](results/five-way/README.md) | Direct LIBSVM, optimized CPU, CUDA v2 (CUDA 13.5.1), NVIDIA cuML and ThunderSVM on 4,000 prepared and 6,000 automatically scaled rows, plus the 12-pair CPU/CUDA release check. |
| [CUDA 12.9 vs. 13.5.1 release study](results/release/README.md) | Pre-precision-fix toolkit comparison, repeated-call context reuse and installed CLI timings (source of the memory plot in the gallery). |

These are separate experiments—compare times within one study. The optimized CPU implementation is an internal OpenBLAS benchmark baseline (not a mode shipped in `cuda-libsvm`). For everyday training, see the [user guide](../docs/training.md).

[Five-way protocol](five-way-protocol.md) · [Rebuild figures offline](../docs/figures.md#reproduction) · [Archived development experiments](archive/README.md)

## Release inputs

The current scaling, five-way and release comparisons use [UCI Gisette](https://archive.ics.uci.edu/dataset/170/gisette). Set `ROOT` to the checkout and run these commands inside a fresh directory under `build/` with Python 3.10+.

```sh
curl -fL https://archive.ics.uci.edu/static/public/170/gisette.zip -o gisette.zip
python3 "$ROOT/benchmarks/prepare.py" --gisette gisette.zip --release
```

The script checks the download and writes `prepared` and `automatic` with matching `.svm`, `.folds` and `.held` files. The [release driver](results/release/README.md#reproduction) verifies all six [input checksums](archive/phase-05/inputs.csv) before measuring.

## Build

Use a 64-bit C and C++17 toolchain, CMake 3.24+, OpenBLAS with CBLAS headers, OpenMP and Python 3 for fixtures and tests. The default build also requires a CUDA toolkit with cuBLAS. CMake downloads and verifies [LIBSVM v337](https://github.com/cjlin1/libsvm/tree/v337). To use an already verified copy, pass `-DFETCHCONTENT_SOURCE_DIR_LIBSVM=/absolute/path/to/libsvm-337`. The original v1.2 sources and binaries are independent of this build.

Linux GPU build for an RTX A6000, from the repository root with `nvcc` on PATH:

```sh
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
cmake -S . -B build/linux -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build/linux -j2
ctest --test-dir build/linux --output-on-failure
```

For a Windows CPU check, use PowerShell with MinGW-w64 and Ninja on PATH. Set `OPENBLAS_ROOT` to the directory containing the OpenBLAS include, lib and bin folders. The last three commands use the [sample input](#sample-input).

```powershell
$env:PATH = "$env:OPENBLAS_ROOT\bin;$env:PATH"
$env:OPENBLAS_NUM_THREADS = 4
$env:OMP_NUM_THREADS = 4
cmake -S . -B build/win -G Ninja -DENABLE_CUDA=OFF -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$env:OPENBLAS_ROOT"
cmake --build build/win -j 3
ctest --test-dir build/win --output-on-failure
Set-Location build
python ../benchmarks/prepare.py train_set
./win/pilot.exe reference sample
./win/pilot.exe cpu sample
```

## Reproduce the current studies

- **Three-method scaling curve (500–6,000 rows):** follow [results/scaling/README.md#reproduction](results/scaling/README.md#reproduction).
- **Five-way comparison & 12-pair release test:** follow [five-way-protocol.md](five-way-protocol.md#reproduce-the-linux-measurements).
- **CUDA 12.9 vs. 13.5.1 toolkit & CLI check:** follow [results/release/README.md#reproduction](results/release/README.md#reproduction).
- **Gallery SVGs (offline, no GPU):** follow [docs/figures.md#reproduction](../docs/figures.md#reproduction).

## Inspect one run

Use `pilot MODE PREFIX` with a prepared prefix such as `sample`, `check` or `gisette`. For example, `linux/pilot cuda gisette` reads `gisette.svm` and `gisette.folds` from the current directory.

| Mode | Work for 9 candidates × 5 folds |
| --- | --- |
| `reference` | Raw RBF in unmodified LIBSVM. Refit the winner for held-out predictions if present. |
| `cpu-repeat` | Recompute distances and kernel for each pair, 9 of each. Diagnostic only. |
| `cpu` | OpenBLAS DGEMM, one distance matrix and three kernels. |
| `cuda` | One feature upload, one cuBLAS DGEMM, three kernels transferred in batches of at most 128 rows. |

All modes use C = 0.5, 2, 8 and gamma = 2⁻¹⁵, 2⁻¹³, 2⁻¹¹. The most correct out-of-fold predictions win, with ties resolved by smaller C then smaller gamma. Tolerance is 0.001, shrinking is on and the solver cache is 64 MiB. The matrix paths use FP64. LIBSVM retains its upstream cache representation. Training and validation use the same zero-filled feature representation.

The input reader checks dimensions and available RAM before dense expansion. GPU runs also check VRAM for features, distances, norms, transfer rows and workspace. Memory estimates include headroom but cannot reserve memory against other processes. Insufficient capacity fails the run. There is no automatic CPU substitution.

The tests compare kernels against direct differences, including duplicate and nearly equal rows, check a partial final batch, compare scores and deterministic reference predictions, and reject malformed input, missing classes and excessive dense memory. `pilot cuda --check` and `pilot cpu --check` run just the matrix checks.

## Sample input

Only the archived pilots and the small five-way check use the [v1.2 training file](https://raw.githubusercontent.com/tpapaz/CUDA-LIBSVM/v1.2/binaries/linux/train_set). Save it as `build/train_set`. Run `sha256sum build/train_set` on Linux or `Get-FileHash build/train_set` in PowerShell. The download with LF line endings must have SHA-256 `9995231cfdc89c6911acbee067bfa7ff8f23eba4c786b3e916816677950b1ac7`.

The [historical study manifest](archive/phase-05/manifest.json) records the Windows checkout with CRLF line endings. Both files produce identical rows and fold assignments.

## Development history (archived studies)

Earlier experiments that guided v2's design live under [`archive/`](archive/README.md). Each folder documents a specific engineering decision (reuse, context persistence, OpenMP CV fits, precomputed final refit, CUDA 11.7 vs. 12.9 startup).

| Study | Purpose |
| --- | --- |
| [pilot-01](archive/pilot-01/README.md) | Initial FP64 distance/kernel reuse pilot (CUDA 11.7, 4 threads) |
| [pilot-02](archive/pilot-02/README.md) | Thread scaling (4/8/16) and cold vs. warm CUDA context reuse |
| [pilot-03](archive/pilot-03/README.md) | Serial vs. OpenMP-parallel LIBSVM cross-validation fits |
| [phase-03](archive/phase-03/README.md) | Fold-specific min-max scaling and model export with serial refit |
| [refits](archive/refits/README.md) | Final refit comparison: serial vs. OpenMP (A) vs. precomputed kernel (B) |
| [crossover](archive/crossover/README.md) | Historical two-method CPU/CUDA crossover (CUDA 11.7, cold vs. warm) |
| [phase-04.md](archive/phase-04.md) | Phase 4 library, CLI and CI verification checkpoint |
| [phase-05](archive/phase-05/README.md) | Initial five-way study on CUDA 11.7 (holds shared validation/prediction CSVs) |
| [startup](archive/startup/README.md) | CUDA 11.7 vs. 12.9 startup overlap and repeated-call experiments |

### Reproduce the archived pilots

Download the [sample input](#sample-input) and [UCI Gisette archive](https://archive.ics.uci.edu/static/public/170/gisette.zip) (`gisette.zip`) into `build/`, then run any archived workflow from `build/`:

```sh
# Pilot 01: initial reuse pilot
python3 ../benchmarks/prepare.py train_set --gisette gisette.zip
nice -n 12 taskset -c 0,2,4,6 python3 ../benchmarks/measure.py linux/pilot run-01

# Pilot 02: thread scaling and warm context reuse
python3 ../benchmarks/prepare.py train_set --gisette gisette.zip --larger
python3 ../benchmarks/measure.py linux/pilot run-02 --scaling
python3 ../benchmarks/summarize_scaling.py run-02/timings.csv
python3 ../benchmarks/summarize_scaling.py run-02/timings.csv --include-load

# Pilot 03: serial vs. parallel CV fits
python3 ../benchmarks/measure.py linux/pilot run-03 --solvers
python3 ../benchmarks/summarize_scaling.py run-03/timings.csv --compare parallel
python3 ../benchmarks/summarize_scaling.py run-03/timings.csv --compare cpu
python3 ../benchmarks/summarize_scaling.py run-03/timings.csv --compare cuda --solver-only
python3 ../benchmarks/plot_solvers.py run-03

# Phase 03: per-fold scaling and model export (add --refit serial for original baseline)
python3 ../benchmarks/prepare.py --gisette gisette.zip --training
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
mkdir run-04
linux/pilot cuda prepared --parallel --verify --export run-04/prepared-cuda > run-04/prepared-cuda.log
linux/pilot cuda automatic --minmax --parallel --verify --export run-04/automatic-cuda > run-04/automatic-cuda.log
linux/pilot cpu automatic --minmax --parallel --verify --export run-04/automatic-cpu > run-04/automatic-cpu.log
linux/pilot cpu prepared --parallel --verify --export run-04/prepared-cpu > run-04/prepared-cpu.log
python3 ../benchmarks/training_report.py linux run-04

# Final refit strategies (serial vs. OpenMP A vs. precomputed kernel B)
python3 ../benchmarks/measure_refits.py linux/pilot run-05
python3 ../benchmarks/training_report.py linux run-05 --refits
python3 ../benchmarks/plot_refits.py run-05

# Historical two-method crossover (CUDA 11.7 cold vs. warm)
python3 ../benchmarks/prepare.py --gisette gisette.zip --crossover
python3 ../benchmarks/measure_crossover.py linux/pilot run-06
python3 ../benchmarks/crossover_report.py linux run-06
python3 ../benchmarks/plot_crossover.py run-06
```

Each runner requires a fresh output directory. On shared machines, append `--prefix` followed by a local resource-checking launcher. Use `--minmax` for fold-specific scaling, `--parallel` for concurrent `(C, fold)` CV fits, `--twice` for sequential in-process runs and `--overlap-init` to match the library/CLI startup path.

| Final refit choice | Final training | Model export |
| --- | --- | --- |
| `--refit serial` | Serial LIBSVM on ordinary features | Ordinary RBF model |
| `--refit omp` | Upstream LIBSVM with OpenMP enabled only for the final fit (`refit_omp`) | Ordinary RBF model |
| `--refit kernel` (default) | Upstream LIBSVM with the full training kernel | Replace each support vector's precomputed row with its ordinary features, then save as RBF |
