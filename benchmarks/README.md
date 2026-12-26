# CUDA-LIBSVM v2 pilot

The prototype compares fixed-feature RBF C-SVC grid searches. The CPU and GPU paths share the LIBSVM solver, fold assignments, scoring and precomputed row layout. The [first run](results/pilot-01/README.md) records the current decision point. Model export and automatic scaling are outside these phases.

## Build

Use a 64-bit C++17 compiler, CMake 3.24+, OpenBLAS with CBLAS headers, OpenMP and Python 3 for fixtures and tests. The default build also requires a CUDA toolkit with cuBLAS. CMake downloads and verifies [LIBSVM v337](https://github.com/cjlin1/libsvm/tree/v337). To use an already verified copy, pass `-DFETCHCONTENT_SOURCE_DIR_LIBSVM=/absolute/path/to/libsvm-337`. The original v1.2 sources and binaries are independent of this build.

Linux GPU build for an RTX A6000, from the repository root with `nvcc` on PATH

```sh
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
cmake -S . -B build/linux -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build/linux -j2
ctest --test-dir build/linux --output-on-failure
```

Windows CPU check from PowerShell with MinGW-w64 and Ninja on PATH. Set `OPENBLAS_ROOT` to the directory containing the OpenBLAS include, lib and bin folders.

```powershell
$env:PATH = "$env:OPENBLAS_ROOT\bin;$env:PATH"
$env:OPENBLAS_NUM_THREADS = 4
$env:OMP_NUM_THREADS = 4
cmake -S . -B build/win -G Ninja -DENABLE_CUDA=OFF -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$env:OPENBLAS_ROOT"
cmake --build build/win -j 3
ctest --test-dir build/win --output-on-failure
Set-Location build
python ../benchmarks/prepare.py ../binaries/linux/train_set
./win/pilot.exe reference sample
./win/pilot.exe cpu sample
```

## Reproduce the pilot on Linux

Run on a GPU available for research. The following commands assume the same four performance cores as the pilot. Adapt affinity to the machine. The measurement script starts one executable at a time and requires a fresh results directory. On a shared machine, use `--prefix` after the output directory to specify a local launcher that checks availability and enforces limits.

```sh
cd build
curl -fL https://archive.ics.uci.edu/static/public/170/gisette.zip -o gisette.zip
python3 ../benchmarks/prepare.py ../binaries/linux/train_set --gisette gisette.zip
nice -n 12 taskset -c 0,2,4,6 python3 ../benchmarks/measure.py linux/pilot run-01
```

The [UCI Gisette](https://archive.ics.uci.edu/dataset/170/gisette) archive is checked by SHA-256. Only its training data enters the pilot. A fixed division by 1,000 requires no fitted statistics. The repository sample retains its supplied values. Seed 42 selects rows within classes and assigns them round-robin to five folds. Each generated `.folds` file pairs a zero-based original row ID with a fold number or −1 for held-out rows. Keep this file with its matching `.svm` file to repeat a search.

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
