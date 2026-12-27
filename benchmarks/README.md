# CUDA-LIBSVM v2 benchmarks

We timed how long it took to choose settings and save a model that distinguishes handwritten 4s from 9s. We checked predictions on 1,000 digits kept out of training. Start with the [figure gallery](../docs/figures.md) for a visual summary.

| Question | Where to look |
| --- | --- |
| How much does CUDA help? | The [paired trials](results/five-way/README.md#paired-trials) give the CPU and CUDA versions the same reuse strategy, LIBSVM solver, validation splits and CPU thread budget. The [earlier toolkit comparison](results/release/README.md) tested CUDA 13.5.1 and 12.9. |
| How does v2 compare with other SVM tools? | The [five-way study](results/five-way/README.md) compares v2 on CUDA 13.5.1 with direct LIBSVM, optimized CPU, ThunderSVM and cuML. Each tool loads data, trains and saves models differently. |
| When does CPU training win? | The [scaling study](results/scaling/README.md) compares direct LIBSVM, optimized CPU and CUDA at eight training sizes. The [startup experiments](results/startup/README.md) explain the cost of starting a new process. |

These are separate experiments. Compare times within one study. The optimized CPU version is a benchmark tool. For everyday training, see the [user guide](../docs/training.md).

[First pilot](results/pilot-01/README.md) · [Five-way protocol](phase-05.md) · [Rebuild the figures offline](../docs/figures.md#reproduction)

## Release inputs

The release and startup comparisons need only [UCI Gisette](https://archive.ics.uci.edu/dataset/170/gisette). Set `ROOT` to the checkout and run these commands inside a fresh directory under `build/` with Python 3.10+.

```sh
curl -fL https://archive.ics.uci.edu/static/public/170/gisette.zip -o gisette.zip
python3 "$ROOT/benchmarks/prepare.py" --gisette gisette.zip --release
```

The script checks the download and writes `prepared` and `automatic` with matching `.svm`, `.folds` and `.held` files. The [release driver](results/release/README.md#reproduction) verifies all six [input checksums](results/phase-05/inputs.csv) before measuring.

## Sample input

Only the original pilots and the small five-way check use the [v1.2 training file](https://raw.githubusercontent.com/tpapaz/CUDA-LIBSVM/e567d31391d51742e1d6fe6cadffa4f9557bd518/binaries/linux/train_set). Save it as `build/train_set`. Run `sha256sum build/train_set` on Linux or `Get-FileHash build/train_set` in PowerShell. The download with LF line endings must have SHA-256 `9995231cfdc89c6911acbee067bfa7ff8f23eba4c786b3e916816677950b1ac7`.

The [historical study manifest](results/phase-05/manifest.json) records the Windows checkout with CRLF line endings. Both files produce identical rows and fold assignments.

## Build

Use a 64-bit C and C++17 toolchain, CMake 3.24+, OpenBLAS with CBLAS headers, OpenMP and Python 3 for fixtures and tests. The default build also requires a CUDA toolkit with cuBLAS. CMake downloads and verifies [LIBSVM v337](https://github.com/cjlin1/libsvm/tree/v337). To use an already verified copy, pass `-DFETCHCONTENT_SOURCE_DIR_LIBSVM=/absolute/path/to/libsvm-337`. The original v1.2 sources and binaries are independent of this build.

Linux GPU build for an RTX A6000, from the repository root with `nvcc` on PATH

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

## Reproduce the pilot on Linux

Download the [sample input](#sample-input) first. Run on a GPU available for research. The following commands assume the same four performance cores as the pilot. Adapt affinity to the machine. The measurement script starts one executable at a time and requires a fresh results directory. On a shared machine, use `--prefix` after the output directory to specify a local launcher that checks availability and enforces limits.

```sh
cd build
curl -fL https://archive.ics.uci.edu/static/public/170/gisette.zip -o gisette.zip
python3 ../benchmarks/prepare.py train_set --gisette gisette.zip
nice -n 12 taskset -c 0,2,4,6 python3 ../benchmarks/measure.py linux/pilot run-01
```

The [UCI Gisette](https://archive.ics.uci.edu/dataset/170/gisette) archive is checked by SHA-256. Only its training data enters the pilot. A fixed division by 1,000 requires no fitted statistics. The repository sample retains its supplied values. Seed 42 selects rows within classes and assigns them round-robin to five folds. Each generated `.folds` file pairs a zero-based original row ID with a fold number or −1 for held-out rows. Keep this file with its matching `.svm` file to repeat a search.

## Repeat the Phase 2 scaling experiments

From the same build directory, use the existing archive. The following commands assume a reserved machine. Use the local monitoring launcher via `--prefix` when sharing a GPU.

```sh
python3 ../benchmarks/prepare.py train_set --gisette gisette.zip --larger
python3 ../benchmarks/measure.py linux/pilot run-02 --scaling
python3 ../benchmarks/summarize_scaling.py run-02/timings.csv
python3 ../benchmarks/summarize_scaling.py run-02/timings.csv --include-load
```

The larger datasets retain all original training fold assignments. The sample expands to 9,000 training rows, excluding the 1,000 held out in the first pilot. Gisette expands to all 6,000 training rows with the same fixed conversion. The official validation set and automatic scaling remain outside these experiments.

The runner rotates 4, 8 and 16 threads for both Gisette sizes. Both repository samples use eight threads. Each budget applies to OpenBLAS and OpenMP, with the same cap on the CPU and CUDA paths. LIBSVM fits run serially. The launcher can read `OMP_NUM_THREADS` to select an appropriate CPU mask. See the [run record](results/pilot-02/README.md) for the topology used.

`pilot cpu gisette --twice` and `pilot cuda gisette --twice` each run two independent searches in a single process. The first includes startup. The second keeps the initialized process and CUDA runtime context, rebuilding the cuBLAS handle, buffers, distances, kernels and models. The runner compares all nine scores, the winner and work counts on every run. The summary reports paired ratios for the first search, the second search and their combined time. Input loading is optional and final model export is outside the measurement.

Use `pilot cuda gisette --overlap-init` to run the same startup routine as the library and CLI. Omitting the flag reproduces the older sequential pilot. The [release test](results/release/README.md#reproduction) includes input reading and final export.

## Compare serial and parallel fits

Use the same inputs generated by `--larger` and an unused output directory. [Pilot 03](results/pilot-03/README.md) records the measurements. The original scaling experiment remains serial.

```sh
python3 ../benchmarks/measure.py linux/pilot run-03 --solvers
python3 ../benchmarks/summarize_scaling.py run-03/timings.csv --compare parallel
python3 ../benchmarks/summarize_scaling.py run-03/timings.csv --compare cpu
python3 ../benchmarks/summarize_scaling.py run-03/timings.csv --compare cuda --solver-only
python3 ../benchmarks/plot_solvers.py run-03
```

Use the local launcher via `--prefix` when sharing hardware. The plot is optional and requires Matplotlib. Use `--compare serial` or `--compare parallel` to hold solver scheduling fixed and compare CPU with CUDA. Use `--compare cpu` or `--compare cuda` to hold the backend fixed and compare serial with parallel fitting. The default metric is search time. Use `--include-load` to add parsing and expansion or `--solver-only` for the fit and validation stage.

The `--parallel` flag on the CPU and CUDA modes schedules the 15 independent combinations of three C values and five folds at each gamma. Each fit uses one thread, private training pointers and a separate LIBSVM cache. Workers share the read-only kernel. The next gamma waits until all fits complete. The maximum team size is the smaller of 15 and the OpenMP thread limit. Memory checks account for up to 64 MiB of cache per simultaneous fit. OpenBLAS, kernel packing and solver work run in separate stages.

For example, `linux/pilot cuda gisette6k --parallel --twice --verify` prints all validation labels after each timed search. The runner compares them directly across configurations and saves their SHA-256 digest. The input to that digest is the comma-separated ASCII prediction sequence in gamma, C and original training row order, excluding held-out rows. The runner checks actual solver team sizes and the configured OpenBLAS and OpenMP budgets.

## Train and export a model

From `build`, use the Linux test build and the same UCI archive as above. Run one command at a time on available hardware. The [Phase 3 measurements](results/phase-03/README.md) used a low-priority launcher with activity monitoring and CPU affinity on a shared machine. Apply your site's limits when reproducing them.

```sh
python3 ../benchmarks/prepare.py --gisette gisette.zip --training
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
mkdir run-04
linux/pilot cuda prepared --parallel --verify --export run-04/prepared-cuda > run-04/prepared-cuda.log
linux/pilot cuda automatic --minmax --parallel --verify --export run-04/automatic-cuda > run-04/automatic-cuda.log
linux/pilot cpu automatic --minmax --parallel --verify --export run-04/automatic-cpu > run-04/automatic-cpu.log
linux/pilot cpu prepared --parallel --verify --export run-04/prepared-cpu > run-04/prepared-cpu.log
python3 ../benchmarks/training_report.py linux run-04
```

Each export requires a new subdirectory under an existing parent. Use a fresh run directory to preserve previous logs. Both datasets include the same 1,000 labelled Gisette validation rows with fold −1. Their IDs start at 6000. They are also saved separately as `.held` for independent prediction checks. The commands above use the current precomputed final fit. Add `--refit serial` to each pilot command to reproduce the original Phase 3 baseline.

- **Prepared** uses 4,000 training rows divided by 1,000. Apply the same conversion to any future input. The default search computes distances once and reuses three kernels across the five folds.
- **Automatic** uses all 6,000 raw training rows. With `--minmax`, each fold fits its own range on the other four folds. Missing entries count as zero. Constant features drop out. Values beyond the training range may fall outside [−1, 1]. Each fold reuses one distance matrix for all nine candidates. Up to three C values run concurrently per gamma.

After selection, `--export` fits an ordinary RBF model on all training rows with upstream LIBSVM. Automatic scaling learns a fresh range on those rows. Keep its `classifier.range` with the model. The report checks all scores and labels, compares CPU and CUDA artifacts, runs the bundled prediction tools and writes three CSVs.

To predict independently with the tools built by CMake, use the matching input format for each model.

```sh
linux/svm-predict prepared.held run-04/prepared-cuda/classifier.model prepared.pred
linux/svm-scale -r run-04/automatic-cuda/classifier.range automatic.held > scaled.svm
linux/svm-predict scaled.svm run-04/automatic-cuda/classifier.model automatic.pred
```

## Compare final training strategies

Use the `prepared` and `automatic` inputs generated with `--training` above. **CPU and CUDA exports default to B.** The `reference` mode always uses ordinary RBF training. Explicit refit choices require `--export` with a CPU or CUDA search. They preserve the same grid, fold assignment and parallel search schedule.

| Choice | Final training | Model export |
| --- | --- | --- |
| Baseline · `--refit serial` | Serial LIBSVM on ordinary features | Ordinary RBF model |
| A · `--refit omp` | Upstream LIBSVM with OpenMP enabled only for the final fit | Ordinary RBF model |
| B · `--refit kernel` (default) | Upstream LIBSVM with the full training kernel | Replace each support vector's precomputed row with its ordinary features using LIBSVM's training indices, then save as RBF |

Keep the CMake-built `refit_omp` shared library with the pilot for all runs. Isolating A in this library keeps each cross-validation fit single-threaded. For B with prepared input, the last kernel is reusable if its gamma wins. Otherwise only the winning kernel is regenerated from retained distances. Automatic scaling always requires a fresh distance matrix and kernel after learning the full training range.

The `final_kernel` record gives the extra distance count, kernel count and elapsed seconds including backend teardown. The `refit` record gives training rows, solver and support-vector remapping time, save time and elapsed time from reading the input to completing the export.

From `build`, use a fresh results directory and allow about 1.3 GB of free space for exports and logs. These commands assume available hardware. On a shared machine append `--prefix` followed by the local monitoring launcher to the measurement command and run the report under the same resource limits.

```sh
python3 ../benchmarks/measure_refits.py linux/pilot run-05
python3 ../benchmarks/training_report.py linux run-05 --refits
python3 ../benchmarks/plot_refits.py run-05
```

The [refit comparison](results/refits/README.md) uses one serial baseline and three rounds of A and B per dataset and backend. The report checks validation labels and scores, work counts, exported model and range hashes, and held-out labels. It runs the bundled prediction tools once per distinct set of model and range bytes for each dataset. The optional plot requires Matplotlib.

## Reproduce the crossover study

The [historical crossover study](results/crossover/README.md) measures the default kernel refit in fresh and warmed processes. For the three-method comparison on the current trainer, follow the [scaling protocol](results/scaling/README.md#reproduction). To repeat the historical two-method design, run the following from `build` with the Linux test build and original UCI archive. Allow about 3 GB for datasets, logs and model files. On shared hardware use a local monitoring launcher via `--prefix` after the measurement arguments and apply resource limits to the report as well.

```sh
python3 ../benchmarks/prepare.py --gisette gisette.zip --crossover
python3 ../benchmarks/measure_crossover.py linux/pilot run-06
python3 ../benchmarks/crossover_report.py linux run-06
python3 ../benchmarks/plot_crossover.py run-06
```

The runner sets eight OpenBLAS and OpenMP threads. Match the CPU affinity to one hardware thread per physical performance core. The first run starts in a fresh process. The second keeps the runtime context and rebuilds all data and matrices. Both include model export. For one pair, run `linux/pilot cuda automatic-4000 --minmax --parallel --twice --verify --export pair`. The two models and ranges go into `pair/cold` and `pair/warm`.

This historical schedule uses the 2,000, 4,000 and 6,000-row inputs from the larger set prepared by `--crossover`. At each size, both scaling modes share the same row IDs and folds. Each larger sample contains the smaller one. The report checks work counts, labels, hashes and winners, then runs the bundled prediction tools on the separate 1,000-row holdout for each distinct export. It writes raw timings, paired ratios, scores and accuracy to CSV. The last command requires Matplotlib.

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
