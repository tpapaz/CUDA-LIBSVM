# Phase 4 · Library and command line

26 December 2026 · Base revision `ed1259b` plus the current v2 worktree · [Usage and API](training.md) · [Benchmark methods](../benchmarks/README.md)

**Phase 4 checkpoint.** The installed command and C++17 API use the same search and precomputed final training implementation as the [crossover study](../benchmarks/results/crossover/README.md). The benchmark suite retains the CPU reference and alternative final fits. The installed CLI has no CPU fallback. See the subsequent [five-way study](../benchmarks/results/phase-05/README.md), [release evaluation](../benchmarks/results/release/README.md) and [package verification](release.md).

## Verification

| Check | Result |
| --- | --- |
| Linux CPU and CUDA, GCC 11.4, CUDA 11.7, SM 86 | Eight CTest cases passed, including the pilot, training, API and CLI tests on both backends. |
| Linux production install | Built with `BUILD_PILOT=OFF` and `BUILD_TESTING=OFF`. An independent CMake project found and linked the installed static library. No OpenBLAS or Python runtime dependency. |
| CLI and C++ example | Identical model, range, scores and fold assignments. Both held-out labels matched upstream prediction. |
| Windows x64, MinGW-w64 GCC 16.2 | All four CPU tests passed from a clean source snapshot with `ENABLE_CUDA=OFF`. Native Windows CUDA results are recorded in [Phase 6](release.md#review-record). |
| CPU continuous integration | The [workflow](../.github/workflows/cpu.yml) checks the source package and runs CPU tests on pushes and pull requests. |

The tests cover two sequential API calls, support-vector lifetime, prepared and scaled prediction, the 110-candidate preset, custom grids, stratification, selection ties, unavailable CUDA, invalid input and refusal to overwrite outputs. Builds used CMake 3.31.6 and LIBSVM 3.37.

## Gisette checks with the installed command

| Input | CV correct | Held-out correct | Selected C | Selected gamma |
| --- | ---: | ---: | ---: | ---: |
| 4,000 prepared | 3,881 / 4,000 | 977 / 1,000 | 8 | 2⁻¹¹ |
| 6,000 automatic | 5,868 / 6,000 | 981 / 1,000 | 8 | 2⁻¹¹ |

For each input, the optimized CPU pilot reused the exact row assignments emitted by the installed command. All nine scores matched and the saved models were byte-identical across backends. The automatic ranges matched as well. Upstream `svm-predict` scored the separate validation rows after restoring the range when needed.

The CV totals differ from the earlier study because the C++ stratified shuffle and the Python preparation script generate different assignments for seed 42. The final settings and exported models still matched the [earlier measurements](../benchmarks/results/crossover/accuracy.csv). Use the saved fold file when comparing different implementations.

## Reproduce the checks

Use the [build and test commands](../benchmarks/README.md#build) followed by the [installation and example](training.md). For the larger checks, generate the [crossover datasets](../benchmarks/README.md#reproduce-the-crossover-study). From the build directory, with the installed command on PATH, use fresh filenames.

```sh
cuda-libsvm train prepared-4000.svm --output prepared.model
cuda-libsvm train automatic-6000.svm --scale minmax --output automatic.model
ln -s prepared-4000.svm prepared.model.svm
ln -s automatic-6000.svm automatic.model.svm
linux/pilot cpu prepared.model --parallel --verify --export cpu-prepared
linux/pilot cpu automatic.model --minmax --parallel --verify --export cpu-automatic
linux/svm-predict prepared.held prepared.model prepared.pred
linux/svm-scale -r automatic.model.range automatic.held > scaled.svm
linux/svm-predict scaled.svm automatic.model automatic.pred
```

The two symlinks let the pilot read each training file alongside its matching `.model.folds` file. Compare the candidate counts against each `.model.scores.csv` and the exported `classifier.model` against its matching CLI model.
