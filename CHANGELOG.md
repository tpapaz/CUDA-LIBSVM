# Changelog

## 2.0.0-rc.1

### Highlights

- Added a C++17 static library (`cuda_libsvm::cuda_libsvm`) and `cuda-libsvm train` CLI for dense RBF C-SVC grid search on Windows and Linux. Built on checksum-verified **LIBSVM 3.37** and **CUDA 13.5.1** (primary) with **CUDA 12.9** compatibility builds.
- Replaced v1.2's FP32 row-by-row `cublasSgemv` loop and CPU `exp(...)` with FP64 `cublasDgemm` and GPU `squared`/`rbf` kernels.
- Run the entire grid search in a single process: reuse squared distances across `gamma` values, reuse each kernel across `C` values and compatible folds, run CV fits in parallel with OpenMP, and refit the winner with a precomputed kernel.
- Overlap CUDA initialization with input file reading and reuse the initialized CUDA context across sequential C++ API calls.
- Added deterministic stratified cross-validation, built-in leakage-free per-fold `--scale minmax`, and `--preset original` (the 110-pair grid from v1.2).
- Export standard LIBSVM 3.37 RBF models, scaling ranges, candidate scores and fold assignments. Reject output collisions and insufficient host/device memory before starting affected work.
- Added CPU and GPU correctness tests (local CTest for CPU and GPU; CPU checks in GitHub Actions), a three-method scaling study (500–6,000 rows), a five-way comparison, and offline-reproducible SVG figures.

### Numerical precision

- Recompute squared distances directly when subtracting nearly equal dot products risks cancellation.
- Write support-vector features with up to 17 significant digits (instead of 8) so reloaded LIBSVM models preserve distinct double-precision values.
- Write bundled `svm-scale` output with up to 17 significant digits (instead of 6) so nearby inputs near a decision boundary remain distinct for `svm-predict`.

### Breaking changes from v1.2

- `svm-train-gpu` and the bundled `grid.py` / `easy.py` scripts are replaced by `cuda-libsvm train` (see [Migrating from v1.2](https://github.com/tpapaz/CUDA-LIBSVM/blob/master/docs/training.md#migrating-from-v12)).
- As in v1.2, prediction uses CPU-based LIBSVM tools (`svm-predict`, plus the bundled 17-digit `svm-scale` when models are trained with `--scale minmax`).
- Prebuilt binaries are distributed via GitHub Releases rather than committed into git. The historical v1.2 source and binaries remain available at tag [`v1.2`](https://github.com/tpapaz/CUDA-LIBSVM/tree/v1.2).

## 1.2

Updated the original GPU-assisted cross-validation implementation to LIBSVM 3.17, CUDA SDK 5.5 and cuBLAS v2.
