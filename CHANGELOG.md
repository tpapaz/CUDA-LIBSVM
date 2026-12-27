# Changelog

## 2.0.0-rc.1

- Added a C++17 library and a training command for dense RBF C-SVC grid search. CUDA computes distances and kernels in double precision. LIBSVM 3.37 runs the solver on the CPU.
- Reuse distances across gamma values and a kernel across costs and compatible folds. Initialize CUDA during input reading and reuse the context across sequential calls.
- Added deterministic stratified cross-validation, optional fold-specific min-max scaling and the original 110-pair preset.
- Export standard RBF models, scaling ranges, scores and fold assignments. Reject output collisions and insufficient memory before starting the affected work.
- Recompute distances directly for nearly equal vectors with large shared values. Save support-vector features with enough precision to preserve distinct values when LIBSVM reloads the model.
- The bundled `svm-scale` writes up to 17 significant digits per feature. This keeps nearby values distinct when scaling new rows for `svm-predict`.
- Added CPU and GPU correctness tests, a five-way comparison and a study of how training time changes with dataset size. The figures can be regenerated from the recorded results.
- Windows and Linux use CUDA 13.5.1 as the primary toolkit, with compatibility builds for CUDA 12.9.

The v2 command has a new interface. Use standard LIBSVM prediction tools with exported models. The [historical implementation](https://github.com/tpapaz/CUDA-LIBSVM/tree/e567d31391d51742e1d6fe6cadffa4f9557bd518) remains available for earlier workflows.

## 1.2

Updated the original GPU-assisted cross-validation implementation to LIBSVM 3.17, CUDA SDK 5.5 and cuBLAS v2.
