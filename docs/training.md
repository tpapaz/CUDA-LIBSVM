# CUDA-LIBSVM v2 training

Use the installed command for one training run, or call the C++17 library repeatedly in one process. Both paths use CUDA for RBF kernel computation and upstream LIBSVM 3.37 for classification. Each training call fits a new model. A second call can benefit from an initialized CUDA runtime.

## Build and install

Use a 64-bit C/C++ toolchain, CMake 3.24 or newer, OpenMP, a CUDA toolkit with cuBLAS and a compatible NVIDIA driver. The target architecture must match the GPU. CMake fetches the pinned LIBSVM archive and verifies its SHA-256. For offline builds, use `-DFETCHCONTENT_SOURCE_DIR_LIBSVM=/path/to/libsvm-337` with a verified source tree.

From the repo root on Linux, this example targets SM 86. Keep the CUDA runtime, cuBLAS and OpenMP runtime on the dynamic loader's search path.

```sh
cmake -S . -B build/prod -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_PILOT=OFF -DBUILD_TESTING=OFF
cmake --build build/prod --parallel 2
cmake --install build/prod --prefix "$PWD/build/install"
export PATH="$PWD/build/install/bin:$PATH"
```

For Windows x64, use a Visual Studio C++ developer shell with a compatible CUDA toolkit and Ninja. This PowerShell example targets SM 75. Windows GPU verification is pending. Keep the CUDA runtime DLLs on PATH.

```powershell
cmake -S . -B build/prod -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_PILOT=OFF -DBUILD_TESTING=OFF
cmake --build build/prod --parallel 2
cmake --install build/prod --prefix "$PWD/build/install"
$env:PATH = "$PWD\build\install\bin;$env:PATH"
```

The production build excludes the CPU benchmark, OpenBLAS, Python and test executables. To run correctness tests, see the [benchmark build](../benchmarks/README.md#build). That build also provides upstream `svm-scale` and `svm-predict` for the examples below. A CPU-only build with `ENABLE_CUDA=OFF` produces test and benchmark targets only.

## Train and predict

Use LIBSVM text with one labelled example per row, integer class labels and strictly increasing positive feature indices. Missing values are zero. Each class must have at least one row per fold. Keep evaluation data separate.

```sh
cuda-libsvm train examples/train.svm --folds 5 --seed 42 --scale minmax --output digits.model
svm-scale -r digits.model.range examples/test.svm > scaled.svm
svm-predict scaled.svm digits.model predictions.txt
```

The tiny example gives 8 correct out of 12 cross-validation predictions and predicts 1 and −1 for the two separate test rows. It illustrates the interface. Use representative data for quality estimates. For native output redirection on Windows, use PowerShell 7.4 or newer.

| Option | Meaning |
| --- | --- |
| `--output PATH` | Required new model path under an existing directory. |
| `--folds N` | Default 5, minimum 2. |
| `--seed N` | Unsigned 32-bit seed, default 42. A stratified shuffle assigns each row once. |
| `--scale minmax` | Learn [−1, 1] ranges independently on the training rows of each fold. Refit ranges on all training rows after selection. Omit for prepared features. |
| `--c LIST` | Comma-separated positive costs. Default 0.5, 2 and 8. |
| `--gamma LIST` | Comma-separated positive gamma values. Default 2⁻¹⁵, 2⁻¹³ and 2⁻¹¹. |
| `--preset original` | Original [grid.py](../binaries/linux/tools/grid.py) grid. Eleven costs 2⁻⁵ through 2¹⁵ in exponent steps of 2 and ten gammas 2³ through 2⁻¹⁵ in exponent steps of −2. Use separately from explicit lists. |

For a custom search on prepared features, run the following.

```sh
cuda-libsvm train examples/train.svm --c 1,4,16 --gamma 0.125,0.5 --output custom.model
svm-predict examples/test.svm custom.model predictions.txt
cuda-libsvm train examples/train.svm --preset original --output grid.model
```

Scores count correct validation predictions across all folds. Ties favor smaller C, then smaller gamma. The command prints the selected values, correct and total counts, folds, seed and output path after a successful save.

| File | Contents |
| --- | --- |
| `digits.model` | Standard LIBSVM RBF model. |
| `digits.model.range` | Only for automatic scaling. Keep with the model and restore before prediction. Constant features drop out. Values outside training ranges may extrapolate. |
| `digits.model.scores.csv` | One row per candidate with C, gamma, correct count, total and a 1 for the winner. |
| `digits.model.folds` | Zero-based input row and fold IDs in input order. Reuse with the same input in the pilot for CPU comparisons. |

## C++ usage

The [complete example](../examples/train.cpp) uses the [public header](../include/cuda_libsvm.hpp). Build it as a separate consumer against the install prefix.

```sh
cmake -S examples -B build/example -DCMAKE_PREFIX_PATH="$PWD/build/install" -DCMAKE_BUILD_TYPE=Release
cmake --build build/example
build/example/train_example examples/train.svm api.model
```

In another CMake project, call `find_package(cuda_libsvm CONFIG REQUIRED)` and link `cuda_libsvm::cuda_libsvm`. Configure a `cuda_libsvm::Settings` or use `Settings::original_grid()`. Pass the input file path and settings to `cuda_libsvm::train`. The returned result owns its support vectors and exposes `scores()`, `best()`, `fold_ids()`, `ranges()`, `features()`, `predict(row)` and `save(path)`. Supply exactly one dense value per feature to `predict`. Supply raw values if automatic scaling was enabled. The result applies the fitted range internally.

## Capacity and errors

A dense training matrix uses 8 × rows × features bytes before scaling. Distances use 8 × rows² bytes of GPU memory. The host kernel uses approximately 16 × rows² bytes on x64. Allow additional room for buffers, feature nodes, scaling and up to 64 MiB per concurrent solver cache. Set `OMP_NUM_THREADS` to limit parallel work. The memory checks cannot reserve capacity against other processes.

The CLI exits with 0 on success, 2 for invalid arguments and 1 for input, memory, CUDA or output failures. The library throws exceptions. If no GPU is visible, check device visibility, driver and runtime compatibility. CPU execution is available only in the benchmark and test suite.

Use a new output name. Existing outputs are protected. The writer stages files beside the target and publishes the model last. On Linux the filesystem must support hard links. A failed or interrupted run may leave partial files after abrupt termination. Check the exit status and use a fresh name before retrying.
