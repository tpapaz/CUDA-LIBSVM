# Training a classifier with CUDA-LIBSVM v2

The trainer uses LIBSVM’s classification method (`C-SVC`) with a radial basis function (RBF) kernel. For regression, other kernels or CPU-only training, use [LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvm/).

If you have the [binary package](package.md), set up its paths and skip to [Train and predict](#train-and-predict). To integrate training into a program, see [C++ usage](#c-usage).

## Choosing a classifier

Start with the data you have. For a table of measurements, compare the RBF classifier with a simple linear model and [boosted decision trees](https://xgboost.readthedocs.io/en/stable/). For images, a [pretrained network](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) can turn each image into a row of numbers. You can try different SVM settings on those rows without retraining the network.

Use the same training and validation rows for each method. Compare accuracy, training time and memory use, then check your choice on a separate test set. The [Gisette results](figures.md) cover SVMs only.

## How the search works

Think of a handwritten digit described by a row of numbers. The **distance** between two rows measures how far apart they are. The RBF **kernel** turns that distance into a similarity score. Identical rows score 1. Very different rows score close to 0.

- **`gamma`** sets how quickly similarity falls with distance. A larger value gives each example a smaller area of influence.
- **`C`** sets the penalty for training errors. A larger value puts more weight on getting the training examples right.

The default search tries three values of each setting, giving nine pairs. To compare them fairly, the trainer divides the rows into five groups called *folds*, keeping the class proportions similar. It trains on four groups and predicts the fifth, rotating until each row has one prediction per pair. This is **five-fold cross-validation**.

The GPU calculates the squared distances between rows. For each `gamma` it turns them into a table of similarities. LIBSVM 3.37 on the CPU can try every `C` with the same table and train several classifiers in parallel.

Two rows can share a very large value and differ by just one unit in another column. When the fast matrix calculation risks losing that difference to rounding, the trainer subtracts the feature values directly for that pair. It also writes up to 17 significant digits per support-vector feature so that standard LIBSVM tools can recover the original double-precision values.

### Choosing how to scale the data

A feature measured in thousands can dominate a distance calculation when another ranges from 0 to 1.

- **Use `--scale minmax`** to put features on comparable scales. In each round only the four training groups determine the ranges. The trainer applies those same ranges to the fifth group before predicting its labels.
- **Omit `--scale`** to use the numbers as supplied. This works for features already in comparable units. Avoid learning a scale from the entire dataset before cross-validation, since that gives training access to information from the rows it will predict.

Different ranges change the distances, so automatic scaling repeats the calculation once per fold. These counts cover the search alone, with five folds.

| Search | Distance tables computed | Similarity tables computed | Classifiers trained |
| --- | ---: | ---: | ---: |
| Nine pairs, prepared features | 1 | 3 | 45 |
| Nine pairs, automatic scaling | 5 | 15 | 45 |
| `--preset original`, prepared features | 1 | 10 | 550 |
| `--preset original`, automatic scaling | 5 | 50 | 550 |

The pair with the most correct predictions wins. Ties favor smaller `C`, then smaller `gamma`. The trainer fits one final model on **all training rows**. With automatic scaling, it learns and saves new ranges from those rows. Keep the separate test set untouched until this step is complete.

## Build and install

These commands install the trainer, the C++17 library and the two LIBSVM tools used below. You need a 64-bit C/C++ toolchain, CMake 3.24+, OpenMP, Python 3 for the test targets and a CUDA toolkit with cuBLAS and a compatible NVIDIA driver. The installed commands run without Python.

Use CUDA 13.5.1 for a new build. CUDA 12.9 also passed the [release checks](../benchmarks/results/release/README.md). CMake downloads LIBSVM 3.37 and verifies its SHA-256. For an offline build, add `-DFETCHCONTENT_SOURCE_DIR_LIBSVM=/path/to/libsvm-337` to the configure command with a verified source tree.

Run the commands for your system from the project root. Replace the example value for `CMAKE_CUDA_ARCHITECTURES` with your GPU’s [compute capability](https://developer.nvidia.com/cuda/gpus) without the decimal point. For example, 8.6 becomes `86`.

### Linux

Keep the CUDA runtime, cuBLAS and OpenMP runtime on the library search path. To choose a specific toolkit, set `CUDA_ROOT` to its directory and add `-DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_ROOT"` to the configure command. Use a fresh build directory per toolkit.

```sh
cmake -S . -B build/prod -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_PILOT=OFF -DBUILD_TESTING=ON
cmake --build build/prod --parallel 2
cmake --install build/prod --prefix "$PWD/build/install"
cmake --install build/prod --prefix "$PWD/build/install" --component inference
export PATH="$PWD/build/install/bin:$PATH"
```

### Windows

Use a Visual Studio x64 developer PowerShell with Ninja available. Set `CUDA_PATH` to the selected toolkit first. We tested both versions on an RTX 2060 with MSVC 19.39.

```powershell
$env:PATH = "$env:CUDA_PATH\bin\x64;$env:CUDA_PATH\bin;$env:PATH"
cmake -S . -B build/prod -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release `
  -DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_PILOT=OFF -DBUILD_TESTING=ON `
  "-DCMAKE_CUDA_COMPILER=$env:CUDA_PATH/bin/nvcc.exe" "-DCUDAToolkit_ROOT=$env:CUDA_PATH"
cmake --build build/prod --parallel 2
cmake --install build/prod --prefix "$PWD/build/install"
cmake --install build/prod --prefix "$PWD/build/install" --component inference
$env:PATH = "$PWD\build\install\bin;$env:PATH"
```

### Trainer only

If you only need the trainer and C++ library, set `-DBUILD_TESTING=OFF` and skip the `--component inference` step. This removes the Python build requirement. Keep the inference tools if you want the bundled high-precision scaler. For CPU comparisons, follow the [benchmark build](../benchmarks/README.md#build).

## Train and predict

The first line of [examples/train.svm](../examples/train.svm) is `-1 1:-5 2:-1`. The class label is `-1`. Feature 1 has value `-5` and feature 2 has value `-1`. Use one example per line with an integer label and positive feature indices in increasing order. Missing features count as zero. Each class needs at least as many rows as there are folds.

Run the commands below from the project root with an unused model name. On Windows, use PowerShell 7.4 or newer for output redirection (Windows PowerShell 5.1 writes UTF-16 on `>`, which breaks `svm-predict`).

```sh
cuda-libsvm --version
cuda-libsvm train examples/train.svm --scale minmax --folds 5 --seed 42 --output toy.model
svm-scale -r toy.model.range examples/test.svm > scaled.svm
svm-predict scaled.svm toy.model predictions.txt
```

1. **Train.** All nine pairs tie at `correct=8/12` during cross-validation. The tie rule selects `C = 0.5` and `gamma = 2⁻¹⁵`.
2. **Apply the saved scale.** The bundled `svm-scale -r` uses the training ranges on the [test rows](../examples/test.svm). The first row’s values `3` and `1` become approximately `0.6` and `0.5`. With prepared features, skip this command and give `svm-predict` the test file in the same units as the training file.
3. **Predict.** `predictions.txt` should contain `1` on the first line and `-1` on the second. These two examples check that the commands work. Use a larger, representative test set to estimate accuracy.

The [upstream LIBSVM 3.37 scaler](https://github.com/cjlin1/libsvm/blob/v337/svm-scale.c#L389) prints six significant digits per feature. Two points on opposite sides of a decision boundary can round to the same inputs. Our bundled scaler keeps up to 17 significant digits so `svm-predict` can read back the same double-precision feature values. The range file and prediction command stay the same.

### Options

| Option | Meaning |
| --- | --- |
| `--output PATH` | Required new model path under an existing directory. |
| `--folds N` | Default 5, minimum 2. |
| `--seed N` | Unsigned 32-bit seed, default 42. A stratified shuffle assigns each row once. |
| `--scale minmax` | Learn [−1, 1] ranges independently on the training rows of each fold. Refit ranges on all training rows after selection. Omit for prepared features. |
| `--c LIST` | Comma-separated positive costs. Default 0.5, 2 and 8. |
| `--gamma LIST` | Comma-separated positive gamma values. Default 2⁻¹⁵, 2⁻¹³ and 2⁻¹¹. |
| `--preset original` | Original [grid.py](https://github.com/tpapaz/CUDA-LIBSVM/blob/v1.2/binaries/linux/tools/grid.py) grid. Eleven costs 2⁻⁵ through 2¹⁵ in exponent steps of 2 and ten gammas 2³ through 2⁻¹⁵ in exponent steps of −2. Use separately from explicit lists. |

For a custom search on prepared features, run the following.

```sh
cuda-libsvm train examples/train.svm --c 1,4,16 --gamma 0.125,0.5 --output custom.model
svm-predict examples/test.svm custom.model custom-predictions.txt
cuda-libsvm train examples/train.svm --preset original --output grid.model
```

The original preset restores the 110 parameter pairs from v1.2. The v2 rules for scaling and splitting the data still apply, so older experiments may give different scores.

### Migrating from v1.2

If you previously ran [`svm-train-gpu` via `easy.py` or `grid.py`](https://github.com/tpapaz/CUDA-LIBSVM/tree/v1.2), replace that pipeline with a single `cuda-libsvm train` call:

```sh
# v1.2 (run from tools/: global pre-CV scaling + 110 separate ../svm-train-gpu processes)
python easy.py ../train.svm
# or, on already-scaled input:
python grid.py -svmtrain ../svm-train-gpu ../train_scaled.svm

# v2 (single process, leakage-free per-fold scaling, standard LIBSVM 3.37 model)
cuda-libsvm train train.svm --scale minmax --preset original --output model
```

| v1.2 workflow | v2 equivalent |
| --- | --- |
| `svm-train-gpu` | `cuda-libsvm train` (replaces the modified LIBSVM 3.17 binary) |
| `grid.py` 110-pair default grid | `--preset original` |
| `easy.py` scaling step | `--scale minmax` (fitted independently inside each fold, then refit on all training rows) |
| `svm-predict` | Unchanged — saved `.model` and `.range` files use standard LIBSVM 3.37 formats |
| FP32 `cublasSgemv` + CPU `exp` | Automatic FP64 `cublasDgemm` + GPU kernels with cancellation fallback |

Note that v2 intentionally uses per-fold scaling and deterministic stratified folds rather than v1.2's pre-CV scaling and unseeded splits, so exact cross-validation counts may differ. The original v1.2 source and binaries remain at tag [`v1.2`](https://github.com/tpapaz/CUDA-LIBSVM/tree/v1.2).

### Files to keep

| File | Contents |
| --- | --- |
| `toy.model` | Standard LIBSVM RBF model. |
| `toy.model.range` | Only for automatic scaling. Keep with the model and restore before prediction. Constant features drop out. Values outside training ranges may extrapolate. |
| `toy.model.scores.csv` | One row per candidate with C, gamma, correct count, total and a 1 for the winner. |
| `toy.model.folds` | Zero-based input row and fold IDs in input order. Reuse with the same input in the pilot for CPU comparisons. |

## C++ usage

The [complete example](../examples/train.cpp) uses the [public header](../include/cuda_libsvm.hpp). Build it against the installation above with the same CUDA toolkit. On Windows, add `-G Ninja -DCMAKE_TRY_COMPILE_CONFIGURATION=Release "-DCUDAToolkit_ROOT=$env:CUDA_PATH"` to the first command so the compiler checks use the same configuration as the build.

```sh
cmake -S examples -B build/example -DCMAKE_PREFIX_PATH="$PWD/build/install" -DCMAKE_BUILD_TYPE=Release
cmake --build build/example
build/example/train_example examples/train.svm api.model
```

In another CMake project, call `find_package(cuda_libsvm CONFIG REQUIRED)` and link `cuda_libsvm::cuda_libsvm`. Configure a `cuda_libsvm::Settings` or use `Settings::original_grid()`. Pass the input file path and settings to `cuda_libsvm::train`. The returned result owns its support vectors and exposes `scores()`, `best()`, `fold_ids()`, `ranges()`, `features()`, `predict(row)` and `save(path)`. Supply exactly one dense value per feature to `predict`. Supply raw values if automatic scaling was enabled. The result applies the fitted range internally.

### Repeated training

For a batch of independent jobs, keep the process alive and call `train` sequentially on the same device. The example accepts multiple input and output pairs.

```sh
build/example/train_example examples/train.svm first.model examples/train.svm second.model
```

The second call can reuse the initialized CUDA context. Each call rereads the input and builds its own scaling ranges, kernel data, solver and model. The example releases each result at the end of the loop. You can keep a result for later predictions. Separate invocations of the command start a fresh process each time.

## Capacity and errors

All inputs use dense storage, even if the file leaves out many zeros. With 10,000 rows, the pairwise tables alone need about 0.75 GiB of GPU memory and 1.49 GiB of system RAM. Twice as many rows need four times that space.

A dense training matrix uses 8 × rows × features bytes before scaling. Distances use 8 × rows² bytes of GPU memory. The host kernel uses approximately 16 × rows² bytes on x64. Allow additional room for buffers, feature nodes, scaling and up to 64 MiB per concurrent solver cache. Set `OMP_NUM_THREADS` to limit parallel work. The memory checks cannot reserve capacity against other processes.

The trainer starts CUDA while reading the input and checks free GPU memory before allocating its buffers. Only the benchmark and test suite support CPU-only training.

The command exits with 0 on success, 2 for invalid arguments and 1 for input, memory, CUDA or output failures. The library throws exceptions.

Use a new output name. Existing outputs are protected. The writer stages files beside the target and publishes the model last. On Linux the filesystem must support hard links. A failed or interrupted run may leave partial files after abrupt termination. Check the exit status and use a fresh name before retrying.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Missing `nvcc` or mismatched CUDA libraries | Start a new build directory. Point both CMake toolkit options at one installation. Put that toolkit’s runtime and cuBLAS libraries on the loader path for this process. |
| No device or no suitable kernel image | Check GPU visibility and driver support. Rebuild with `CMAKE_CUDA_ARCHITECTURES` set for your GPU. |
| Insufficient device or host memory | Reduce the number of rows or choose a machine with more free memory. A smaller search grid still requires a full distance matrix. |
| Invalid folds or feature indices | Check the least frequent class count, reduce the number of folds if needed, and sort unique feature indices from 1 upwards. |
| Prediction differs after scaling | Check which scaler runs with `command -v svm-scale` on Linux or `Get-Command svm-scale` on Windows. Use the bundled scaler on the original input with the saved range. Pass raw values to the C++ API when the model scales internally. |
| Output path already exists | Choose an unused basename in a writable directory. Check for the model and all sidecar files. |
| Small jobs are slow | Include initialization when measuring one-off work. Compare repeated calls in one process and check the [measured size curve](figures.md#2-runtime-by-training-size). |
