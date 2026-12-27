# CUDA-LIBSVM v2 · Binary package

This package tunes and trains a support vector machine for classification. The GPU compares rows of numbers using a radial basis function (RBF) kernel. LIBSVM trains the models on the CPU. The saved model works on a CPU-only machine.

Check the archive against `SHA256SUMS` and extract it into a fresh directory. Keep the directory structure intact. Run the commands for your system from the folder containing `bin` and `examples`. The command-line tools work without Python.

## Requirements

Use a 64-bit x86 machine, an NVIDIA GPU and a compatible driver. Select the CUDA 13.5.1 build for a new setup or the 12.9 build for an existing 12.9 installation. The archive name identifies the CUDA major and minor version. The trainer needs the corresponding CUDA runtime, cuBLAS and OpenMP runtime. Install these dependencies separately if needed.

These builds target NVIDIA GPUs with [compute capability](https://developer.nvidia.com/cuda/gpus) 7.5, 8.0, 8.6, 8.9 and 9.0. For a different architecture, build from source.

Training stores distances on the GPU and similarity scores in system RAM. For 10,000 rows these tables alone need about 0.75 GiB and 1.49 GiB respectively. Doubling the rows quadruples both sizes. Allow additional room for the input, temporary storage and the CPU solver.

### Linux

Set `CUDA_ROOT` to the matching toolkit directory. Include its shared libraries and the extracted commands in this shell’s search paths. The Linux packages use GCC and libgomp.

```sh
export PATH="$PWD/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_ROOT/lib64:$CUDA_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=2
```

### Windows

Use PowerShell 7.4 or newer (Windows PowerShell 5.1 writes UTF-16 on `>` redirection, which breaks `svm-predict`) with the x64 Microsoft C++ and OpenMP runtimes available. Set `CUDA_PATH` to the matching toolkit directory.

```powershell
$env:PATH = "$PWD\bin;$env:CUDA_PATH\bin\x64;$env:CUDA_PATH\bin;$env:PATH"
$env:OMP_NUM_THREADS = 2
```

## Train, scale and predict

The trainer tests nine pairs of settings on five different splits of the 12 training rows. It then uses the winning settings to train one model on all 12 rows.

```sh
cuda-libsvm --version
cuda-libsvm train examples/train.svm --scale minmax --folds 5 --seed 42 --output toy.model
svm-scale -r toy.model.range examples/test.svm > scaled.svm
svm-predict scaled.svm toy.model predictions.txt
```

Expect `correct=8/12` during tuning. The last command writes the two predictions to `predictions.txt`, first `1` then `-1`.

- **For prediction**, keep `toy.model` and `toy.model.range` together. Use the bundled `svm-scale -r` before calling `svm-predict`. It writes up to 17 significant digits per feature. Other copies of `svm-scale` may round to six and change a label near the decision boundary.
- **For already prepared data**, omit `--scale minmax` and skip `svm-scale`. Use the same units for training and prediction.
- **To review the search**, open `toy.model.scores.csv` for the results and `toy.model.folds` for the row assignments. Use a fresh model name for another run. See `cuda-libsvm --help` for options.

## Use the library

Use CMake 3.24+, a compatible C++17 toolchain and the matching CUDA development libraries. On Windows run these commands from a Visual Studio x64 developer PowerShell with Ninja available. In a separate CMake project use `find_package(cuda_libsvm CONFIG REQUIRED)` and link `cuda_libsvm::cuda_libsvm`.

```sh
# Linux
cmake -S examples -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD" -DCUDAToolkit_ROOT="$CUDA_ROOT"
cmake --build build --parallel 2
build/train_example examples/train.svm first.model examples/train.svm second.model
```

```powershell
# Windows
cmake -S examples -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release `
  "-DCMAKE_PREFIX_PATH=$PWD" "-DCUDAToolkit_ROOT=$env:CUDA_PATH"
cmake --build build --parallel 2
.\build\train_example.exe examples/train.svm first.model examples/train.svm second.model
```

Both jobs run in one process. Each job learns new ranges, performs a separate search and saves its own model. The second benefits from an initialized CUDA context.

For full documentation, see the online [Training & API guide](https://github.com/tpapaz/CUDA-LIBSVM/blob/master/docs/training.md), [Troubleshooting](https://github.com/tpapaz/CUDA-LIBSVM/blob/master/docs/training.md#troubleshooting), [Benchmark figures](https://github.com/tpapaz/CUDA-LIBSVM/blob/master/docs/figures.md) and [legacy v1.2 tag](https://github.com/tpapaz/CUDA-LIBSVM/tree/v1.2). Those guides, recorded benchmark results and reproduction scripts are also included in the source archive (raw datasets such as UCI Gisette are separate downloads).

The `share/cuda_libsvm` directory contains the project license, third-party notices, LIBSVM copyright, changelog and citation metadata.

If you [report a problem](https://github.com/tpapaz/CUDA-LIBSVM/issues/new), include your operating system, GPU model, the output of `cuda-libsvm --version` and a small example with no private data.
