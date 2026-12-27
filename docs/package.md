# CUDA-LIBSVM v2 · Binary package

This review build contains a trainer, the upstream LIBSVM scaling and prediction tools, a static C++17 library and examples. Verify the archive against `SHA256SUMS` before extracting it into a fresh directory. Run the following from the directory containing `bin` and `examples`. Keep the directory structure intact.

## Requirements

Use a 64-bit x86 machine, an NVIDIA GPU and a compatible driver. Select the CUDA 13.5.1 build for a new setup or the 12.9 build for an existing 12.9 installation. The archive name identifies the CUDA major and minor version. The trainer needs the corresponding CUDA runtime, cuBLAS and OpenMP runtime. The package does not install these libraries or change the driver. Prediction runs on CPU.

Review binaries target SM 75, 80, 86, 89 and 90. For a different architecture, build from source. For best results keep input files and output models on a local disk. The distance matrix needs 8 × rows² bytes on the device. Host storage includes approximately 16 × rows² bytes for the kernel and 8 × rows × features bytes for dense inputs, plus solver caches and working memory.

### Linux

Set `CUDA_ROOT` to the matching toolkit directory. Include its shared libraries and the extracted commands in this shell’s search paths. The review build uses GCC and libgomp.

```sh
export PATH="$PWD/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_ROOT/lib64:$CUDA_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=2
```

### Windows

Use PowerShell 7.4 or newer with the x64 Microsoft C++ and OpenMP runtimes available. Set `CUDA_PATH` to the matching toolkit directory.

```powershell
$env:PATH = "$PWD\bin;$env:CUDA_PATH\bin\x64;$env:CUDA_PATH\bin;$env:PATH"
$env:OMP_NUM_THREADS = 2
```

## Train, scale and predict

```sh
cuda-libsvm --version
cuda-libsvm train examples/train.svm --scale minmax --folds 5 --seed 42 --output digits.model
svm-scale -r digits.model.range examples/test.svm > scaled.svm
svm-predict scaled.svm digits.model predictions.txt
```

Expect `correct=8/12` during selection and predictions `1` and `-1`. Use a fresh model name for another run. Keep `digits.model.range` with the model to transform new rows. Omit scaling for prepared features and give `svm-predict` inputs in their original training units. The trainer also saves `.scores.csv` and `.folds`. Run `cuda-libsvm --help` for grid and fold options.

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

Both jobs run in one process. Each job learns new ranges, performs a separate search and saves its own model. The second benefits from an initialized CUDA context. The source archive includes the full training guide, benchmark evidence and troubleshooting steps.

The `share/cuda_libsvm` directory contains the project license, third-party notices, LIBSVM copyright, changelog and citation metadata.
