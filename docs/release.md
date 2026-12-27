# Preparing a CUDA-LIBSVM v2 release

CUDA 13.5.1 is the primary toolkit and CUDA 12.9 is the compatibility build. The version comes from [VERSION](../VERSION). Mark release candidates as pre-releases on GitHub.

[Build guide](training.md) · [Binary package instructions](package.md) · [Benchmark evidence](../benchmarks/results/five-way/README.md) · [Figure sources](figures.md) · [Notices](../NOTICE.md)

## Review record

The [changelog](../CHANGELOG.md) covers the public API, training command and numerical fixes. The source archive includes the tests, plotting code and recorded study inputs. Its SHA-256 identifies the exact snapshot independently of the base revision. Rebuild all binary packages when changing the model writer or scaler.

| Check | Evidence |
| --- | --- |
| Numerical precision | [Direct kernel checks](../benchmarks/pilot.cpp) cover nearly equal rows with large coordinates. [CLI regressions](../tests/cli.py) check adjacent doubles after model export. The bundled scaler and predictor must reproduce the [C++ predictions](../tests/api.cpp) for two points on opposite sides of a decision boundary. |
| Release performance | [Current five-way trials](../benchmarks/results/five-way/README.md#paired-trials) use CUDA 13.5.1. The [earlier toolkit comparison](../benchmarks/results/release/README.md) measured 12.9 and 13.5.1 before the precision changes. |
| Accuracy and compatibility | [Saved-fold comparison](../benchmarks/results/five-way/README.md#did-the-models-agree). The optimized CPU and CUDA paths match direct LIBSVM on all nine settings. The saved models reproduce 977/1,000 and 981/1,000 correct. |
| Size dependence | The [scaling study](../benchmarks/results/scaling/README.md) covers 144 runs at eight sizes. CUDA and direct LIBSVM produced identical model files in all 16 workloads. The [optimized CPU model at 5,000 scaled rows](../benchmarks/results/scaling/README.md#prediction-checks) differed in its coefficients. All test labels matched. |
| Linux x86-64 | Ubuntu 22.04, GCC 11.4, RTX A6000 (SM 86). All eight CTest cases passed per toolkit. All four CPU-only checks passed. |
| Windows x64 | MSVC 19.39, RTX 2060 (SM 75). All eight CTest cases passed per toolkit. All four CPU-only checks also passed with MinGW-w64 GCC 16.2. |
| Distribution | All four native packages passed after extraction to a new location. The CLI and two sequential C++ calls produced identical models, ranges, scores and fold assignments within each platform. Minimal builds reproduced the same example files. |
| Portability | Both Linux packages reproduced the saved Gisette model and range hashes. Both Windows packages loaded the Linux models and matched every held-out prediction on both workloads. |
| Reproduction | The [offline gallery](figures.md#reproduction) produces editable SVGs, PDFs and PNGs. The package check compares the SVGs with the documentation and verifies the checksums of the distribution archives. |

The performance measurements use the Linux system and a fixed eight-core budget. The package checks exercise functionality. SM 80, 89 and 90 have compile coverage only. The Windows builds used CUDA 13.5.1 and 12.9.2. See the [toolkit and library versions](../benchmarks/results/release/README.md#protocol) for the Linux study.

## Build from a clean source snapshot

Use Python 3.10+ and an unused output directory. Running the following from the source root creates a source ZIP and `SHA256SUMS`. Extract the ZIP and use its top-level directory for the rest of the checks. The CMake build fetches the pinned LIBSVM 3.37 archive unless a verified source directory is supplied. For offline use, see [Build and install](training.md#build-and-install).

```sh
python tools/package.py build/source-review
```

The [package script](../tools/package.py) lists the exact paths to distribute. Update that list when adding, moving or removing a source file. The [CPU workflow](../.github/workflows/cpu.yml) compares the ZIP contents with the tracked paths. Keep generated builds, raw datasets, machine configuration and private notes outside the tracked tree.

Use separate build and install trees for each toolkit. Keep OpenBLAS, Python, test executables and the benchmark driver out of the installation. Running all eight tests requires the [benchmark dependencies](../benchmarks/README.md#build). On a shared machine, use a free GPU and limit the build and test jobs to the assigned resources.

### Linux

Point `CUDA_ROOT` to CUDA 13.5.1 and set `name=cuda13`. Repeat in a new shell with CUDA 12.9 and `name=cuda12`. Use a single-configuration generator.

```sh
export PATH="$CUDA_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_ROOT/lib64:$CUDA_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE
out="build/$name"
dest="$PWD/build/$name-install"
cmake -S . -B "$out" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DBUILD_PILOT=ON \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_ROOT" \
  '-DCMAKE_CUDA_ARCHITECTURES=75;80;86;89;90'
cmake --build "$out" --parallel 2
ctest --test-dir "$out" --output-on-failure
cmake --install "$out" --prefix "$dest"
cmake --install "$out" --prefix "$dest" --component inference
"$dest/bin/cuda-libsvm" --version
```

### Windows

Use an x64 Visual Studio developer PowerShell with Ninja. Set `CUDA_PATH` for the selected toolkit and `OPENBLAS_ROOT` to a distribution with an x64 MSVC import library. Set `$name = 'cuda13'` and repeat in a fresh shell with `$name = 'cuda12'`. Map build paths to relative paths in the static library.

```powershell
$env:PATH = "$env:CUDA_PATH\bin\x64;$env:CUDA_PATH\bin;$env:OPENBLAS_ROOT\bin;$env:PATH"
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:CL = '/experimental:deterministic "/pathmap:' + $PWD.Path + '=."'
$out = "build/$name"
$dest = "$PWD/build/$name-install"
cmake -S . -B $out -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release `
  -DBUILD_TESTING=ON -DBUILD_PILOT=ON '-DCMAKE_CUDA_ARCHITECTURES=75;80;86;89;90' `
  "-DCMAKE_CUDA_COMPILER=$env:CUDA_PATH/bin/nvcc.exe" "-DCUDAToolkit_ROOT=$env:CUDA_PATH" `
  "-DCBLAS_INCLUDE_DIR=$env:OPENBLAS_ROOT/include" "-DOPENBLAS_LIBRARY=$env:OPENBLAS_ROOT/lib/libopenblas.lib"
cmake --build $out --parallel 2
ctest --test-dir $out --output-on-failure
cmake --install $out --prefix $dest
cmake --install $out --prefix $dest --component inference
& "$dest/bin/cuda-libsvm.exe" --version
```

## Assemble and inspect

1. Confirm the [release criteria](../benchmarks/five-way-protocol.md#frozen-before-timing) and [paired results](../benchmarks/results/five-way/README.md#paired-trials). Run `python benchmarks/study.py figures --output build/comparison` from the source root to regenerate the tables, including `release.csv`.
2. On the machine producing the figure archive, [render the gallery](figures.md#reproduction) into `build/figures`. Review the SVG, PDF and PNG exports. The packaging script checks that the SVGs match the documentation.
3. On each platform, put both corresponding toolkit runtime library directories on the loader path for this shell so the package tool can check both executables. Use a new destination. Omit `--figures build/figures` if the figure archive has already been produced elsewhere.

```sh
python tools/package.py build/packages --install build/cuda13-install --install build/cuda12-install --figures build/figures
```

4. Verify `SHA256SUMS` in each package directory. On Linux use `sha256sum -c SHA256SUMS`. On Windows use the following PowerShell block.

```powershell
Get-Content SHA256SUMS | ForEach-Object {
    $expected, $file = $_ -split '  ', 2
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $expected) {
        throw "Checksum mismatch for $file"
    }
}
```

5. Extract each native archive into a different directory. Follow [the enclosed README](package.md) with only the matching toolkit on the loader path. Verify the two predicted labels, compile the separate consumer and compare the models, ranges, scores and fold files across both API calls and the CLI. Check runtime dependencies and confirm that no package contains local paths, private machine identifiers, raw logs, training datasets or toolchains.
6. Merge the manifests only after confirming that the source ZIPs have identical hashes. Keep one source ZIP, one figures ZIP, two Linux `.tar.gz` files and two Windows ZIPs. Verify the combined manifest against all six archives.

### Check a model on both platforms

Follow the [installed command protocol](../benchmarks/results/release/README.md#repeating-the-command-check) with the [recorded inputs](../benchmarks/archive/phase-05/inputs.csv). Compare each Linux model and range with the corresponding SHA-256 values for the first optimized CPU trial in [the current five-way study](../benchmarks/results/five-way/timings.csv). Transfer only the models, range and matching held-out inputs to the Windows test directory. Both platforms use the same commands.

```sh
svm-predict prepared.held prepared.model prepared.pred
svm-scale -r automatic.model.range automatic.held > scaled.svm
svm-predict scaled.svm automatic.model automatic.pred
```

Compare the output labels in order to the `p1` column in [prepared-held.csv](../benchmarks/archive/phase-05/prepared-held.csv) and [automatic-held.csv](../benchmarks/archive/phase-05/automatic-held.csv). The bundled scaler maps 16 unseen features to zero for the automatic workload. The expected scores are 977 and 981 out of 1,000.

## Maintainer review

Check the [BSD 3-Clause attribution](../LICENSE), the [dependency notices](../NOTICE.md), the [citation](../CITATION.cff) and version strings. Review the changes to the trainer, tests, benchmark scripts, documentation, package builder and figures together. Record the final source revision before publication. Changing the version or release contents requires a fresh build and checksums. No packaging command publishes anything.
