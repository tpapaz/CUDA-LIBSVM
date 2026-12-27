# CUDA-LIBSVM v2

Tune an RBF classifier and save a standard LIBSVM model. CUDA computes pairwise distances and kernels, then LIBSVM 3.37 fits the classifiers on the CPU. The search reuses work across costs and gamma values, which helps most on dense, high-dimensional datasets.

**2.0.0-rc.1 is under review.** Training requires a 64-bit system and an NVIDIA GPU with enough memory for a double-precision distance matrix. Use CUDA 13.5.1 with cuBLAS and a compatible driver. Both 13.5.1 and 12.9 passed the Windows and Linux test suites. Prediction with the upstream tools runs on CPU.

[Build and CLI reference](docs/training.md) · [C++ example](examples/train.cpp) · [Six figures](docs/figures.md) · [Benchmark results](benchmarks/results/release/README.md) · [Release guide](docs/release.md)

## Train and predict

From the repository root or an extracted binary package, put the directory containing `cuda-libsvm`, `svm-scale` and `svm-predict` on your path. Use a fresh model name. On Windows, run the commands in PowerShell 7.4 or newer for native redirection.

```sh
cuda-libsvm --version
cuda-libsvm train examples/train.svm --scale minmax --folds 5 --seed 42 --output digits.model
svm-scale -r digits.model.range examples/test.svm > scaled.svm
svm-predict scaled.svm digits.model predictions.txt
```

The example selects C = 0.5 and gamma = 2⁻¹⁵, scores 8/12 in cross-validation and predicts `1` and `-1` on the two test rows. It illustrates the interface. For preprocessed inputs, omit `--scale minmax` and pass the test rows in those same units directly to `svm-predict`.

The model is an ordinary RBF C-SVC model. Keep its `.range` file for scaled predictions. The `.scores.csv` and `.folds` files record the grid and assignments. See the [options and file formats](docs/training.md#train-and-predict), [capacity checks](docs/training.md#capacity-and-errors) and [troubleshooting](docs/training.md#troubleshooting).

## How training works

![CPU reads training rows while CUDA initializes. The GPU computes distances and RBF kernels. CPU solvers compare costs and refit the winner before model export.](docs/figures/workflow.svg)

Prepared inputs share one distance matrix across the grid. With automatic scaling the program learns ranges using each fold’s training rows, reuses distances within that fold and fits a new scaler on all training data for the final model. For [repeated jobs](docs/training.md#repeated-training), call `cuda_libsvm::train` in the same process to reuse the CUDA context.

## Where CUDA helps

On Gisette with 5,000 features, one RTX A6000 and eight Intel Core i9-14900K cores, CUDA 13.5.1 won all 12 fresh-process pairs per workload. Each trial timed training input through final model export. The CPU used the same kernel reuse, solver, folds and thread budget.

| Workload | CPU median | CUDA median | Median paired speedup | Held-out correct |
| --- | ---: | ---: | ---: | ---: |
| 4,000 prepared rows | 1.464 s | 1.110 s | **1.32×** | 977 / 1,000 |
| 6,000 rows with automatic scaling | 13.360 s | 8.170 s | **1.64×** | 981 / 1,000 |

On 1,000 prepared rows in a separate [size study](docs/figures.md#2-runtime-by-training-size), the CPU won all three fresh runs. Startup, feature count and solver time affect the result. The host kernel and GPU distance matrix grow quadratically with training rows. The implementation uses dense storage even for sparse text.

![Time to save a model at four training sizes. On prepared data the CPU leads at 1,000 rows and CUDA at the three larger sizes.](docs/figures/runtime.svg)

[Paired results and ranges](benchmarks/results/release/README.md) · [Five-way comparison](benchmarks/results/phase-05/README.md) · [Linux protocol](benchmarks/phase-05.md) · [Rebuild the figures](docs/figures.md#reproduction)

## Research and history

Please cite [A. Athanasopoulos, A. Dimou, V. Mezaris and I. Kompatsiaris, *GPU Acceleration for Support Vector Machines*](https://repository.tudelft.nl/record/uuid:6716875f-5b40-4e7b-9f9d-24a85c02ee3b), WIAMIS 2011, Delft, and identify the software version used. [Citation metadata](CITATION.cff) · [Changelog](CHANGELOG.md) · [Software and data notices](NOTICE.md)

Original v2 code and documentation use the [BSD 3-Clause License](LICENSE). The [v1.2 source, original instructions, acknowledgements and disclaimer](https://github.com/tpapaz/CUDA-LIBSVM/tree/e567d31391d51742e1d6fe6cadffa4f9557bd518) remain available for reproducing historical work. Version 2 builds independently.
