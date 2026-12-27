# CUDA-LIBSVM v2

CUDA-LIBSVM tunes and trains a support vector machine (SVM) in one command. Give it labelled rows of numbers. It uses an NVIDIA GPU to compare the rows and saves a standard [LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvm/) model that can predict labels on a CPU-only machine.

**2.0.0-rc.1 is under review.** [Package guide](docs/package.md) · [Build from source](docs/training.md#build-and-install) · [C++ example](examples/train.cpp) · [Six figures](docs/figures.md)

## Why we rebuilt it

Our 2011 research explored how a GPU could speed up LIBSVM. In one video experiment, we described each shot with 6,000 numbers. The GPU sped up comparisons between shots during tuning, while the CPU trained the classifiers.

The [v1.2 tuning script](https://github.com/tpapaz/CUDA-LIBSVM/blob/e567d31391d51742e1d6fe6cadffa4f9557bd518/binaries/linux/tools/grid.py) launched **110 separate runs** with CUDA 5.5. Each recalculated distances between the same examples. With `--preset original`, v2 tries those 110 settings in one process and computes distances **once** when the input values stay fixed.

## When to use it

Use v2 when you have many measurements per example, need to try several settings and want LIBSVM-compatible predictions. The command line and C++ library work without Python.

| Your goal | Where to start |
| --- | --- |
| Train on a small dataset or use known settings | [LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvm/) on the CPU avoids GPU startup. |
| Run training and prediction on the GPU | [cuML](https://docs.nvidia.com/cuml/latest/api/generated/cuml.svm.SVC/) for Python or [ThunderSVM](https://github.com/Xtra-Computing/thundersvm) for LIBSVM-style commands. |
| Fit more rows into limited memory | Try a [linear model or an approximate kernel](https://scikit-learn.org/stable/modules/kernel_approximation.html). Doubling the rows in v2 quadruples the [space for comparisons](docs/training.md#capacity-and-errors). |

If you’re [choosing a classifier](docs/training.md#choosing-a-classifier), compare accuracy on your own data. Our benchmarks cover SVMs only.

## How training works

The radial basis function (RBF) kernel gives nearby examples higher similarity scores. Two settings matter here.

- `gamma` controls how quickly similarity falls with distance.
- `C` controls how strongly the model penalizes training errors.

The GPU calculates similarities for each `gamma`. LIBSVM 3.37 on the CPU reuses them for every `C`. The [default search](docs/training.md#how-the-search-works) tests nine pairs on five groups of rows, then trains the winner on all training rows. With automatic scaling, each split gets its own scale and distances.

![The CPU reads the data while CUDA starts. The GPU computes distances and similarities. The CPU compares settings and saves the final model.](docs/figures/workflow.svg)

## Train and predict

Use 64-bit Windows or Linux with CUDA 13.5.1 or 12.9. After setup, run this example from the project or package root with an unused model name. On Windows use PowerShell 7.4 or newer.

```sh
cuda-libsvm --version
cuda-libsvm train examples/train.svm --scale minmax --folds 5 --seed 42 --output toy.model
svm-scale -r toy.model.range examples/test.svm > scaled.svm
svm-predict scaled.svm toy.model predictions.txt
```

Expect `correct=8/12` during tuning and two labels in `predictions.txt`, first `1` then `-1`. Keep `toy.model.range` with the model to [scale new examples consistently](docs/training.md#train-and-predict).

## Where CUDA helps

We trained models to tell handwritten **4s from 9s** on [Gisette](https://archive.ics.uci.edu/dataset/170/gisette), with 5,000 features per digit. We measured the time from reading the file to saving the model. Both versions reused calculations and ran the same solver on eight Intel Core i9-14900K cores. CUDA 13.5.1 also used an RTX A6000.

| Training data | Optimized CPU median | CUDA median | Median paired speedup | Correct on unseen digits |
| --- | ---: | ---: | ---: | ---: |
| 4,000 rows, already scaled | 1.464 s | 1.110 s | **1.32×** | 977 / 1,000 |
| 6,000 rows, automatic scaling | 13.360 s | 8.170 s | **1.64×** | 981 / 1,000 |

Both versions made identical predictions. CUDA finished first in [all 12 paired runs](benchmarks/results/release/README.md) per workload. In a separate [size study](docs/figures.md#2-runtime-by-training-size), the CPU won on 1,000 already scaled rows.

![The CPU leads at 1,000 prepared rows and CUDA at the three larger sizes.](docs/figures/runtime.svg)

In an [earlier five-way study](benchmarks/results/phase-05/README.md#five-way-comparison), v2 with CUDA 11.7 finished both searches faster than the cuML and ThunderSVM scripts we tested. All five methods agreed on the unseen digits. The timings reflect each tool’s solver, input reader and export format.

## Research and history

Please cite [A. Athanasopoulos, A. Dimou, V. Mezaris and I. Kompatsiaris, *GPU Acceleration for Support Vector Machines*](https://repository.tudelft.nl/record/uuid:6716875f-5b40-4e7b-9f9d-24a85c02ee3b), WIAMIS 2011, Delft, and identify the software version used.

Original v2 code and documentation use the [BSD 3-Clause License](LICENSE). The [v1.2 source](https://github.com/tpapaz/CUDA-LIBSVM/tree/e567d31391d51742e1d6fe6cadffa4f9557bd518) preserves the original instructions, acknowledgements and disclaimer.

[Citation metadata](CITATION.cff) · [Changelog](CHANGELOG.md) · [Software and data notices](NOTICE.md) · [Release guide](docs/release.md)
