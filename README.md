# CUDA-LIBSVM v2

CUDA-LIBSVM tunes and trains a support vector machine (SVM) in one command. Give it labelled rows of numbers. It uses an NVIDIA GPU to compare the rows and saves a standard [LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvm/) model that can predict labels on a CPU-only machine.

**2.0.0-rc.1 is under review.** [Package guide](docs/package.md) · [Build from source](docs/training.md#build-and-install) · [C++ example](examples/train.cpp) · [Six figures](docs/figures.md)

## Why we rebuilt it

In our [2011 study](https://repository.tudelft.nl/record/uuid:6716875f-5b40-4e7b-9f9d-24a85c02ee3b), we trained 20 classifiers to search 50 hours of video. One looked for buses. Another identified nighttime scenes. A single shot could have 6,000 measurements, and the largest searches compared thousands of shots over and over.

NVIDIA had introduced [CUDA](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/introduction.html) just a few years earlier, in 2006. It let us use a graphics card with 512 MB of memory to run many of those comparisons at once. LIBSVM still trained the classifiers on the CPU.

Today, GPU acceleration is common in machine learning. Libraries such as [cuML](https://docs.nvidia.com/cuml/latest/api/generated/cuml.svm.SVC/) can train SVMs directly on the GPU. Revisiting our code raised a different question. **Why recalculate the distance between two shots every time we try a new setting?**

The [v1.2 tuning script](https://github.com/tpapaz/CUDA-LIBSVM/blob/e567d31391d51742e1d6fe6cadffa4f9557bd518/binaries/linux/tools/grid.py) launched 110 separate runs. Each recalculated the distances between shots. With `--preset original`, v2 tries all 110 settings in one process. As long as the input values stay fixed, it calculates those distances **once**.

## When to use it

That reuse helps most when each example has many measurements and you need to try several settings. For example, a pretrained image model can give you a row of numbers for each photo. You can tune an SVM on those rows from the command line or C++ and use LIBSVM for prediction without Python.

| Your goal | Where to start |
| --- | --- |
| Train on a small dataset or use known settings | [LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvm/) on the CPU avoids GPU startup. |
| Run training and prediction on the GPU | [cuML](https://docs.nvidia.com/cuml/latest/api/generated/cuml.svm.SVC/) for Python or [ThunderSVM](https://github.com/Xtra-Computing/thundersvm) for LIBSVM-style commands. |
| Fit more rows into limited memory | Try a [linear model or an approximate kernel](https://scikit-learn.org/stable/modules/kernel_approximation.html). Doubling the rows in v2 quadruples the [space for comparisons](docs/training.md#capacity-and-errors). |

If you’re [choosing a classifier](docs/training.md#choosing-a-classifier), compare accuracy on your own data. Our benchmarks cover SVMs only.

## How training works

Two photos can stay the same distance apart while the model changes how similar it considers them. The radial basis function (RBF) kernel turns distances into similarity scores. The trainer tries different values for two settings.

- `gamma` controls how quickly similarity falls with distance.
- `C` controls how strongly the model penalizes training errors.

The GPU calculates similarities for each `gamma`. LIBSVM 3.37 on the CPU reuses them for every `C`. The [default search](docs/training.md#how-the-search-works) tests nine pairs on five groups of rows, then trains the winner on all training rows. With automatic scaling, each split gets its own scale and distances.

![The CPU reads the data while CUDA starts. The GPU computes distances and similarities. The CPU compares settings and saves the final model.](docs/figures/workflow.svg)

## Train and predict

The included example uses just 12 rows, so you can follow the whole search and check the saved model. Use 64-bit Windows or Linux with CUDA 13.5.1 or 12.9. After setup, run these commands from the project or package root with an unused model name. On Windows use PowerShell 7.4 or newer.

```sh
cuda-libsvm --version
cuda-libsvm train examples/train.svm --scale minmax --folds 5 --seed 42 --output toy.model
svm-scale -r toy.model.range examples/test.svm > scaled.svm
svm-predict scaled.svm toy.model predictions.txt
```

Expect `correct=8/12` during tuning and two labels in `predictions.txt`, first `1` then `-1`. Keep `toy.model.range` with the model to [scale new examples consistently](docs/training.md#train-and-predict).

## Where CUDA helps

Like the video shots in our first study, each example in [Gisette](https://archive.ics.uci.edu/dataset/170/gisette) has thousands of measurements. The task is to tell handwritten **4s from 9s** using 5,000 features per digit.

How long does it take to go from a file of training examples to a saved model? We gave each tool the same nine settings and five validation splits. We ran one job at a time on eight Intel Core i9-14900K cores and used a single RTX A6000 for GPU work.

| SVM workflow | Runs per workload | 4,000 prepared rows | 6,000 rows with automatic scaling |
| --- | ---: | ---: | ---: |
| LIBSVM 3.37, direct RBF | 1 | 132.812 s | 616.795 s |
| Optimized CPU with reuse | 12 | 1.493 s | 13.603 s |
| CUDA-LIBSVM v2, CUDA 13.5.1 | 12 | **1.114 s** | **8.397 s** |
| NVIDIA cuML 25.10 | 3 | 18.247 s | 27.680 s |
| ThunderSVM | 3 | 27.138 s | 38.693 s |

**All five methods made the same predictions** on the 1,000 unseen digits within each workload. They got 977 right in the first test and 981 in the second. Both the training size and scaling changed.

Much of the time saving comes from reusing distances, even on a CPU. To measure what the GPU adds, we compared the two versions that use the same reuse strategy and LIBSVM solver. CUDA finished first in all 12 trials on each workload. The median paired speedup was **1.34×** on prepared data and **1.62×** with automatic scaling.

Times are medians, except for the single direct LIBSVM run. The cuML and ThunderSVM scripts train a fresh model for each setting and split. Their solvers, precision and file formats differ. See the [five-way results and raw timings](benchmarks/results/five-way/README.md) for what each run includes.

GPU startup still matters for small datasets. In an [earlier size study](docs/figures.md#2-runtime-by-training-size), the CPU finished first on 1,000 prepared rows.

![The CPU leads at 1,000 prepared rows and CUDA at the three larger sizes.](docs/figures/runtime.svg)

## Research and history

Please cite [A. Athanasopoulos, A. Dimou, V. Mezaris and I. Kompatsiaris, *GPU Acceleration for Support Vector Machines*](https://repository.tudelft.nl/record/uuid:6716875f-5b40-4e7b-9f9d-24a85c02ee3b), WIAMIS 2011, Delft, and identify the software version used.

Original v2 code and documentation use the [BSD 3-Clause License](LICENSE). The [v1.2 source](https://github.com/tpapaz/CUDA-LIBSVM/tree/e567d31391d51742e1d6fe6cadffa4f9557bd518) preserves the original instructions, acknowledgements and disclaimer.

[Citation metadata](CITATION.cff) · [Changelog](CHANGELOG.md) · [Software and data notices](NOTICE.md) · [Release guide](docs/release.md)
