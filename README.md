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

For a larger test, we chose a public dataset with thousands of measurements per example, much like the original video shots. On [Gisette](https://archive.ics.uci.edu/dataset/170/gisette), the task is to tell handwritten **4s from 9s** using 5,000 measurements per digit.

How much time does CUDA save once the CPU also reuses distances? We timed both versions from reading the file to saving the model. They ran the same LIBSVM solver on eight Intel Core i9-14900K cores. The CUDA 13.5.1 build also used an RTX A6000.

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
