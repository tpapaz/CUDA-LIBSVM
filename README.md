# CUDA-LIBSVM v2

CUDA-LIBSVM tunes and trains a support vector machine (SVM) in one command. Give it labelled rows of numbers. It uses an NVIDIA GPU to compare the rows and saves a standard [LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvm/) model that can predict labels on a CPU-only machine.

**Release candidate 2.0.0-rc.1** · [Downloads](https://github.com/tpapaz/CUDA-LIBSVM/releases) · [Package guide](docs/package.md) · [Build from source](docs/training.md#build-and-install) · [C++ example](examples/train.cpp) · [Figures](docs/figures.md)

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

The included example uses 12 rows, so you can follow the whole search and check the saved model. Choose the [Windows or Linux package](https://github.com/tpapaz/CUDA-LIBSVM/releases) for CUDA 13.5.1 or 12.9. Follow the [setup instructions](docs/package.md#requirements), then run these commands from the project or package root with an unused model name. On Windows use PowerShell 7.4 or newer.

```sh
cuda-libsvm --version
cuda-libsvm train examples/train.svm --scale minmax --folds 5 --seed 42 --output toy.model
svm-scale -r toy.model.range examples/test.svm > scaled.svm
svm-predict scaled.svm toy.model predictions.txt
```

Expect `correct=8/12` during tuning and two labels in `predictions.txt`, first `1` then `-1`. Keep `toy.model.range` with the model. Use the bundled `svm-scale` to [preserve precision](docs/training.md#train-and-predict) when you scale new examples. Rounding can change the label of a point close to the decision boundary.

Testing the release candidate? [Report a problem](https://github.com/tpapaz/CUDA-LIBSVM/issues/new) with your OS, GPU model, `cuda-libsvm --version` output and a small example we can reproduce. Remove private data and local paths before posting.

## Where CUDA helps

Our original video study asked how training time changed as we added more shots. We repeated that comparison on [Gisette](https://archive.ics.uci.edu/dataset/170/gisette), a public dataset of handwritten **4s and 9s**. Each digit has 5,000 features. We timed everything from reading the training file to saving the winning model.

We used one RTX A6000 and up to eight Intel Core i9-14900K cores. Each method tried the same nine settings on the same five validation splits. **Prepared** means we divided all values by 1,000. **Automatic scaling** means each split learned its own scale from its training rows.

### How much time does v2 save?

On 6,000 prepared rows, direct LIBSVM took **267.23 seconds** and CUDA-LIBSVM v2 took **2.07 seconds**. With automatic scaling the same rows took **611.04 seconds** and **8.29 seconds** respectively. These are medians of three fresh runs. The tenfold steps on the time axis keep both curves visible.

![CUDA-LIBSVM v2 finished ahead of direct LIBSVM at all eight measured sizes from 500 to 6,000 rows, with and without automatic scaling.](docs/figures/overall.svg)

### How much does the GPU add?

Much of that improvement comes from reusing calculations. To measure what the GPU adds, we gave an optimized CPU version the same reuse strategy and LIBSVM solver. At 6,000 rows, that brought the CPU times down to **2.89 seconds** and **13.59 seconds**.

![With reuse on both sides, the first measured CUDA lead came at 1,500 prepared rows and 1,000 automatically scaled rows.](docs/figures/runtime.svg)

On small jobs, starting CUDA can take longer than the work it saves. The first tested size where CUDA beat the optimized CPU was **1,500 prepared rows** or **1,000 rows with automatic scaling**. The crossover depends on the hardware and data. See the [scaling study](benchmarks/results/scaling/README.md#measurements) for all 144 timings.

At every size and in both modes, all three methods agreed on all 1,000 test labels. The CUDA and direct LIBSVM models matched byte for byte. One optimized CPU model had [slightly different coefficients](benchmarks/results/scaling/README.md#prediction-checks).

### How does v2 compare with other SVM tools?

In a [separate five-way test](benchmarks/results/five-way/README.md), we used 4,000 prepared rows and 6,000 automatically scaled rows. CUDA finished ahead of the optimized CPU in all 12 pairs on each workload. The median paired speedups were **1.34×** and **1.62×** respectively.

![Time to a saved model on 4,000 prepared and 6,000 automatically scaled rows. CUDA-LIBSVM took 1.114 and 8.397 seconds, compared with 1.493 and 13.603 seconds for the optimized CPU.](docs/figures/comparison.svg)

**All five methods made the same predictions** on the 1,000 unseen digits within each workload. They got 977 right in the first test and 981 in the second. Both training size and scaling changed.

The cuML and ThunderSVM scripts fit a fresh model for each setting and split. Their solvers, precision and export formats differ. The [timing table and protocol](benchmarks/results/five-way/README.md#time-to-a-saved-model) describe what each measurement includes.

## Research and history

Please cite [A. Athanasopoulos, A. Dimou, V. Mezaris and I. Kompatsiaris, *GPU Acceleration for Support Vector Machines*](https://repository.tudelft.nl/record/uuid:6716875f-5b40-4e7b-9f9d-24a85c02ee3b), WIAMIS 2011, Delft, and identify the software version used.

Original v2 code and documentation use the [BSD 3-Clause License](LICENSE). The [v1.2 source](https://github.com/tpapaz/CUDA-LIBSVM/tree/e567d31391d51742e1d6fe6cadffa4f9557bd518) preserves the original code, instructions and disclaimer.

[Citation metadata](CITATION.cff) · [Changelog](CHANGELOG.md) · [Software and data notices](NOTICE.md) · [Release guide](docs/release.md)

### Acknowledgements

From the [original CUDA-LIBSVM project](https://github.com/tpapaz/CUDA-LIBSVM/blob/e567d31391d51742e1d6fe6cadffa4f9557bd518/README.md#acknowledgements)

> This work was supported by the EU FP7 projects GLOCAL (FP7-248984) and WeKnowIt (FP7-215453)
