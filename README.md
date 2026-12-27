# CUDA-LIBSVM v2

With CUDA-LIBSVM, you can **use labelled examples to classify new data**. Supply one row of measurements per example. A single command tests different settings for a support vector machine (SVM), trains it with the best settings and saves a standard [LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvm/) model.

**Release candidate 2.0.0-rc.1** · [Downloads](https://github.com/tpapaz/CUDA-LIBSVM/releases) · [Package guide](docs/package.md) · [Build from source](docs/training.md#build-and-install) · [C++ example](examples/train.cpp) · [Figures](docs/figures.md)

## What you can do

- **Classify images or video clips.** Use the features you’ve already extracted with a pretrained model. You can try new categories or correct labels without retraining the network.
- **Spot potential faults in sensor data.** Train on readings you’ve labelled as normal or faulty, then flag new readings for review.
- **Compare SVM settings faster.** When you try multiple settings, CUDA-LIBSVM reuses the comparisons your NVIDIA GPU has already made between rows.
- **Run predictions on a CPU.** Train on Windows or Linux, then use the saved model in your existing LIBSVM application without CUDA or Python.

[Try the commands with sample data](#train-and-predict) · [See the benchmark results](#where-cuda-helps)

## Why we rebuilt it

In our [2011 study](https://repository.tudelft.nl/record/uuid:6716875f-5b40-4e7b-9f9d-24a85c02ee3b), we trained 20 classifiers to search 50 hours of video. Each shot had up to 6,000 measurements. Comparing thousands of shots took time.

NVIDIA had introduced [CUDA](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/introduction.html) just a few years earlier, in 2006. It let us use a graphics card with 512 MB of memory to compare many shots at once.

In 2013, [CUDA-LIBSVM v1.2](https://github.com/tpapaz/CUDA-LIBSVM/commit/091f78ae81d3ea6e5a955dd5cd4403effa130223) brought that approach to LIBSVM 3.17 and CUDA 5.5. You could keep using the familiar LIBSVM options for RBF classification. For each pair of settings, the GPU helped build a table of similarities between examples. LIBSVM reused that table across the five rounds of cross-validation and trained the classifiers on the CPU.

The [v1.2 tuning script](https://github.com/tpapaz/CUDA-LIBSVM/blob/e567d31391d51742e1d6fe6cadffa4f9557bd518/binaries/linux/tools/grid.py) still launched 110 separate runs by default. Each run recalculated distances between the same examples.

Today, libraries such as [cuML](https://docs.nvidia.com/cuml/latest/api/generated/cuml.svm.SVC/) can train SVMs directly on the GPU. Revisiting our code raised a different question. **How much work could we reuse across settings?**

With `--preset original`, v2 tests the same 110 pairs in one process. If your input values stay fixed, it calculates the distances **once for the entire search**.

## When to use it

You’ll benefit most when you need to **try several settings on thousands of labelled examples**, each with many measurements.

In our [handwritten digit benchmark](#where-cuda-helps), tuning and saving a model on 6,000 automatically scaled examples took about **10 minutes** with direct LIBSVM, **14 seconds** with an optimized CPU version that also reused comparisons and **8 seconds** with CUDA-LIBSVM. All three predicted the same labels for 1,000 test examples.

| Your goal | Where to start |
| --- | --- |
| Tune an SVM with a [radial basis function (RBF) kernel](#how-training-works) | Use the [CUDA-LIBSVM command](#train-and-predict) or [C++ library](docs/training.md#c-usage). |
| Train on a small dataset or use known settings | [LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvm/) on the CPU avoids GPU startup. |
| Run training and prediction on the GPU | [cuML](https://docs.nvidia.com/cuml/latest/api/generated/cuml.svm.SVC/) for Python or [ThunderSVM](https://github.com/Xtra-Computing/thundersvm) for LIBSVM-style commands. |
| Fit more rows into limited memory | Try a [linear model or an approximate kernel](https://scikit-learn.org/stable/modules/kernel_approximation.html). Doubling the rows in v2 quadruples the [space for comparisons](docs/training.md#capacity-and-errors). |

If you’re [choosing a classifier](docs/training.md#choosing-a-classifier), compare accuracy on your own data. Our benchmarks cover SVMs only.

## How training works

The RBF kernel turns the distance between two rows of measurements into a similarity score. You can tune two settings.

- `gamma` controls how quickly similarity falls with distance.
- `C` controls how strongly the model penalizes training errors.

The GPU calculates similarities for each `gamma`. LIBSVM 3.37 on the CPU reuses them for every `C`. The [default search](docs/training.md#how-the-search-works) tests nine pairs on five groups of rows, then trains the winner on all training rows. With automatic scaling, each split gets its own scale and distances.

![The CPU reads the data while CUDA starts. The GPU computes distances and similarities. The CPU compares settings and saves the final model.](docs/figures/workflow.svg)

## Train and predict

You can try the whole workflow with [12 labelled rows](examples/train.svm). For example, in `1 1:5 2:1` the first `1` is the label. The two measurements are `5` and `1`.

Choose the [Windows or Linux package](https://github.com/tpapaz/CUDA-LIBSVM/releases) for CUDA 13.5.1 or 12.9. Follow the [setup instructions](docs/package.md#requirements), then run these commands from the project or package root with an unused model name. On Windows use PowerShell 7.4 or newer.

```sh
cuda-libsvm --version
cuda-libsvm train examples/train.svm --scale minmax --folds 5 --seed 42 --output toy.model
svm-scale -r toy.model.range examples/test.svm > scaled.svm
svm-predict scaled.svm toy.model predictions.txt
```

Expect `correct=8/12` during tuning and two labels in `predictions.txt`, first `1` then `-1`. Keep `toy.model.range` with the model. Use the bundled `svm-scale` to [preserve precision](docs/training.md#train-and-predict) when you scale new examples. Rounding can change the label of a point close to the decision boundary.

For new examples, keep the measurements in the same order. If the labels are unknown, use `0` as a placeholder and run `svm-predict -q`. This hides the accuracy report, which only makes sense with real labels.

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
