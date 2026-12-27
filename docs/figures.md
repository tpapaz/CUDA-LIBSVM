# CUDA-LIBSVM v2 in figures

In the [original video experiments](../README.md#what-changed-from-v12-to-v2), a row of numbers described a video shot. Here it describes a handwritten 4 or 9. We used the public [Gisette dataset](https://archive.ics.uci.edu/dataset/170/gisette) so you can repeat the comparison with the same 5,000 measurements per digit.

These figures separate two questions. How much work can we avoid by reusing distances? Once both versions do that, how much faster is the GPU? We also checked that the saved models agreed on digits they had never seen. All tests used one RTX A6000 and eight Intel Core i9-14900K cores.

The plots compare two ways to prepare the numbers. **Prepared** means we divided every value by 1,000. **Automatic** means the program learned a scale for each feature using only the training rows in each fold. Every search tested nine settings on five saved folds.

The [scaling study](../benchmarks/results/scaling/README.md) varies the number of training rows. The [five-way study](../benchmarks/results/five-way/README.md) compares more tools at two fixed workloads. Both use the trainer with the numerical fixes. Only the memory plot uses the [earlier toolkit comparison](../benchmarks/results/release/README.md).

[Reproduce the figures](#reproduction) · [Test protocol](../benchmarks/five-way-protocol.md) · [CUDA 12.9 and 13.5.1 results](../benchmarks/results/release/README.md)

## 1. Training workflow

![Input reading overlaps CUDA startup. The GPU computes squared distances and RBF kernels. The CPU compares costs, refits the winner and saves a standard LIBSVM model.](figures/workflow.svg)

**The same distances can serve many models.** With prepared inputs the GPU computes them once. Automatic scaling changes the numbers between folds, so the GPU computes five distance tables in sequence and one more for the final model. Only the final scale goes with the model for prediction.

[Walk through the search](training.md#how-the-search-works) · [Editable vector diagram](figures/workflow.svg)

## 2. Runtime by training size

![From 500 to 6,000 rows, v2 beat direct LIBSVM at every measured size. At 6,000 rows the median dropped from 267.23 to 2.07 seconds with prepared features and from 611.04 to 8.29 seconds with automatic scaling.](figures/overall.svg)

**The first comparison measures the entire workflow.** Direct LIBSVM computes the kernel as each model trains. V2 reuses distances and kernels across settings and uses CUDA to compute them. Each step up the vertical axis multiplies elapsed time by ten.

Each point shows the median of three fresh processes. Whiskers span the fastest to slowest run and can be smaller than the marker. The timer includes input, GPU startup and transfers where applicable, the search, final training and model export. [All 144 measurements](../benchmarks/results/scaling/timings.csv)

## 3. What CUDA adds

![The optimized CPU finished first at 500 and 1,000 prepared rows and 500 automatically scaled rows. CUDA led at every larger size tested in each mode.](figures/runtime.svg)

**The second comparison keeps reuse and the solver fixed.** It uses the same CUDA measurements as the first plot and compares them with the optimized CPU. Both panels now start at zero and show seconds on a linear scale. The right panel covers a longer time span because each fold needs its own scale and distances.

With 1,000 prepared rows the CPU took 230 ms and CUDA took 247 ms. At 1,500 rows the order reversed, with 356 ms for the CPU and 343 ms for CUDA. With automatic scaling the first measured CUDA lead came at 1,000 rows. The labels mark the first observed lead on this hardware. The exact crossover can lie between measurements.

The [scaling protocol](../benchmarks/results/scaling/README.md#protocol) explains the CPU budget and run order. The [prediction checks](../benchmarks/results/scaling/README.md#prediction-checks) use exported models and a separate test set.

## 4. Reuse and CUDA

![Rebuilding each candidate, reusing on CPU and reusing with CUDA took 7.37, 1.49 and 1.11 seconds on prepared data, and 78.70, 13.60 and 8.40 seconds on automatically scaled data.](figures/reuse.svg)

**Reusing comparisons saves time even on a CPU.** The first bar shows a CPU run that rebuilt the tables for every pair of settings. Reuse cut the number of distance calculations from nine to one on prepared data and from 45 to five with scaling. Each search still trained 45 classifiers.

All three bars come from the [same study](../benchmarks/results/five-way/timings.csv). The CPU rebuild test ran once and could train fewer models at the same time. To see the extra benefit of CUDA, compare the last two bars. Both used the same reuse strategy and CPU thread limit. They show medians and ranges from 12 fresh runs each.

## 5. Five SVM workflows

![CUDA-LIBSVM and the optimized CPU finished ahead of cuML, ThunderSVM and direct LIBSVM in both tested workflows.](figures/comparison.svg)

In this [separate comparison](../benchmarks/results/five-way/README.md#time-to-a-saved-model), each method tests the same settings on the same splits. The horizontal axis uses tenfold steps. The number beside each method is the run count per workload. The printed time is the median where the method ran more than once.

The cuML and ThunderSVM scripts fit a separate model for each setting and fold. Their precision, solvers and output formats differ. The [paired CPU and CUDA trials](../benchmarks/results/five-way/README.md#paired-trials) isolate the effect of using the GPU with the same reuse strategy.

## 6. Search grid

![The highest validation scores occur at cost 8 and gamma 2 to the power −11, with 96.88 percent correct on prepared data and 97.55 percent with scaling.](figures/grid.svg)

**Each square represents one choice of `C` and `gamma`.** The percentage counts how many training rows the model classified correctly when each row took its turn in a validation fold. The outlined winner was `C = 8` and `gamma = 2⁻¹¹` in both searches. The [direct LIBSVM scores](../benchmarks/archive/phase-05/scores.csv) matched both CUDA builds for every setting. The 1,000 test rows played no part in this choice.

## 7. Peak memory

![CUDA 13.5.1 used up to 1,048 MiB of host RAM and 556 MiB of GPU memory on 4,000 prepared rows, rising to 1,756 and 786 MiB on 6,000 automatically scaled rows.](figures/memory.svg)

**Check both system RAM and GPU memory.** The GPU holds distances while the CPU holds similarity scores. Doubling the number of rows quadruples the space for each table.

Bars show the largest peak across 12 processes per version, with two jobs per process. Lines span the smallest to largest peaks. We [sampled memory](../benchmarks/results/release/timings.csv) every 25 ms, including CUDA startup. Brief peaks can be missed, so allow [extra space](training.md#capacity-and-errors).

## 8. Held-out accuracy

![LIBSVM, optimized CPU, CUDA-LIBSVM, ThunderSVM and cuML all scored 977 of 1,000 on prepared data and 981 of 1,000 with scaling.](figures/accuracy.svg)

**All five methods made the same mistakes** on the 1,000 unseen digits within each workload. They missed 23 after training on 4,000 prepared rows and 19 after training on 6,000 automatically scaled rows. Both the training size and scaling changed, so the four extra correct predictions cannot be attributed to scaling alone.

The lines show uncertainty in each accuracy estimate (approximate 95% Wilson intervals, assuming independent rows). Testing repeatedly on the same digits adds no new evidence about accuracy. The [five-way rerun](../benchmarks/results/five-way/README.md#did-the-models-agree) checks that the saved CUDA model agrees with predictions made before saving.

[Prepared predictions](../benchmarks/archive/phase-05/prepared-held.csv) · [Scaled predictions](../benchmarks/archive/phase-05/automatic-held.csv)

## Reproduction

Run these commands in a Python 3.10 virtual environment from the source root. The [plotting code](../benchmarks/figures.py) reads the recorded CSV files offline. It needs no GPU, benchmark dependencies or raw training data once NumPy and Matplotlib are installed.

```sh
python -m pip install matplotlib==3.10.8 numpy==2.2.6
python benchmarks/study.py gallery --output build/figures
```

The output contains eight editable SVGs, eight vector PDFs for print and eight PNG previews at 180 dpi. The repository keeps only the SVGs for this gallery. Review each format after changing data or labels. Use the same Python, fonts and plotting versions for byte comparisons. To refresh the embedded figures after review, run the following from the source root.

```sh
python -c "from pathlib import Path; import shutil; [shutil.copyfile(p, Path('docs/figures') / p.name) for p in Path('build/figures').glob('*.svg')]"
```

### Measure the size curve again

Follow the [three-method scaling protocol](../benchmarks/results/scaling/README.md#reproduction). For the other inputs, see the [five-way protocol](../benchmarks/five-way-protocol.md#reproduce-the-linux-measurements) and [toolkit study](../benchmarks/results/release/README.md#reproduction). Keep private run directories separate from the recorded CSV files.
