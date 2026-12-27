# CUDA-LIBSVM v2 in six figures

[Reproduce the figures](#reproduction) · [Test protocol](../benchmarks/phase-05.md) · [Dual-toolkit comparison](../benchmarks/results/release/README.md)

All measurements use [Gisette](https://archive.ics.uci.edu/dataset/170/gisette) with 5,000 features, an RTX A6000 and eight Intel Core i9-14900K cores. Each search scores nine C and gamma pairs on the same five saved folds. The prepared inputs use a fixed division by 1,000. Automatic scaling learns each feature’s minimum and maximum from the training part of each fold. The two primary workloads differ in both size and preprocessing.

## 1. Training workflow

![Input reading overlaps CUDA startup. The GPU computes squared distances and RBF kernels. The CPU compares costs, refits the winner and saves a standard LIBSVM model.](figures/workflow.svg)

Prepared inputs need one distance matrix. Automatic scaling changes the coordinates between folds, so the GPU computes five matrices in sequence and one more for the final fit. The range saved for prediction comes from the full training split. [Editable vector diagram](figures/workflow.svg) · [Training and prediction](training.md)

## 2. Runtime by training size

![The CPU wins on 1,000 prepared rows. CUDA wins at 2,000, 4,000 and 6,000 prepared rows and at all four sizes with fold-specific scaling.](figures/runtime.svg)

The points show median seconds from reading the file to saving the model, including startup, transfer and refit. Whiskers cover the full range of three fresh processes. On 1,000 prepared rows, CPU and CUDA took 218 and 231 ms respectively. At 2,000 rows they took 510 and 408 ms. The precise crossover depends on the system and data. The panels use different time scales.

This [48-run size study](../benchmarks/results/release/curve.csv) is separate from the 12-pair release test. All 96 first and repeat jobs agreed within each workload on scores, validation labels and exported files. Only the first jobs enter the plot.

## 3. Reuse and CUDA

![Rebuilding each candidate, reusing on CPU and reusing with CUDA took 7.20, 1.46 and 1.11 seconds on prepared data, and 79.52, 13.36 and 8.17 seconds on automatically scaled data.](figures/reuse.svg)

Reuse reduced distance computations during search from nine to one on prepared data and from 45 to five with scaling. Each search still fits 45 classifiers. The [CPU rebuild control](../benchmarks/results/phase-05/timings.csv) ran once and allowed fewer simultaneous fits, so the first difference also reflects scheduling. The [optimized CPU and CUDA 13.5.1 bars](../benchmarks/results/release/timings.csv) show medians and ranges of 12 fresh runs. Their difference measures the extra time saved by CUDA under the same solver budget.

## 4. Search grid

![The highest validation scores occur at cost 8 and gamma 2 to the power −11, with 96.88 percent correct on prepared data and 97.55 percent with scaling.](figures/grid.svg)

Both panels use the same color scale from 86% to 98%. The outline marks the winner. Each cell counts one prediction per training row across five fixed folds, so these percentages describe a single split. The [direct LIBSVM scores](../benchmarks/results/phase-05/scores.csv) matched both CUDA builds for every candidate. The held-out rows play no role in selection.

## 5. Peak memory

![CUDA 13.5.1 used up to 1,048 MiB of host RAM and 556 MiB of GPU memory on 4,000 prepared rows, rising to 1,756 and 786 MiB on 6,000 automatically scaled rows.](figures/memory.svg)

Each of the 12 processes per variant ran two jobs. Bars show the highest observed process peak, with a line from the smallest peak to the largest. [Host high-water marks and GPU allocations](../benchmarks/results/release/timings.csv) are sampled every 25 ms and include the CUDA context for GPU runs. Brief peaks can be missed. Allow headroom above the measured values and check [capacity](training.md#capacity-and-errors) for larger inputs.

## 6. Held-out accuracy

![LIBSVM, optimized CPU, CUDA-LIBSVM, ThunderSVM and cuML all scored 977 of 1,000 on prepared data and 981 of 1,000 with scaling.](figures/accuracy.svg)

The [five-way study](../benchmarks/results/phase-05/README.md) used the same 1,000 unseen rows for every model. The lines show approximate 95% Wilson intervals for a proportion, assuming independent rows. Repeating a fit on these rows adds no independent observations. These intervals describe sampling uncertainty for each score, not differences between models. The CUDA series originally used 11.7. The [12.9 and 13.5.1 checks](../benchmarks/results/release/README.md#correctness) reproduced the models and labels.

[Prepared predictions](../benchmarks/results/phase-05/prepared-held.csv) · [Scaled predictions](../benchmarks/results/phase-05/automatic-held.csv)

## Reproduction

Run these commands in a Python 3.10 virtual environment from the source root. The [plotting code](../benchmarks/figures.py) reads the recorded CSV files offline. It needs no GPU, benchmark dependencies or raw training data once NumPy and Matplotlib are installed.

```sh
python -m pip install matplotlib==3.10.8 numpy==2.2.6
python benchmarks/study.py gallery --output build/figures
```

The output contains six editable SVGs, six vector PDFs for print and six PNG previews at 180 dpi. The repository keeps only the SVGs for this gallery. Review each format after changing data or labels. Use the same Python, fonts and plotting versions for byte comparisons. To refresh the embedded figures after review, run the following from the source root.

```sh
python -c "from pathlib import Path; import shutil; [shutil.copyfile(p, Path('docs/figures') / p.name) for p in Path('build/figures').glob('*.svg')]"
```

### Measure the size curve again

Use a fresh private directory and the [benchmark build](../benchmarks/README.md#build) with CUDA 13.5.1. Set `ROOT` to the source root, `OUT` to the directory containing `pilot` and the upstream tools, and download the [original UCI archive](https://archive.ics.uci.edu/static/public/170/gisette.zip) as `gisette.zip`.

```sh
python3 "$ROOT/benchmarks/prepare.py" --gisette gisette.zip --crossover
python3 "$ROOT/benchmarks/measure_crossover.py" "$OUT/pilot" runs --release
python3 "$ROOT/benchmarks/crossover_report.py" "$OUT" runs --release
```

Use the same eight cores and a free GPU throughout. On shared equipment, append `--prefix` and a local resource-checking launcher to each of the last two commands. The report checks both jobs per process, the search counts, predictions, model and range consistency before writing `runs/curve.csv`. Record the hardware, versions and any deviations separately. For the other inputs, follow the [five-way protocol](../benchmarks/phase-05.md#reproduce-the-linux-measurements) and the [release study](../benchmarks/results/release/README.md#reproduction).
