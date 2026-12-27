# CUDA-LIBSVM v2 in six figures

In the [original video experiments](../README.md#why-we-rebuilt-it), a row of numbers described a video shot. Here it describes a handwritten 4 or 9. We used the public [Gisette dataset](https://archive.ics.uci.edu/dataset/170/gisette) so you can repeat the comparison with the same 5,000 measurements per digit.

These figures separate two questions. How much work can we avoid by reusing distances? Once both versions do that, how much faster is the GPU? We also checked that the saved models agreed on digits they had never seen. All tests used one RTX A6000 and eight Intel Core i9-14900K cores.

The plots compare two ways to prepare the numbers. **Prepared** means we divided every value by 1,000. **Automatic** means the program learned a scale for each feature using only the training rows in each fold. Every search tested nine settings on five saved folds.

The reuse, settings and accuracy figures use the [current five-way comparison](../benchmarks/results/five-way/README.md). The size and memory figures come from [earlier measurements](../benchmarks/results/release/README.md) before the numerical fixes.

[Reproduce the figures](#reproduction) · [Test protocol](../benchmarks/phase-05.md) · [CUDA 12.9 and 13.5.1 results](../benchmarks/results/release/README.md)

## 1. Training workflow

![Input reading overlaps CUDA startup. The GPU computes squared distances and RBF kernels. The CPU compares costs, refits the winner and saves a standard LIBSVM model.](figures/workflow.svg)

**The same distances can serve many models.** With prepared inputs the GPU computes them once. Automatic scaling changes the numbers between folds, so the GPU computes five distance tables in sequence and one more for the final model. Only the final scale goes with the model for prediction.

[Walk through the search](training.md#how-the-search-works) · [Editable vector diagram](figures/workflow.svg)

## 2. Runtime by training size

![The CPU wins on 1,000 prepared rows. CUDA wins at 2,000, 4,000 and 6,000 prepared rows and at all four sizes with fold-specific scaling.](figures/runtime.svg)

**GPU startup can outweigh the time saved on small jobs.** With 1,000 prepared rows, the CPU finished in 218 ms and CUDA in 231 ms. At 2,000 rows, CUDA finished in 408 ms and the CPU in 510 ms. Where that changes depends on the hardware and data.

Each point is the median time from opening the input to saving the model, including startup and data transfers. The vertical lines span three fresh runs. Check the time scale on each panel. This [size study](../benchmarks/results/release/curve.csv) is separate from the 12-pair release test. All 48 processes also ran a second job. Scores, validation labels and exported files agreed within each workload across all 96 jobs. The plot uses the first jobs only.

## 3. Reuse and CUDA

![Rebuilding each candidate, reusing on CPU and reusing with CUDA took 7.37, 1.49 and 1.11 seconds on prepared data, and 78.70, 13.60 and 8.40 seconds on automatically scaled data.](figures/reuse.svg)

**Reusing comparisons saves time even on a CPU.** The first bar shows a CPU run that rebuilt the tables for every pair of settings. Reuse cut the number of distance calculations from nine to one on prepared data and from 45 to five with scaling. Each search still trained 45 classifiers.

All three bars come from the [same study](../benchmarks/results/five-way/timings.csv). The CPU rebuild test ran once and could train fewer models at the same time. To see the extra benefit of CUDA, compare the last two bars. Both used the same reuse strategy and CPU thread limit. They show medians and ranges from 12 fresh runs each.

## 4. Search grid

![The highest validation scores occur at cost 8 and gamma 2 to the power −11, with 96.88 percent correct on prepared data and 97.55 percent with scaling.](figures/grid.svg)

**Each square represents one choice of `C` and `gamma`.** The percentage counts how many training rows the model classified correctly when each row took its turn in a validation fold. The outlined winner was `C = 8` and `gamma = 2⁻¹¹` in both searches. The [direct LIBSVM scores](../benchmarks/results/phase-05/scores.csv) matched both CUDA builds for every setting. The 1,000 test rows played no part in this choice.

## 5. Peak memory

![CUDA 13.5.1 used up to 1,048 MiB of host RAM and 556 MiB of GPU memory on 4,000 prepared rows, rising to 1,756 and 786 MiB on 6,000 automatically scaled rows.](figures/memory.svg)

**Check both system RAM and GPU memory.** The GPU holds distances while the CPU holds similarity scores. Doubling the number of rows quadruples the space for each table.

Bars show the largest peak across 12 processes per version, with two jobs per process. Lines span the smallest to largest peaks. We [sampled memory](../benchmarks/results/release/timings.csv) every 25 ms, including CUDA startup. Brief peaks can be missed, so allow [extra space](training.md#capacity-and-errors).

## 6. Held-out accuracy

![LIBSVM, optimized CPU, CUDA-LIBSVM, ThunderSVM and cuML all scored 977 of 1,000 on prepared data and 981 of 1,000 with scaling.](figures/accuracy.svg)

**All five methods made the same mistakes** on the 1,000 unseen digits within each workload. They missed 23 after training on 4,000 prepared rows and 19 after training on 6,000 automatically scaled rows. Both the training size and scaling changed, so the four extra correct predictions cannot be attributed to scaling alone.

The lines show uncertainty in each accuracy estimate (approximate 95% Wilson intervals, assuming independent rows). Testing repeatedly on the same digits adds no new evidence about accuracy. The [five-way rerun](../benchmarks/results/five-way/README.md#did-the-models-agree) checks that the saved CUDA model agrees with predictions made before saving.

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
