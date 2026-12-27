# Phase 3 · CPU and CUDA crossover on Gisette

26 December 2026 · [Reproduction steps](../../README.md#reproduce-the-archived-pilots) · [Paired results](summary.csv) · [Timings and hashes](timings.csv) · [Candidate scores](scores.csv) · [Held-out accuracy](accuracy.csv)

**With CUDA 11.7**, a fresh process on prepared data favored CPU at 2,000 and 4,000 rows and CUDA at 6,000. The crossover lies between the last two measurements. With fold-specific scaling, CUDA led at every tested size, though only by about 3% at 2,000 rows. The warm repeat favored CUDA in all 18 pairs. See the [updated size study](../../../docs/figures.md#2-runtime-by-training-size) for CUDA 13.5.1.

![Median CPU time divided by CUDA time for three training sizes and both scaling modes](crossover.png)

## Time to a saved model

Times are medians in seconds for three runs per backend. Speedup is the median of three paired CPU/CUDA ratios. Values above 1 favor CUDA.

| Input | Rows | First CPU | First CUDA | Speedup | Warm CPU | Warm CUDA | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prepared | 2,000 | 0.491 | 1.021 | 0.48× | 0.478 | 0.353 | 1.35× |
| Prepared | 4,000 | 1.462 | 1.708 | 0.86× | 1.416 | 1.033 | 1.37× |
| Prepared | 6,000 | 2.869 | 2.685 | 1.07× | 2.831 | 1.991 | 1.41× |
| Automatic | 2,000 | 2.231 | 2.168 | 1.03× | 2.161 | 1.507 | 1.44× |
| Automatic | 4,000 | 6.538 | 4.806 | 1.36× | 6.481 | 4.148 | 1.56× |
| Automatic | 6,000 | 13.331 | 8.718 | 1.53× | 13.222 | 7.984 | 1.65× |

Median CUDA backend initialization across the 18 processes fell from 654 ms to 0.88 ms on the second pass. This explains much of the first-run penalty. A warm process also benefits from CPU runtime state and file caching. Separate command-line launches pay startup each time.

Of the two primary workloads, only automatic scaling at 6,000 rows exceeded the 1.20× target from a fresh process. Prepared data at 4,000 rows fell short in all three pairs. The [release evaluation](../../results/release/README.md) used 12 paired trials per workload and required at least 11 CUDA wins.

## Correctness

All 72 fits of the final model selected C = 8 and gamma = 2⁻¹¹. The 3,240 cross-validation fits produced 2,592,000 out-of-fold predictions. All labels, scores, model bytes and applicable range files matched within each workload. The two primary workloads reproduced the earlier 16-thread model, range and prediction hashes. The upstream tools scored each unique export on the same 1,000 labelled validation rows.

| Rows | Prepared CV | Automatic CV | Prepared held out | Automatic held out |
| ---: | ---: | ---: | ---: | ---: |
| 2,000 | 1,924 | 1,940 | 970 | 972 |
| 4,000 | 3,875 | 3,884 | 977 | 978 |
| 6,000 | 5,838 | 5,853 | 977 | 981 |

## Study design

- CPU and CUDA now default to the precomputed final fit selected in the [refit comparison](../refits/README.md). Both use the same LIBSVM solver and export ordinary RBF models. Prepared data reuses one set of distances across all five folds. Automatic mode fits a range and computes distances separately for each fold, plus a fresh range and kernel for final training.
- Gisette has 5,000 features. Both modes use identical training rows and folds at each size. The stratified 2,000-row subset is contained in the 4,000-row subset, which is contained in the full 6,000-row training set. Seed 42 and original row IDs preserve each row's fold when expanding. Prepared data uses a fixed division by 1,000. Automatic mode starts from raw features.
- Each round rotates the starting size and alternates backend order. Each process runs twice, first from a fresh process and then in the same process with an initialized runtime. The second pass reads the files again and rebuilds all buffers, distances, kernels and models. Neither timing includes process launch or prediction. Both include input parsing through model and range writing. Cold and warm refer to the process, with no system cache flush.
- The 1,000 labelled validation rows are scored separately after timing. This avoids placing prediction work between the first and second passes. The earlier refit comparison loaded those rows with the training input and used a different thread budget, so absolute times are specific to each study.
- Shared Ubuntu 22.04 host, i9-14900K and RTX A6000, CUDA 11.7, GCC 11.4, OpenBLAS 0.3.20, Release build and unmodified LIBSVM 3.37. Both paths use eight threads on eight physical performance cores with passive OpenMP waiting. Each gamma runs up to eight independent fits on prepared inputs or three on each automatically scaled fold.
- Preliminary 16-thread runs were interrupted by resource limits and excluded. All reported pairs were rerun with the same eight-thread cap on both backends.
