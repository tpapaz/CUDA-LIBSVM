# Phase 5 · Five implementations on Gisette

26 December 2026 · [Protocol and reproduction](../../five-way-protocol.md) · [Run manifest](manifest.json) · [Inputs](inputs.csv) · [Excluded attempts](attempts.csv)

This is the original CUDA 11.7 study. See the [five-way rerun with CUDA 13.5.1](../../results/five-way/README.md) for the current distance calculation and model export.

**Initial decision with CUDA 11.7 — hold the release.** With automatic scaling on 6,000 training rows, CUDA shortened training by 4.60 seconds at the median and won every pair. On 4,000 prepared rows the optimized CPU finished first every time. Both workloads must pass. See the [subsequent release benchmarks](../../results/release/README.md) for CUDA 12.9 and 13.5.1.

![All twelve paired speedups fall below one for prepared data and exceed 1.5 for automatic scaling](paired.png)

## Paired release test

The target for each workload was a median CPU/CUDA ratio of at least 1.20× and 11 or more CUDA wins out of 12. The ratio is calculated for each pair before taking the median. The inner interval omits the smallest and largest ratio. Times cover training file read through final model and scaler write in a fresh process.

| Workload | CPU median | CUDA median | Median ratio | Inner interval | Full range | CUDA wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 prepared | 1.464 s | 1.716 s | 0.855× | 0.843–0.867× | 0.839–0.934× | 0/12 |
| 6,000 automatic | 13.394 s | 8.794 s | 1.525× | 1.518–1.530× | 1.517–1.532× | 12/12 |

[All 24 pairs](pairs.csv) · [Threshold results](release.csv) · [Per-run stages and export hashes](timings.csv)

**Where the time went.** On prepared features, CUDA reduced the median distance stage from 0.671 to 0.312 seconds. Backend initialization rose from 0.027 to 0.657 seconds. Upload and download added about 0.045 seconds. With automatic scaling, the five distance calculations together fell from 7.562 to 3.314 seconds. The final full-data kernel took 0.733 seconds on CUDA versus 1.657 seconds on CPU. The two workloads differ in size and preprocessing. See the [earlier matched-size comparison](../crossover/README.md) to separate those effects.

## Five-way comparison

Measured on one RTX A6000 and an i9-14900K with an eight-core budget. Time is the median in seconds. Memory is the highest sampled process RAM and GPU memory in MiB across trials. Each workload used the same saved folds and nine candidates for every method.

| Implementation | Trials per workload | Prepared time | RAM / GPU | Automatic time | RAM / GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| LIBSVM 3.37, direct RBF | 1 | 134.840 | 467 / 0 | 613.630 | 1,148 / 0 |
| Optimized CPU | 12 | **1.464** | 784 / 0 | 13.394 | 1,426 / 0 |
| CUDA-LIBSVM v2 | 12 | 1.716 | 2,171 / 884 | **8.794** | 2,881 / 1,114 |
| ThunderSVM | 3 | 25.831 | 3,204 / 870 | 39.376 | 3,743 / 1,002 |
| cuML | 3 | 18.247 | 2,053 / 1,648 | 27.645 | 2,627 / 1,764 |

**Reuse control.** Rebuilding distances and kernels for every candidate took 7.202 seconds on prepared data and 79.515 seconds with automatic scaling. With reuse, distance counts during search fell from 9 to 1 and from 45 to 5, respectively. All searches still performed 45 fits. The control also has fewer fits available to schedule at once.

**Limits of the comparison.** Direct LIBSVM runs independent fits concurrently and refits the winner serially. The two external Python workflows train a fresh model per candidate and fold, with different loaders, solvers and export formats. ThunderSVM used its standard float kernels after the double build failed. cuML received double inputs. Both optimized paths use double distances. The external results describe these specific workflows. Only the matched CPU/CUDA pairs determine release performance. See [summary and spreads](summary.csv) and [sampling details](../../five-way-protocol.md#reading-the-csv-files).

## Prediction checks

All five implementations chose C = 8 and gamma = 2⁻¹¹ on both workloads. Every method predicted exactly the same held-out labels on the 1,000 UCI validation rows.

| Workload | Best five-fold score | Held-out correct | API vs. exported errors |
| --- | ---: | ---: | ---: |
| [Prepared](prepared-cv.csv) | 3,875 / 4,000 | [977 / 1,000](prepared-held.csv) | 0 |
| [Automatic](automatic-cv.csv) | 5,853 / 6,000 | [981 / 1,000](automatic-held.csv) | 0 |

- Direct LIBSVM, both CPU variants and CUDA agreed on every out-of-fold prediction. Within each workload, all their model files and applicable ranges were byte-identical. The public C++ refit reproduced the exports. The upstream tools and the API agreed on every held-out prediction. For automatic scaling, 16 features present in validation were absent from the learned range. Both paths mapped them to zero.
- Across the nine [candidates](scores.csv), cuML differed from direct LIBSVM on two of 36,000 predictions for prepared data and one of 54,000 for automatic scaling. ThunderSVM differed on zero and two, respectively. Each discrepancy affected a losing candidate. Repeated trials reproduced these results.
- The [small check](small-cv.csv) exposed startup overhead. CPU took 4.6 ms and CUDA took 697 ms. Every method scored 66/100 in cross-validation and [11/20 on validation](small-held.csv). ThunderSVM differed on 14 of 100 labels per candidate and two validation labels. The equal totals conceal those differences. The [separate original grid](original-grid.csv) evaluated 110 pairs on its [own folds](original-folds.csv) and selected C = 512 and gamma = 0.03125 with 85/100 correct.
