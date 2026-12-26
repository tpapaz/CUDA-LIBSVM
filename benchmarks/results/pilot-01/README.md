# Phase 1–2 review · pilot-01

26 December 2026 · branch `v2` · base revision `e567d31391d51742e1d6fe6cadffa4f9557bd518` plus the uncommitted pilot sources. [Reproduction steps](../../README.md) · [Timings in seconds](timings.csv) · [Candidate scores](scores.csv) · [Reference predictions](heldout.csv)

**Pause before Phase 3.** Reuse delivered the largest observed improvement on Gisette. CUDA consistently shortened its search, but the median paired speedup was below 1.20×. The smaller problem ran faster on CPU. The release test is still outstanding.

## Search results

Each pair starts fresh processes and alternates which backend runs first. Four pairs per dataset, five saved folds, nine candidates and 45 fits per search. Search timing includes backend initialization, allocations, GPU transfers and all validation predictions. Parsing is measured separately. No final fit, model write or process teardown is in the search timer. Ratios are optimized CPU seconds divided by CUDA seconds, computed within pairs.

| Training data | CPU median | CUDA median | Median paired speedup | CUDA wins |
| --- | ---: | ---: | ---: | ---: |
| Repository sample, 2,000 × 95 | 0.081 s | 0.679 s | 0.119× | 0/4 |
| Gisette, 4,000 × 5,000 | 2.872 s | 2.444 s | 1.177× | 4/4 |

Gisette ratios ranged from 1.174× to 1.181×. Including input loading reduced the median ratio to 1.161×. The single CPU diagnostic that recomputed distances and kernels for each pair took 14.073 s, about 4.90 times the CPU median with reuse. This diagnostic uses dense precomputation throughout. Upstream LIBSVM uses its own kernel cache.

### Where Gisette time went

| Stage, median seconds | CPU | CUDA |
| --- | ---: | ---: |
| Input loading, outside search | 0.236 | 0.235 |
| Backend initialization | 0.028 | 0.644 |
| Upload | — | 0.011 |
| Distances | 1.351 | 0.307 |
| RBF generation | 0.057 | 0.004 |
| Kernel download | — | 0.034 |
| Packing LIBSVM rows | 0.031 | 0.034 |
| LIBSVM training and validation | 1.357 | 1.359 |

Stage medians exclude some shared allocations and loop overhead and need not sum to the search median. GPU operations are synchronized for profiling. The CPU solver and validation took about 56% of the CUDA search. Initialization consumed another 26%. A separate single diagnostic with `CUDA_MODULE_LOADING=LAZY` took 2.493 s including 0.672 s of initialization, with unchanged candidate scores. It is excluded from the paired results.

## Correctness

- Unmodified LIBSVM 3.37, optimized CPU and CUDA matched all nine candidate counts on the repository sample and the 200-row balanced Gisette check. The latter selected C = 8, gamma = 2⁻¹¹ and 189/200 correct.
- On 4,000 Gisette rows, CUDA and both precomputed CPU modes matched all nine candidate counts. The winner scored 3,875/4,000 (96.875%) at C = 8, gamma = 2⁻¹¹. This is a cross-validation result. Raw LIBSVM was only run on the smaller checks. Gisette's separate validation labels remain unused.
- The sample tied at 1,980/2,000 for every candidate. The tie rule selected C = 0.5 and gamma = 2⁻¹⁵. Repeated raw LIBSVM fits gave identical held-out predictions across Windows and Linux. Every prediction was −1, so 990/1,000 accuracy corresponds to 50% balanced accuracy and zero positive recall and F1. Positive precision is undefined with no predicted positives.
- `scores.csv` records one copy after checking equality across the runs for each dataset. Pair 0 in `timings.csv` identifies reference runs, the small consistency check and diagnostics.

## Environment and verification

- Linux x86-64, Ubuntu 22.04.5, kernel 6.8.0-149, i9-14900K, 125 GiB RAM, one RTX A6000 with 49,140 MiB, driver 620.70.06. Shared machine with four idle notebook kernels at the initial check. No exclusivity claim.
- GCC 11.4.0, CMake 3.31.6 Release, CUDA 11.7.64 targeting SM 86, cuBLAS 11.10.1.25, pthread OpenBLAS 0.3.20, Python 3.10.12. Affinity 0,2,4,6, nice +12, four OpenBLAS and OpenMP threads, passive OpenMP waiting. One pilot process at a time with a separate activity monitor. Increasing the CPU thread budget could change this result.
- Linux Release CPU and CUDA CTest passed. Linux Debug CPU CTest also passed with AddressSanitizer and UndefinedBehaviorSanitizer. An earlier build had a C++ class name collision with upstream LIBSVM. The corrected build passed before measurement.
- Native Windows x64 CPU CTest passed with MinGW-w64 GCC 16.2.0, CMake 3.31.6, Ninja and OpenBLAS 0.3.34. Windows CUDA remains untested.

| Input | SHA-256 |
| --- | --- |
| Repository train_set as read | `b4a154272dd87f23a1c77b4bb4640b2e45e8383ef5ad9105024eb8aa474072e2` |
| UCI archive | `430bb631b3e494659f13763c117f06f5aa8a269b0d8e13ccf5b71d95303f3808` |
| sample.folds | `5741c51b6ce432ee0ac35388b95a4256d20cfd1f43c0f75f5a7b3a7f7d57277e` |
| check.folds | `3b6dfa03a735838836b26d78e7242e249aa05b3e26bf88409afc39b1471344c8` |
| gisette.folds | `c04dd61e36c73c3bf4476c5ea4b5b879668b5a5bd563ec679c9fca65155f3f78` |

## Decisions for the next review

1. Measure repeated searches in one process alongside fresh starts to isolate initialization. Keep startup in the standalone release measurement and test sensitivity to CPU thread count.
2. Keep the agreed release requirement of at least 1.20× median end-to-end speedup and 11/12 CUDA wins on each primary workload, with held-out quality and model compatibility checks. A full input-to-model comparison requires later phases.
3. Retain the broader benchmark plan covering MNIST, synthetic scalability and image embeddings, and the five-way study on one Linux machine. Investigate a GPU solver as a separate future research direction. No Phase 3 or GPU solver work has started.
