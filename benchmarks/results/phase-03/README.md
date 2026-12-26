# Phase 3 · Fold-specific scaling and model export

26 December 2026 · [Reproduce the runs](../../README.md#train-and-export-a-model) · [Timings and file hashes](timings.csv) · [All grid scores](scores.csv) · [Held-out labels](heldout.csv)

**Ready for review before Phase 4.** Both search backends selected C = 8 and gamma = 2⁻¹¹ on both primary workloads. CPU and CUDA produced identical candidate scores, validation labels, saved models and held-out predictions within each workload. The two automatic range files were also byte-identical.

## Time to a usable model

Seconds for one fresh process per configuration, with a 16-thread budget for both backends. Total time starts before reading input and ends after writing the model and any range file. It includes startup, input parsing, feature conversion and cleanup between search and refit. Held-out prediction happens afterwards.

| Gisette training rows | Search backend | Search | Final CPU fit | Save | Total | Held-out correct |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4,000 prepared | CPU | 1.059 | 13.074 | 0.077 | 14.559 | 977 / 1,000 |
| 4,000 prepared | CUDA | 1.310 | 13.035 | 0.080 | 14.771 | 977 / 1,000 |
| 6,000 automatic | CPU | 9.838 | 52.958 | 0.963 | 64.342 | 981 / 1,000 |
| 6,000 automatic | CUDA | 6.379 | 52.764 | 0.978 | 60.707 | 981 / 1,000 |

With prepared features, CUDA took 0.21 s longer overall. With automatic scaling, CUDA saved 3.46 s during search and 3.63 s overall. The speedup fell from **1.542× in search to 1.060× overall** because the final CPU fit occupied 87% of the CUDA run. Both backends use the same serial upstream LIBSVM fit on ordinary features.

The release target remains open for both workloads. It requires a median end-to-end ratio of at least 1.20× and 11 CUDA wins in 12 pairs per workload, with held-out accuracy and prediction checks. A single pair per workload cannot establish repeatability.

**Decision for review.** On this automatic run, even reducing the entire CUDA search to zero would leave 54.33 s for the other stages. Against the 64.34 s CPU baseline that would give 1.18×. Investigate final fitting on both backends under equal thread budgets before investing further in search speed alone.

## Validation

| Workload | Best five-fold score | Distance matrices | RBF kernels | CV fits | Concurrent fits per gamma |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prepared | 3,875 / 4,000 | 1 | 3 | 45 | 15 |
| Automatic | 5,853 / 6,000 | 5 | 15 | 45 | 3 |

- All 90,000 out-of-fold predictions across the two grids matched between CPU and CUDA. The prepared scores also reproduce [Pilot 03](../pilot-03/README.md).
- Upstream `svm-predict` reproduced every in-memory prediction from all four exports on the 1,000 labelled Gisette validation rows. The automatic path first restored the saved range using `svm-scale -r`. These rows were excluded from selection and refitting. Training size and preprocessing both differ between workloads, so the four extra correct predictions cannot be attributed to scaling alone.
- On the same 200-row `check` subset, direct LIBSVM RBF, CPU and CUDA agreed on all nine candidate scores and every validation label per mode. Prepared features gave 189/200 at C = 8 and gamma = 2⁻¹¹. Fold-specific scaling changed feature distances and shifted the best gamma to 2⁻¹³ at C = 8, with 188/200 versus 187/200 at 2⁻¹¹. Run `pilot MODE check --verify` with and without `--minmax` for `reference`, `cpu` and `cuda`.
- Four Linux tests and two Windows CPU tests passed. The [training fixture](../../../tests/training.py) compares independent upstream training and prediction for every fold and candidate. A validation-only value of 128 leaves that fold's range at [−4, 4]. It enters the final range, while held-out values of 256 and above stay excluded. Scaling once before cross-validation changes the fixture's predictions, confirming that the test can detect leakage. Tests also cover constants, sparse zeros, unseen features, tie-breaking and protection of existing output directories.

## Environment

Ubuntu 22.04, Core i9-14900K, RTX A6000, CUDA 11.7, OpenBLAS 0.3.20, GCC 11.4, Release build and unmodified LIBSVM 3.37. The runs used logical CPUs 0–15 on eight performance cores, passive OpenMP waiting and low priority. A monitor checked competing workloads, available memory and temperature. Each run finished before the next started. Run order was prepared CUDA, automatic CUDA, automatic CPU and prepared CPU.
