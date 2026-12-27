# Phase 3 · Final training with OpenMP or a precomputed kernel

26 December 2026 · [Reproduce the study](../../README.md#reproduce-the-archived-pilots) · [Raw timings and hashes](timings.csv) · [Original Phase 3 run](../phase-03/README.md)

**The precomputed kernel (B) gave the shortest time to a saved model on both backends.** With automatic scaling the CUDA advantage reached 1.49× in all three pairs. On prepared data the CPU won all three pairs. The [training library](../../../docs/training.md) now uses B.

![Measured file-to-model times for both Gisette workloads](refits.png)

## End-to-end results

Times are in seconds. A and B show medians of three runs. Speedup is the median of the paired CPU time divided by CUDA time. A ratio above one favors CUDA.

| Training set | Final fit | CPU | CUDA | Speedup | CUDA wins |
| --- | --- | ---: | ---: | ---: | ---: |
| 4,000 prepared | Serial | 14.474 | 14.765 | 0.980× | 0/1 |
| | A · OpenMP | 2.644 | 2.916 | 0.906× | 0/3 |
| | B · Kernel | 1.522 | 1.773 | 0.854× | 0/3 |
| 6,000 automatic | Serial | 64.233 | 60.879 | 1.055× | 1/1 |
| | A · OpenMP | 25.899 | 22.444 | 1.154× | 3/3 |
| | B · Kernel | 13.101 | 8.791 | 1.490× | 3/3 |

With automatic scaling, B cut the median CUDA time by 13.65 s relative to A. This includes 0.728 s to build the full kernel and 0.091 s for the solve and support-vector remapping. The CPU path spent 1.605 s and 0.093 s respectively. On prepared data, B avoided another kernel build on both backends. CUDA initialization took 0.654 s within the 1.773 s total, which helps explain why CPU finished first.

Only the automatic workload cleared 1.20× in this pilot. The [release evaluation](../../results/release/README.md) used 12 pairs and required at least 11 CUDA wins on each workload.

## Compatibility checks

All 28 runs matched the serial baseline within their workload across 1,260,000 out-of-fold predictions, every candidate score, and 28,000 held-out predictions. Both grids selected C = 8 and gamma = 2⁻¹¹. The [candidate scores](../phase-03/scores.csv) and [held-out results](../phase-03/heldout.csv) matched the original Phase 3 files byte for byte. Prepared accuracy was 977/1,000 and automatic accuracy was 981/1,000. The training splits differ in size.

The exports had one model hash per workload and one range hash for automatic scaling. Upstream prediction reproduced every in-memory label for each unique export. Four Linux tests and two Windows CPU tests passed, including a non-final winning gamma, a multiclass support-vector ordering check, and interleaved held-out rows. The multiclass comparison uses sparse inputs with zero entries omitted on both sides. LIBSVM preserves explicitly supplied zeros in model text while the pilot drops them. Byte equality is an observation for these inputs.

## What changes during the final fit

All paths use LIBSVM 3.37 for the solver. The CPU backend uses OpenBLAS for distances. CUDA uses cuBLAS and GPU kernels. Both search the same nine candidates across five folds and export a conventional RBF model. Each run starts in a fresh process and measures time from reading the input to finishing the model and range files. The held-out check runs afterwards.

- **Serial** trains directly on feature vectors with one CPU thread after the parallel search.
- **A · OpenMP** uses the upstream OpenMP implementation to fill kernel cache entries in the final training step. Cross-validation still uses isolated, single-threaded LIBSVM fits.
- **B · Precomputed kernel** trains on the full kernel with one CPU solver thread. The exporter maps support vectors to the original training features via LIBSVM's one-based indices, preserves class order and coefficients, and writes an RBF model. Prediction needs only the model and the corresponding feature preprocessing.

For prepared features the winning gamma was last, so B could use the kernel already in host memory. If another gamma wins, B regenerates its kernel from retained distances. Automatic scaling changes the feature transformation for the final fit. B learns the range on all 6,000 training rows and computes one additional distance matrix and one kernel. The time for this step is included in the totals.

## How to read the measurements

- The serial baseline used the original Phase 3 executable with the same inputs and settings, rerun once per backend and workload. A and B ran three paired rounds. Round 2 reversed the strategy order and backend order from rounds 1 and 3. The second workload reversed backend order within each strategy. Each process finished before the next started.
- Both backends used a 16-thread cap across the same eight performance cores with SMT. The search ran up to 15 concurrent fits per gamma on prepared features or three per fold and gamma with automatic scaling. OpenMP dynamic teams were disabled and waiting was passive.
- Shared Linux host with Core i9-14900K and RTX A6000, Ubuntu 22.04, GCC 11.4, CUDA 11.7, OpenBLAS 0.3.20 and Release builds. Jobs ran at reduced priority with CPU affinity and workload monitoring. Timings are preliminary and sensitive to shared host activity.
- In the CSV, `fit` includes the solver and any support-vector remapping. `final_kernel_seconds` includes additional matrix work and release of the retained backend. `input_to_model` also covers loading, range fitting, feature conversion, search and file output. The search columns exclude extra matrix work for final training.
