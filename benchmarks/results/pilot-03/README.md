# Phase 2 · Parallel LIBSVM fits

26 December 2026 · [Reproduce the study](../../README.md#compare-serial-and-parallel-fits) · [Raw timings](timings.csv) · [Candidate scores](scores.csv) · [Earlier thread comparison](../pilot-02/README.md)

**Review before Phase 3.** Parallel fits roughly halved first-search time on both backends for 6,000 Gisette rows and 16 threads. With both paths parallel, CUDA's additional advantage was 1.073× on the first search and 1.555× on the second. At 4,000 rows the CPU won the first search at this thread budget.

![First and second searches at 16 threads on 6,000 Gisette rows. First search dropped from 4.60 to 2.22 seconds on CPU and 4.34 to 2.07 seconds on CUDA.](search-times.png)

### Benefit of parallel fitting within each backend

Median search times in seconds on 6,000 Gisette rows with a 16-thread budget. Each gamma has 15 jobs. No fits run on the GPU.

| Backend | Search | Serial | Parallel | Median speedup | Range |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU | First | 4.595 | 2.215 | 2.076× | 2.056–2.082 |
| CPU | Second | 4.521 | 2.193 | 2.059× | 2.058–2.068 |
| CUDA | First | 4.342 | 2.068 | 2.100× | 2.067–2.215 |
| CUDA | Second | 3.655 | 1.409 | 2.593× | 2.587–2.599 |

The fit and validation stage alone fell from 2.706 to 0.467 seconds in the second CUDA search, a median paired speedup of 5.79×. Matrix work and startup still contribute to total time. Including input loading, parallel CUDA versus parallel CPU at 16 threads reached 1.064× on the first 6,000-row search and 1.448× on the second. Over both searches including loading, the ratio was 1.224× at 6,000 rows and 1.042× at 4,000.

The standalone 1.20× release criterion remains open. These are three-pair search experiments with prepared features. Keep the parallel CPU baseline and include startup, automatic scaling, final fit and model writing in the later release study. Phase 3 has not started.

### Additional CUDA benefit with both solvers parallel

The table gives median paired CPU time divided by CUDA time. A value above 1 favors CUDA. The last column compares the sum of both searches within each process, including the first startup.

| Dataset | Threads | First | Second | Both |
| --- | ---: | ---: | ---: | ---: |
| Gisette 4,000 | 4 | 1.310× | 2.309× | 1.666× |
| Gisette 4,000 | 8 | 0.842× | 1.590× | 1.102× |
| Gisette 4,000 | 16 | 0.803× | 1.557× | 1.054× |
| Gisette 6,000 | 4 | 1.708× | 2.339× | 1.974× |
| Gisette 6,000 | 8 | 1.111× | 1.577× | 1.300× |
| Gisette 6,000 | 16 | 1.073× | 1.555× | 1.268× |
| Sample 2,000 | 8 | 0.118× | 1.754× | 0.186× |
| Sample 9,000 | 8 | 0.617× | 1.111× | 0.787× |

CUDA won all 24 second-search pairs and 12 of 24 first-search pairs. The larger repository sample still favored the CPU across both searches combined. Its 95 features give less distance work per pair of rows than the 5,000 features in Gisette.

### Correctness

All 192 searches completed, covering 8,640 fits and 8,856,000 out-of-fold predictions. For each dataset every predicted label matched across both backends, schedules, budgets and repeats. The candidate scores and winners file matches pilot 02 byte for byte. Gisette reached 3,875/4,000 and 5,838/6,000 correct with C = 8 and gamma = 2⁻¹¹. These are cross-validation scores. The held-out samples were excluded.

## Study design

- Compare serial and parallel fits in the same build. Repeat each on CPU (OpenBLAS) and CUDA (cuBLAS) under equal CPU budgets. Each gamma supplies one shared, read-only host kernel to three C values × five folds. A dynamic OpenMP loop assigns independent fits. All model state and row pointer arrays are private. The next gamma waits until all fits complete. Per-worker cache allowance is 64 MiB, up to 960 MiB for 15 workers.
- Four datasets and three rounds. Gisette uses 4, 8 and 16 threads at both 4,000 and 6,000 rows. The repository sample uses eight at 2,000 and 9,000 rows. The 16-thread budget spans both hardware threads on each of eight performance cores. The fit stage has only 15 independent jobs at one gamma. The serial comparison uses one fit worker and the full thread budget for matrix work. The upstream LIBSVM target is compiled without internal OpenMP.
- Each fresh process runs two searches. The second keeps the initialized runtime and rebuilds all data and matrices. Both use the same fixed-feature conversion, folds, grid, solver tolerance and cache size as [pilot 02](../pilot-02/README.md). Input and fold hashes were checked against that study. Timings exclude loading unless specified. The solver timer includes training, scoring and fit scheduling. Final training, model export and process teardown remain outside the search timer.
- Thread budgets rotate by round. Rounds 1 and 3 run the serial pair first and round 2 the parallel pair first. Within each pair, serial CPU precedes serial CUDA and parallel CUDA precedes parallel CPU. This fixed within-pair order and shared hardware limit interpretation of small differences. All reported speedups are medians of three paired time ratios. Ranges give observed minima and maxima.
- The runner checks each team size, work count, winner, all nine scores and every out-of-fold label. Predictions are emitted after the timer and compared directly. The CSV keeps a digest per search, with the sequence documented in the reproduction guide.
- Environment matches pilot 02. One process at a time ran at reduced priority with CPU affinity and workload monitoring on the shared RTX A6000 host. Base revision `ed1259b9c3c13c2d599996827946619c41389580` plus the uncommitted pilot 02 and 03 changes. Linux CPU and CUDA tests and native Windows CPU tests passed.
