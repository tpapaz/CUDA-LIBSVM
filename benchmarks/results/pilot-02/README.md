# Phase 2 follow-up · pilot-02

26 December 2026 · branch `v2` · base `ed1259b9c3c13c2d599996827946619c41389580` plus this follow-up. [Reproduction steps](../../README.md#repeat-the-phase-2-scaling-experiments) · [Raw timings](timings.csv) · [Scores](scores.csv) · [First pilot](../pilot-01/README.md)

**Review before Phase 3.** A second search benefits substantially from an initialized CUDA context. With the fastest tested CPU search baseline on 6,000 Gisette rows, CUDA was 1.033× as fast on the first search and 1.234× on the second. The pair together reached 1.121×. The standalone release target of 1.20× end to end remains unverified.

## What changed the result

1. **CUDA startup.** Across 24 CUDA processes, median backend initialization dropped from 656 ms to 0.33 ms on the second search. Every warm CUDA search beat its paired warm CPU search. Other runtime state also warmed up, so the change in total time cannot all be attributed to CUDA initialization.
2. **Larger datasets.** At eight threads the first search on Gisette changed from a CPU win at 4,000 rows to a CUDA win at 6,000. The 95-feature repository sample still favored CPU on first use at 9,000 rows. Row count alone does not determine the winner.
3. **CPU thread count.** Doubling from four to eight threads roughly halved CPU distance time on Gisette. Going to 16 hardware threads gave a smaller gain. At 6,000 rows, 16 threads and a warm context, LIBSVM training and validation still accounted for about 74% of CUDA search time.

### Search timing

Times are medians in seconds. Ratios above 1 favor CUDA. The last column compares the total cost of two successive searches including the first startup. Each ratio reflects three pairs. Run [the summary script](../../summarize_scaling.py) to see all ranges and win counts.

| Input | Threads | First CPU | First CUDA | First ratio | Second CPU | Second CUDA | Second ratio | Combined ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gisette 4,000 | 4 | 2.861 | 2.477 | 1.161× | 2.831 | 1.761 | 1.607× | 1.346× |
| Gisette 4,000 | 8 | 2.143 | 2.415 | 0.876× | 2.096 | 1.715 | 1.211× | 1.015× |
| Gisette 4,000 | 16 | 2.131 | 2.430 | 0.878× | 2.080 | 1.712 | 1.217× | 1.016× |
| Gisette 6,000 | 4 | 6.153 | 4.436 | 1.379× | 6.206 | 3.795 | 1.639× | 1.499× |
| Gisette 6,000 | 8 | 4.728 | 4.332 | 1.087× | 4.535 | 3.643 | 1.242× | 1.153× |
| Gisette 6,000 | 16 | 4.455 | 4.314 | 1.033× | 4.484 | 3.627 | 1.234× | 1.121× |
| Sample 2,000 | 8 | 0.078 | 0.701 | 0.112× | 0.075 | 0.044 | 1.695× | 0.208× |
| Sample 9,000 | 8 | 1.108 | 1.607 | 0.683× | 1.028 | 0.943 | 1.086× | 0.832× |

Including input loading reduced the second-search ratio at 16 threads to 1.193× for 4,000 Gisette rows and 1.214× for 6,000. The two-search ratios including loading were 1.015× and 1.111× respectively.

### Correctness and decision

All 96 searches agreed within each dataset on all nine candidate scores and the chosen parameters. Both original datasets reproduced the first pilot's scores. The larger Gisette search selected C = 8 and gamma = 2⁻¹¹ with 5,838/6,000 correct (97.30% cross-validation). The 9,000-row sample scored 8,910/9,000, equal to its majority-class baseline. These measurements do not establish held-out quality. Linux CPU and CUDA tests and native Windows CPU tests passed.

Keep the 1.20× end-to-end criterion and retain the strongest CPU comparison. A standalone invocation pays the full initialization cost. A library that performs repeated searches in one process can spread that cost across calls. Before expanding the implementation, review whether to prioritize that workflow or investigate the remaining serial solver cost. Phase 3, automatic scaling, final export and the 12-pair release study remain pending.

## Measurement protocol

- i9-14900K, RTX A6000, Ubuntu 22.04, CUDA 11.7.64, cuBLAS 11.10.1.25, GCC 11.4.0, OpenBLAS 0.3.20 pthreads, Release build for SM 86. Benchmarks ran sequentially on shared hardware.
- Threads refer to the OpenBLAS and OpenMP budgets. Four workers used one logical CPU on each of four performance cores, eight used all eight performance cores, and sixteen used both hardware threads on those same eight cores. The efficiency cores remained outside the benchmark mask. LIBSVM training and prediction remained serial. The pilot checked the reported thread limits for every process.
- Three rounds rotate the budgets 4/8/16, 8/16/4 and 16/4/8. CPU ran first in rounds one and three. CUDA ran first in round two. Repository samples use eight threads. Only the two Gisette sizes vary thread count.
- Each process searches twice. **Cold** is the first search in a fresh process. **Warm** is the next one in that process. The CUDA context remains initialized. Each search reads the input again, recreates buffers, uploads features on CUDA and recomputes all matrices and fits. Both paths can benefit from warmed runtime and filesystem state. A warm run cannot establish standalone CLI speed.
- The [original grid for this pilot](../../README.md#inspect-one-run) is unchanged. Each search performs one FP64 distance calculation, three RBF kernels and 45 fits. Search timing includes startup of the selected backend, transfers and solver work. Input loading is reported separately. Final training, model export and process teardown remain outside this timer.
- CPU/CUDA is the median of three matched time ratios. Values above 1 favor CUDA. Combined results sum the two search times within each process before division. With three pairs, these are exploratory results.

## Input verification

The 2,000- and 4,000-row inputs match the first pilot. Larger sets preserve all existing training fold assignments. Both sample sizes exclude the same 1,000 held-out rows. All Gisette runs use the fixed divisor of 1,000 and training data only. The labelled validation set remains untouched. The generated inputs and folds matched between Windows and Linux.

| File | SHA-256 |
| --- | --- |
| sample9k.svm | `4222d58d994928a4165ecfbf38fa67bdf76f838974d7149419b033ca28e30a72` |
| sample9k.folds | `681ccaaae92c7b35069cacbb24669f7ba8b05da400d5bc1b312a273ba9b59aa5` |
| gisette6k.svm | `231797f6a346ee9aadb86a6886ae25cb195b36c7820cb615aa424d313feca111` |
| gisette6k.folds | `ab8b6da3b7ab9817755f279b477704ea7bf84c219f70934f3a8cafa6f5600a16` |
