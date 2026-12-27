# Five SVM workflows on Gisette

27 December 2026 UTC · [All runs](timings.csv) · [Protocol and reproduction](../../five-way-protocol.md) · [Earlier CUDA 11.7 comparison](../../archive/phase-05/README.md)

We measured the time to read the input, choose settings, fit the winning model and save it. Each workflow tried the same nine combinations of `C` and `gamma` on five fixed splits of the training rows. We reserved a separate set of 1,000 digits for checking predictions. For the 4,000-row sample we divided every feature by 1,000. For all 6,000 training rows we learned a separate min-max scale from the training portion of each fold.

## Time to a saved model

| Workflow | Runs per workload | 4,000 prepared rows | 6,000 automatically scaled rows |
| --- | ---: | ---: | ---: |
| LIBSVM 3.37, direct RBF | 1 | 132.812 s | 616.795 s |
| Optimized CPU with reuse | 12 | 1.493 s | 13.603 s |
| CUDA-LIBSVM v2, CUDA 13.5.1 | 12 | **1.114 s** | **8.397 s** |
| NVIDIA cuML 25.10 | 3 | 18.247 s | 27.680 s |
| ThunderSVM (`5c6a056`) | 3 | 27.138 s | 38.693 s |

We report the median where we have repeated runs. Direct LIBSVM ran once per workload with independent fits in parallel. The optimized CPU and CUDA paths reuse distances and similarities between settings. The [cuML and ThunderSVM scripts](../../external.py) fit each setting and fold separately. They use different loaders, solvers, precision and export formats. Python imports and held-out predictions are outside the timer. These times describe the workflows we tested on one dataset.

**How much does reuse help?** As a separate check, the CPU rebuilt distances and similarities for every setting. This took 7.375 s and 78.697 s in one run per workload. Reuse cut the number of distance tables from nine to one on the prepared rows and from 45 to five with automatic scaling. All searches still ran 45 fits. The rebuild check also had fewer independent fits available at once.

## Paired trials

To isolate CUDA’s contribution, we compared the two optimized versions. They use the same LIBSVM solver, reuse strategy, CPU budget and output precision. Each pair starts two fresh processes, one after the other, alternating which runs first. We divide the CPU time by the GPU time for each pair before taking the median. The inner interval omits the smallest and largest ratio.

| Workload | CUDA wins | Median speedup | Inner interval | Full range | Release test |
| --- | ---: | ---: | ---: | ---: | --- |
| 4,000 prepared | 12/12 | 1.341× | 1.279–1.353× | 1.278–1.354× | pass |
| 6,000 automatic | 12/12 | 1.619× | 1.612–1.624× | 1.611–1.629× | pass |

The [predefined test](../../five-way-protocol.md#frozen-before-timing) requires at least 11 wins in 12 pairs and a median of at least 1.20× on **each** workload. CUDA may miss at most one more held-out digit than the CPU. The saved model must reproduce all predictions from the CUDA library.

## Did the models agree?

All five workflows selected `C = 8` and `gamma = 2⁻¹¹`. Within each workload, all five predicted exactly the same labels on the unseen digits. The two workloads differ in both training size and scaling.

| Workload | Best five-fold score | Correct on unseen digits | API vs. saved model differences |
| --- | ---: | ---: | ---: |
| [Prepared](../../archive/phase-05/prepared-cv.csv) | 3,875 / 4,000 | [977 / 1,000](../../archive/phase-05/prepared-held.csv) | 0 |
| [Automatic](../../archive/phase-05/automatic-cv.csv) | 5,853 / 6,000 | [981 / 1,000](../../archive/phase-05/automatic-held.csv) | 0 |

All native methods produced byte-identical models within each workload. The public C++ API reproduced the timed CUDA exports. We used the unmodified LIBSVM utilities to check the saved models. For automatic scaling, the API and upstream tools both mapped 16 unseen features to zero. For cuML and ThunderSVM we checked predictions from the fitted models in memory.

The [input checksums](../../archive/phase-05/inputs.csv), [candidate scores](../../archive/phase-05/scores.csv), all fold and held-out prediction tables and the [110-setting check](../../archive/phase-05/original-grid.csv) matched the original collection byte for byte. We share those files between studies. A few fold predictions for losing candidates differed between solvers, [as before](../../archive/phase-05/README.md#prediction-checks).

## What changed since the first study?

- The native CUDA build uses CUDA 13.5.1 and starts the runtime while reading the input. The first call is included in `load` and `total`.
- Both optimized versions subtract features directly when rounding could hide a small distance. All native model writers store up to 17 significant digits per support-vector feature. This changes the model checksums. The [regression cases](../../../tests/cli.py) exercise the original failures and two adjacent double-precision numbers.
- The [hardware, inputs, grid, solver settings and external packages](../../archive/phase-05/manifest.json) match the earlier study. We used eight physical Intel Core i9-14900K cores and one RTX A6000. ThunderSVM used its CUDA 11.7 single-precision build and cuML used its CUDA 12 wheels with double inputs.

The [70 measurements](timings.csv) include six small checks and 32 runs per Gisette workload, counting the CPU rebuild control. All scheduled runs completed without exclusions. [Regenerate the summaries, individual paired ratios and plot](../../five-way-protocol.md#rebuild-tables-and-the-chart-offline) from the recorded data.
