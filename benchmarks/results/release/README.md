# Phase 5 · Integrated CUDA startup and release benchmarks

26 December 2026 UTC · [Protocol](#protocol) · [Reproduction](#reproduction)

This toolkit comparison and the [original four-size curve](curve.csv) predate the distance and export precision fixes. The [five-way study](../five-way/README.md) and [three-method scaling study](../scaling/README.md) use the updated trainer. Its models store more digits, so use the [new model hashes](../five-way/timings.csv) to check a fresh build.

**Both CUDA builds passed the speed and prediction criteria on both Gisette workloads.** Each beat the optimized CPU in 12 of 12 fresh-process trials per workload. These results cover one RTX A6000 and an eight-core CPU budget.

## Time from input to saved model

| Workload | CUDA toolkit | CPU median | GPU median | Median speedup | Inner interval | Full range |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4,000 prepared | 12.9 | 1.464 s | 1.138 s | 1.292× | 1.274–1.304× | 1.265–1.320× |
| 4,000 prepared | 13.5.1 | 1.464 s | 1.110 s | 1.320× | 1.275–1.340× | 1.274–1.356× |
| 6,000 automatic | 12.9 | 13.360 s | 8.214 s | 1.629× | 1.619–1.632× | 1.600–1.634× |
| 6,000 automatic | 13.5.1 | 13.360 s | 8.170 s | 1.636× | 1.612–1.641× | 1.605–1.649× |

[All timings](timings.csv) · [Earlier CUDA 11.7 results](../../archive/phase-05/README.md) · [Startup controls](../../archive/startup/README.md)

Each speedup is the median of twelve paired CPU/GPU ratios. On the prepared data, the [earlier CUDA 11.7 build](../../archive/phase-05/README.md#paired-release-test) achieved 0.855×. The new builds both initialize CUDA while parsing the file. The earlier comparison also used a different toolkit, so the improvement combines both changes.

**Choosing a toolkit.** Comparing the two GPU times within each trial, 13.5.1 reduced median paired elapsed time by 1.32% on prepared data and 0.38% with automatic scaling. It finished first in 8 and 10 of the 12 trials, respectively. On prepared data, median time for input and initialization together was 275 ms on 12.9 and 248 ms on 13.5.1. Distance computation took 322 and 324 ms. These measurements favor 13.5.1 for fresh jobs on this system. They give little reason to replace a working 12.9 installation for throughput alone.

## Repeated calls

| Workload | Second CPU job | Second job on 12.9 | Second job on 13.5.1 | Two-job speedup on 12.9 | Two-job speedup on 13.5.1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prepared | 1.413 s | 1.048 s | 1.054 s | 1.316× | 1.328× |
| Automatic | 13.243 s | 8.080 s | 8.081 s | 1.633× | 1.635× |

The two-job ratios include the first startup. Each job reread its data, rebuilt the cuBLAS handle, buffers, distances and kernels, and exported an independent model. CPU runtimes and filesystem caches can also benefit from the second call. See the [C++ example](../../../docs/training.md#repeated-training).

In a separate API check, each GPU build retained the same CUDA context ID across 12 calls to `train` and `save`. The sequence used eight prepared jobs followed by small, automatic, prepared and small jobs. The 37 files from each build matched the CPU outputs byte for byte. The check used the API’s own folds and is outside the timing comparison.

## Correctness

All 72 fresh processes completed both jobs. Every one of the 144 jobs matched the direct LIBSVM reference on all nine candidate scores and every validation-fold prediction. Each chose C = 8 and gamma = 2⁻¹¹. Models and applicable ranges were byte-identical to their Phase 5 counterparts.

| Workload | Best five-fold result | Held-out correct | API vs. upstream prediction differences |
| --- | ---: | ---: | ---: |
| Prepared | 3,875 / 4,000 | [977 / 1,000](../../archive/phase-05/prepared-held.csv) | 0 |
| Automatic | 5,853 / 6,000 | [981 / 1,000](../../archive/phase-05/automatic-held.csv) | 0 |

Both libraries and the upstream tools agreed on every held-out label. As before, 16 features present in the validation set were absent from the fitted range and mapped to zero. On the small sample, the optimized CPU and both CUDA commands matched all [110 original grid scores](../../archive/phase-05/original-grid.csv), selected C = 512 and gamma = 0.03125 with 85/100 correct and produced identical models.

## Installed command

A separate check timed [72 commands](cli.csv) from process launch through exit, including all score, fold, model and range writes. Both GPU builds won all 12 pairs per workload. The small timing differences between CUDA versions changed direction on the larger workload.

| Workload | CPU median | 12.9 median | 13.5.1 median | 12.9 speedup | 13.5.1 speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prepared | 1.490 s | 1.173 s | 1.167 s | 1.271× | 1.277× |
| Automatic | 13.338 s | 8.031 s | 8.051 s | 1.664× | 1.658× |

The command generates its own stratified folds with seed 42. The best scores were 3,881/4,000 and 5,868/6,000. Within each workload, the three builds produced identical fold files and candidate scores. The chosen parameters, final models and applicable ranges matched the saved-fold study. Different splits can change solver times, so these rows are reported separately from the release criterion.

## Protocol

Use the [Phase 5 release test](../../five-way-protocol.md#frozen-before-timing) unchanged for each toolkit. Keep the same [hardware, driver, solver and compiler](../../archive/phase-05/manifest.json), [input hashes](../../archive/phase-05/inputs.csv), saved folds, nine candidates, and eight physical cores. The build uses the startup changes in this tree on top of `67efacf`. No machine-wide configuration changes are required.

For each workload, run 12 trials with one optimized CPU process and two CUDA processes per trial. Use CUDA 12.9 (nvcc 12.9.86, runtime 12.9.79, cuBLAS 12.9.2.10) and CUDA 13.5.1 (nvcc 13.5.79, runtime 13.5.76, cuBLAS 13.11.0.59) with default module loading. Use the same CPU build in all trials. Run sequentially, CPU first on odd trials and last on even trials, reversing the relative GPU order in half the trials.

Time the first training job in each process from input reading through model and optional range export. Include startup, transfers, cross-validation and final fit. The pilot uses the production initialization routine with the saved folds. Compare each GPU time with the same trial's CPU time. Each workload requires a median paired ratio of at least 1.20× and at least 11 CUDA wins out of 12. Report all measurements and the second-smallest to second-largest interval. A second full job in each process measures context reuse separately. Only the first jobs determine the release result.

Check every job against the [shared reference](../../archive/phase-05/README.md) for all nine scores, out-of-fold predictions, winner and work counts. For a fresh run, verify the model and range hashes against the [current writer](../five-way/timings.csv). Compare each CUDA library's public API predictions with upstream LIBSVM on the 1,000 reserved validation rows per workload. Identical exports share one prediction check. Verify the 110-pair preset separately on the small sample.

One preliminary correctness run stopped on a load check. All eight Linux tests subsequently passed with a two-core test budget on each of CUDA 12.9 and 13.5.1. CUDA 11.7 also passed the eight compatibility tests. All timed trials ran with eight cores and completed without exclusions.

## Reproduction

Follow the [Gisette preparation steps](../../README.md#release-inputs) in a new private build directory. Use `prepared` and `automatic` with their matching `.svm`, `.folds` and `.held` files. For this comparison, the native dependencies in the [build guide](../../README.md#build), Python 3.10+ and nvidia-ml-py are sufficient. Set `ROOT` to the checkout and `CUDA12` and `CUDA13` to the toolkit roots. Each executable must load its own toolkit libraries.

```sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE
for build in out cuda13; do
  toolkit=$CUDA12
  if [ "$build" = cuda13 ]; then toolkit=$CUDA13; fi
  cmake -S "$ROOT" -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DCMAKE_CUDA_COMPILER="$toolkit/bin/nvcc" -DCUDAToolkit_ROOT="$toolkit"
  cmake --build "$build" -j2
  ctest --test-dir "$build" --output-on-failure
done
python "$ROOT/benchmarks/startup.py" measure --release
python "$ROOT/benchmarks/startup.py" report --release --results release-runs
```

Use a free GPU and the same CPU allocation throughout. Optionally add `--device` and `--prefix` followed by a local scheduling command to the measurement invocation. Keep private run directories separate for each build and set of inputs. Use only a fresh directory for a new comparison.

Run `python benchmarks/startup.py report --release` from the checkout root to summarize the [saved measurements](timings.csv) offline with the Python standard library. The [startup study](../../archive/startup/README.md#reproduction) explains the columns. The `first_call` duration is inside `load`. Total time also includes final scaling and building feature rows, which have no individual timing columns. The two measurements from each process share peak memory samples.

### Repeating the command check

Use the same inputs and trial order as above. Build and install [the production command](../../../docs/training.md#build-and-install) separately for each toolkit. Use the test-only optimized CPU command `out/cli_cpu_test` as the control. For each row from `schedule(release=True)` in [startup.py](../../startup.py), run the corresponding command once in a new process. Pass a unique output path and leave the grid, seed and fold count at their defaults.

```sh
"$binary" train prepared.svm --output "$new_model"
# For the automatic workload, choose a different output path.
"$binary" train automatic.svm --scale minmax --output "$new_scaled_model"
```

Record elapsed wall time using a monotonic clock immediately before launching the executable and at process exit. Exclude any wait for resources and all verification work. Compare every output file across the three builds for each workload. Compute the median of the 12 CPU/GPU ratios separately for each version.
