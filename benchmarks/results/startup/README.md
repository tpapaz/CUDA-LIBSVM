# Phase 5 follow-up · CUDA startup and repeated training

**CUDA 12.9 with initialization during input reading cleared the speed and quality targets on both workloads.** Keep the change in the pilot until review. The C++ API already supports repeated training in one process.

## First job and subsequent job

Each time is a median in seconds. Ratios divide CPU by CUDA within each trial, then take the median. The last column includes the cost of the first startup by dividing the sum of both CPU times by the sum of both CUDA times within each pair.

| Gisette workload | Backend | First job | Second job | First ratio | Second ratio | Combined ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4,000 prepared | CPU | 1.464 | 1.412 | | | |
| | CUDA 11.7 | 1.720 | 1.040 | 0.851× | 1.355× | 1.041× |
| | CUDA 12.9 | 1.219 | 1.052 | 1.201× | 1.344× | 1.271× |
| | CUDA 12.9 with overlap | **1.138** | 1.050 | **1.284×** | 1.345× | 1.312× |
| 6,000 automatic | CPU | 13.348 | 13.214 | | | |
| | CUDA 12.9 | 8.287 | 8.077 | 1.609× | 1.638× | 1.623× |
| | CUDA 12.9 with overlap | **8.225** | 8.087 | **1.624×** | 1.638× | 1.630× |

**Reducing startup.** On prepared data, ordinary initialization fell from 660 ms to 124 ms after the rebuild. The maximum sampled GPU footprint fell from 884 to 556 MiB. Overlap put a 154 ms first CUDA call inside a 276 ms input stage. Subsequent setup took 8 ms. The input stage took 49 ms longer than reading alone. The net reduction in median time to a saved model was 81 ms.

**Loading controls.** With explicit LAZY versus EAGER module loading the median first job took 1.719 versus 1.716 seconds on 11.7 and 1.216 versus 1.558 seconds on 12.9. Overlapping the first query on 11.7 still took 1.608 seconds. Simply changing the loading flag on the old build did not recover the time.

**Context reuse.** On 11.7 the second job won decisively, yet the two jobs together delivered only 1.041×. On 12.9, overlap helped most on the first job. For repeated work, call `cuda_libsvm::train` again in the same process, allowing each result to go out of scope when finished. No background service or persistent training buffers are required.

## Fresh-process decision

The original trials and the separate confirmation both passed on CUDA 12.9. Overlap gave greater margin on the prepared data. All 24 individual ratios there with overlap exceeded 1.20×, compared with 14 of 24 without overlap. The test applies the 1.20× threshold to the median. A CUDA win requires a ratio above 1×. Inner intervals omit the extremes.

| Workload | CUDA | Wins | Median | Inner interval | Full range |
| --- | --- | ---: | ---: | ---: | ---: |
| Prepared | 11.7 | 0/12 | 0.8508× | 0.8400–0.8545 | 0.8284–0.8558 |
| Prepared | 12.9 | 12/12 | 1.2013× | 1.1944–1.2126 | 1.1914–1.2176 |
| Prepared | 12.9 with overlap | 12/12 | 1.2839× | 1.2719–1.3367 | 1.2639–1.3423 |
| Automatic | 12.9 | 12/12 | 1.6087× | 1.6029–1.6194 | 1.5990–1.6240 |
| Automatic | 12.9 with overlap | 12/12 | 1.6244× | 1.6148–1.6387 | 1.6079–1.6409 |
| Prepared confirmation | 12.9 | 12/12 | 1.2085× | 1.1950–1.2361 | 1.1838–1.2418 |
| Prepared confirmation | 12.9 with overlap | 12/12 | 1.3016× | 1.2672–1.3509 | 1.2567–1.3516 |

**Correctness.** All 135 processes completed both jobs. The 270 exports matched Phase 5, including every candidate score, out-of-fold label, model and applicable range. The public API and upstream prediction tools agreed on every validation row, with 977/1,000 correct on prepared data and 981/1,000 on automatic. The upstream scaler mapped 16 validation features absent from the fitted range to zero, consistent with the earlier study.

**Additional API check.** A separate single sequence used the unmodified C++ training API and its own seeded folds. Eight prepared calls to `train` and `save` took 11.09 s in total on CPU, 8.84 s on CUDA 11.7 and 8.36 s on CUDA 12.9. The 11.7 cumulative ratio first exceeded 1.20× on call five. The crossover point is specific to this one sequence. Further calls on the small, automatic, prepared and small datasets kept the same CUDA context within each GPU process. All 37 output files per backend matched across the three builds. This check is outside the paired study.

## Protocol fixed before the paired trials

Use the [Phase 5 inputs, folds, grid, hardware and thresholds](../phase-05/README.md) at revision 120fa0b plus the benchmark-only overlap switch in this tree. Keep the eight-core budget and run one process at a time. Compare a CUDA 11.7 build with CUDA 12.9 on the same driver. Use a single optimized CPU baseline from the 12.9 build. The CPU path makes no CUDA calls.

- **Fresh process.** Compare both CUDA 12.9 variants against CPU on both primary workloads. The overlap variant starts the CPU reader in a separate thread while the main thread issues the first CUDA memory query. Begin the clock before launching either operation and check capacity again immediately before allocation. Include all transfers, refitting and model export. On prepared data, also repeat the CUDA 11.7 baseline.
- **Same process.** Repeat the whole job immediately after the first export. Each pass reads the inputs again and recreates the solver, CUDA handle and buffers. Reuse no computed matrices. Compare the second pass to the second CPU pass. Also compare the sums of both passes, including startup. Process reuse can benefit other runtimes and filesystem caches as well as CUDA.
- **Controls.** Measure three fresh processes each with explicit LAZY and EAGER module loading on both versions, plus overlap on 11.7, on the prepared workload. Controls and preliminary probes do not count toward the release test.

Run 12 paired trials per workload, alternating CPU first and last and rotating CUDA variants. Use only the first pass of each process for the fresh-process criterion of ≥1.20× median CPU/CUDA and ≥11 of 12 CUDA wins on **each** workload. Report the full spread and second-smallest to second-largest interval. Require the exact Phase 5 candidate scores, predictions, selected parameters and exported bytes. Verify one distinct export per workload on the 1,000 reserved validation rows with the public API and upstream prediction tools. Report any interruption separately. Keep the production library, CLI and release status unchanged pending review.

### Independent confirmation

The first prepared runs put CUDA 12.9 near 1.20×. This prompted a second block of 12 pairs on the prepared data for the two 12.9 variants and CPU. Trials 13–24 followed the automatic workload with unchanged timing and verification rules. They are reported separately from the original comparison.

## Reproduction

Use the [Phase 5 data preparation](../../phase-05.md#reproduce-the-linux-measurements) and the [same machine and thread budget](../phase-05/manifest.json). Start in a new private working directory under `build/` with prepared.svm, automatic.svm and their matching .folds and .held files. Set `ROOT` to the checkout and `CUDA11` and `CUDA12` to separate toolkit roots. Both builds use SM 86. The measurement driver needs Python 3.10+ and nvidia-ml-py. The external SVM packages are unnecessary here.

```sh
for build in legacy out; do
  toolkit=$CUDA12
  if [ "$build" = legacy ]; then toolkit=$CUDA11; fi
  cmake -S "$ROOT" -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DCMAKE_CUDA_COMPILER="$toolkit/bin/nvcc" -DCUDAToolkit_ROOT="$toolkit"
  cmake --build "$build" -j2
  ctest --test-dir "$build" --output-on-failure
done
python "$ROOT/benchmarks/startup.py" measure
python "$ROOT/benchmarks/startup.py" report --results startup-runs
```

As in Phase 5, use an available GPU and an eight-core allocation. Pass `--device` and optionally `--prefix` followed by a local scheduling command to measure. Run with only the matching libraries in each executable's search path. The tested versions were nvcc 11.7.64 with cuBLAS 11.10.1.25, and nvcc 12.9.86 with runtime 12.9.79 and cuBLAS 12.9.2.10. The latter used isolated NVIDIA redistributables. No driver change or persistent service is needed.

From the checkout root, `python benchmarks/startup.py report` summarizes the [saved measurements](timings.csv) offline with the standard library. The timing file is the only new data artifact. The measurement driver rejects any disagreement with the [existing inputs](../phase-05/inputs.csv), [candidate results](../phase-05/scores.csv), prediction columns and [export hashes](../phase-05/timings.csv).

Times are seconds. The variant number identifies the CUDA build. Unqualified variants use the runtime default. For overlap, `load` measures wall time until reading and the first CUDA query have both completed. The `first_call` duration is inside that interval. The `init` column records subsequent backend setup, including later folds during search. For ordinary CUDA runs the first call is already included in `init`. Do not add these overlapping stages to total time. The two rows for one process share its sampled memory peaks in KiB.
