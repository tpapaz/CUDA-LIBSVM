# Training time as the dataset grows

27 December 2026 UTC · [All timings](timings.csv) · [Validation scores](scores.csv) · [Held-out checks](accuracy.csv)

We timed three ways to tune and save the same RBF classifier. Each method searched nine pairs of `C` and `gamma` on the same five folds, trained the winner on all available training rows and wrote a standard LIBSVM model.

**Reusing distances saved most of the time.** With reuse on both sides, the first size at which CUDA beat the optimized CPU was 1,500 prepared rows or 1,000 automatically scaled rows. The order held in all three rounds at each size. The exact crossover depends on the data and hardware.

## What the two comparisons measure

**Direct LIBSVM versus CUDA-LIBSVM v2** measures the whole change in workflow. LIBSVM 3.37 evaluates the RBF kernel during each fit. V2 reuses distances across gamma values and kernel entries across costs. This comparison includes differences in reuse, scheduling and the final fit.

![Direct LIBSVM and CUDA-LIBSVM runtimes by training size on a logarithmic time axis.](../../../docs/figures/overall.svg)

**Optimized CPU versus CUDA** measures the additional benefit of moving the distance and kernel calculations to the GPU. Both versions use double precision, the same reuse strategy and the same CPU solver. The CPU implementation uses OpenBLAS. The GPU implementation uses CUDA 13.5.1 and cuBLAS.

![Optimized CPU and CUDA times by training size with the same reuse strategy.](../../../docs/figures/runtime.svg)

## Measurements

Times are medians of three fresh processes. For each speedup we divided the baseline time by the CUDA time within each round, then took the median of those three ratios. This can differ from dividing the displayed times. Above 1×, CUDA finished first. All three methods agreed on every test label within each row of the tables.

### Prepared features

| Rows | Direct LIBSVM | Optimized CPU | CUDA v2 | Direct / CUDA | CPU / CUDA | Test correct |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 3.928 s | 0.102 s | 0.188 s | 20.90× | 0.54× | 956/1,000 |
| 1,000 | 12.002 s | 0.230 s | 0.247 s | 48.42× | 0.90× | 957/1,000 |
| 1,500 | 23.756 s | 0.356 s | 0.343 s | 69.69× | 1.13× | 969/1,000 |
| 2,000 | 39.338 s | 0.509 s | 0.444 s | 88.97× | 1.17× | 970/1,000 |
| 3,000 | 78.896 s | 0.947 s | 0.750 s | 105.25× | 1.24× | 972/1,000 |
| 4,000 | 133.123 s | 1.488 s | 1.128 s | 117.60× | 1.32× | 977/1,000 |
| 5,000 | 195.963 s | 2.167 s | 1.592 s | 122.18× | 1.36× | 977/1,000 |
| 6,000 | 267.228 s | 2.894 s | 2.074 s | 129.00× | 1.40× | 977/1,000 |

### Automatic scaling

| Rows | Direct LIBSVM | Optimized CPU | CUDA v2 | Direct / CUDA | CPU / CUDA | Test correct |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 5.645 s | 0.393 s | 0.477 s | 11.83× | 0.81× | 949/1,000 |
| 1,000 | 30.463 s | 0.919 s | 0.844 s | 36.06× | 1.09× | 960/1,000 |
| 1,500 | 63.170 s | 1.580 s | 1.256 s | 50.69× | 1.27× | 969/1,000 |
| 2,000 | 92.539 s | 2.330 s | 1.704 s | 54.63× | 1.37× | 972/1,000 |
| 3,000 | 184.633 s | 4.334 s | 2.822 s | 65.32× | 1.53× | 971/1,000 |
| 4,000 | 309.831 s | 6.724 s | 4.381 s | 70.72× | 1.54× | 978/1,000 |
| 5,000 | 451.277 s | 9.938 s | 6.289 s | 71.70× | 1.58× | 981/1,000 |
| 6,000 | 611.042 s | 13.595 s | 8.287 s | 73.74× | 1.64× | 981/1,000 |

## Protocol

We used the [Gisette dataset](https://archive.ics.uci.edu/dataset/170/gisette) to distinguish handwritten 4s and 9s. Each example has 5,000 features. With seed 42, we selected 500, 1,000, 1,500, 2,000, 3,000, 4,000, 5,000 and 6,000 training rows. Each larger sample contains the smaller ones. Rows keep their fold assignments and each fold has equal numbers of both classes.

- **Prepared features.** Divide by 1,000. Reuse one distance table across all five folds.
- **Automatic scaling.** Fit a min-max scale on the training portion of each fold. Recompute distances for each split, then once more when fitting the winner on all training rows.

We used the [same hardware and toolchain as the five-way study](../five-way/README.md#what-changed-since-the-first-study) and the trainer at [`343d942`](https://github.com/tpapaz/CUDA-LIBSVM/commit/343d94210116a874a8b03a79e08b1076cdf111ad). Every process had a limit of eight physical CPU cores. Direct LIBSVM could run independent fits across gamma values. With automatic scaling the two reuse methods share one kernel across three costs at a time, so that part of the search uses three solver workers.

One process ran at a time. We rotated the starting size and the order of methods across three rounds. Each method ran first, second and third once per size and scaling mode. The 144 measurements are separate from the [12-pair release test](../five-way/README.md#paired-trials).

The timer starts just before reading the training file. It includes CUDA startup overlapping input, transfers, cross-validation, final training and writing the model and optional scale file. Process launch, waiting for resources and testing the saved model are outside the timer. In [timings.csv](timings.csv), `threads` is the configured limit, `cold` means a fresh process and `input_to_model` is total elapsed time in seconds.

## Prediction checks

For each size and scaling mode, the [report](../../crossover_report.py) checks all nine validation scores against the row predictions. It compares the validation labels, selected parameters, saved models and any scale files across methods and rounds. Identical exports share one prediction check with the upstream LIBSVM tools on 1,000 separate test digits. The test digits never enter training or parameter selection.

All three methods agreed on every validation prediction, winning setting, scale file and test label for each workload. Each method reproduced its model byte for byte across rounds. The saved CUDA models also matched direct LIBSVM byte for byte in all 16 workloads. Separately, we refit each winner with the [public C++ API](../../check_export.cpp). It reproduced all 16 CUDA exports and every test prediction.

**One model differed at the byte level.** With 5,000 automatically scaled rows, the optimized CPU model contained the same 1,628 support vectors in the same order as the other two models. The largest absolute coefficient difference was 8.35 × 10⁻⁹. The intercept differed by 6.40 × 10⁻¹¹. The two files account for the two entries for this workload in [accuracy.csv](accuracy.csv).

We traced this to one pair of training rows. Both optimized methods computed the kernel in double precision. When LIBSVM stored those values in its single-precision solver cache, two of the 25 million entries rounded differently. They represent the same pair in opposite orders. In an untimed check, replacing only those two entries in the CPU kernel with the CUDA values reproduced the direct LIBSVM model byte for byte.

We loaded both models with LIBSVM 3.37 and compared the decision scores on the same 1,000 scaled test digits. The largest absolute change was 3.71 × 10⁻¹⁰. The smallest absolute score was 0.00768, so no score changed sign. Both models classified 981 digits correctly. This checks the observed examples only.

## Reproduction

Follow the [Linux benchmark build instructions](../../README.md#build) with CUDA 13.5.1. Set `ROOT` to the checkout and `OUT` to the directory containing `pilot`, `svm-scale` and `svm-predict`. In a fresh working directory, download the [original UCI archive](https://archive.ics.uci.edu/static/public/170/gisette.zip) as `gisette.zip`.

```sh
python3 "$ROOT/benchmarks/prepare.py" --gisette gisette.zip --crossover
python3 "$ROOT/benchmarks/measure_crossover.py" "$OUT/pilot" runs --release
python3 "$ROOT/benchmarks/crossover_report.py" "$OUT" runs --release
```

Use the same eight physical cores and an available GPU throughout. On shared equipment, append `--prefix` followed by a local resource-checking launcher to the last two commands. Keep logs, raw data, models and machine configuration private. The report writes `timings.csv`, `scores.csv` and `accuracy.csv` under `runs`. The [gallery instructions](../../../docs/figures.md#reproduction) rebuild the plots from the recorded CSV files without a GPU.

The report writes the three CSV files after verifying the predictions. It then checks for identical model bytes across methods. That last check returned a nonzero exit status for the 5,000-row case above. The separate [release criteria](../../five-way-protocol.md#frozen-before-timing) are unchanged.

For the API check, use a separate directory for each size. Link the training file as `prepared.svm` or `automatic.svm` and the matching test file as `prepared.held` or `automatic.held`. Run `check_export` with the mode, winning `C`, winning `gamma` and a new model filename. Compare the output files with the timed CUDA export and the printed labels with `svm-predict`. The label hashes use comma-separated labels in row order, without a trailing newline.

To check the rounding difference, apply the full-training scale to `automatic-5000.svm` and compute the final kernel at `gamma = 2⁻¹¹`. Compare entries after converting each to `float`, as in LIBSVM 3.37's `SVC_Q` cache. The entries at zero-based positions (120, 2812) and (2812, 120) rounded to 0.2261938750743866 on the optimized CPU and 0.2261938601732254 on CUDA. These are adjacent single-precision values on this build.

To reproduce the recorded score difference, scale `automatic.held` with the original LIBSVM 3.37 `svm-scale -r` and the saved 5,000-row range. It prints six significant digits per feature. The bundled scaler now prints up to 17, which can change the last digits of the scores. Prediction checks are outside the timed interval. LIBSVM maps 24 features missing from that range to zero. Call `svm_predict_values` on each scaled row with both models. Compare the two scores before applying the zero threshold.
