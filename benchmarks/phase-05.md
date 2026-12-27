# Comparing five SVM workflows on Gisette

The [current comparison](results/five-way/README.md) repeats the [original Phase 5 study](results/phase-05/README.md) with CUDA 13.5.1 for v2. The CUDA worker starts the runtime while reading the input, just like the training command. The CPU and GPU paths share the distance correction. All native workers, including the direct LIBSVM baseline, use the same higher-precision model writer. We checked the recorded results with upstream LIBSVM 3.37 tools. The bundled `svm-scale` now writes up to 17 significant digits per feature. Scaling the test rows happens after timing. The solver and `svm-predict` are unchanged.

## Frozen before timing

Use the [historical sample](README.md#sample-input) to exercise every solver once. Take the first 60 rows per class, use 50 for training with round-robin stratified folds and hold out the other 10. Test the original 110-pair preset separately on these 100 training examples. This checks functionality on a balanced subset.

For the two primary studies use raw [UCI Gisette](https://archive.ics.uci.edu/dataset/170/gisette) and the existing crossover inputs. Fix seed 42, five saved stratified folds, C ∈ {0.5, 2, 8}, gamma ∈ {2⁻¹⁵, 2⁻¹³, 2⁻¹¹}, RBF C-SVC, tolerance 0.001. Break ties by smaller C, then smaller gamma. Use the 1,000 labelled validation rows only after selection.

* Prepared uses a stratified 4,000-row sample divided by 1,000.
* Automatic uses all 6,000 training rows. Learn min/max on each fold's training partition. Transform to [−1, 1], map constants to zero and allow extrapolation. Learn a fresh range on the full training split for final fitting.

Use one GPU and an eight-core budget throughout. Run the optimized OpenBLAS CPU and CUDA implementations with double-precision distances and the same LIBSVM 3.37 solver. Start a fresh process for every measurement. Alternate CPU first on odd trials and CUDA first on even trials for 12 pairs per workload. Time reading training inputs through writing the final model and any scaler, including initialization inside that interval, preprocessing, transfers, cross-validation and refit. Exclude prediction checks. Compare each saved model with the in-memory results using the bundled prediction tools. Repeated identical exports can share one check.

For each workload require **both** a median paired CPU/CUDA ratio ≥ 1.20 and at least 11 CUDA wins out of 12. Report all ratios and the interval from second-smallest to second-largest. Allow at most one fewer correct held-out prediction than CPU. Require zero differences between native and exported CUDA predictions. Compare every candidate against direct LIBSVM and investigate any selection differences. A miss on either workload keeps the release on hold.

For context run direct LIBSVM once per workload with independent fits in parallel, one CPU run rebuilding distances and kernels for every candidate, and three runs each of ThunderSVM (revision 5c6a056, standard single-precision kernel build) and cuML 25.10 (double inputs). The external Python adapters use their own model formats and exclude module imports. These comparisons are descriptive. No external solver contributes to the release ratio. Keep failed attempts separate and never use them to calculate speedups.

## Reproduce the Linux measurements

Download the [sample input](README.md#sample-input) to `build/train_set` first. Use a fresh private directory under the ignored `build/` tree, an available GPU and an eight-core CPU allocation. All workers run sequentially. Follow the [build guide](README.md) and use Python 3.10. Set `CUDA13` to the CUDA 13.5.1 toolkit root for v2. Use a compatible driver and keep CUDA 11.7 on PATH for the pinned ThunderSVM build. cuML uses its own CUDA 12 wheels. Change both architecture flags together for other GPUs.

```sh
root=$PWD
mkdir -p build/study
cd build/study
ln -s "$root/build/train_set" train_set
cmake -S "$root" -B out -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_COMPILER="$CUDA13/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA13"
cmake --build out -j2
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ctest --test-dir out --output-on-failure

curl -fL https://codeload.github.com/Xtra-Computing/thundersvm/tar.gz/5c6a056ac7f474b085d5415c81c5d48a1419642a -o thunder.tar.gz
echo 'd5f9b63c2a6f4b5fdf5a33b6a7f5dfcdf8d8a2b8bf1e4c0d908d3dd130182642  thunder.tar.gz' | sha256sum -c -
mkdir thunder
tar xf thunder.tar.gz -C thunder --strip-components=1
cmake -S thunder -B thunder/build -DUSE_CUDA=ON -DUSE_DOUBLE=OFF \
  -DCMAKE_BUILD_TYPE=Release -DCUDA_NVCC_FLAGS=-arch=sm_86 -DCMAKE_EXPORT_NO_PACKAGE_REGISTRY=ON
cmake --build thunder/build --target thundersvm -j2

python3 -m venv env
env/bin/python -m pip install --upgrade pip
env/bin/python -m pip install --only-binary=:all: --extra-index-url https://pypi.nvidia.com \
  -r "$root/benchmarks/requirements-study.txt"
env/bin/python -m pip check
export PYTHONPATH="$PWD/thunder/python"
study="$root/benchmarks/study.py"
env/bin/python "$study" check
env/bin/python "$study" small
```

Check supports an explicit physical GPU index via `--device` (default 0). Use the same index throughout. The driver sets `CUDA_VISIBLE_DEVICES` per worker, then confirms each GPU process has memory allocated on that physical device via NVML. For CPU allocation or resource monitoring, append `--prefix` followed by a local wrapper command to each mode. The wrapper must preserve the allocation and propagate exit status. Check available memory before each job on a shared machine. Use one fresh study directory per build, environment and dataset. Repeating a mode resumes completed trials, retaining failed directories for inspection.

```sh
curl -fL https://archive.ics.uci.edu/static/public/170/gisette.zip -o gisette.zip
env/bin/python "$root/benchmarks/prepare.py" --gisette gisette.zip --release
env/bin/python "$study" full
env/bin/python "$study" collect
```

The small run exercises the five methods plus the reuse control. The original CLI grid uses its own seeded folds and is checked separately. For each distinct timed CUDA export, collection refits the chosen C and gamma with the public C++ API and requires identical model and scaler bytes. It compares `Result::predict` on unscaled validation rows (already converted to the prescribed units for prepared features) against the bundled prediction tools on the measured export. The adapters record external in-memory predictions. Their exported models are timed but do not enter the LIBSVM compatibility check.

## Rebuild tables and the chart offline

On a workstation with Python 3.10+ and Matplotlib, run the following from the repository root. No GPU or benchmark environment is needed.

```sh
python benchmarks/study.py figures --output build/comparison
```

The default combines the [new timings](results/five-way/timings.csv) with the [shared scores and prediction tables](results/phase-05/README.md#prediction-checks). It rechecks the schedule, candidate grid, counts and labels before generating `summary.csv`, `pairs.csv`, `release.csv` and `paired.png`. To analyze a fresh collection, add `--results build/study/results`. For the earlier comparison, use `--results benchmarks/results/phase-05`.

Record the hardware, versions, source revision, changes and exceptions for a new run using the [manifest](results/phase-05/manifest.json) and [attempt log](results/phase-05/attempts.csv) as templates. Keep paths, process IDs, raw logs, environment dumps, source datasets and serialized models private.

## Reading the CSV files

- Each timings row covers one fresh process. Times are seconds. For current CUDA runs, `load` includes the first runtime call, which overlaps file reading. Search includes preprocessing and solver work after loading. Columns within search overlap the search total. Fit is the final solve. Total also includes creating final feature rows, preparing the final kernel if needed, and saving. Blank fields mean the implementation does not expose that stage. CPU-repeat rebuilds distances per candidate, limiting concurrent fits to five for prepared data and one for automatic scaling. Its elapsed difference includes this scheduling cost.
- Peak RAM is sampled Linux process VmHWM. GPU memory is sampled per-process NVML usage including the context. Polling at 25 ms (1 ms for small) can miss brief peaks. External processes include Python imports and held-out predictions in memory observations. CUDA solver time in the external adapters includes host/device movement and prediction. External startup before input reading, data loaders and serialization formats differ. Compare total times as implementation-specific workflows.
- In `scores.csv`, cv identifies the prediction column in the corresponding *-cv.csv. Rows use zero-based source IDs. Held and api in `timings.csv` identify columns in *-held.csv in validation-file order. Identical vectors share a column within one file. Blank api means that only the CUDA library is checked through its public API. The original preset’s fold IDs refer to positions in small.svm.
- All successful trials appear in timings. Compare individual pairs before interpreting medians. A ratio greater than one favors CUDA. The second-to-penultimate interval is an order-statistic summary, with no assumption that timings are normally distributed.
