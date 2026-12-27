# Archived development experiments

These folders record the chronological engineering milestones that shaped CUDA-LIBSVM v2 during development. They are kept for transparency and reproducibility, not as the current release benchmarks.

For current `2.0.0-rc.1` measurements (CUDA 13.5.1, numerical precision fixes and 17-digit export/scaling), see:

- [Three-method scaling study](../results/scaling/README.md) — direct LIBSVM, optimized CPU and CUDA v2 from 500 to 6,000 Gisette rows.
- [Five-way comparison](../results/five-way/README.md) — direct LIBSVM, optimized CPU, CUDA v2, cuML and ThunderSVM.
- [CUDA 12.9 vs. 13.5.1 release study](../results/release/README.md) — pre-precision-fix toolkit comparison (source of the memory plot).

## Milestone index

| Milestone | Scope | Decision settled |
| --- | --- | --- |
| [pilot-01](pilot-01/README.md) | Phases 1–2 · Initial FP64 kernel reuse pilot (CUDA 11.7, 4 threads, search only) on the v1.2 sample and 4,000 Gisette rows | Confirmed reuse drove the main speedup (4.90× over rebuilding on CPU) and flagged CUDA 11.7 startup (0.644 s) and serial CPU solving (1.359 s) as bottlenecks. |
| [pilot-02](pilot-02/README.md) | Phase 2 follow-up · Thread scaling (4/8/16) and cold vs. warm repeats (CUDA 11.7) | Established persistent CUDA context reuse across sequential calls (init dropped from 656 ms to 0.33 ms on the second pass). |
| [pilot-03](pilot-03/README.md) | Phase 2 · Serial vs. OpenMP-parallel CV fits (CUDA 11.7, 4/8/16 threads) | Adopted parallel CV fitting across `(C, fold)` per `gamma`, roughly halving first-search time on both backends. |
| [phase-03](phase-03/README.md) | Phase 3 · Per-fold min-max scaling and RBF model export with serial refitting (CUDA 11.7, 16 threads) | Verified leakage-free scaling and byte-identical CPU/CUDA exports; showed serial final refitting took 87% of automatic-scaling runtime. |
| [refits](refits/README.md) | Phase 3 · Final fit strategies: serial vs. OpenMP (A) vs. precomputed kernel (B) (CUDA 11.7, 16 threads) | Adopted **precomputed kernel (B)** with support-vector remapping, cutting CUDA automatic-scaling time by 13.65 s relative to A. |
| [crossover](crossover/README.md) | Phase 3 · Two-method CPU/CUDA crossover on 2,000/4,000/6,000 Gisette rows (CUDA 11.7, 8 threads) | Confirmed warm CUDA won all 18 pairs while cold CUDA 11.7 lagged at 4,000 prepared rows (0.86×), motivating startup optimization. |
| [phase-04.md](phase-04.md) | Phase 4 checkpoint · C++17 library, `cuda-libsvm` CLI, Linux/Windows CPU checks and CI | Verified standalone library/CLI packaging without OpenBLAS or Python runtime dependencies and with no CPU fallback in the CLI. |
| [phase-05](phase-05/README.md) | Phase 5 · Initial five-way Gisette study (CUDA 11.7, 8 threads) | Held the release on CUDA 11.7 (0.855× on 4,000 prepared rows). Also stores the shared input hashes, scores, CV/held-out prediction tables and 110-grid check reused by the current five-way study. |
| [startup](startup/README.md) | Phase 5 follow-up · CUDA 11.7 vs. 12.9, LAZY/EAGER loading controls and overlapped initialization | Adopted **CUDA 12.9+ with CUDA initialization overlapped with input reading**, passing both release criteria (1.284×–1.302× prepared, 1.624× automatic). |

> **Note:** `benchmarks/archive/phase-05/` is still read by `benchmarks/study.py` and `benchmarks/figures.py` for the shared candidate scores, fold predictions, held-out predictions and input checksums that matched byte for byte in the current [five-way study](../results/five-way/README.md).
