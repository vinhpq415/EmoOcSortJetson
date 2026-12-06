# Vectorized OC-SORT Kalman path

The original per-track implementation remains the default. Set `vectorized=True` on
`OCSortTracker`, or pass `--vectorized True` to `run_single.py` and `run_multi.py`, to enable
batched 7-state prediction, skipped-frame prediction, and closed-form advance. Matched 7-state,
4-measurement updates use a specialized solve-based update. This implementation adds no package
dependencies.

## One-command workflow

Run the local equivalence scenarios and all four baseline/vectorized microbenchmarks with one
command:

```sh
python tools/run_vectorized_kalman.py
```

Run the full workflow, including the Phase 4 Orin matrix, summary generation, and exact comparison
of offline HOTA, IDSW, FP, and FN against the existing `jetson_trt` baseline, on the Jetson:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python tools/run_vectorized_kalman.py --orin
```

The default Orin output phase is `jetson_trt_vec`; change it with `--phase <name>`. The local
workflow accepts `--repeat`, `--frames`, and `--replay <cache.npz>`. Use `--skip-equivalence` or
`--skip-benchmarks` to omit a local stage. `--orin` also runs
`run_phase4.py rt1 ksweep off7 --vectorized --force`, then calls `summarize_multi.py` and compares
the per-stream offline metrics.

## Individual commands

Run the equivalence matrix directly:

```sh
python tools/check_equivalence.py
```

Run one baseline benchmark and its vectorized counterpart for each k value:

```sh
python tools/bench_tracker.py --repeat 5 --k 3 --output outputs/bench_tracker/base_k3.json --references outputs/bench_tracker/base_k3_refs.json
python tools/bench_tracker.py --repeat 5 --k 3 --vectorized --output outputs/bench_tracker/vec_k3.json --references outputs/bench_tracker/vec_k3_refs.json
python tools/bench_tracker.py --repeat 5 --k 6 --output outputs/bench_tracker/base_k6.json --references outputs/bench_tracker/base_k6_refs.json
python tools/bench_tracker.py --repeat 5 --k 6 --vectorized --output outputs/bench_tracker/vec_k6.json --references outputs/bench_tracker/vec_k6_refs.json
```

To replay a cached sequence instead of seeded synthetic detections, add
`--replay outputs/dets_cache/<tag>/VNTraffic.npz`. Each report contains update and skip mean/p95,
advance timings for n = 1, 2, 5, 10, and mean/maximum live tracker counts. Keep the input,
repetition count, and k the same when comparing paths.

| Path | k | Update mean / p95 (ms) | Skip mean / p95 (ms) | Advance n=1/2/5/10 (ms) | Mean / max tracks |
|---|---:|---:|---:|---:|---:|
| Baseline | 3 | Pending measurement | Pending measurement | Pending measurement | Pending measurement |
| Vectorized | 3 | Pending measurement | Pending measurement | Pending measurement | Pending measurement |
| Baseline | 6 | Pending measurement | Pending measurement | Pending measurement | Pending measurement |
| Vectorized | 6 | Pending measurement | Pending measurement | Pending measurement | Pending measurement |

## Skip cost notes

Each skipped frame still visits every live tracker, records a missing-frame marker in the Kalman
observation history for ORU, and appends a predicted box to per-track history. Work per skipped
frame therefore depends on the number of live trackers. In V1, skipped frames do not age tracks
toward `max_age`; a larger k can keep more trackers alive in real time. The benchmark reports live
tracker counts to distinguish that effect from per-frame work that grows with history length. The
batched path reduces per-track 7x7 prediction operations while preserving history behavior. Orin
measurements are still needed to determine whether live-track growth explains the observed
2.0-to-4.8 ms increase and whether the 0.5 ms target is met.
