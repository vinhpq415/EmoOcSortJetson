# OC-SORT vector Kalman path

The original per-track implementation remains the default. Pass `vectorized=True` to
`OCSortTracker` (or `--vectorized True` to `run_single.py` / `run_multi.py`) to use batched
7-state predict, skip, and closed-form advance. Matched 7-state/4-measurement updates use the
specialized solve-based path. No new package is required.

## Equivalence and microbenchmarks

Run these commands in the project environment, first with the default path and then with
`--vectorized`:

```sh
python tools/check_equivalence.py
python tools/bench_tracker.py --repeat 5 --k 3 --output outputs/bench_tracker/base_k3.json --references outputs/bench_tracker/base_k3_refs.json
python tools/bench_tracker.py --repeat 5 --k 6 --output outputs/bench_tracker/base_k6.json --references outputs/bench_tracker/base_k6_refs.json
python tools/bench_tracker.py --repeat 5 --k 3 --vectorized --output outputs/bench_tracker/vec_k3.json --references outputs/bench_tracker/vec_k3_refs.json
python tools/bench_tracker.py --repeat 5 --k 6 --vectorized --output outputs/bench_tracker/vec_k6.json --references outputs/bench_tracker/vec_k6_refs.json
```

To replay a cached sequence instead of seeded synthetic detections, pass
`--replay outputs/dets_cache/<tag>/VNTraffic.npz`. The report includes update/skip mean and p95,
advance timings for n = 1, 2, 5, 10, and mean/maximum live tracker counts. Use the same input,
`--repeat`, and k for both implementations.

| Path | k | update mean / p95 (ms) | skip mean / p95 (ms) | advance n=1/2/5/10 (ms) | mean / max tracks |
|---|---:|---:|---:|---:|---:|
| baseline | 3 | pending measurement | pending measurement | pending measurement | pending measurement |
| vectorized | 3 | pending measurement | pending measurement | pending measurement | pending measurement |
| baseline | 6 | pending measurement | pending measurement | pending measurement | pending measurement |
| vectorized | 6 | pending measurement | pending measurement | pending measurement | pending measurement |

For the Orin pipeline comparison, use separate output phases so the reference data stays intact:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python tools/run_phase4.py rt1 ksweep off7 --phase jetson_trt_vec --vectorized --force
python tools/summarize_multi.py --phase jetson_trt_vec
```

Compare `OFF_B3_k3_fast` metrics from `jetson_trt_vec` with the existing
`outputs/jetson_trt/OFF_B3_k3_fast` metrics. Keep detector settings and cached detections fixed.
Record HOTA, IDSW, FP, and FN alongside `ms_est`, `ms_track`, drop%, p95 latency, and throughput.

## Skip cost notes

The skip path must still visit each live tracker. It also records a missing-frame marker in the
Kalman observation history (needed by ORU) and appends a predicted box to per-track history. Thus
the work per skip is proportional to the live tracker count. In V1, skipped frames do not age
tracks toward `max_age`; a larger k can therefore leave more trackers alive in real time. The
benchmark records live tracker counts so measurements can distinguish that change from a
per-frame cost that grows with history length. The batched path removes per-track 7x7 prediction
operations, but deliberately preserves these history semantics. The target device run is needed
to confirm whether live-track growth explains the observed 2.0-to-4.8 ms increase and whether
the batching meets the 0.5 ms target.
