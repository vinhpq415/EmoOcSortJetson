"""Deterministic OC-SORT microbenchmark and reference-output recorder."""
import argparse
import cProfile
import json
import os
import pstats
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

from emo_ocsort.tracker import DEFAULT_OCSORT, OCSortTracker


def detections(seed=1729, frames=240, objects=30):
    """Return deterministic 1080p detections with 30 moving objects and clutter."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform([80, 80], [1840, 1000], size=(objects, 2))
    velocity = rng.uniform([-2.0, -1.2], [2.0, 1.2], size=(objects, 2))
    sizes = rng.uniform([30, 35], [100, 130], size=(objects, 2))
    result = []
    for frame in range(frames):
        centers += velocity
        centers[:, 0] = np.clip(centers[:, 0], 50, 1870)
        centers[:, 1] = np.clip(centers[:, 1], 50, 1030)
        rows = []
        for (cx, cy), (w, h) in zip(centers, sizes):
            jx, jy = rng.normal(0, 1.5, 2)
            rows.append([cx + jx - w / 2, cy + jy - h / 2,
                         cx + jx + w / 2, cy + jy + h / 2,
                         float(rng.uniform(.72, .99))])
        for _ in range(18):
            cx, cy = rng.uniform([0, 0], [1920, 1080])
            w, h = rng.uniform(25, 100), rng.uniform(30, 120)
            rows.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2,
                         float(rng.uniform(.31, .75))])
        result.append(np.asarray(rows, dtype=np.float64))
    return result


def run_sequence(k, frames=240, seed=1729, cfg=None, replay=None):
    dets = replay if replay is not None else detections(seed, frames)
    tracker = OCSortTracker(**(cfg or {}))
    # EMO: keep import/BLAS warm-up outside the measured interval.
    for i, det in enumerate(dets[:min(20, len(dets))]):
        if i % (k + 1) == 0:
            tracker.update(det, (1080, 1920))
        else:
            tracker.skip()
    for n in (1, 2, 5, 10):
        tracker.advance(n)
    tracker = OCSortTracker(**(cfg or {}))
    outputs, timings = [], {"update": [], "skip": [], "advance": [], "live_tracks": []}
    period = k + 1
    for i, det in enumerate(dets):
        start = time.perf_counter()
        if i % period == 0:
            out = tracker.update(det, (1080, 1920))
            timings["update"].append(time.perf_counter() - start)
        else:
            out = tracker.skip()
            timings["skip"].append(time.perf_counter() - start)
        outputs.append(np.asarray(out).tolist())
        timings["live_tracks"].append(len(tracker.t.trackers))
    # Exercise advance independently with a fresh warmed tracker.
    for n in (1, 2, 5, 10):
        tracker = OCSortTracker(**(cfg or {}))
        for det in dets[:8]:
            tracker.update(det, (1080, 1920))
        start = time.perf_counter()
        tracker.advance(n)
        timings["advance"].append((n, time.perf_counter() - start))
    return outputs, timings


def summarize(values):
    a = np.asarray(values, dtype=float) * 1000
    return {"calls": int(a.size), "mean_ms": float(a.mean()) if a.size else 0.0,
            "p95_ms": float(np.percentile(a, 95)) if a.size else 0.0}


def benchmark_one(k, frames, seed, vectorized, repeat, profile=False, replay=None,
                  skip_oru=DEFAULT_OCSORT["skip_oru"]):
    all_times = {"update": [], "skip": [], "advance": {1: [], 2: [], 5: [], 10: []}, "live_tracks": []}
    reference = None
    cfg = {"vectorized": vectorized, "skip_oru": bool(skip_oru)}
    for rep in range(repeat):
        if profile and rep == 0:
            profiler = cProfile.Profile()
            profiler.enable()
            ref, timing = run_sequence(k, frames, seed, cfg, replay)
            profiler.disable()
            pstats.Stats(profiler).sort_stats("cumtime").print_stats(30)
        else:
            ref, timing = run_sequence(k, frames, seed, cfg, replay)
        reference = ref
        for key in ("update", "skip"):
            all_times[key].extend(timing[key])
        all_times["live_tracks"].extend(timing["live_tracks"])
        for n, value in timing["advance"]:
            all_times["advance"][n].append(value)
    report = {"seed": seed, "frames": frames, "k": k, "skip_oru": bool(skip_oru),
              "repeat": repeat, "vectorized": vectorized, "timings": {
                  "update": summarize(all_times["update"]),
                  "skip": summarize(all_times["skip"]),
                  "advance": {str(n): summarize(v) for n, v in all_times["advance"].items()}},
              "live_tracks": {"mean": float(np.mean(all_times["live_tracks"])),
                              "max": int(np.max(all_times["live_tracks"]))}}
    return report, reference


def _format_sweep_markdown(reports):
    lines = [
        "# Benchmark tracker theo k (live tracks & thời gian skip)",
        "",
        "| k | live_tracks mean | live_tracks max | skip mean (ms) | skip p95 (ms) | update mean (ms) | update p95 (ms) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rep in reports:
        lt = rep["live_tracks"]
        sk = rep["timings"]["skip"]
        up = rep["timings"]["update"]
        lines.append(
            f"| {rep['k']} | {lt['mean']:.2f} | {lt['max']} | "
            f"{sk['mean_ms']:.3f} | {sk['p95_ms']:.3f} | {up['mean_ms']:.3f} | {up['p95_ms']:.3f} |"
        )
    if len(reports) >= 2:
        ordered = sorted(reports, key=lambda r: r["k"])
        first, last = ordered[0], ordered[-1]
        means = [r["live_tracks"]["mean"] for r in ordered]
        non_decreasing = all(b >= a for a, b in zip(means, means[1:]))
        delta = last["live_tracks"]["mean"] - first["live_tracks"]["mean"]
        if non_decreasing and delta > 0.5:
            verdict = (
                f"Xác nhận giả thuyết: live_tracks mean tăng theo k "
                f"({first['live_tracks']['mean']:.2f} ở k={first['k']} → "
                f"{last['live_tracks']['mean']:.2f} ở k={last['k']})."
            )
        else:
            verdict = (
                f"Bác giả thuyết \"k lớn → nhiều track sống hơn\": live_tracks mean ở "
                f"k={first['k']} là {first['live_tracks']['mean']:.2f} so với "
                f"{last['live_tracks']['mean']:.2f} ở k={last['k']} (chênh lệch {delta:+.2f})."
            )
        lines.extend(["", f"**Kết luận:** {verdict}"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--ks", type=int, nargs="+", help="run a sweep over multiple k values (e.g. 2 3 4 5 6)")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--vectorized", action="store_true", help="benchmark the opt-in batched predict/skip path")
    parser.add_argument("--skip_oru", type=lambda s: s.lower() in ("1", "true", "yes"),
                        default=DEFAULT_OCSORT["skip_oru"],
                        help="True = exact/original ORU, False = fast ORU (default False)")
    parser.add_argument("--replay", type=Path, help="optional per-frame detection-cache .npz")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--references", type=Path)
    args = parser.parse_args()
    if args.k < 0 or (args.ks and any(k < 0 for k in args.ks)):
        raise SystemExit("--k/--ks must be non-negative")
    replay = None
    if args.replay:
        with np.load(args.replay) as cache:
            replay = [np.asarray(cache[k], dtype=np.float64) for k in sorted(cache.files, key=lambda x: int(x))]
        args.frames = len(replay)
    if args.ks:
        reports = []
        for k in args.ks:
            report, _ = benchmark_one(k, args.frames, args.seed, args.vectorized, args.repeat,
                                      args.profile, replay, skip_oru=args.skip_oru)
            reports.append(report)
        md_text = _format_sweep_markdown(reports)
        output = args.output or Path("outputs/bench_tracker/k_sweep.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
        md_path = output.with_suffix(".md")
        md_path.write_text(md_text, encoding="utf-8")
        print(md_text, end="")
        return

    report, reference = benchmark_one(args.k, args.frames, args.seed, args.vectorized, args.repeat,
                                      args.profile, replay, skip_oru=args.skip_oru)
    suffix = "vectorized" if args.vectorized else "baseline"
    output = args.output or Path(f"outputs/bench_tracker/{suffix}.json")
    references = args.references or Path(f"outputs/bench_tracker/{suffix}_references.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    references.parent.mkdir(parents=True, exist_ok=True)
    references.write_text(json.dumps(reference, separators=(",", ":")) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
