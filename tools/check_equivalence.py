"""Compare the opt-in batched Kalman paths with the original per-track path."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

from emo_ocsort.tracker import OCSortTracker
from bench_tracker import detections


def build_case(seed, kind, k, frames=100):
    dets = detections(seed=seed, frames=frames)
    if kind == "empty":
        return [d[:0] for d in dets]
    if kind == "single":
        return [d[:1] for d in dets]
    if kind == "gaps":
        # Drop the first five objects for a run, then let them reappear.
        return [np.concatenate((d[5:],), axis=0) if 25 <= i % 70 < 42 else d
                for i, d in enumerate(dets)]
    if kind == "detect":
        return dets
    return [d if i % (k + 1) == 0 else d[:0] for i, d in enumerate(dets)]


def run(dets, cfg, advance_every=0, sparse_k=None):
    tracker = OCSortTracker(**cfg)
    outputs = []
    for i, frame in enumerate(dets):
        if sparse_k is not None and i % (sparse_k + 1):
            out = tracker.skip()
        else:
            out = tracker.update(frame, (1080, 1920))
        outputs.append(out.copy())
        if advance_every and (i + 1) % advance_every == 0:
            tracker.advance((1, 2, 5, 10)[(i // advance_every) % 4])
    return outputs


def assert_same(reference, candidate, label):
    if len(reference) != len(candidate):
        raise AssertionError(f"{label}: frame count changed")
    for frame, (a, b) in enumerate(zip(reference, candidate)):
        if a.shape != b.shape:
            raise AssertionError(f"{label}: output shape differs at frame {frame}: {a.shape} != {b.shape}")
        if a.size and (not np.array_equal(a[:, 4], b[:, 4]) or
                       not np.allclose(a[:, :4], b[:, :4], rtol=0, atol=1e-6)):
            raise AssertionError(f"{label}: IDs or boxes differ at frame {frame}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 73, 1729])
    args = parser.parse_args()
    checked = 0
    for seed in args.seeds:
        for mode in ("V0", "V1", "V2"):
            for oru in (True, False):
                cfg = {"skip_mode": mode, "skip_oru": oru}
                for kind in ("detect", "sparse", "gaps", "empty", "single"):
                    for k in ((2, 3, 6) if kind == "sparse" else (3,)):
                        dets = build_case(seed, kind, k)
                        cadence = k if kind == "sparse" else None
                        ref = run(dets, {**cfg, "vectorized": False}, advance_every=17, sparse_k=cadence)
                        got = run(dets, {**cfg, "vectorized": True}, advance_every=17, sparse_k=cadence)
                        assert_same(ref, got, f"seed={seed},mode={mode},oru={oru},case={kind},k={k}")
                        checked += 1
    print(f"equivalence passed: {checked} scenarios")


if __name__ == "__main__":
    main()
