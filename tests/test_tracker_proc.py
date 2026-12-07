import json
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from emo_ocsort.multistream import MultiStreamRunner
from emo_ocsort.tracker import DEFAULT_OCSORT, OCSortTracker
from emo_ocsort.tracker_proc import TrackerProcessPool, TrackerWorkerError


def tracker_config():
    return {**DEFAULT_OCSORT, "skip_mode": "V1", "skip_oru": False}


def make_detections(rng, step):
    count = int(rng.integers(0, 7))
    if count == 0:
        return np.empty((0, 6), dtype=np.float32)
    x1 = rng.uniform(0, 300, size=count)
    y1 = rng.uniform(0, 180, size=count)
    widths = rng.uniform(20, 90, size=count)
    heights = rng.uniform(15, 70, size=count)
    return np.column_stack((x1, y1, x1 + widths, y1 + heights,
                            rng.uniform(0.35, 0.99, size=count),
                            np.full(count, 2 + (step % 2)))).astype(np.float32)


class SyntheticDetector:
    def __init__(self, frames):
        self.frame_ids = {id(frame): i for i, frame in enumerate(frames)}
        self.last_timing = {"infer_ms": 0.0}

    def __call__(self, frames):
        outputs = []
        for frame in frames:
            fid = self.frame_ids[id(frame)]
            x = 10 + fid * 1.5
            outputs.append(np.asarray([[x, 20, x + 45, 58, 0.9, 2],
                                       [180, 80 + fid * 0.2, 220, 125 + fid * 0.2, 0.8, 7]],
                                      dtype=np.float32))
        self.last_timing = {"infer_ms": 0.0, "batch": len(frames)}
        return outputs


def synthetic_frames(count):
    frames = []
    for i in range(count):
        frame = np.zeros((160, 320, 3), dtype=np.uint8)
        frame[0, 0, 0] = i
        frames.append(frame)
    return frames


def normalize_track_ids(tracks):
    """Normalize arbitrary ID labels while preserving identity continuity."""
    values = np.asarray(tracks).copy()
    mapping = {}
    for row in values:
        original = int(row[4])
        mapping.setdefault(original, len(mapping))
        row[4] = mapping[original]
    return values


def normalize_mot_ids(contents):
    mapping = {}
    lines = []
    for line in contents.decode("utf-8").splitlines():
        fields = line.split(",")
        identity = int(fields[1])
        mapping.setdefault(identity, len(mapping))
        fields[1] = str(mapping[identity])
        lines.append(",".join(fields))
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


class TrackerProcessEquivalenceTests(unittest.TestCase):
    def test_seeded_500_operation_sequence_matches_local_tracker(self):
        rng = np.random.default_rng(20261126)
        cfg = tracker_config()
        local = OCSortTracker(**cfg)
        pool = TrackerProcessPool(1, cfg)
        remote = pool.trackers[0]
        try:
            for step in range(500):
                action = rng.choice(("update", "skip", "advance"), p=(0.58, 0.30, 0.12))
                if action == "update":
                    dets = make_detections(rng, step)
                    expected = local.update(dets, (240, 400))
                    actual = remote.update(dets, (240, 400))
                    np.testing.assert_array_equal(normalize_track_ids(actual), normalize_track_ids(expected),
                                                   err_msg=f"update at step {step}")
                elif action == "skip":
                    np.testing.assert_array_equal(normalize_track_ids(remote.skip()),
                                                  normalize_track_ids(local.skip()),
                                                  err_msg=f"skip at step {step}")
                else:
                    gap = int(rng.integers(1, 5))
                    closed_form = bool(rng.integers(0, 2))
                    remote.advance(gap, closed_form)
                    local.advance(gap, closed_form)
        finally:
            pool.close()
        self.assertTrue(all(not proc.is_alive() for proc in pool.processes))


class TrackerProcessLifecycleTests(unittest.TestCase):
    def test_killed_worker_is_reported_and_cleaned_up(self):
        pool = TrackerProcessPool(1, tracker_config())
        proc = pool.processes[0]
        proc.terminate()
        proc.join(timeout=2)
        try:
            with self.assertRaises(TrackerWorkerError):
                pool.trackers[0].send_skip()
        finally:
            pool.close()
        self.assertFalse(proc.is_alive())

    def test_worker_exception_is_reported_and_process_exits(self):
        pool = TrackerProcessPool(1, tracker_config())
        proc, remote = pool.processes[0], pool.trackers[0]
        remote._send("invalid-command")
        deadline = time.monotonic() + 5
        failed = False
        try:
            while time.monotonic() < deadline:
                try:
                    remote.poll_results()
                except TrackerWorkerError:
                    failed = True
                    break
                if not proc.is_alive():
                    break
                time.sleep(0.01)
        finally:
            pool.close()
        self.assertTrue(failed)
        self.assertFalse(proc.is_alive())

    def test_keyboard_interrupt_context_cleans_workers(self):
        pool = TrackerProcessPool(2, tracker_config())
        processes = list(pool.processes)
        with self.assertRaises(KeyboardInterrupt):
            with pool:
                raise KeyboardInterrupt
        self.assertTrue(all(not proc.is_alive() for proc in processes))


class MultiStreamProcessIntegrationTests(unittest.TestCase):
    def test_offline_max_frames_raw_mot_bytes_match_with_detection_cache(self):
        import run_multi

        frames = synthetic_frames(24)
        detector = SyntheticDetector(frames)
        cache = {i + 1: detector([frame])[0] for i, frame in enumerate(frames)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "sequences.json"
            data.write_text(json.dumps({"sequences": {"Toy": {"fps": 30}}}))
            argv_base = ["run_multi.py", "--mode", "offline", "--streams", "2",
                         "--offsets", "0", "0", "--seq", "Toy", "--max_frames", "24",
                         "--use_cache", "--policy", "periodic_est", "--k", "3",
                         "--skip_oru", "False", "--async_gpu", "1", "--cuda_graph", "0",
                         "--precision", "fp32",
                         "--switch_interval", "0"]
            patches = (
                patch.object(run_multi, "predecode", return_value=(frames, 0.0)),
                patch.object(run_multi.paths, "sequences_json", return_value=data),
                patch.object(run_multi.paths, "output_root", return_value=root / "outputs"),
                patch.object(run_multi.dets_cache, "load", return_value=cache),
            )
            for exp, tracker_procs in (("local", "0"), ("remote", "1")):
                with self.subTest(tracker_procs=tracker_procs):
                    with ExitStack() as stack:
                        for patcher in patches:
                            stack.enter_context(patcher)
                        stack.enter_context(patch.object(
                            sys, "argv", argv_base + ["--exp", exp, "--tracker_procs", tracker_procs]
                        ))
                        run_multi.main()
            local = root / "outputs" / "phase4" / "local" / "raw" / "s0.txt"
            remote = root / "outputs" / "phase4" / "remote" / "raw" / "s0.txt"
            self.assertEqual(normalize_mot_ids(local.read_bytes()), normalize_mot_ids(remote.read_bytes()))
            self.assertEqual(
                normalize_mot_ids((root / "outputs" / "phase4" / "local" / "raw" / "s1.txt").read_bytes()),
                normalize_mot_ids((root / "outputs" / "phase4" / "remote" / "raw" / "s1.txt").read_bytes()),
            )


if __name__ == "__main__":
    unittest.main()
