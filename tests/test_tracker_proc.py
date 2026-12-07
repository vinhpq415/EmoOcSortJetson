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
    def test_pool_warmup_and_ping_leave_clean_tracker_state(self):
        cfg = tracker_config()
        pool = TrackerProcessPool(2, cfg)
        try:
            self.assertGreaterEqual(pool.startup_s, 0.0)
            self.assertGreaterEqual(pool.warmup_s, 0.0)
            self.assertEqual(len(pool.ping_ms_per_worker), 2)
            rtts = pool.ping()
            self.assertEqual(len(rtts), 2)
            self.assertTrue(all(rtt >= 0.0 for rtt in rtts))

            local = OCSortTracker(**cfg)
            dets = np.asarray([[10.0, 20.0, 55.0, 60.0, 0.9, 2.0]], dtype=np.float32)
            expected = local.update(dets, (160, 320))
            actual = pool.trackers[0].update(dets, (160, 320))
            np.testing.assert_array_equal(normalize_track_ids(actual), normalize_track_ids(expected))
        finally:
            pool.close()
        self.assertTrue(all(not proc.is_alive() for proc in pool.processes))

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

    def test_worker_killed_mid_run_raises_and_cleans_all_workers(self):
        frames = synthetic_frames(30)
        base_det = SyntheticDetector(frames)
        pool = TrackerProcessPool(2, tracker_config())
        processes = list(pool.processes)
        calls = {"n": 0}

        def killing_detector(batch):
            calls["n"] += 1
            if calls["n"] == 3:
                processes[1].kill()
                processes[1].join(timeout=2)
            return base_det(batch)

        killing_detector.last_timing = {"infer_ms": 0.0}
        runner = MultiStreamRunner(
            frames, 30.0, 2, [0.0, 0.0], killing_detector, tracker_config(),
            {"name": "periodic_est", "k": 2, "afd": True, "drops_count": False},
            mode="offline", async_gpu=True, tracker_procs=True, remote_trackers=pool,
        )
        try:
            with self.assertRaises(TrackerWorkerError):
                runner.run()
        finally:
            pool.close()
        self.assertTrue(all(not proc.is_alive() for proc in processes))

    def test_keyboard_interrupt_mid_run_cleans_workers(self):
        frames = synthetic_frames(30)
        base_det = SyntheticDetector(frames)
        pool = TrackerProcessPool(2, tracker_config())
        processes = list(pool.processes)
        calls = {"n": 0}

        def interrupting_detector(batch):
            calls["n"] += 1
            if calls["n"] == 3:
                raise KeyboardInterrupt("simulated Ctrl+C")
            return base_det(batch)

        interrupting_detector.last_timing = {"infer_ms": 0.0}
        runner = MultiStreamRunner(
            frames, 30.0, 2, [0.0, 0.0], interrupting_detector, tracker_config(),
            {"name": "periodic_est", "k": 2, "afd": True, "drops_count": False},
            mode="offline", async_gpu=True, tracker_procs=True, remote_trackers=pool,
        )
        with self.assertRaises(KeyboardInterrupt):
            try:
                runner.run()
            finally:
                pool.close()
        self.assertTrue(all(not proc.is_alive() for proc in processes))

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
        import check_equivalence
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
                         "--use_cache", "--policy", "periodic_est",
                         "--skip_oru", "False", "--async_gpu", "1", "--cuda_graph", "0",
                         "--precision", "fp32",
                         "--switch_interval", "0"]
            patches = (
                patch.object(run_multi, "predecode", return_value=(frames, 0.0)),
                patch.object(run_multi.paths, "sequences_json", return_value=data),
                patch.object(run_multi.paths, "output_root", return_value=root / "outputs"),
                patch.object(run_multi.dets_cache, "load", return_value=cache),
            )
            for k in (2, 3, 6):
                for exp, tracker_procs in ((f"local_k{k}", "0"), (f"remote_k{k}", "1")):
                    with self.subTest(k=k, tracker_procs=tracker_procs):
                        with ExitStack() as stack:
                            for patcher in patches:
                                stack.enter_context(patcher)
                            stack.enter_context(patch.object(
                                sys, "argv",
                                argv_base + ["--k", str(k), "--exp", exp, "--tracker_procs", tracker_procs]
                            ))
                            run_multi.main()
                ok, mismatches = check_equivalence.compare_mot_dirs(
                    root / "outputs" / "phase4" / f"local_k{k}",
                    root / "outputs" / "phase4" / f"remote_k{k}",
                    streams=2,
                )
                self.assertTrue(ok, msg=f"k={k} mismatches: {mismatches}")

    def test_realtime_startup_records_metrics_and_no_initial_drops(self):
        import run_multi

        frames = synthetic_frames(15)
        detector = SyntheticDetector(frames)
        cache = {i + 1: detector([frame])[0] for i, frame in enumerate(frames)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "sequences.json"
            data.write_text(json.dumps({"sequences": {"Toy": {"fps": 30}}}))
            argv = [
                "run_multi.py", "--mode", "realtime", "--streams", "2",
                "--offsets", "0", "0.25", "--seq", "Toy", "--max_frames", "15",
                "--use_cache", "--policy", "periodic_est", "--k", "2",
                "--skip_oru", "False", "--async_gpu", "1", "--cuda_graph", "0",
                "--precision", "fp32", "--switch_interval", "0",
                "--exp", "rt_startup", "--tracker_procs", "1",
            ]
            with ExitStack() as stack:
                stack.enter_context(patch.object(run_multi, "predecode", return_value=(frames, 0.0)))
                stack.enter_context(patch.object(run_multi.paths, "sequences_json", return_value=data))
                stack.enter_context(patch.object(run_multi.paths, "output_root", return_value=root / "outputs"))
                stack.enter_context(patch.object(run_multi.dets_cache, "load", return_value=cache))
                stack.enter_context(patch.object(sys, "argv", argv))
                run_multi.main()

            summary = json.loads((root / "outputs" / "phase4" / "rt_startup" / "summary.json").read_text())
            startup = summary["startup_metrics"]
            self.assertEqual(startup["first_frame_idx_per_stream"], [0, 0])
            self.assertEqual(startup["startup_dropped_first_5_total"], 0)
            self.assertLess(startup["first_frame_latency_ms_max"], 40.0)
            self.assertEqual(summary["orphan_tracker_processes_after_close"], 0)


if __name__ == "__main__":
    unittest.main()
