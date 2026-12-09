import contextlib
import io
import json
import sys
import tempfile
import threading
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

    def test_async_worker_thread_warmed_before_t0_avoids_cold_start_spike(self):
        class ColdStartMockDetector:
            def __init__(self):
                self.warmup_tids = []
                self.seen_tids = []
                self._initialized_tids = set()
                self.last_timing = {"pre_ms": 0.0, "infer_ms": 0.0, "post_ms": 0.0}

            def warmup(self, batch=1, iters=1, frame_hw=None):
                tid = threading.get_ident()
                self.warmup_tids.append(tid)
                if tid not in self._initialized_tids:
                    time.sleep(0.12)
                    self._initialized_tids.add(tid)

            def __call__(self, batch_frames):
                tid = threading.get_ident()
                self.seen_tids.append(tid)
                if tid not in self._initialized_tids:
                    time.sleep(0.12)
                    self._initialized_tids.add(tid)
                self.last_timing = {"pre_ms": 0.0, "infer_ms": 1.0, "post_ms": 0.0, "batch": len(batch_frames)}
                det = np.asarray([[20.0, 30.0, 65.0, 75.0, 0.9, 2.0]], dtype=np.float32)
                return [det.copy() for _ in batch_frames]

        frames = synthetic_frames(15)
        main_tid = threading.get_ident()
        for tracker_procs in (False, True):
            for explicit_warmup in (True, False):
                with self.subTest(tracker_procs=tracker_procs, explicit_warmup=explicit_warmup):
                    det = ColdStartMockDetector()
                    runner = MultiStreamRunner(
                        frames, 30.0, 2, [0.0, 0.25], det, tracker_config(),
                        {"name": "periodic_est", "k": 2, "afd": True, "drops_count": False},
                        mode="realtime", async_gpu=True, tracker_procs=tracker_procs,
                    )
                    workers = list(runner._tracker_pool.processes) if runner._tracker_pool is not None else []
                    try:
                        if explicit_warmup:
                            tid = runner.warmup_runtime(warmup_hw=(160, 320), batch_sizes=[1, 2], iters=1)
                            self.assertNotEqual(tid, main_tid)
                        runner.run()
                        summ = runner.summary()
                    finally:
                        runner.close()

                    self.assertTrue(det.warmup_tids)
                    self.assertNotEqual(det.warmup_tids[0], main_tid)
                    self.assertEqual(set(det.seen_tids), {det.warmup_tids[0]})
                    self.assertEqual(summ["per_stream"][0]["dropped"], 0)
                    first_lats = [s.log[0]["latency_ms"] for s in runner.streams]
                    self.assertLess(max(first_lats), 40.0)
                    self.assertIsNone(runner._det_executor)
                    self.assertIsNone(runner._notify_read)
                    self.assertIsNone(runner._notify_write)
                    self.assertTrue(all(not p.is_alive() for p in workers))

    def test_run_multi_production_defaults_and_compat(self):
        import run_multi

        self.assertIs(DEFAULT_OCSORT["skip_oru"], False)
        with patch.object(sys, "argv", ["run_multi.py", "--exp", "prod_defaults"]):
            args = run_multi.parse()
        self.assertEqual(args.policy, "periodic_est")
        self.assertEqual(args.k, 2)
        self.assertIs(args.skip_oru, False)
        self.assertEqual(args.gpu_preprocess, 1)
        self.assertEqual(args.gpu_postprocess, 1)
        self.assertEqual(args.async_gpu, 1)
        self.assertEqual(args.closed_form, 1)
        self.assertEqual(args.imgsz, [384, 640])
        self.assertEqual(run_multi.resolve_tracker_procs(args), 1)

        with patch.object(sys, "argv", ["run_multi.py", "--exp", "ncc_auto", "--policy", "ncc"]):
            args_ncc = run_multi.parse()
        self.assertEqual(run_multi.resolve_tracker_procs(args_ncc), 0)

        with patch.object(sys, "argv", ["run_multi.py", "--exp", "sync_auto", "--async_gpu", "0"]):
            args_sync = run_multi.parse()
        self.assertEqual(run_multi.resolve_tracker_procs(args_sync), 0)

        with patch.object(sys, "argv", ["run_multi.py", "--exp", "bad_ncc", "--policy", "ncc", "--tracker_procs", "1"]):
            with self.assertRaises(SystemExit):
                run_multi.resolve_tracker_procs(run_multi.parse())

        with patch.object(sys, "argv", ["run_multi.py", "--exp", "bad_sync", "--async_gpu", "0", "--tracker_procs", "1"]):
            with self.assertRaises(SystemExit):
                run_multi.resolve_tracker_procs(run_multi.parse())

    def test_summarize_multi_skips_run_single_dirs(self):
        import summarize_multi

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            phase = root / "test_phase"
            valid = phase / "RT4_B3_k2"
            valid.mkdir(parents=True)
            (valid / "config.json").write_text(json.dumps({
                "policy": {"name": "periodic_est", "k": 2, "sim_thresh": 0.75, "drops_count": False},
                "cuda_graph": True, "switch_interval_s": 0.0005, "tracker": {"skip_oru": False},
            }))
            (valid / "summary.json").write_text(json.dumps({
                "mode": "realtime", "async_gpu": True, "closed_form_advance": True, "streams": 4,
                "drop_ratio": 0.0, "skip_ratio_of_processed": 0.666, "detect_ratio_of_all": 0.334,
                "throughput_fps": 120.0, "demand_fps": 120.0,
                "ms_per_processed_frame": {"decision": 0.0, "advance": 0.0, "est": 1.5, "det": 5.0, "track": 2.8, "tick": 0.1},
                "det_ms_per_batch": {"1": 13.5, "4": 35.8},
                "per_stream": [{"latency_ms_mean": 15.0, "latency_ms_p95": 36.0}],
            }))
            (valid / "metrics.json").write_text(json.dumps({
                "mean_std": {
                    "HOTA": {"mean": 70.0, "std": 0.0}, "DetA": {"mean": 70.1}, "AssA": {"mean": 70.2},
                    "MOTA": {"mean": 81.0}, "IDF1": {"mean": 83.5}, "IDSW": {"mean": 22.0}, "FN": {"mean": 2450.0},
                },
            }))

            cache_build = phase / "CACHE_BUILD"
            cache_build.mkdir()
            (cache_build / "config.json").write_text(json.dumps({"exp": "CACHE_BUILD"}))
            (cache_build / "metrics.json").write_text(json.dumps({"VNTraffic": {"HOTA": 75.37}}))

            raw_out = io.BytesIO()
            text_out = io.TextIOWrapper(raw_out, encoding="utf-8")
            with patch.object(summarize_multi.paths, "output_root", return_value=root), \
                 patch.object(sys, "argv", ["summarize_multi.py", "--phase", "test_phase"]), \
                 contextlib.redirect_stdout(text_out):
                summarize_multi.main()
                text_out.flush()

            csv_text = (phase / "summary.csv").read_text(encoding="utf-8")
            md_text = (phase / "summary.md").read_text(encoding="utf-8")
            self.assertIn("RT4_B3_k2", csv_text)
            self.assertIn("RT4_B3_k2", md_text)
            self.assertNotIn("CACHE_BUILD", csv_text)
            self.assertNotIn("CACHE_BUILD", md_text)


if __name__ == "__main__":
    unittest.main()
