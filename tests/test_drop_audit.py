import sys
import time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from emo_ocsort import sources  # noqa: E402


class _FakeCap:
    def __init__(self, items, frame_count_prop=None, delay_s=0.0):
        self._items = list(items)
        self._idx = -1
        self._opened = True
        self._delay_s = delay_s
        self._frame_count_prop = frame_count_prop
        self.released = False

    def isOpened(self):
        return self._opened

    def read(self):
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        self._idx += 1
        if self._idx >= len(self._items):
            return False, None
        return True, self._items[self._idx][1]

    def get(self, prop):
        if prop == 7 and self._frame_count_prop is not None:
            return float(self._frame_count_prop)
        if 0 <= self._idx < len(self._items):
            return self._items[self._idx][0]
        return -1.0

    def release(self):
        self.released = True
        self._opened = False


class TestDropAuditHelpers(unittest.TestCase):
    def test_summarize_missing_frames_zero_missing(self):
        res = sources.summarize_missing_frames(list(range(1, 511)), 510)
        self.assertEqual(res["index_base"], 1)
        self.assertEqual(res["expected_frames"], 510)
        self.assertEqual(res["first_frame"], 1)
        self.assertEqual(res["last_frame"], 510)
        self.assertEqual(res["unprocessed"], 0)
        self.assertEqual(res["start_missing"], 0)
        self.assertEqual(res["end_missing"], 0)
        self.assertEqual(res["max_frame_gap"], 0)
        self.assertEqual(res["unprocessed_frame_ranges"], [])
        self.assertEqual(res["unprocessed_frame_indices"], [])

    def test_summarize_missing_frames_start_middle_and_end(self):
        # Expected 1..15; missing start [1,2], middle [6,8] and [11,11], end [14,15]
        processed = [3, 4, 5, 9, 10, 12, 13]
        res = sources.summarize_missing_frames(processed, 15)
        self.assertEqual(res["first_frame"], 3)
        self.assertEqual(res["last_frame"], 13)
        self.assertEqual(res["start_missing"], 2)
        self.assertEqual(res["end_missing"], 2)
        self.assertEqual(res["unprocessed"], 8)
        self.assertEqual(res["max_frame_gap"], 3)
        self.assertEqual(res["unprocessed_frame_ranges"], [[1, 2], [6, 8], [11, 11], [14, 15]])
        self.assertEqual(res["unprocessed_frame_indices"], [1, 2, 6, 7, 8, 11, 14, 15])

    def test_summarize_missing_frames_long_clip_uses_ranges_only(self):
        # 5000 frames: missing [12, 14] and [203, 203] and tail [4999, 5000]
        missing = {12, 13, 14, 203, 4999, 5000}
        processed = [i for i in range(1, 5001) if i not in missing]
        res = sources.summarize_missing_frames(processed, 5000)
        self.assertEqual(res["unprocessed"], 6)
        self.assertEqual(res["max_frame_gap"], 3)
        self.assertEqual(res["end_missing"], 2)
        self.assertEqual(res["unprocessed_frame_ranges"], [[12, 14], [203, 203], [4999, 5000]])
        self.assertIsNone(res["unprocessed_frame_indices"])

    def test_assess_denominator_statuses(self):
        # 1. Fully verified
        ok = sources.assess_denominator(
            source_kind="gst_file",
            expected_frames=510,
            expected_frames_source="video_probe",
            seq_length=510,
            probed_video_frames=510,
            probed_method="cv2.CAP_PROP_FRAME_COUNT",
            actual_frames_read_per_stream=[510, 510],
            observed_frames_per_stream=[510, 510],
        )
        self.assertEqual(ok["status"], "verified")
        self.assertTrue(ok["reliable"])
        self.assertEqual(ok["warnings"], [])

        # 2. VNTraffic case: seq_length=500 in sequences.json, video actually 510 everywhere
        warn = sources.assess_denominator(
            source_kind="gst_file",
            expected_frames=510,
            expected_frames_source="video_probe",
            seq_length=500,
            probed_video_frames=510,
            probed_method="cv2.CAP_PROP_FRAME_COUNT",
            actual_frames_read_per_stream=[510, 510],
            observed_frames_per_stream=[510, 510],
        )
        self.assertEqual(warn["status"], "verified_with_metadata_warning")
        self.assertTrue(warn["reliable"])
        self.assertTrue(any("seq_length_metadata(500)" in w for w in warn["warnings"]))

        # 3. Early EOF truncation: probed 510, source stopped at 500 -> mismatch!
        bad = sources.assess_denominator(
            source_kind="gst_file",
            expected_frames=510,
            expected_frames_source="video_probe",
            seq_length=500,
            probed_video_frames=510,
            probed_method="cv2.CAP_PROP_FRAME_COUNT",
            actual_frames_read_per_stream=[500, 510],
            observed_frames_per_stream=[510, 510],
        )
        self.assertEqual(bad["status"], "mismatch")
        self.assertFalse(bad["reliable"])

        # 4. Live RTSP -> uncertain
        live = sources.assess_denominator(
            source_kind="rtsp",
            expected_frames=None,
            expected_frames_source="rtsp_live_unbounded",
            actual_frames_read_per_stream=[900],
            observed_frames_per_stream=[900],
        )
        self.assertEqual(live["status"], "uncertain")
        self.assertFalse(live["reliable"])


class TestSourceGapAndOverwriteSemantics(unittest.TestCase):
    def setUp(self):
        self._orig_import_cv2 = sources._import_cv2
        fake_cv2 = types.SimpleNamespace(
            CAP_PROP_POS_MSEC=0,
            CAP_PROP_FRAME_COUNT=7,
            CAP_GSTREAMER=1800,
            VideoCapture=lambda _p: _FakeCap([], frame_count_prop=510),
        )
        sources._import_cv2 = lambda: fake_cv2

    def tearDown(self):
        sources._import_cv2 = self._orig_import_cv2

    def test_probe_video_frame_count(self):
        cnt, method = sources.probe_video_frame_count("dummy.mp4")
        self.assertEqual(cnt, 510)
        self.assertEqual(method, "cv2.CAP_PROP_FRAME_COUNT")

    def test_source_gap_missing_and_unread_vs_slot_updates(self):
        # Deliver PTS for 0-based indices 0, 1, 4, 5 (missing 2, 3 at source = 1-based [3, 4])
        # Consumer reads EVERY frame as it arrives -> unread_frames_overwritten == 0,
        # while latest_slot_updates == 3!
        step_ms = 1000.0 / 30.0
        items = [(idx * step_ms, [idx]) for idx in (0, 1, 4, 5)]
        cap = _FakeCap(items, delay_s=0.01)
        src = sources.ThreadedCaptureSource(
            open_fn=lambda: cap,
            fps=30.0,
            use_pts=True,
            expected_total=7,  # tail frame 6 (1-based 7) also missing at EOF
        )
        src.start(time.perf_counter())
        last = -1
        consumed = []
        deadline = time.monotonic() + 2.0
        while not src.done(last) and time.monotonic() < deadline:
            pkt = src.get_latest(last)
            if pkt is not None:
                consumed.append(pkt.frame_idx)
                last = pkt.frame_idx
            else:
                time.sleep(0.001)
        src.close()

        st = src.stats()
        self.assertEqual(consumed, [0, 1, 4, 5])
        self.assertEqual(st["frames_read"], 4)
        self.assertEqual(st["unique_frames_delivered"], 4)
        self.assertEqual(st["min_frame_idx"], 0)
        self.assertEqual(st["max_frame_idx"], 5)
        self.assertEqual(st["source_gap_missing"], 2)
        self.assertEqual(st["source_gap_ranges_1based"], [[3, 4]])
        self.assertEqual(st["latest_slot_updates"], 3)
        self.assertEqual(st["unread_frames_overwritten"], 0)
        self.assertEqual(st["frames_overwritten"], 0)

    def test_unread_frames_overwritten_counts_true_consumer_drops(self):
        step_ms = 1000.0 / 30.0
        items = [(idx * step_ms, [idx]) for idx in range(5)]
        cap = _FakeCap(items, delay_s=0.002)
        src = sources.ThreadedCaptureSource(
            open_fn=lambda: cap,
            fps=30.0,
            use_pts=True,
            expected_total=5,
        )
        src.start(time.perf_counter())
        deadline = time.monotonic() + 2.0
        while not src.done(4) and time.monotonic() < deadline:
            time.sleep(0.005)
        src.close()

        # Consumer never called get_latest() while 5 frames arrived -> 4 unread overwrites
        st = src.stats()
        self.assertEqual(st["frames_read"], 5)
        self.assertEqual(st["source_gap_missing"], 0)
        self.assertEqual(st["latest_slot_updates"], 4)
        self.assertEqual(st["unread_frames_overwritten"], 4)
        self.assertEqual(st["frames_overwritten"], 4)

    def _run_source_to_eof(self, items, fps=30.0, expected_total=None, use_pts=True):
        cap = _FakeCap(items, delay_s=0.0)
        src = sources.ThreadedCaptureSource(
            open_fn=lambda: cap,
            fps=fps,
            use_pts=use_pts,
            expected_total=expected_total,
        )
        src.start(time.perf_counter())
        last = -1
        deadline = time.monotonic() + 2.0
        while not src.done(last) and time.monotonic() < deadline:
            pkt = src.get_latest(last)
            if pkt is not None:
                last = pkt.frame_idx
            else:
                time.sleep(0.001)
        src.close()
        return src

    def test_pts_failure_from_frame_zero_is_flagged(self):
        items = [(-1.0, [i]) for i in range(5)]
        src = self._run_source_to_eof(items, fps=30.0, expected_total=5, use_pts=True)
        st = src.stats()
        self.assertEqual(st["frames_read"], 5)
        self.assertEqual(st["pts_fallback_count"], 5)
        self.assertEqual(st["pts_valid_count"], 0)
        self.assertFalse(st["pts_reliable"])

    def test_duplicate_quantized_pts_is_counted_and_marks_pts_unreliable(self):
        # At 30 FPS, 33.4 ms and 45.0 ms both round to frame_idx=1
        items = [(0.0, [0]), (33.4, [1]), (45.0, [2])]
        src = self._run_source_to_eof(items, fps=30.0, expected_total=3, use_pts=True)
        st = src.stats()
        self.assertEqual(st["frames_read"], 3)
        self.assertEqual(st["duplicate_idx_dropped"], 1)
        self.assertFalse(st["pts_reliable"])

        denom = sources.assess_denominator(
            source_kind="gst_file",
            expected_frames=3,
            expected_frames_source="video_probe",
            seq_length=3,
            probed_video_frames=3,
            actual_frames_read_per_stream=[st["frames_read"]],
            source_stats=[st],
        )
        self.assertEqual(denom["status"], "uncertain")
        self.assertFalse(denom["reliable"])
        self.assertEqual(denom["duplicate_idx_per_stream"], [1])
        self.assertTrue(any("duplicate_pts_idx_dropped" in w for w in denom["warnings"]))

    def test_source_missing_in_range_ignores_out_of_range_pts_drift(self):
        # Missing 1-based [3, 4] (0-based 2, 3), plus drifted out-of-range idx 10, 11 (> expected_n=10)
        step_ms = 1000.0 / 30.0
        indices = [0, 1, 4, 5, 6, 7, 8, 9, 10, 11]
        items = [(idx * step_ms, [idx]) for idx in indices]
        src = self._run_source_to_eof(items, fps=30.0, expected_total=10, use_pts=True)
        self.assertEqual(src.source_missing_in_range(10), 2)

    def test_appsink_midstream_drop_reaching_true_eof_keeps_denominator_verified(self):
        step_ms = 1000.0 / 30.0
        dropped_mid = {100, 101, 102}
        items = [(idx * step_ms, [idx]) for idx in range(510) if idx not in dropped_mid]
        src = self._run_source_to_eof(items, fps=30.0, expected_total=510, use_pts=True)
        st = src.stats()
        self.assertEqual(st["frames_read"], 507)
        self.assertEqual(st["source_gap_missing"], 3)
        self.assertEqual(st["max_frame_idx"], 509)
        self.assertTrue(st["pts_reliable"])
        self.assertEqual(src.source_missing_in_range(510), 3)

        denom = sources.assess_denominator(
            source_kind="gst_file",
            expected_frames=510,
            expected_frames_source="video_probe",
            seq_length=510,
            probed_video_frames=510,
            actual_frames_read_per_stream=[st["frames_read"]],
            observed_frames_per_stream=[510],
            source_stats=[st],
        )
        self.assertEqual(denom["status"], "verified")
        self.assertTrue(denom["reliable"])
        self.assertEqual(denom["warnings"], [])

    def test_early_eof_with_source_stats_marks_mismatch(self):
        step_ms = 1000.0 / 30.0
        items = [(idx * step_ms, [idx]) for idx in range(500)]
        src = self._run_source_to_eof(items, fps=30.0, expected_total=510, use_pts=True)
        st = src.stats()
        self.assertEqual(st["frames_read"], 500)
        self.assertEqual(st["source_gap_missing"], 0)
        self.assertEqual(st["max_frame_idx"], 499)
        self.assertTrue(st["pts_reliable"])
        self.assertEqual(src.source_missing_in_range(510), 10)

        denom = sources.assess_denominator(
            source_kind="gst_file",
            expected_frames=510,
            expected_frames_source="video_probe",
            seq_length=510,
            probed_video_frames=510,
            actual_frames_read_per_stream=[st["frames_read"]],
            observed_frames_per_stream=[500],
            source_stats=[st],
        )
        self.assertEqual(denom["status"], "mismatch")
        self.assertFalse(denom["reliable"])

    def test_compute_observed_frames_does_not_mask_early_stop(self):
        # Early stop at 300 frames (< expected 510) must report 300, not 510
        obs_early = sources.compute_observed_frames(
            last_idx=299,
            log_len=300,
            internal_dropped=0,
            source_stats={"max_frame_idx": 299, "frames_read": 300},
        )
        self.assertEqual(obs_early, 300)

        # Runner stopped at last_idx=9 while source read up to max_frame_idx=14 -> 15
        obs_src = sources.compute_observed_frames(
            last_idx=9,
            log_len=10,
            internal_dropped=0,
            source_stats={"max_frame_idx": 14, "frames_read": 15},
        )
        self.assertEqual(obs_src, 15)


if __name__ == "__main__":
    unittest.main()
