"""Tests for the RTSP LAN validation tools: frame tag, tag indexer, reconnect, e2e latency."""
import importlib.util
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from emo_ocsort import sources  # noqa: E402

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_CV2 = importlib.util.find_spec("cv2") is not None

if HAS_NUMPY:
    import numpy as np
    from emo_ocsort.frame_tag import TagIndexer, TagSpec, draw_tag, read_tag


def _frame(h, w, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestFrameTag(unittest.TestCase):
    def test_roundtrip_native_sizes(self):
        for h, w in ((1080, 1920), (720, 1200)):
            for idx in (0, 1, 509, 12345, TagSpec().max_index):
                f = draw_tag(_frame(h, w, idx % 7), idx)
                self.assertEqual(read_tag(f), idx, (h, w, idx))

    @unittest.skipUnless(HAS_CV2, "cv2 required")
    def test_roundtrip_after_resize_like_source_hw(self):
        import cv2
        cases = (((1080, 1920), (360, 640)), ((720, 1200), (384, 640)), ((1080, 1920), (540, 960)))
        for (h, w), (th, tw) in cases:
            for interp in (cv2.INTER_LINEAR, cv2.INTER_AREA, cv2.INTER_NEAREST):
                for idx in (7, 4096, 40000):
                    f = draw_tag(_frame(h, w, 3), idx)
                    small = cv2.resize(f, (tw, th), interpolation=interp)
                    self.assertEqual(read_tag(small, orig_width=w), idx, ((h, w), (th, tw), interp, idx))

    @unittest.skipUnless(HAS_CV2, "cv2 required")
    def test_roundtrip_after_lossy_compression(self):
        import cv2
        for q in (90, 60, 35):
            f = draw_tag(_frame(1080, 1920, 5), 31337)
            ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, q])
            self.assertTrue(ok)
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            small = cv2.resize(dec, (640, 360), interpolation=cv2.INTER_LINEAR)
            self.assertEqual(read_tag(small, orig_width=1920), 31337, q)

    def test_untagged_or_corrupted_frame_is_rejected(self):
        self.assertIsNone(read_tag(_frame(1080, 1920, 1)))
        self.assertIsNone(read_tag(np.zeros((1080, 1920, 3), np.uint8)))
        f = draw_tag(_frame(1080, 1920, 2), 1000)
        c = TagSpec().cell_px(1920)
        # make one complement cell equal to its data cell -> must be rejected, not misread
        x = c + 5 * c
        f[2 * c:3 * c, x:x + c] = f[c:2 * c, x:x + c]
        self.assertIsNone(read_tag(f))

    def test_index_out_of_range(self):
        with self.assertRaises(ValueError):
            draw_tag(_frame(1080, 1920), TagSpec().max_index + 1)

    def test_region_covers_tag(self):
        x, y, w, h = TagSpec().region(1920)
        self.assertEqual((x, y), (0, 0))
        self.assertEqual(w, (TagSpec().cols + 2) * 24)
        self.assertEqual(h, 4 * 24)


@unittest.skipUnless(HAS_NUMPY, "numpy required")
class TestTagIndexer(unittest.TestCase):
    def _tagged(self, idx):
        return draw_tag(np.full((360, 640, 3), 90, np.uint8), idx)

    def test_relative_starts_at_zero_and_keeps_gaps(self):
        ix = TagIndexer(mode="relative")
        got = [ix.assign(self._tagged(t)) for t in (100, 101, 103, 104)]
        self.assertEqual(got, [0, 1, 3, 4])
        st = ix.stats()
        self.assertEqual(st["frame_tag_first_global_idx"], 100)
        self.assertEqual(st["frame_tag_failures"], 0)

    def test_absolute_keeps_file_index(self):
        ix = TagIndexer(mode="absolute", period=510)
        self.assertEqual([ix.assign(self._tagged(t)) for t in (0, 1, 5)], [0, 1, 5])

    def test_loop_wrap_continues_monotonic(self):
        ix = TagIndexer(mode="relative", period=510)
        got = [ix.assign(self._tagged(t)) for t in (507, 508, 509, 0, 1)]
        self.assertEqual(got, [0, 1, 2, 3, 4])
        self.assertEqual(ix.stats()["frame_tag_loops"], 1)
        # without a period the largest index seen + 1 is used
        ix2 = TagIndexer(mode="absolute")
        got2 = [ix2.assign(self._tagged(t)) for t in (508, 509, 0)]
        self.assertEqual(got2, [508, 509, 510])

    def test_unreadable_tag_falls_back_to_next_index(self):
        ix = TagIndexer(mode="relative")
        a = ix.assign(self._tagged(10))
        b = ix.assign(np.zeros((360, 640, 3), np.uint8))
        c = ix.assign(self._tagged(12))
        self.assertEqual((a, b, c), (0, 1, 2))
        self.assertEqual(ix.stats()["frame_tag_failures"], 1)


class TestRtspPipelineOptions(unittest.TestCase):
    def test_default_pipeline_unchanged(self):
        pipe = sources.build_rtsp_pipeline("rtsp://h:8554/vn0", latency_ms=150, protocol="tcp")
        self.assertIn("rtspsrc location=rtsp://h:8554/vn0 latency=150 protocols=tcp ! rtph264depay", pipe)
        self.assertNotIn("timeout", pipe)
        self.assertNotIn("drop-on-latency", pipe)

    def test_timeout_and_drop_on_latency(self):
        pipe = sources.build_rtsp_pipeline("rtsp://h/vn0", latency_ms=50, protocol="udp",
                                           timeout_ms=2000, drop_on_latency=True)
        self.assertIn("protocols=udp tcp-timeout=2000000 timeout=2000000 drop-on-latency=true !", pipe)

    def test_reconnect_policy_backoff(self):
        pol = sources.ReconnectPolicy(backoff_s=(0.1, 0.5))
        self.assertEqual([pol.delay(i) for i in (1, 2, 3, 9)], [0.1, 0.5, 0.5, 0.5])


class _Cap:
    """Fake capture yielding `frames`, then failing reads (stream lost / EOS)."""

    def __init__(self, frames, opened=True):
        self._frames = list(frames)
        self._opened = opened

    def isOpened(self):
        return self._opened

    def read(self):
        if self._frames:
            return True, self._frames.pop(0)
        return False, None

    def get(self, prop):
        return -1.0

    def release(self):
        self._opened = False


def _opener(caps):
    caps = list(caps)

    def _open():
        return caps.pop(0) if caps else _Cap([], opened=False)
    return _open


def _wait_done(src, timeout=5.0):
    t_end = time.perf_counter() + timeout
    while time.perf_counter() < t_end:
        if src._exhausted:
            return True
        time.sleep(0.01)
    return False


@unittest.skipUnless(HAS_CV2, "cv2 required (source thread imports it)")
class TestReconnect(unittest.TestCase):
    def test_retries_first_connect_then_reconnects_after_loss(self):
        caps = [_Cap([], opened=False), _Cap([], opened=False),
                _Cap(["f0", "f1", "f2"]), _Cap(["f3", "f4"])]
        pol = sources.ReconnectPolicy(connect_timeout_s=2.0, reconnect_timeout_s=0.3, backoff_s=(0.01,))
        src = sources.ThreadedCaptureSource(_opener(caps), fps=30.0, use_pts=False, reconnect=pol)
        src.start(time.perf_counter())
        self.assertTrue(_wait_done(src))
        st = src.stats()
        src.close()
        self.assertEqual(st["frames_read"], 5)
        self.assertEqual(st["reconnects"], 1)
        self.assertTrue(st["reconnect_gave_up"])        # publisher gone after f4
        self.assertGreaterEqual(st["open_attempts"], 5)
        self.assertEqual(len(st["outages"]), 1)
        self.assertEqual(st["max_frame_idx"], 4)

    def test_first_connect_timeout_raises(self):
        pol = sources.ReconnectPolicy(connect_timeout_s=0.1, backoff_s=(0.02,))
        src = sources.ThreadedCaptureSource(_opener([]), fps=30.0, use_pts=False, reconnect=pol)
        src.start(time.perf_counter())
        self.assertTrue(_wait_done(src))
        with self.assertRaises(RuntimeError):
            src.get_latest(-1)
        src.close()

    def test_without_policy_behaviour_is_unchanged(self):
        src = sources.ThreadedCaptureSource(_opener([_Cap(["a", "b"])]), fps=30.0, use_pts=False)
        src.start(time.perf_counter())
        self.assertTrue(_wait_done(src))
        st = src.stats()
        src.close()
        self.assertEqual(st["frames_read"], 2)
        self.assertNotIn("reconnects", st)
        self.assertNotIn("frame_tag_decoded", st)


@unittest.skipUnless(HAS_CV2 and HAS_NUMPY, "cv2 and numpy required")
class TestTaggedSource(unittest.TestCase):
    def test_network_gap_is_counted_and_arrivals_recorded(self):
        file_idx = [50, 51, 52, 54, 55, 56]                 # frame 53 lost on the network
        frames = [draw_tag(np.full((360, 640, 3), 80, np.uint8), t) for t in file_idx]
        src = sources.ThreadedCaptureSource(_opener([_Cap(frames)]), fps=30.0, use_pts=False,
                                            frame_indexer=TagIndexer(mode="relative"), record_arrivals=True)
        src.start(time.perf_counter())
        self.assertTrue(_wait_done(src))
        st = src.stats()
        src.close()
        self.assertEqual(st["network_missing_frames"], 1)
        self.assertEqual(st["source_gap_ranges_1based"], [[4, 4]])
        self.assertEqual(st["frame_tag_decoded"], 6)
        self.assertEqual([a[0] for a in src.arrivals], [0, 1, 2, 4, 5, 6])
        self.assertEqual([a[1] for a in src.arrivals], file_idx)


class TestE2ELatency(unittest.TestCase):
    def test_send_time_reconstruction_with_loops(self):
        import rtsp_e2e_latency as e2e
        fps, period, t0, lat = 30.0, 510, 1000.0, 0.080
        # receiver connects during loop 2 at file frame 300 and keeps receiving into loop 3
        rows = []
        g0 = 7
        for k, abs_n in enumerate(range(2 * period + 300, 2 * period + 300 + 260)):
            t = abs_n % period
            rows.append({"idx": k, "file_idx": t, "global_idx": g0 + k, "wall": t0 + abs_n / fps + lat})
        vals = e2e.e2e_for_stream(rows, t0, fps, period, clock_offset_ms=0.0)
        self.assertTrue(all(abs(v - 80.0) < 1e-6 for v in vals), vals[:3])
        # a receiver clock 25 ms ahead is corrected by --clock_offset_ms
        shifted = [dict(r, wall=r["wall"] + 0.025) for r in rows]
        vals2 = e2e.e2e_for_stream(shifted, t0, fps, period, clock_offset_ms=25.0)
        self.assertAlmostEqual(vals2[0], 80.0, places=6)

    def test_stats_helper(self):
        import rtsp_e2e_latency as e2e
        s = e2e._stats([10.0, 20.0, 30.0, 40.0])
        self.assertEqual((s["n"], s["mean"], s["max"]), (4, 25.0, 40.0))
        self.assertEqual(e2e._stats([])["n"], 0)


if __name__ == "__main__":
    unittest.main()
