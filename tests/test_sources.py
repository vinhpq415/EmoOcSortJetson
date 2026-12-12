import importlib.util
import sys
import time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from emo_ocsort import sources  # noqa: E402

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_CV2 = importlib.util.find_spec("cv2") is not None


class _FakeFrame:
    def __init__(self, data):
        self.data = list(data)
        self.shape = (1, len(self.data), 3)

    def copy(self):
        return _FakeFrame(self.data)

    def __iter__(self):
        return iter(self.data)

    def __len__(self):
        return len(self.data)


class _FakeCap:
    def __init__(self, items, delay_s=0.0):
        # items: list of (pts_ms, frame)
        self._items = list(items)
        self._idx = -1
        self._opened = True
        self._delay_s = delay_s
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
        if 0 <= self._idx < len(self._items):
            return self._items[self._idx][0]
        return -1.0

    def release(self):
        self.released = True
        self._opened = False


class TestPipelinesAndPts(unittest.TestCase):
    def test_gst_file_pipeline_nvdec_and_sync(self):
        pipe = sources.build_gst_file_pipeline("/tmp/video.mp4", codec="h264", use_nvdec=True, sync=True)
        self.assertIn("filesrc location=/tmp/video.mp4", pipe)
        self.assertIn("nvv4l2decoder", pipe)
        self.assertIn("appsink drop=true max-buffers=1 sync=true", pipe)

        pipe_h265 = sources.build_gst_file_pipeline("/tmp/v2.mp4", codec="h265", use_nvdec=False, sync=False)
        self.assertIn("h265parse", pipe_h265)
        self.assertIn("avdec_h265", pipe_h265)
        self.assertIn("sync=false", pipe_h265)

    def test_rtsp_pipeline_tcp_and_udp(self):
        pipe_tcp = sources.build_rtsp_pipeline("rtsp://127.0.0.1:8554/stream0", latency_ms=0, protocol="tcp")
        self.assertIn("rtspsrc location=rtsp://127.0.0.1:8554/stream0 latency=0 protocols=tcp", pipe_tcp)
        self.assertIn("nvv4l2decoder", pipe_tcp)
        self.assertIn("appsink drop=true max-buffers=1 sync=false", pipe_tcp)

        pipe_udp = sources.build_rtsp_pipeline("rtsp://127.0.0.1:8554/stream1", latency_ms=10, protocol="udp")
        self.assertIn("latency=10 protocols=udp", pipe_udp)

    def test_early_resize_pipeline_nvdec_and_software(self):
        pipe_nv = sources.build_gst_file_pipeline(
            "/tmp/video.mp4", codec="h264", use_nvdec=True, sync=True, resize_hw=(360, 640)
        )
        self.assertIn("nvvidconv ! video/x-raw,width=640,height=360,format=BGRx ! videoconvert", pipe_nv)

        pipe_rtsp = sources.build_rtsp_pipeline(
            "rtsp://127.0.0.1:8554/stream0", use_nvdec=True, resize_hw=(360, 640)
        )
        self.assertIn("nvvidconv ! video/x-raw,width=640,height=360,format=BGRx ! videoconvert", pipe_rtsp)

        pipe_sw = sources.build_gst_file_pipeline(
            "/tmp/video.mp4", codec="h264", use_nvdec=False, sync=False, resize_hw=(360, 640)
        )
        self.assertIn("videoscale ! video/x-raw,width=640,height=360 ! videoconvert", pipe_sw)

        with self.assertRaises(ValueError):
            sources.build_rtsp_pipeline("rtsp://127.0.0.1:8554/s0", resize_hw=(0, 640))

    def test_pts_ms_to_frame_idx(self):
        fps = 30.0
        self.assertEqual(sources.pts_ms_to_frame_idx(0.0, fps), 0)
        self.assertEqual(sources.pts_ms_to_frame_idx(33.33, fps), 1)
        self.assertEqual(sources.pts_ms_to_frame_idx(1000.0, fps), 30)
        self.assertEqual(sources.pts_ms_to_frame_idx(2500.0, fps, base_pts_ms=500.0), 60)
        self.assertEqual(sources.pts_ms_to_frame_idx(-10.0, fps), 0)


class TestThreadedCaptureAndVerify(unittest.TestCase):
    def setUp(self):
        self._orig_import_cv2 = sources._import_cv2
        fake_cv2 = types.SimpleNamespace(CAP_PROP_POS_MSEC=0, CAP_GSTREAMER=1800)
        sources._import_cv2 = lambda: fake_cv2

    def tearDown(self):
        sources._import_cv2 = self._orig_import_cv2

    def test_threaded_source_keeps_latest_and_maps_pts(self):
        items = [(i * (1000.0 / 30.0), [i, i + 1, i + 2]) for i in range(6)]
        cap = _FakeCap(items, delay_s=0.003)
        src = sources.ThreadedCaptureSource(
            open_fn=lambda: cap,
            fps=30.0,
            offset_s=0.0,
            use_pts=True,
            expected_total=6,
            sample_indices=(0, 3, 5),
        )
        t0 = time.perf_counter()
        src.start(t0)
        deadline = time.monotonic() + 2.0
        while not src.done(5) and time.monotonic() < deadline:
            time.sleep(0.005)
        src.close()

        pkt = src.get_latest(-1)
        self.assertIsNotNone(pkt)
        self.assertEqual(pkt.frame_idx, 5)
        self.assertTrue(src.done(5))
        self.assertTrue(cap.released)
        st = src.stats()
        self.assertEqual(st["frames_read"], 6)
        self.assertGreaterEqual(st["frames_overwritten"], 1)
        self.assertEqual([idx for idx, _ in src.samples], [0, 3, 5])

    def test_verify_pts_frame_mapping_pass_and_mismatch(self):
        direct_items = [(i * 33.33, [i * 10, i * 10 + 1]) for i in range(5)]
        samples_ok = [(0, [0, 1]), (2, [20, 21]), (4, [40, 41])]
        res_ok = sources.verify_pts_frame_mapping(
            "dummy.mp4",
            samples_ok,
            max_mae=1.0,
            cap_factory=lambda _p: _FakeCap(direct_items),
        )
        self.assertTrue(res_ok["all_matched"])
        self.assertEqual(res_ok["matched"], 3)

        samples_bad = [(2, [30, 31])]  # shifted by +1 frame
        res_bad = sources.verify_pts_frame_mapping(
            "dummy.mp4",
            samples_bad,
            max_mae=1.0,
            cap_factory=lambda _p: _FakeCap(direct_items),
        )
        self.assertFalse(res_bad["all_matched"])
        self.assertEqual(res_bad["matched"], 0)

    def test_threaded_source_propagates_orig_hw(self):
        items = [(0.0, [1, 2, 3]), (33.33, [4, 5, 6])]
        cap = _FakeCap(items)
        src = sources.ThreadedCaptureSource(
            open_fn=lambda: cap,
            fps=30.0,
            use_pts=True,
            expected_total=2,
            orig_hw=(1080, 1920),
        )
        src.start(time.perf_counter())
        deadline = time.monotonic() + 1.0
        while not src.done(1) and time.monotonic() < deadline:
            time.sleep(0.005)
        src.close()
        pkt = src.get_latest(-1)
        self.assertIsNotNone(pkt)
        self.assertEqual(pkt.orig_hw, (1080, 1920))


@unittest.skipUnless(HAS_NUMPY and HAS_CV2, "requires numpy and cv2")
class TestMultiStreamSourceAdapter(unittest.TestCase):
    def test_default_predecode_vs_source_adapter(self):
        import numpy as np
        from emo_ocsort.multistream import MultiStreamRunner

        class _ZeroDet:
            def __init__(self):
                self.last_timing = {"pre_ms": 0.0, "infer_ms": 0.1, "post_ms": 0.0}

            def __call__(self, frames):
                return [np.empty((0, 6), dtype=np.float32) for _ in frames]

        frames = [np.full((64, 64, 3), i, dtype=np.uint8) for i in range(6)]
        trk_cfg = {"det_thresh": 0.3, "skip_mode": "V1", "skip_oru": False}
        pol_cfg = {"name": "periodic_est", "k": 2}

        r_default = MultiStreamRunner(
            frames, 30.0, 2, [0.0, 0.0], _ZeroDet(), trk_cfg, pol_cfg, mode="offline", async_gpu=False
        ).run()
        self.assertEqual(r_default.summary()["frames_processed"], 12)
        self.assertEqual(r_default.summary()["frames_dropped"], 0)

        items = [(i * (1000.0 / 30.0), frames[i]) for i in range(6)]
        srcs = [
            sources.ThreadedCaptureSource(
                open_fn=lambda it=items: _FakeCap(it, delay_s=0.005),
                fps=30.0,
                offset_s=0.0,
                use_pts=True,
                pace_wall_clock=True,
                expected_total=6,
            )
            for _ in range(2)
        ]
        r_live = MultiStreamRunner(
            None, 30.0, 2, [0.0, 0.0], _ZeroDet(), trk_cfg, pol_cfg, mode="realtime", async_gpu=True, sources=srcs
        ).run()
        summ_live = r_live.summary()
        self.assertIn("source_stats", summ_live)
        self.assertGreaterEqual(summ_live["frames_processed"], 2)


if __name__ == "__main__":
    unittest.main()
