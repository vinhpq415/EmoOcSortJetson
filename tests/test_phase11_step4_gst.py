"""Unit and integration tests for Phase 11 Stage 2 (GStreamer output sink, zero-resize fast path, summary)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from emo_ocsort.vis import (  # noqa: E402
    TiledDisplaySink,
    build_gst_display_pipeline,
    build_gst_writer_pipeline,
)
import summarize_phase11_step4_gst  # noqa: E402


class _FakeWriter:
    def __init__(self, opened=True):
        self._opened = opened
        self.frames = []
        self.released = False

    def isOpened(self):
        return self._opened

    def write(self, img):
        self.frames.append(img.shape)

    def release(self):
        self.released = True


def _write_fake_exp(root, exp, streams, source, k, batch_hist, decode_ms, bg_ms, p95_ms, hota, writer_backend, pts=None):
    exp_dir = root / exp
    exp_dir.mkdir(parents=True, exist_ok=True)
    pol = {"name": "none", "k": 0} if k == 0 else {"name": "periodic_est", "k": k}
    (exp_dir / "config.json").write_text(json.dumps({
        "exp": exp,
        "streams": streams,
        "source": source,
        "source_hw": [360, 640] if source == "gst_file" else None,
        "tile_hw": [360, 640] if source == "gst_file" else [540, 960],
        "display_backend": "auto",
        "async_gpu": True,
        "policy": pol,
    }), encoding="utf-8")
    summ = {
        "batch_hist": batch_hist,
        "throughput_fps": 30.0 * streams,
        "drop_ratio": 0.0,
        "latency_ms_mean": p95_ms * 0.7,
        "latency_ms_p95": p95_ms,
        "decode_ms_per_frame": decode_ms,
        "ms_per_processed_frame": {"decision": 0.05, "advance": 0.0, "est": 0.1, "track": 0.35, "display": 0.04},
        "stage_breakdown_ms": {
            "per_processed_frame": {
                "preprocess_ms": 0.25, "inference_ms": 3.1, "postprocess_ms": 0.15,
                "ocsort_ms": 0.5, "display_ms": 0.04, "total_sequential_ms": 4.04,
            },
            "per_detect_batch": {
                "preprocess_ms": 0.9, "inference_ms": 11.2, "postprocess_ms": 0.5,
                "ocsort_ms": 1.1, "display_ms": 0.04, "total_sequential_ms": 13.74,
            },
        },
        "display_stats": {
            "async_display": True,
            "frames_enqueued": 100,
            "frames_presented": 50,
            "frames_display_dropped": 0,
            "bg_render_ms_mean": bg_ms,
            "bg_render_ms_p95": bg_ms * 1.2,
            "backend_requested": "auto",
            "writer_backend": writer_backend,
            "gui_backend": None,
            "tile_hw": [360, 640],
            "canvas_hw": [360, 640] if streams == 1 else [720, 1280],
        },
    }
    if pts is not None:
        summ["pts_check"] = pts
    (exp_dir / "summary.json").write_text(json.dumps(summ), encoding="utf-8")
    (exp_dir / "metrics.json").write_text(json.dumps({
        "mean_std": {
            "HOTA": {"mean": hota, "std": 0.2},
            "MOTA": {"mean": hota - 2.0, "std": 0.3},
            "IDF1": {"mean": hota + 4.0, "std": 0.2},
        },
        "per_stream": {
            f"{exp}_s{i}": {"seq": "VNTraffic", "HOTA": hota}
            for i in range(streams)
        },
    }), encoding="utf-8")


class TestPhase11Step4Gst(unittest.TestCase):
    def test_gst_pipeline_builders(self):
        p_nvenc = build_gst_writer_pipeline("/tmp/out.mp4", 30.0, 1280, 720, bitrate=8_000_000, use_nvenc=True)
        self.assertIn("appsrc", p_nvenc)
        self.assertIn("nvvidconv", p_nvenc)
        self.assertIn("nvv4l2h264enc bitrate=8000000 insert-sps-pps=true", p_nvenc)
        self.assertIn("h264parse ! qtmux ! filesink location=/tmp/out.mp4 sync=false", p_nvenc)

        p_x264 = build_gst_writer_pipeline("/tmp/out.mp4", 30.0, 1280, 720, bitrate=8_000_000, use_nvenc=False)
        self.assertIn("x264enc bitrate=8000 speed-preset=ultrafast tune=zerolatency", p_x264)
        self.assertIn("h264parse ! qtmux ! filesink location=/tmp/out.mp4 sync=false", p_x264)

        p_nv3d = build_gst_display_pipeline(30.0, 1280, 720, sink="nv3dsink")
        self.assertIn("nvvidconv", p_nv3d)
        self.assertIn("nv3dsink sync=false", p_nv3d)

        p_egl = build_gst_display_pipeline(30.0, 1280, 720, sink="nveglglessink")
        self.assertIn("nvvidconv", p_egl)
        self.assertIn("nveglglessink sync=false", p_egl)

        p_auto = build_gst_display_pipeline(30.0, 1280, 720, sink="autovideosink")
        self.assertNotIn("nvvidconv", p_auto)
        self.assertIn("autovideosink sync=false", p_auto)

    def test_tiled_display_sink_backend_selection_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_p = Path(tmp) / "out.mp4"

            # Scenario A: CAP_GSTREAMER opens on first attempt -> gst_nvenc
            created_a = []

            def factory_a(*args):
                w = _FakeWriter(opened=True)
                created_a.append((args, w))
                return w

            sink_a = TiledDisplaySink(
                n_streams=1, tile_hw=(360, 640), fps=30.0,
                show_gui=False, save_path=out_p, async_display=False,
                backend="auto", writer_factory=factory_a,
            )
            self.assertEqual(sink_a.stats()["writer_backend"], "gst_nvenc")
            self.assertIn("nvv4l2h264enc", sink_a.stats()["gst_writer_pipeline"])
            sink_a.update_tile(0, np.zeros((360, 640, 3), dtype=np.uint8), [], fid=1)
            sink_a.present()
            sink_a.close()
            self.assertEqual(len(created_a), 1)
            self.assertEqual(created_a[0][1].frames, [(360, 640, 3)])
            self.assertTrue(created_a[0][1].released)

            # Scenario B: CAP_GSTREAMER fails (both nvenc & x264), OpenCV mp4v succeeds under backend="auto"
            created_b = []

            def factory_b(*args):
                is_gst = len(args) >= 2 and args[1] == cv2.CAP_GSTREAMER
                w = _FakeWriter(opened=not is_gst)
                created_b.append((is_gst, w))
                return w

            sink_b = TiledDisplaySink(
                n_streams=1, tile_hw=(360, 640), fps=30.0,
                show_gui=False, save_path=out_p, async_display=False,
                backend="auto", writer_factory=factory_b,
            )
            self.assertEqual(sink_b.stats()["writer_backend"], "opencv_mp4v")
            self.assertIsNone(sink_b.stats()["gst_writer_pipeline"])
            # 2 failed gst attempts (released) + 1 successful opencv writer
            self.assertEqual(len(created_b), 3)
            self.assertTrue(created_b[0][1].released)
            self.assertTrue(created_b[1][1].released)
            sink_b.close()
            self.assertTrue(created_b[2][1].released)

            # Scenario C: backend="gst" raises RuntimeError when both NVENC and x264 fail
            def factory_c(*args):
                return _FakeWriter(opened=False)

            with self.assertRaises(RuntimeError):
                TiledDisplaySink(
                    n_streams=1, tile_hw=(360, 640), fps=30.0,
                    show_gui=False, save_path=out_p, async_display=False,
                    backend="gst", writer_factory=factory_c,
                )

    def test_tiled_display_sink_1x1_and_2x2_zero_resize_fast_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            frame = np.full((360, 640, 3), 20, dtype=np.uint8)
            # Box in 1080x1920 coordinates: (300, 300) -> (900, 600) maps to (100, 100) -> (300, 200) on 360x640
            tracks = [(300.0, 300.0, 900.0, 600.0, 7)]

            # 1x1 layout
            mp4_1 = tmp_p / "tiled_1x1.mp4"
            sink1 = TiledDisplaySink(
                n_streams=1, tile_hw=(360, 640), fps=30.0,
                show_gui=False, save_path=mp4_1, async_display=False, backend="opencv",
            )
            self.assertEqual(sink1.stats()["canvas_hw"], [360, 640])
            self.assertEqual(sink1.stats()["tile_hw"], [360, 640])
            buf_id_before = id(sink1._tiles[0])
            sink1.update_tile(0, frame, tracks, fid=1, skipped=False, orig_hw=(1080, 1920))
            self.assertEqual(id(sink1._tiles[0]), buf_id_before)
            canvas1 = sink1.present()
            sink1.close()
            # Verify rectangle border drawn at scaled (x=100, y=100..200) rather than unscaled (300, 300)
            self.assertFalse(np.all(canvas1[100, 100] == 20))
            self.assertFalse(np.all(canvas1[200, 300] == 20))
            self.assertTrue(np.all(canvas1[300, 300] == 20))
            cap1 = cv2.VideoCapture(str(mp4_1))
            ok1, read1 = cap1.read()
            cap1.release()
            self.assertTrue(ok1)
            self.assertEqual(read1.shape, (360, 640, 3))

            # 2x2 layout
            mp4_4 = tmp_p / "tiled_2x2.mp4"
            sink4 = TiledDisplaySink(
                n_streams=4, tile_hw=(360, 640), fps=30.0,
                show_gui=False, save_path=mp4_4, async_display=False, backend="opencv",
            )
            self.assertEqual(sink4.stats()["canvas_hw"], [720, 1280])
            for sid in range(4):
                sink4.update_tile(sid, frame, tracks, fid=1, skipped=(sid % 2 == 1), orig_hw=(1080, 1920))
            sink4.present()
            sink4.close()
            cap4 = cv2.VideoCapture(str(mp4_4))
            ok4, read4 = cap4.read()
            cap4.release()
            self.assertTrue(ok4)
            self.assertEqual(read4.shape, (720, 1280, 3))

    def test_summarize_phase11_step4_gst_with_stage1_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            stage2_dir = tmp_p / "phase11_step4_gst"
            stage1_dir = tmp_p / "phase11_step2"

            _write_fake_exp(stage2_dir, "GST1_k0", 1, "gst_file", 0, {"1": 510}, 0.8, 3.2, 18.0, 74.0, "gst_nvenc",
                            pts={"checked": 4, "matched": 4, "all_matched": True})
            _write_fake_exp(stage2_dir, "GST1_k2", 1, "gst_file", 2, {"1": 170}, 0.8, 3.1, 14.5, 72.8, "gst_nvenc")
            _write_fake_exp(stage2_dir, "GST4_k0", 4, "gst_file", 0, {"4": 500, "1": 10}, 0.9, 5.5, 62.0, 71.5, "gst_nvenc",
                            pts={"checked": 4, "matched": 4, "all_matched": True})
            _write_fake_exp(stage2_dir, "GST4_k2", 4, "gst_file", 2, {"4": 165, "1": 5}, 0.9, 5.2, 41.0, 72.5, "gst_nvenc")
            _write_fake_exp(stage2_dir, "GST4_k3", 4, "gst_file", 3, {"1": 510}, 0.9, 5.0, 26.5, 70.4, "gst_nvenc")

            _write_fake_exp(stage1_dir, "ASYNC_CV_k2", 4, "cv_file", 2, {"4": 165}, 5.5, 77.0, 54.7, 72.67, "opencv_mp4v")
            _write_fake_exp(stage1_dir, "ASYNC_CV_k3", 4, "cv_file", 3, {"1": 510}, 5.7, 76.5, 34.2, 70.02, "opencv_mp4v")

            csv_p, md_p = summarize_phase11_step4_gst.summarize_dir(stage2_dir, stage1_dir=stage1_dir)
            self.assertTrue(csv_p.is_file())
            self.assertTrue(md_p.is_file())
            md = md_p.read_text(encoding="utf-8")
            self.assertIn("Bảng 1 — GStreamer 1 Luồng", md)
            self.assertIn("Bảng 2 — GStreamer 4 Luồng", md)
            self.assertIn("Bảng 3 — Phân rã 5 Khâu", md)
            self.assertIn("Bảng 4 & Sơ đồ Mermaid", md)
            self.assertIn("```mermaid", md)
            self.assertIn("`ASYNC_CV_k2` -> `GST4_k2`", md)
            self.assertIn("`ASYNC_CV_k3` -> `GST4_k3`", md)
            self.assertIn("4/4 OK", md)


if __name__ == "__main__":
    unittest.main()
