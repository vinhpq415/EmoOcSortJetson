import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from emo_ocsort.ocsort_tracker.ocsort import KalmanBoxTracker, OCSort  # noqa: E402
from emo_ocsort.sources import compute_isotropic_source_hw  # noqa: E402
from emo_ocsort.tracker import DEFAULT_OCSORT  # noqa: E402
import run_multi  # noqa: E402
import summarize_phase11_gram  # noqa: E402


def _box_iou(a, b):
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class TestPhase11GramFixes(unittest.TestCase):
    def test_compute_isotropic_source_hw(self):
        cases = [
            ((1080, 1920), (384, 640), (360, 640)),
            ((720, 1200), (384, 640), (384, 640)),
            ((960, 1280), (384, 640), (384, 512)),
            ((720, 1280), (384, 640), (360, 640)),
        ]
        for orig_hw, target_hw, expected in cases:
            got = compute_isotropic_source_hw(orig_hw, target_hw)
            self.assertEqual(got, expected, f"orig={orig_hw}, target={target_hw}")
            self.assertEqual(got[0] % 2, 0)
            self.assertEqual(got[1] % 2, 0)
            ar_orig = orig_hw[1] / orig_hw[0]
            ar_got = got[1] / got[0]
            self.assertLess(abs(ar_got - ar_orig) / ar_orig, 0.005)

    def test_source_hw_aspect_ratio_warning_and_auto_mode(self):
        seqs = ["GRAM_M30_HD_c1", "GRAM_M30_HD_c2"]
        orig_hws = [(720, 1200), (720, 1200)]

        # Explicit 360x640 on 720x1200 -> 6.7% aspect mismatch -> warning per stream
        hws, mode, warns = run_multi._resolve_source_hws([360, 640], "gst_file", seqs, orig_hws, (384, 640))
        self.assertEqual(mode, "explicit")
        self.assertEqual(hws, [(360, 640), (360, 640)])
        self.assertEqual(len(warns), 2)
        self.assertIn(">3%", warns[0])

        # Explicit 384x640 on 720x1200 -> exact match -> no warnings
        hws2, mode2, warns2 = run_multi._resolve_source_hws([384, 640], "gst_file", seqs, orig_hws, (384, 640))
        self.assertEqual(mode2, "explicit")
        self.assertEqual(hws2, [(384, 640), (384, 640)])
        self.assertEqual(warns2, [])

        # Auto-isotropic 0 0 on mixed resolutions -> exact per-stream fit, no warnings
        hws3, mode3, warns3 = run_multi._resolve_source_hws(
            [0, 0], "gst_file", ["GRAM_M30_HD", "VNTraffic"], [(720, 1200), (1080, 1920)], (384, 640)
        )
        self.assertEqual(mode3, "auto_isotropic")
        self.assertEqual(hws3, [(384, 640), (360, 640)])
        self.assertEqual(warns3, [])

        # Partial zero is rejected
        with self.assertRaises(SystemExit):
            run_multi._resolve_source_hws([0, 640], "gst_file", seqs, orig_hws, (384, 640))

    def test_kalman_legacy_compat_and_multicache_isolation(self):
        # Verify DEFAULT_OCSORT has no None values and contains the new float defaults
        self.assertNotIn(None, DEFAULT_OCSORT.values())
        self.assertEqual(DEFAULT_OCSORT["kf_r_scale"], 1.0)
        self.assertEqual(DEFAULT_OCSORT["kf_q_scale_vel"], 0.01)

        bbox = np.array([100.0, 200.0, 220.0, 300.0, 0.9])
        trk_legacy = KalmanBoxTracker(bbox, kf_r_scale=10.0, kf_q_scale_vel=0.0001)
        expected_R = np.diag([1.0, 1.0, 10.0, 10.0])
        expected_P = np.diag([10.0, 10.0, 10.0, 10.0, 10000.0, 10000.0, 10000.0])
        expected_Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.01, 0.01, 0.0001])
        np.testing.assert_allclose(trk_legacy.kf.R, expected_R, atol=1e-12)
        np.testing.assert_allclose(trk_legacy.kf.P, expected_P, atol=1e-12)
        np.testing.assert_allclose(trk_legacy.kf.Q, expected_Q, atol=1e-12)

        # Ensure _multi_cache isolates distinct kf_q_scale_vel values
        KalmanBoxTracker._multi_cache.clear()
        t_new = KalmanBoxTracker(bbox, kf_r_scale=1.0, kf_q_scale_vel=0.01)
        t_old = KalmanBoxTracker(bbox, kf_r_scale=10.0, kf_q_scale_vel=0.0001)
        t_new.predict_skip_n(3, oru=False)
        t_old.predict_skip_n(3, oru=False)
        self.assertGreater(float(t_new.kf.P[6, 6]), float(t_old.kf.P[6, 6]))
        self.assertIn((3, 0.01, 0.01), KalmanBoxTracker._multi_cache)
        self.assertIn((3, 0.01, 0.0001), KalmanBoxTracker._multi_cache)

    def test_perspective_receding_vehicle_k2_skip_iou(self):
        """Receding highway vehicle under 1/Z perspective: new KF prevents area-shrink collapse at k=2."""
        # Build 75-frame (~2.5s @ 30 FPS, ~70m @ 100 km/h) receding trajectory: y: 600->180, size: 160x140 -> 45x42.
        n_frames = 75
        z_vals = np.linspace(1.0, 3.5, n_frames)
        inv_z = 1.0 / z_vals
        # Map inv_z in [1/3.5, 1.0] linearly to y in [180, 600], w in [45, 160], h in [42, 140]
        t_norm = (inv_z - inv_z[-1]) / (inv_z[0] - inv_z[-1])
        gt_boxes = []
        for t in t_norm:
            cx = 600.0 + 30.0 * (1.0 - t)
            cy = 180.0 + (600.0 - 180.0) * t
            w = 45.0 + (160.0 - 45.0) * t
            h = 42.0 + (140.0 - 42.0) * t
            gt_boxes.append(np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0, 0.9], dtype=np.float64))

        def run_k2(kf_r_scale, kf_q_scale_vel):
            trk = OCSort(
                det_thresh=0.3,
                min_hits=1,
                skip_mode="V1",
                skip_oru=False,
                kf_r_scale=kf_r_scale,
                kf_q_scale_vel=kf_q_scale_vel,
            )
            skip_ious = []
            for idx, gt in enumerate(gt_boxes):
                if idx % 3 == 0:
                    trk.update(gt.reshape(1, 5).copy(), (720, 1200), (720, 1200))
                else:
                    out = trk.skip()
                    if idx >= 12 and len(out) > 0:
                        skip_ious.append(_box_iou(out[0, :4], gt[:4]))
            return float(np.mean(skip_ious))

        mean_iou_new = run_k2(1.0, 0.01)
        mean_iou_legacy = run_k2(10.0, 0.0001)
        self.assertGreater(mean_iou_new, 0.80, f"expected new KF skip IoU > 0.80, got {mean_iou_new:.4f}")
        self.assertLess(mean_iou_legacy, 0.65, f"expected legacy KF skip IoU < 0.65, got {mean_iou_legacy:.4f}")

    def test_offset_step_frames_and_summarize_phase11_gram(self):
        offsets = run_multi._resolve_offsets([0.0, 0.3, 0.6, 0.9], streams=4, fps=30.0, offset_step_frames=7)
        self.assertEqual(offsets, [0.0, 0.233333, 0.466667, 0.7])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            def _make_exp(name, source, wall_s, presented, enq, disp_drop, bg_ms, backend, hota, loca, mota, idf1, fp, fn):
                d = root / name
                d.mkdir(parents=True)
                (d / "config.json").write_text(json.dumps({
                    "source": source,
                    "offsets_s": [0.0, 0.233333, 0.466667, 0.7],
                    "policy": {"k": 2},
                    "display_backend": backend,
                }), encoding="utf-8")
                (d / "summary.json").write_text(json.dumps({
                    "wall_s": wall_s,
                    "frames_processed": 9000 if "75s" in name else 37560,
                    "throughput_fps": 118.5,
                    "drop_ratio": 0.0,
                    "latency_ms_mean": 14.0,
                    "latency_ms_p95": 31.0,
                    "decode_ms_per_frame": 33.25 if source == "gst_file" else 2.7,
                    "display_stats": {
                        "frames_enqueued": enq,
                        "frames_presented": presented,
                        "frames_display_dropped": disp_drop,
                        "bg_render_ms_mean": bg_ms,
                        "writer_backend": backend,
                    },
                }), encoding="utf-8")
                (d / "metrics.json").write_text(json.dumps({
                    "mean_std": {
                        "HOTA": {"mean": hota, "std": 0.1},
                        "LocA": {"mean": loca, "std": 0.1},
                        "MOTA": {"mean": mota, "std": 0.1},
                        "IDF1": {"mean": idf1, "std": 0.1},
                        "IDSW": {"mean": 4.0, "std": 0.5},
                        "FP": {"mean": fp, "std": 10.0},
                        "FN": {"mean": fn, "std": 10.0},
                    }
                }), encoding="utf-8")
                # Orin AGX 3-rail power (no VDD_IN total rail -> must sum all 3 rails = 24.67W)
                (d / "sysmon.json").write_text(json.dumps({
                    "gpu": {"gpu_util_pct": {"mean": 28.0}},
                    "cpu": {"max_core_mean_pct": 18.0},
                    "power": {
                        "VDD_GPU_SOC": {"mean_mw": 16600.0},
                        "VDD_CPU_CV": {"mean_mw": 2970.0},
                        "VIN_SYS_5V0": {"mean_mw": 5100.0},
                    },
                    "thermal": {"max_c": {"tj": 54.5}, "throttle_suspected": False},
                    "windows": [{"drop_ratio": 0.0}],
                }), encoding="utf-8")

            _make_exp("CV4_75s_k2", "cv_file", 75.7, 1100, 9000, 4500, 68.0, "opencv_mp4v", 63.0, 81.0, 71.0, 84.0, 900, 1000)
            _make_exp("GST4_75s_k2", "gst_file", 75.7, 2200, 9000, 2900, 6.5, "gst_nvenc", 63.5, 81.5, 72.0, 85.0, 850, 950)
            _make_exp("GST4_75s_k2_legacyKF", "gst_file", 75.7, 2200, 9000, 2900, 6.5, "gst_nvenc", 56.4, 77.8, 53.9, 75.1, 1492, 1881)
            _make_exp("GST4_313s_k1", "gst_file", 313.7, 8880, 37560, 13548, 8.7, "gst_nvenc", 64.0, 81.2, 72.5, 84.5, 3800, 4200)

            csv_p, md_p = summarize_phase11_gram.summarize_dir(root)
            md = md_p.read_text(encoding="utf-8")
            self.assertIn("Out Video FPS", md)
            self.assertIn("LocA", md)
            self.assertIn("FP / FN", md)
            self.assertNotIn("Disp Drop (%)", md)
            self.assertIn("GST4_75s_k2_legacyKF", md)
            self.assertIn("24.7W", md)

            with open(csv_p, encoding="utf-8") as f:
                rows = {r["exp"]: r for r in csv.DictReader(f)}
            self.assertAlmostEqual(float(rows["GST4_75s_k2"]["out_video_fps"]), 29.3, places=1)
            self.assertAlmostEqual(float(rows["CV4_75s_k2"]["out_video_fps"]), 14.7, places=1)
            self.assertAlmostEqual(float(rows["GST4_75s_k2"]["power_w"]), 24.67, places=2)
            self.assertIn("display_coalesced_pct", rows["GST4_75s_k2"])


if __name__ == "__main__":
    unittest.main()
