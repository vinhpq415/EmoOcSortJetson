"""Offline unit tests for Phase 11 Step 5 (skip_phase, multi-stream PTS indices, long suite GT, summaries)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from emo_ocsort.emo_policy import SkipPolicy  # noqa: E402
import build_vntraffic_long_suite as bsuite  # noqa: E402
import run_multi  # noqa: E402
import summarize_phase11_step4_gst as sum4  # noqa: E402
import summarize_phase11_step5 as sum5  # noqa: E402


def _write_step5_exp(
    root,
    exp,
    seqs,
    k,
    skip_phase,
    hota_per_stream,
    p95_ms=32.0,
    wall_s=17.9,
    frames_processed=2040,
    pts_per_stream=None,
    windows=None,
    throttle=False,
):
    exp_dir = root / exp
    exp_dir.mkdir(parents=True, exist_ok=True)
    n_streams = len(seqs)
    offsets = [0.0, 0.3, 0.6, 0.9][:n_streams]
    (exp_dir / "config.json").write_text(json.dumps({
        "exp": exp,
        "seq": seqs[0],
        "seqs": seqs,
        "streams": n_streams,
        "offsets_s": offsets,
        "source": "gst_file",
        "display_backend": "auto",
        "policy": {"name": "periodic_est", "k": k, "skip_phase": skip_phase},
    }), encoding="utf-8")

    summ = {
        "wall_s": wall_s,
        "frames_processed": frames_processed,
        "throughput_fps": round(frames_processed / wall_s, 2),
        "drop_ratio": 0.0,
        "latency_ms_mean": round(p95_ms * 0.72, 2),
        "latency_ms_p95": p95_ms,
        "decode_ms_per_frame": 33.2,
        "batch_hist": {"1": 500},
        "display_stats": {
            "bg_render_ms_mean": 12.4,
            "writer_backend": "gst_nvenc",
        },
    }
    if pts_per_stream is not None:
        total_chk = sum(p["checked"] for p in pts_per_stream)
        total_mat = sum(p["matched"] for p in pts_per_stream)
        pts_obj = {
            "checked": total_chk,
            "matched": total_mat,
            "all_matched": total_chk == total_mat,
            "per_stream": pts_per_stream,
            "details": [],
        }
        summ["pts_check"] = {
            "checked": total_chk,
            "matched": total_mat,
            "all_matched": total_chk == total_mat,
            "per_stream": pts_per_stream,
        }
        (exp_dir / "pts_check.json").write_text(json.dumps(pts_obj), encoding="utf-8")

    (exp_dir / "summary.json").write_text(json.dumps(summ), encoding="utf-8")

    per_stream = {}
    for i, (seq_name, h_val) in enumerate(zip(seqs, hota_per_stream)):
        per_stream[f"{exp}_s{i}"] = {
            "seq": seq_name,
            "HOTA": h_val,
            "MOTA": h_val + 10.0,
            "IDF1": h_val + 9.0,
            "IDSW": 5.0,
        }
    mean_h = sum(hota_per_stream) / len(hota_per_stream)
    var_h = sum((v - mean_h) ** 2 for v in hota_per_stream) / len(hota_per_stream)
    std_h = var_h ** 0.5
    (exp_dir / "metrics.json").write_text(json.dumps({
        "per_stream": per_stream,
        "mean_std": {
            "HOTA": {"mean": round(mean_h, 3), "std": round(std_h, 3)},
            "MOTA": {"mean": round(mean_h + 10.0, 3), "std": round(std_h, 3)},
            "IDF1": {"mean": round(mean_h + 9.0, 3), "std": round(std_h, 3)},
            "IDSW": {"mean": 5.0, "std": 0.0},
        },
    }), encoding="utf-8")

    sysmon = {
        "gpu": {"gpu_util_pct": {"mean": 68.5}},
        "cpu": {"max_core_mean_pct": 54.2},
        "power": {"VDD_IN": {"mean_mw": 28400.0}, "VDD_GPU_SOC": {"mean_mw": 14100.0}},
        "thermal": {"max_c": {"tj": 58.5, "gpu": 54.0}, "throttle_suspected": throttle},
        "windows": windows if windows is not None else [{"drop_ratio": 0.0, "latency_ms_p95": p95_ms}],
    }
    (exp_dir / "sysmon.json").write_text(json.dumps(sysmon), encoding="utf-8")


class TestPhase11Step5(unittest.TestCase):
    def test_skip_phase_periodic_est_k3_all_phases(self):
        with self.assertRaises(ValueError):
            SkipPolicy(name="periodic_est", k=3, skip_phase=-1)

        # Verify skip_phase=0 matches default (omitted skip_phase) identically.
        pol_default = SkipPolicy(name="periodic_est", k=3, fps=30.0)
        pol_p0 = SkipPolicy(name="periodic_est", k=3, fps=30.0, skip_phase=0)
        seq_default, seq_p0 = [], []
        for fid in range(1, 21):
            s_def, _ = pol_default.decide(None, fid, None)
            pol_default.commit(None, s_def)
            seq_default.append(s_def)

            s_p0, _ = pol_p0.decide(None, fid, None)
            pol_p0.commit(None, s_p0)
            seq_p0.append(s_p0)
        self.assertEqual(seq_default, seq_p0)

        # Verify p = 0, 1, 2, 3 over 20 frames: fid=1 always detected, fid>=2 matches (fid-1)%4 == p.
        for p in range(4):
            pol = SkipPolicy(name="periodic_est", k=3, fps=30.0, skip_phase=p)
            detected_fids = []
            for fid in range(1, 21):
                skip, _ = pol.decide(None, fid, None)
                pol.commit(None, skip)
                if not skip:
                    detected_fids.append(fid)
            self.assertEqual(detected_fids[0], 1, f"p={p}: fid=1 must always be detected")
            expected_after_1 = [fid for fid in range(2, 21) if (fid - 1) % 4 == p]
            self.assertEqual(detected_fids[1:], expected_after_1, f"p={p}: mismatch in detected frames")

    def test_pts_sample_indices_helper(self):
        self.assertEqual(run_multi._pts_sample_indices(None), (0, 30, 120, 240))
        self.assertEqual(run_multi._pts_sample_indices(510), (0, 30, 120, 240, 480))
        self.assertEqual(run_multi._pts_sample_indices(2500), (0, 30, 120, 240, 480, 1200, 2400))
        self.assertEqual(run_multi._pts_sample_indices(10500), (0, 30, 120, 240, 480, 1200, 2400, 5000, 10000))

    def test_orin_agx_3rail_power_sum_and_vdd_in(self):
        # Real Jetson Orin AGX reports 3 sub-rails (VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0) with no VDD_IN.
        orin_agx_sysmon = {
            "power": {
                "VDD_GPU_SOC": {"mean_mw": 16620.0},
                "VDD_CPU_CV": {"mean_mw": 2930.0},
                "VIN_SYS_5V0": {"mean_mw": 5120.0},
            }
        }
        self.assertAlmostEqual(sum5._extract_power_w(orin_agx_sysmon), 24.67, places=2)

        # Boards with VDD_IN must use VDD_IN directly without double-counting sub-rails.
        orin_nx_sysmon = {
            "power": {
                "VDD_IN": {"mean_mw": 28400.0},
                "VDD_CPU_GPU_CV": {"mean_mw": 14100.0},
            }
        }
        self.assertAlmostEqual(sum5._extract_power_w(orin_nx_sysmon), 28.40, places=2)

    def test_long_suite_gt_cycles_and_disjoint_clips(self):
        # Synthetic 500-frame MOT GT (plus a frame 501 row that must be ignored).
        src_gt = []
        for fr in range(1, 501):
            src_gt.append(f"{fr},1,100.0,200.0,50.0,40.0,1,1,1")
            src_gt.append(f"{fr},25,300.0,400.0,60.0,45.0,1,1,1")
        src_gt.append("501,1,100.0,200.0,50.0,40.0,1,1,1")

        master_gt, master_ids = bsuite.build_master_gt_lines(src_gt)
        self.assertEqual(len(master_gt), 21 * 500 * 2)
        self.assertEqual(master_ids, 21 * 2)

        stats = bsuite.validate_gt_lines(master_gt, bsuite.MASTER_FRAMES)
        self.assertEqual(stats["min_frame"], 1)
        self.assertEqual(stats["max_frame"], 10500)

        # Verify no track_id overlap between distinct cycles.
        cycle_id_sets = [set() for _ in range(bsuite.CYCLES)]
        for row in master_gt:
            parts = row.split(",")
            fr = int(parts[0])
            tid = int(parts[1])
            cycle_idx = (fr - 1) // bsuite.BASE_FRAMES
            cycle_id_sets[cycle_idx].add(tid)
        for i in range(bsuite.CYCLES):
            for j in range(i + 1, bsuite.CYCLES):
                self.assertTrue(cycle_id_sets[i].isdisjoint(cycle_id_sets[j]))

        # Verify the 4 clips are strictly disjoint, 2500 frames each, and cover mod 4 = {0,1,2,3}.
        intervals = [(lo, hi) for _, lo, hi in bsuite.CLIPS]
        for idx in range(len(intervals)):
            lo, hi = intervals[idx]
            self.assertEqual(hi - lo + 1, 2500)
            if idx > 0:
                prev_lo, prev_hi = intervals[idx - 1]
                self.assertGreater(lo, prev_hi, "clips must be strictly disjoint")

        mod4_phases = {(lo - 1) % 4 for _, lo, _ in bsuite.CLIPS}
        self.assertEqual(mod4_phases, {0, 1, 2, 3})
        mod2_phases = [(lo - 1) % 2 for _, lo, _ in bsuite.CLIPS]
        self.assertEqual(mod2_phases, [0, 1, 0, 1])

        for name, lo, hi in bsuite.CLIPS:
            clip_gt, clip_ids = bsuite.slice_gt_lines(master_gt, lo, hi)
            self.assertEqual(len(clip_gt), 2500 * 2, name)
            self.assertGreaterEqual(clip_ids, 10)
            c_stats = bsuite.validate_gt_lines(clip_gt, 2500)
            self.assertEqual(c_stats["min_frame"], 1)
            self.assertEqual(c_stats["max_frame"], 2500)

        # Duplicate (frame, tid) must fail validate_gt_lines.
        with self.assertRaises(AssertionError):
            bsuite.validate_gt_lines(["1,5,0,0,10,10,1,1,1", "1,5,1,1,10,10,1,1,1"], 10)

    def test_summarize_step5_and_updated_step4(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)

            # 1) Step 5 summary test
            s5_dir = tmp_p / "phase11_step5_val"
            pts_4ch = [
                {"sid": i, "seq": f"VNTraffic_c{i+1}", "checked": 7, "matched": 7, "all_matched": True}
                for i in range(4)
            ]
            _write_step5_exp(s5_dir, "P17_k1_p0", ["VNTraffic"] * 4, k=1, skip_phase=0, hota_per_stream=[73.5] * 4)
            _write_step5_exp(s5_dir, "P17_k1_p1", ["VNTraffic"] * 4, k=1, skip_phase=1, hota_per_stream=[72.9] * 4)
            _write_step5_exp(s5_dir, "P17_k3_p0", ["VNTraffic"] * 4, k=3, skip_phase=0, hota_per_stream=[71.8] * 4)
            _write_step5_exp(s5_dir, "P17_k3_p1", ["VNTraffic"] * 4, k=3, skip_phase=1, hota_per_stream=[70.2] * 4)
            _write_step5_exp(
                s5_dir,
                "CLIP4_83s_k3",
                ["VNTraffic_c1", "VNTraffic_c2", "VNTraffic_c3", "VNTraffic_c4"],
                k=3,
                skip_phase=0,
                hota_per_stream=[71.5, 70.4, 71.1, 70.8],
                wall_s=84.3,
                frames_processed=10000,
                pts_per_stream=pts_4ch,
            )
            _write_step5_exp(
                s5_dir,
                "LONG4_350s_k3",
                ["VNTraffic_x21"] * 4,
                k=3,
                skip_phase=0,
                hota_per_stream=[71.2] * 4,
                wall_s=351.0,
                frames_processed=42000,
                pts_per_stream=[
                    {"sid": i, "seq": "VNTraffic_x21", "checked": 9, "matched": 9, "all_matched": True}
                    for i in range(4)
                ],
                windows=[{"drop_ratio": 0.0}, {"drop_ratio": 0.001}],
                throttle=False,
            )

            csv5, md5 = sum5.summarize_dir(s5_dir)
            self.assertTrue(csv5.is_file())
            self.assertTrue(md5.is_file())
            md5_text = md5.read_text(encoding="utf-8")
            self.assertIn("Bảng 1 — Quét Pha Skip", md5_text)
            self.assertIn("Bảng 2 — 4 Luồng × 4 Clip Rời Nhau", md5_text)
            self.assertIn("Bảng 3 — 4 Luồng × Video Liền Mạch", md5_text)
            self.assertIn("28/28 (4/4 ch OK)", md5_text)
            self.assertIn("36/36 (4/4 ch OK)", md5_text)
            self.assertIn("71.50 / 70.40 / 71.10 / 70.80", md5_text)
            self.assertIn("`NO`", md5_text)

            # 2) Updated Step 4 summary test (Source Read/Pacing, Wall / Steady FPS, ASYNC_PRE pairs)
            s1_dir = tmp_p / "stage1"
            s2_dir = tmp_p / "stage2"
            for root_d, exp_name, src, k_val, hota_v in [
                (s1_dir, "ASYNC_PRE_k3", "predecode", 3, 71.78),
                (s1_dir, "ASYNC_CV_k3", "cv_file", 3, 70.02),
                (s2_dir, "GST4_k3", "gst_file", 3, 71.80),
            ]:
                ed = root_d / exp_name
                ed.mkdir(parents=True, exist_ok=True)
                (ed / "config.json").write_text(json.dumps({
                    "exp": exp_name, "streams": 4, "offsets_s": [0.0, 0.3, 0.6, 0.9],
                    "source": src, "policy": {"name": "periodic_est", "k": k_val},
                }), encoding="utf-8")
                (ed / "summary.json").write_text(json.dumps({
                    "wall_s": 18.0, "frames_processed": 2040, "throughput_fps": 113.3,
                    "drop_ratio": 0.0, "latency_ms_mean": 14.0, "latency_ms_p95": 30.7,
                    "decode_ms_per_frame": 33.2 if src == "gst_file" else 5.7,
                    "batch_hist": {"1": 510},
                    "display_stats": {"bg_render_ms_mean": 13.5, "writer_backend": "gst_nvenc"},
                }), encoding="utf-8")
                (ed / "metrics.json").write_text(json.dumps({
                    "mean_std": {
                        "HOTA": {"mean": hota_v, "std": 0.1},
                        "MOTA": {"mean": 83.0, "std": 0.1},
                        "IDF1": {"mean": 82.0, "std": 0.1},
                    },
                }), encoding="utf-8")

            _, md4 = sum4.summarize_dir(s2_dir, stage1_dir=s1_dir)
            md4_text = md4.read_text(encoding="utf-8")
            self.assertIn("Source Read/Pacing (ms/f)", md4_text)
            self.assertIn("Wall / Steady FPS", md4_text)
            self.assertIn("`ASYNC_PRE_k3` -> `GST4_k3`", md4_text)
            self.assertIn("`ASYNC_CV_k3` -> `GST4_k3`", md4_text)
            self.assertIn("fid=2", md4_text)


if __name__ == "__main__":
    unittest.main()
