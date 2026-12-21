"""Unit and integration tests for Phase 11 Stage 1 (4-way split, --seqs, offset 0.3s, TiledDisplaySink)."""
import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from emo_ocsort.multistream import MultiStreamRunner  # noqa: E402
from emo_ocsort.sources import CvFileSource  # noqa: E402
from emo_ocsort.tracker import DEFAULT_OCSORT  # noqa: E402
from emo_ocsort.vis import TiledDisplaySink  # noqa: E402
import split_vntraffic_4way  # noqa: E402
import summarize_phase11_step2  # noqa: E402


class DummyBoxDetector:
    """Fast deterministic detector returning one moving box per frame with synthetic stage timings."""

    def __init__(self):
        self.calls = 0
        self.last_timing = {"pre_ms": 0.5, "infer_ms": 2.0, "post_ms": 0.3}

    def __call__(self, frames, orig_shapes=None):
        self.calls += 1
        out = []
        for f in frames:
            val = int(f[0, 0, 0])
            x1 = 40.0 + (val % 60) * 2.0
            out.append(np.array([[x1, 50.0, x1 + 80.0, 110.0, 0.9]], dtype=np.float32))
        self.last_timing = {"pre_ms": 0.5, "infer_ms": 2.0, "post_ms": 0.3, "batch": len(frames)}
        return out


def _make_frames(n, h=120, w=160, seed_offset=0):
    frames = []
    for i in range(n):
        img = np.full((h, w, 3), (i + seed_offset) % 255, dtype=np.uint8)
        frames.append(img)
    return frames


def _write_test_mp4(path, frames, fps=30.0):
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    assert writer.isOpened(), f"failed to open VideoWriter for {path}"
    try:
        for f in frames:
            writer.write(f)
    finally:
        writer.release()


class TestPhase11Step2(unittest.TestCase):
    def test_split_gt_lines_filters_and_reindexes(self):
        gt_lines = [
            "1,10,10,20,30,40,1,1,1",
            "125,11,15,25,35,45,1,1,1",
            "126,11,16,26,35,45,1,1,1",
            "250,12,20,30,40,50,1,1,1",
            "251,13,22,32,40,50,1,1,1",
        ]
        p2, n_ids = split_vntraffic_4way.split_gt_lines(gt_lines, 126, 250)
        self.assertEqual(n_ids, 2)
        self.assertEqual(len(p2), 2)
        self.assertTrue(p2[0].startswith("1,11,"))
        self.assertTrue(p2[1].startswith("125,12,"))

    def test_offset_03s_k3_is_pure_b1_and_k2_collides_to_b4(self):
        fps = 30.0
        offsets = [0.0, 0.3, 0.6, 0.9]
        seqs = ["VNTraffic_p1", "VNTraffic_p2", "VNTraffic_p3", "VNTraffic_p4"]
        frames_per_stream = [_make_frames(60, seed_offset=i * 10) for i in range(4)]

        # k=3 with offset 0.3s (9 frames @ 30 FPS): 9 mod 4 == 1 -> 100% batch=1
        runner_k3 = MultiStreamRunner(
            frames=None,
            fps=fps,
            n_streams=4,
            offsets_s=offsets,
            detector=DummyBoxDetector(),
            tracker_cfg=dict(DEFAULT_OCSORT),
            policy_cfg={"name": "periodic_est", "k": 3, "afd": False},
            mode="offline",
            async_gpu=False,
            frames_per_stream=frames_per_stream,
            fps_per_stream=[fps] * 4,
            seq_names=seqs,
        ).run()
        summ_k3 = runner_k3.summary()
        det_batches_k3 = {b: c for b, c in summ_k3["batch_hist"].items() if int(b) > 0}
        self.assertEqual(set(det_batches_k3.keys()), {"1"})
        self.assertEqual([s["seq"] for s in summ_k3["per_stream"]], seqs)

        # k=2 with offset 0.3s (9 frames @ 30 FPS): 9 mod 3 == 0 -> steady-state collides into batch=4
        runner_k2 = MultiStreamRunner(
            frames=None,
            fps=fps,
            n_streams=4,
            offsets_s=offsets,
            detector=DummyBoxDetector(),
            tracker_cfg=dict(DEFAULT_OCSORT),
            policy_cfg={"name": "periodic_est", "k": 2, "afd": False},
            mode="offline",
            async_gpu=False,
            frames_per_stream=frames_per_stream,
            fps_per_stream=[fps] * 4,
            seq_names=seqs,
        ).run()
        summ_k2 = runner_k2.summary()
        self.assertIn("4", summ_k2["batch_hist"])
        self.assertGreater(summ_k2["batch_hist"]["4"], 5)

    def test_tiled_display_sink_with_cv_file_and_stage_breakdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            seqs = ["VNTraffic_p1", "VNTraffic_p2", "VNTraffic_p3", "VNTraffic_p4"]
            sources = []
            for i in range(4):
                vp = tmp_p / f"{seqs[i]}.mp4"
                _write_test_mp4(vp, _make_frames(12, h=120, w=160, seed_offset=i * 20), fps=30.0)
                sources.append(CvFileSource(vp, fps=30.0, offset_s=i * 0.05, expected_total=12))

            tiled_mp4 = tmp_p / "tiled_2x2.mp4"
            sink = TiledDisplaySink(
                n_streams=4,
                tile_hw=(120, 160),
                fps=30.0,
                show_gui=False,
                save_path=tiled_mp4,
                seq_names=seqs,
            )
            runner = MultiStreamRunner(
                frames=None,
                fps=30.0,
                n_streams=4,
                offsets_s=[i * 0.05 for i in range(4)],
                detector=DummyBoxDetector(),
                tracker_cfg=dict(DEFAULT_OCSORT),
                policy_cfg={"name": "periodic_est", "k": 3, "afd": False},
                mode="realtime",
                async_gpu=False,
                sources=sources,
                fps_per_stream=[30.0] * 4,
                seq_names=seqs,
                display_sink=sink,
            ).run()
            summ = runner.summary()
            self.assertIn("display", summ["ms_per_processed_frame"])
            self.assertGreaterEqual(summ["ms_per_processed_frame"]["display"], 0.0)
            self.assertIn("display_stats", summ)
            self.assertTrue(summ["display_stats"]["async_display"])
            self.assertGreaterEqual(summ["display_stats"]["frames_presented"], 1)
            sb = summ["stage_breakdown_ms"]["per_detect_batch"]
            for key in ("preprocess_ms", "inference_ms", "postprocess_ms", "ocsort_ms", "display_ms", "total_sequential_ms"):
                self.assertIn(key, sb)
            self.assertTrue(tiled_mp4.is_file())
            cap = cv2.VideoCapture(str(tiled_mp4))
            ok, canvas = cap.read()
            cap.release()
            self.assertTrue(ok)
            self.assertEqual(canvas.shape, (240, 320, 3))

    def test_summarize_phase11_step2_outputs_csv_and_mermaid(self):
        with tempfile.TemporaryDirectory() as tmp:
            phase_dir = Path(tmp)
            exp_dir = phase_dir / "SEQ_PRE_k3"
            exp_dir.mkdir(parents=True)
            (exp_dir / "config.json").write_text(json.dumps({
                "exp": "SEQ_PRE_k3",
                "streams": 4,
                "source": "predecode",
                "async_gpu": False,
                "policy": {"name": "periodic_est", "k": 3},
            }))
            (exp_dir / "summary.json").write_text(json.dumps({
                "batch_hist": {"1": 128},
                "throughput_fps": 120.0,
                "drop_ratio": 0.0,
                "latency_ms_mean": 12.5,
                "latency_ms_p95": 18.2,
                "decode_ms_per_frame": 1.1,
                "ms_per_processed_frame": {"decision": 0.1, "advance": 0.0, "est": 0.2, "track": 0.4, "display": 2.1},
                "stage_breakdown_ms": {
                    "per_processed_frame": {
                        "preprocess_ms": 0.3, "inference_ms": 3.5, "postprocess_ms": 0.2,
                        "ocsort_ms": 0.7, "display_ms": 2.1, "total_sequential_ms": 6.8,
                    },
                    "per_detect_batch": {
                        "preprocess_ms": 1.2, "inference_ms": 14.0, "postprocess_ms": 0.8,
                        "ocsort_ms": 1.5, "display_ms": 2.1, "total_sequential_ms": 19.6,
                    },
                },
            }))
            (exp_dir / "metrics.json").write_text(json.dumps({
                "mean_std": {"HOTA": {"mean": 70.1, "std": 1.0}, "MOTA": {"mean": 68.0, "std": 1.2}, "IDF1": {"mean": 75.5, "std": 0.8}},
                "per_stream": {
                    f"SEQ_PRE_k3_s{i}": {"seq": f"VNTraffic_p{i+1}", "HOTA": 70.0 + i * 0.1}
                    for i in range(4)
                },
            }))
            csv_p, md_p = summarize_phase11_step2.summarize_dir(phase_dir)
            self.assertTrue(csv_p.is_file())
            self.assertTrue(md_p.is_file())
            md = md_p.read_text()
            self.assertIn("```mermaid", md)
            self.assertIn("1. Preprocess", md)
            self.assertIn("5. Display 2x2", md)
            self.assertIn("SEQ_PRE_k3", md)

    def test_run_multi_seqs_end_to_end_with_trackeval(self):
        import types
        import run_multi

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            data_root = tmp_p / "data"
            out_root = tmp_p / "out"
            seqs = ["S_p1", "S_p2", "S_p3", "S_p4"]
            meta = {"benchmark": "VEHICLE", "split": "test", "sequences": {}}
            (data_root / "videos").mkdir(parents=True)
            gt_base = data_root / "trackeval" / "gt" / "mot_challenge" / "VEHICLE-test"
            for i, s_name in enumerate(seqs):
                frames = _make_frames(10, h=120, w=160, seed_offset=i * 10)
                _write_test_mp4(data_root / "videos" / f"{s_name}.mp4", frames, fps=30.0)
                meta["sequences"][s_name] = {
                    "video": f"videos/{s_name}.mp4",
                    "fps": 30.0,
                    "width": 160,
                    "height": 120,
                    "video_num_frames": 10,
                    "seq_length": 10,
                    "eval_range": [1, 10],
                }
                gt_dir = gt_base / s_name
                (gt_dir / "gt").mkdir(parents=True)
                gt_rows = [f"{fid},1,{40 + ((fid - 1 + i * 10) % 60) * 2},50,80,60,1,1,1" for fid in range(1, 11)]
                (gt_dir / "gt" / "gt.txt").write_text("\n".join(gt_rows) + "\n", newline="\n")
                (gt_dir / "seqinfo.ini").write_text(
                    f"[Sequence]\nname={s_name}\nimDir=img1\nframeRate=30\nseqLength=10\nimWidth=160\nimHeight=120\nimExt=.jpg\n",
                    newline="\n",
                )
            (data_root / "sequences.json").write_text(json.dumps(meta, indent=2), newline="\n")

            args = argparse.Namespace(
                exp="P11_E2E",
                phase="phase11_test",
                seq="S_p1",
                seqs=seqs,
                streams=4,
                offsets=[0.0, 0.05, 0.1, 0.15],
                mode="offline",
                max_frames=None,
                use_cache=False,
                precision="fp32",
                policy="periodic_est",
                k=3,
                sim_thresh=0.75,
                afd=0,
                drops_count=0,
                async_gpu=0,
                cuda_graph=0,
                gpu_preprocess=0,
                gpu_postprocess=0,
                imgsz=[384, 640],
                weights=None,
                switch_interval=0.0,
                closed_form=1,
                tracker_procs=0,
                sysmon=0,
                sysmon_interval=0.5,
                long_window_s=60.0,
                temp_threshold_c=80.0,
                duration_s=None,
                skip_eval=False,
                pin_trackers=0,
                source="predecode",
                codec="h264",
                rtsp_urls=None,
                rtsp_base="rtsp://127.0.0.1:8554/stream",
                rtsp_protocol="tcp",
                rtsp_latency=0,
                verify_pts=0,
                source_hw=None,
                reuse_buffers=1,
                display=0,
                save_tiled_video=str(out_root / "phase11_test" / "P11_E2E" / "tiled_2x2.mp4"),
                **DEFAULT_OCSORT,
            )

            eval_calls = []

            def _fake_eval(trackers_folder, trackers, seqs=None, output_folder=None):
                eval_calls.append((list(trackers), list(seqs or [])))
                for trk in trackers:
                    for sq in (seqs or []):
                        pred_p = Path(trackers_folder) / "VEHICLE-test" / trk / "data" / f"{sq}.txt"
                        self.assertTrue(pred_p.is_file(), f"missing filtered pred {pred_p}")
                return {"trackers": trackers, "seqs": seqs}, ""

            def _fake_summarize(res, tracker):
                return {
                    sq: {
                        "HOTA": 85.0, "DetA": 86.0, "AssA": 84.0, "LocA": 90.0,
                        "MOTA": 80.0, "MOTP": 88.0, "IDF1": 87.0, "IDSW": 0, "FP": 1, "FN": 2,
                    }
                    for sq in res["seqs"]
                }

            fake_te = types.SimpleNamespace(evaluate=_fake_eval, summarize=_fake_summarize)
            fake_torch = types.SimpleNamespace(
                cuda=types.SimpleNamespace(is_available=lambda: False, get_device_name=lambda _d: "cpu"),
                device=lambda s: types.SimpleNamespace(type=s),
            )
            fake_det_mod = types.SimpleNamespace(
                YoloV5Detector=lambda **kw: DummyBoxDetector(),
                auto_fp16=lambda _d: False,
            )
            with patch.dict(sys.modules, {"run_trackeval": fake_te, "torch": fake_torch, "emo_ocsort.detector": fake_det_mod}), \
                 patch.object(run_multi.paths, "data_root", return_value=data_root), \
                 patch.object(run_multi.paths, "output_root", return_value=out_root), \
                 patch.object(run_multi.paths, "sequences_json", return_value=data_root / "sequences.json"), \
                 patch.object(run_multi.paths, "video_path", side_effect=lambda s: data_root / "videos" / f"{s}.mp4"), \
                 patch("filter_preds.DEFAULT_META", str(data_root / "sequences.json")):
                run_multi.run_experiment(args)

            self.assertEqual(len(eval_calls), 4)
            exp_dir = out_root / "phase11_test" / "P11_E2E"
            met = json.loads((exp_dir / "metrics.json").read_text())
            self.assertEqual(len(met["per_stream"]), 4)
            for i, s_name in enumerate(seqs):
                self.assertEqual(met["per_stream"][f"P11_E2E_s{i}"]["seq"], s_name)
                self.assertAlmostEqual(met["per_stream"][f"P11_E2E_s{i}"]["HOTA"], 85.0)
            self.assertTrue((exp_dir / "tiled_2x2.mp4").is_file())


if __name__ == "__main__":
    unittest.main()
