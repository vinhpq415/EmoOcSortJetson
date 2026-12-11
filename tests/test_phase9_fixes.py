import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from emo_ocsort.emo_policy import SkipPolicy  # noqa: E402
from emo_ocsort.multistream import MultiStreamRunner  # noqa: E402
from emo_ocsort.tracker import DEFAULT_OCSORT, OCSortTracker  # noqa: E402


class Phase9StartupAndRenderFixTests(unittest.TestCase):
    def test_startup_tracks_have_no_blind_window_at_frames_4_to_9_under_skip(self):
        for k in (1, 2, 3):
            for vectorized in (False, True):
                with self.subTest(k=k, vectorized=vectorized):
                    cfg = {**DEFAULT_OCSORT, "min_hits": 3, "skip_mode": "V1",
                           "skip_oru": False, "vectorized": vectorized}
                    tracker = OCSortTracker(**cfg)
                    policy = SkipPolicy(name="periodic_est", k=k, afd=True, fps=30.0)
                    dummy_frame = np.zeros((360, 640, 3), dtype=np.uint8)

                    counts_by_fid = {}
                    ids_by_fid = {}
                    for fid in range(1, 19):
                        x = 40.0 + fid * 3.0
                        dets = np.asarray([
                            [x, 60.0, x + 50.0, 105.0, 0.88],
                            [300.0, 120.0 + fid * 1.5, 360.0, 175.0 + fid * 1.5, 0.82],
                        ], dtype=np.float32)
                        skip, _ = policy.decide(dummy_frame, fid, tracker)
                        out = tracker.skip() if skip else tracker.update(dets, (360, 640))
                        policy.commit(dummy_frame, skip)
                        counts_by_fid[fid] = len(out)
                        ids_by_fid[fid] = sorted(int(r[4]) for r in out)

                    for fid in range(1, 19):
                        self.assertEqual(
                            counts_by_fid[fid], 2,
                            msg=f"Expected 2 tracks at frame {fid} (k={k}, vec={vectorized}), got {counts_by_fid}",
                        )
                        self.assertEqual(ids_by_fid[fid], ids_by_fid[1])

    def test_startup_grace_survives_initial_advance_drops(self):
        cfg = {**DEFAULT_OCSORT, "min_hits": 3, "skip_mode": "V1", "skip_oru": False}
        tracker = OCSortTracker(**cfg)
        dets1 = np.asarray([[50.0, 60.0, 100.0, 110.0, 0.9]], dtype=np.float32)
        out1 = tracker.update(dets1, (360, 640))
        self.assertEqual(len(out1), 1)

        # Even if 3 real-time frames were dropped right after frame 1, det_frame_count is still 1 <= 3.
        tracker.advance(3, closed_form=True)
        dets5 = np.asarray([[56.0, 60.0, 106.0, 110.0, 0.9]], dtype=np.float32)
        out5 = tracker.update(dets5, (360, 640))
        self.assertEqual(len(out5), 1)

    def test_multistream_tracker_procs_no_gap_frames_4_to_9(self):
        frames = [np.zeros((160, 320, 3), dtype=np.uint8) for _ in range(15)]

        class MovingDet:
            def __init__(self):
                self.last_timing = {"infer_ms": 0.0}

            def __call__(self, batch):
                det = np.asarray([[30.0, 40.0, 80.0, 90.0, 0.9, 2.0]], dtype=np.float32)
                return [det.copy() for _ in batch]

        runner = MultiStreamRunner(
            frames, 30.0, 2, [0.0, 0.0], MovingDet(),
            {**DEFAULT_OCSORT, "skip_mode": "V1", "skip_oru": False},
            {"name": "periodic_est", "k": 2, "afd": True, "drops_count": False},
            mode="offline", async_gpu=True, tracker_procs=True,
        )
        try:
            runner.run()
            emitted_fids = [int(row.split(",")[0]) for row in runner.streams[0].rows]
            self.assertEqual(emitted_fids, list(range(1, 16)))
        finally:
            runner.close()

    def test_render_tracks_video_aligns_1based_fid_exactly(self):
        import render_tracks_video

        fake_frames = [
            (1, np.zeros((64, 96, 3), dtype=np.uint8), 0.1),
            (2, np.zeros((64, 96, 3), dtype=np.uint8), 0.1),
            (3, np.zeros((64, 96, 3), dtype=np.uint8), 0.1),
        ]
        captured = []

        class FakeSink:
            def __init__(self, *args, **kwargs):
                pass

            def write(self, img):
                pass

            def close(self):
                pass

        def spy_draw(frame, tracks, text=""):
            tids = [int(t[4]) for t in tracks]
            captured.append((text, tids))
            return frame

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            mot_file = tmp_p / "tracks.txt"
            mot_file.write_text(
                "1,10,5,5,20,20,1,-1,-1,-1\n"
                "2,20,8,5,20,20,1,-1,-1,-1\n"
                "3,30,11,5,20,20,1,-1,-1,-1\n",
                encoding="utf-8",
            )
            out_mp4 = tmp_p / "out.mp4"
            with patch.object(render_tracks_video, "VideoReader", return_value=iter(fake_frames)), \
                 patch.object(render_tracks_video, "VideoSink", FakeSink), \
                 patch.object(render_tracks_video, "draw_tracks", side_effect=spy_draw), \
                 patch.object(sys, "argv", [
                     "render_tracks_video.py",
                     "--tracks", str(mot_file),
                     "--video", str(tmp_p / "dummy.mp4"),
                     "--out", str(out_mp4),
                     "--label", "TEST",
                 ]):
                render_tracks_video.main()

        self.assertEqual(captured, [
            ("TEST | f=1", [10]),
            ("TEST | f=2", [20]),
            ("TEST | f=3", [30]),
        ])


if __name__ == "__main__":
    unittest.main()
