"""Render MOT tracking results (e.g. outputs/.../raw/s0.txt) onto the source video as an MP4."""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from emo_ocsort import paths  # noqa: E402
from emo_ocsort.video import VideoReader  # noqa: E402
from emo_ocsort.vis import VideoSink, draw_tracks  # noqa: E402


def load_mot_tracks(txt_path):
    """Parse MOT-format lines (fid,tid,x,y,w,h,...) into {fid_1based: [(x1,y1,x2,y2,tid), ...]}."""
    by_frame = defaultdict(list)
    with Path(txt_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                continue
            fid = int(float(parts[0]))
            tid = int(float(parts[1]))
            x1, y1, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            by_frame[fid].append((x1, y1, x1 + w, y1 + h, tid))
    return by_frame


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracks", required=True, help="Path to MOT txt file (e.g. outputs/.../raw/s0.txt)")
    ap.add_argument("--seq", default="VNTraffic", help="Sequence name in sequences.json (used if --video is omitted)")
    ap.add_argument("--video", default=None, help="Explicit path to source MP4")
    ap.add_argument("--out", required=True, help="Output MP4 path")
    ap.add_argument("--fps", type=float, default=30.0, help="Output FPS (default: 30)")
    ap.add_argument("--width", type=int, default=960, help="Output width in px (0 = keep original, default: 960)")
    ap.add_argument("--max_frames", type=int, default=None, help="Optional max frames to render")
    ap.add_argument("--label", default="", help="Optional top-left text overlay")
    args = ap.parse_args()

    video_p = Path(args.video) if args.video else paths.video_path(args.seq)
    by_frame = load_mot_tracks(args.tracks)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    sink = VideoSink(out_p, fps=args.fps, width=args.width if args.width > 0 else None)
    rendered = 0
    try:
        for idx, frame, _ in VideoReader(video_p, max_frames=args.max_frames):
            fid = idx + 1
            tracks = by_frame.get(fid, [])
            text = f"{args.label} | f={fid}" if args.label else f"f={fid}"
            sink.write(draw_tracks(frame, tracks, text=text))
            rendered += 1
    finally:
        sink.close()

    size_mb = out_p.stat().st_size / (1024 * 1024) if out_p.exists() else 0.0
    print(f"Rendered {rendered} frames -> {out_p} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
