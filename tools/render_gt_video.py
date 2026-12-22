"""Render Ground-Truth (and optional Prediction) bounding boxes + ROI overlay onto MP4 videos.

Usage:
    python tools/render_gt_video.py --seqs GRAM_M30_HD_c1 GRAM_M30_HD_c2 GRAM_M30_HD_c3 GRAM_M30_HD_c4
    python tools/render_gt_video.py --seqs GRAM_M30_HD --max_frames 900
    python tools/render_gt_video.py --seqs GRAM_M30_HD_c1 --pred outputs/.../raw/stream_0.txt
"""
import argparse
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from emo_ocsort import paths  # noqa: E402


def load_mot_boxes(mot_path):
    """Return dict[frame_id (1-based)] -> list[(tid, x, y, w, h, conf)]."""
    by_frame = defaultdict(list)
    p = Path(mot_path)
    if not p.is_file():
        raise FileNotFoundError(f"MOT file not found: {p}")
    with open(p, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                continue
            fr = int(float(parts[0]))
            tid = int(float(parts[1]))
            x, y, w, h = (float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]))
            conf = float(parts[6]) if len(parts) > 6 else 1.0
            by_frame[fr].append((tid, x, y, w, h, conf))
    return by_frame


def _load_roi(seq_meta, data_root):
    rel = seq_meta.get("roi_mask")
    if not rel:
        return None
    rp = Path(rel)
    if not rp.is_absolute():
        rp = Path(data_root) / rp
    if not rp.is_file():
        return None
    return cv2.imread(str(rp), cv2.IMREAD_GRAYSCALE)


def _open_ffmpeg_writer(out_mp4, width, height, fps, crf=22):
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return None
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", f"{fps:.6f}",
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", str(int(crf)),
        "-pix_fmt", "yuv420p",
        "-threads", "8",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def _draw_boxes(frame, boxes, color, prefix, label_pos="top"):
    for tid, x, y, w, h, _ in boxes:
        x1, y1 = int(round(x)), int(round(y))
        x2, y2 = int(round(x + w)), int(round(y + h))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{prefix}{tid}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        if label_pos == "top":
            ly = max(th + 4, y1 - 2)
            cv2.rectangle(frame, (x1, ly - th - 3), (x1 + tw + 4, ly + 1), color, -1)
            cv2.putText(frame, label, (x1 + 2, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        else:
            ly = min(frame.shape[0] - 2, y2 + th + 3)
            cv2.rectangle(frame, (x1, ly - th - 3), (x1 + tw + 4, ly + 1), color, -1)
            cv2.putText(frame, label, (x1 + 2, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)


def render_sequence(seq, data_root, out_mp4, pred_path=None, max_frames=0, show_roi=True, crf=22):
    data_root = Path(data_root)
    raw_meta = json.loads((data_root / "sequences.json").read_text(encoding="utf-8"))
    seqs_meta = raw_meta.get("sequences", raw_meta)
    if seq not in seqs_meta:
        raise KeyError(f"Sequence '{seq}' not found in {data_root / 'sequences.json'}")
    meta = seqs_meta[seq]

    vid_path = data_root / "videos" / f"{seq}.mp4"
    gt_path = data_root / "trackeval" / "gt" / "mot_challenge" / "VEHICLE-test" / seq / "gt" / "gt.txt"
    gt_by_frame = load_mot_boxes(gt_path)
    pred_by_frame = load_mot_boxes(pred_path) if pred_path else None

    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vid_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(meta.get("fps") or cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_expected = int(meta.get("seq_length") or cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    roi_mask = _load_roi(meta, data_root) if show_roi else None
    roi_alpha_lut = None
    roi_contours = None
    if roi_mask is not None:
        if roi_mask.shape[:2] != (height, width):
            roi_mask = cv2.resize(roi_mask, (width, height), interpolation=cv2.INTER_NEAREST)
        outside_u8 = (roi_mask <= 127).astype(np.uint8)
        roi_alpha_lut = (outside_u8, np.full((height, width, 3), (0, 0, 120), dtype=np.uint8))
        contours, _ = cv2.findContours((roi_mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        roi_contours = contours

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    proc = _open_ffmpeg_writer(out_mp4, width, height, fps, crf=crf)
    cv_writer = None
    if proc is None:
        cv_writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not cv_writer.isOpened():
            cap.release()
            raise RuntimeError(f"Cannot open writer for {out_mp4}")

    fid = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            fid += 1
            if max_frames > 0 and fid > max_frames:
                break

            if roi_alpha_lut is not None:
                outside_u8, red_img = roi_alpha_lut
                blended = cv2.addWeighted(frame, 0.45, red_img, 0.55, 0.0)
                cv2.copyTo(blended, outside_u8, frame)
                if roi_contours:
                    cv2.drawContours(frame, roi_contours, -1, (0, 255, 255), 2)

            gt_boxes = gt_by_frame.get(fid, [])
            _draw_boxes(frame, gt_boxes, color=(0, 230, 0), prefix="GT:", label_pos="top")

            hud = f"{seq} | Frame {fid}/{total_expected} | GT: {len(gt_boxes)}"
            if pred_by_frame is not None:
                p_boxes = pred_by_frame.get(fid, [])
                _draw_boxes(frame, p_boxes, color=(0, 120, 255), prefix="P:", label_pos="bottom")
                hud += f" | Pred: {len(p_boxes)}"
            if roi_alpha_lut is not None:
                hud += " | ROI: ON (red=ignored)"

            cv2.rectangle(frame, (8, 8), (8 + len(hud) * 10 + 16, 38), (0, 0, 0), -1)
            cv2.putText(frame, hud, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

            if proc is not None:
                proc.stdin.write(frame.tobytes())
            else:
                cv_writer.write(frame)
    finally:
        cap.release()
        if proc is not None:
            proc.stdin.close()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with code {rc} for {out_mp4}")
        if cv_writer is not None:
            cv_writer.release()

    mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[render] {seq}: wrote {out_mp4} ({fid} frames, {mb:.1f} MB)")
    return out_mp4


def main():
    ap = argparse.ArgumentParser(description="Render GT (+ optional Pred) boxes and ROI onto MP4 videos.")
    ap.add_argument("--seqs", nargs="+", required=True, help="Sequence names in sequences.json")
    ap.add_argument("--data_root", type=str, default=str(paths.data_root()))
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "outputs" / "gt_vis"))
    ap.add_argument("--pred", type=str, default=None, help="Optional MOT prediction txt (only when 1 seq)")
    ap.add_argument("--max_frames", type=int, default=0, help="Limit frames (0 = full video)")
    ap.add_argument("--no_roi", action="store_true", help="Disable ROI shading/contour")
    ap.add_argument("--crf", type=int, default=22, help="H.264 CRF quality (default 22)")
    args = ap.parse_args()

    if args.pred and len(args.seqs) != 1:
        raise ValueError("--pred can only be used with a single sequence in --seqs")

    out_dir = Path(args.out_dir)
    for seq in args.seqs:
        suffix = "_gt_vs_pred.mp4" if args.pred else "_gt.mp4"
        render_sequence(
            seq=seq,
            data_root=args.data_root,
            out_mp4=out_dir / f"{seq}{suffix}",
            pred_path=args.pred,
            max_frames=args.max_frames,
            show_roi=not args.no_roi,
            crf=args.crf,
        )


if __name__ == "__main__":
    main()
