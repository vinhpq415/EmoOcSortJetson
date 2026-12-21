"""Split VNTraffic (500 GT frames @ 30 FPS) into 4 disjoint 125-frame sequences + MOT GT.

Segments (1-based MOT frame indices):
    VNTraffic_p1 : frames   1..125  -> re-indexed 1..125
    VNTraffic_p2 : frames 126..250  -> re-indexed 1..125
    VNTraffic_p3 : frames 251..375  -> re-indexed 1..125
    VNTraffic_p4 : frames 376..500  -> re-indexed 1..125

Usage:
    python tools/split_vntraffic_4way.py --verify
    python tools/split_vntraffic_4way.py --skip_existing --verify
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from emo_ocsort import paths  # noqa: E402

SEGMENTS = (
    ("VNTraffic_p1", 1, 125),
    ("VNTraffic_p2", 126, 250),
    ("VNTraffic_p3", 251, 375),
    ("VNTraffic_p4", 376, 500),
)


def split_gt_lines(gt_lines, lo, hi):
    """Filter MOT GT rows to [lo, hi] (1-based inclusive) and re-index frame to 1..(hi - lo + 1)."""
    out = []
    unique_ids = set()
    for raw in gt_lines:
        line = raw.strip()
        if not line:
            continue
        parts = line.split(",")
        fr = int(float(parts[0]))
        if lo <= fr <= hi:
            parts[0] = str(fr - lo + 1)
            unique_ids.add(int(float(parts[1])))
            out.append(",".join(parts))
    return out, len(unique_ids)


def _open_frame_writer(out_path, width, height, fps):
    """Open an exact-frame H.264 encoder via ffmpeg, falling back to cv2.VideoWriter."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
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
            "-preset", "fast",
            "-crf", "18",
            "-g", "30",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        return ("ffmpeg", proc)

    import cv2
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"cannot open cv2.VideoWriter for {out_path}")
    return ("cv2", writer)


def _write_frame(handle, frame):
    kind, obj = handle
    if kind == "ffmpeg":
        obj.stdin.write(frame.tobytes())
    else:
        obj.write(frame)


def _close_writer(handle, out_path):
    kind, obj = handle
    if kind == "ffmpeg":
        obj.stdin.close()
        stderr = obj.stderr.read().decode("utf-8", errors="replace") if obj.stderr else ""
        rc = obj.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({rc}) for {out_path}: {stderr}")
    else:
        obj.release()


def _write_seqinfo_ini(path, name, fps, seq_length, width, height):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        "[Sequence]\n"
        f"name={name}\n"
        "imDir=img1\n"
        f"frameRate={int(round(fps))}\n"
        f"seqLength={int(seq_length)}\n"
        f"imWidth={int(width)}\n"
        f"imHeight={int(height)}\n"
        "imExt=.jpg\n"
    )
    path.write_text(text, newline="\n")


def split_dataset(data_root=None, skip_existing=False):
    import cv2

    root = Path(data_root) if data_root is not None else paths.data_root()
    seq_json_path = root / "sequences.json"
    meta = json.loads(seq_json_path.read_text())
    src_meta = meta["sequences"]["VNTraffic"]
    src_video = root / src_meta["video"]
    fps = float(src_meta["fps"])
    width = int(src_meta["width"])
    height = int(src_meta["height"])
    gt_root = root / "trackeval" / "gt" / "mot_challenge" / "VEHICLE-test"
    src_gt_path = gt_root / "VNTraffic" / "gt" / "gt.txt"

    if not src_video.is_file():
        raise FileNotFoundError(f"source video not found: {src_video}")
    if not src_gt_path.is_file():
        raise FileNotFoundError(f"source GT not found: {src_gt_path}")

    src_gt_lines = src_gt_path.read_text().splitlines()

    need_video_encode = []
    for name, lo, hi in SEGMENTS:
        out_vid = root / "videos" / f"{name}.mp4"
        if not (skip_existing and out_vid.is_file()):
            need_video_encode.append((name, lo, hi, out_vid))

    if need_video_encode:
        cap = cv2.VideoCapture(str(src_video))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open source video: {src_video}")
        writers = {}
        counts = {}
        try:
            fid = 0
            max_hi = max(hi for _, _, hi, _ in need_video_encode)
            while fid < max_hi:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"source video ended early at frame {fid} (expected >= {max_hi})")
                fid += 1
                if frame.shape[0] != height or frame.shape[1] != width:
                    raise RuntimeError(
                        f"unexpected frame shape {frame.shape[:2]} at frame {fid}, expected {(height, width)}"
                    )
                for name, lo, hi, out_vid in need_video_encode:
                    if lo <= fid <= hi:
                        if name not in writers:
                            writers[name] = _open_frame_writer(out_vid, width, height, fps)
                            counts[name] = 0
                        _write_frame(writers[name], frame)
                        counts[name] += 1
                        if fid == hi:
                            _close_writer(writers.pop(name), out_vid)
                            print(f"[split] wrote {out_vid} ({counts[name]} frames)")
        finally:
            cap.release()
            for name, handle in list(writers.items()):
                _close_writer(handle, root / "videos" / f"{name}.mp4")
    else:
        print("[split] all 4 split videos already exist (--skip_existing)")

    # Write GT, seqinfo.ini, and update sequences.json idempotently (leave seqmaps/VEHICLE-test.txt untouched).
    for name, lo, hi in SEGMENTS:
        seg_len = hi - lo + 1
        out_gt_lines, num_ids = split_gt_lines(src_gt_lines, lo, hi)
        seg_dir = gt_root / name
        gt_path = seg_dir / "gt" / "gt.txt"
        gt_path.parent.mkdir(parents=True, exist_ok=True)
        gt_path.write_text("\n".join(out_gt_lines) + ("\n" if out_gt_lines else ""), newline="\n")
        _write_seqinfo_ini(seg_dir / "seqinfo.ini", name, fps, seg_len, width, height)
        meta["sequences"][name] = {
            "video": f"videos/{name}.mp4",
            "fps": fps,
            "width": width,
            "height": height,
            "video_num_frames": seg_len,
            "seq_length": seg_len,
            "eval_range": [1, seg_len],
            "gt_frame_to_video_index": "video_index = gt_frame - 1",
            "source_seq": "VNTraffic",
            "source_frame_range": [lo, hi],
            "num_ids": num_ids,
            "num_boxes": len(out_gt_lines),
        }
        print(f"[split] {name}: GT frames 1..{seg_len} (src {lo}..{hi}), ids={num_ids}, boxes={len(out_gt_lines)}")

    seq_json_path.write_text(json.dumps(meta, indent=2) + "\n", newline="\n")
    return [name for name, _, _ in SEGMENTS]


def verify_split(data_root=None, work_dir=None, require_trackeval=False):
    import cv2
    from filter_preds import filter_file

    root = Path(data_root) if data_root is not None else paths.data_root()
    seq_json_path = root / "sequences.json"
    gt_root = root / "trackeval" / "gt" / "mot_challenge" / "VEHICLE-test"

    # 1. Verify exact frame count and resolution for every split mp4.
    for name, lo, hi in SEGMENTS:
        expected_n = hi - lo + 1
        vpath = root / "videos" / f"{name}.mp4"
        if not vpath.is_file():
            raise FileNotFoundError(f"missing split video: {vpath}")
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open split video: {vpath}")
        count = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape != (1080, 1920, 3):
                    raise AssertionError(f"{name} frame {count + 1}: shape {frame.shape} != (1080, 1920, 3)")
                count += 1
        finally:
            cap.release()
        if count != expected_n:
            raise AssertionError(f"{name}: decoded {count} frames, expected {expected_n}")
        print(f"[verify] {name}.mp4: exact {count} frames, 1920x1080 -> OK")

    # 2. Verify GT files + filter_preds alignment (0 rows removed, frames 1..125).
    work = Path(work_dir) if work_dir is not None else (paths.output_root() / "phase11_split_selfcheck")
    work.mkdir(parents=True, exist_ok=True)
    tracker = "GT_SELF_P11"
    seq_names = [name for name, _, _ in SEGMENTS]
    for name in seq_names:
        gt_lines = (gt_root / name / "gt" / "gt.txt").read_text().splitlines()
        raw = work / f"{name}_raw.txt"
        raw.write_text(
            "".join(",".join(l.split(",")[:6]) + ",1,-1,-1,-1\n" for l in gt_lines if l.strip()),
            newline="\n",
        )
        kept, removed = filter_file(
            raw,
            work / "trackers" / "VEHICLE-test" / tracker / "data" / f"{name}.txt",
            name,
            meta_path=str(seq_json_path),
        )
        if kept == 0 or removed != 0:
            raise AssertionError(f"{name}: filter_preds kept={kept}, removed={removed} (expected all kept, 0 removed)")
        print(f"[verify] {name}: {kept} GT rows kept, {removed} removed by filter_preds -> OK")

    # 3. TrackEval GT self-check on VNTraffic_p1..p4 (if TrackEval is available).
    try:
        import run_trackeval
    except ModuleNotFoundError as exc:
        if require_trackeval:
            raise
        print(f"[verify] [SKIP] TrackEval not installed locally ({exc}); video & GT alignment verified OK")
        return True

    prev_gt_folder = run_trackeval.GT_FOLDER
    run_trackeval.GT_FOLDER = root / "trackeval" / "gt" / "mot_challenge"
    try:
        res, _ = run_trackeval.evaluate(
            work / "trackers",
            [tracker],
            seqs=seq_names,
            output_folder=work / "results",
        )
    finally:
        run_trackeval.GT_FOLDER = prev_gt_folder

    summary = run_trackeval.summarize(res, tracker)
    ok = True
    for name in seq_names:
        m = summary[name]
        perfect = (
            all(abs(m[k] - 100.0) < 1e-6 for k in ("HOTA", "DetA", "AssA", "LocA", "MOTA", "MOTP", "IDF1"))
            and m["IDSW"] == 0
            and m["FP"] == 0
            and m["FN"] == 0
        )
        ok &= perfect
        print(
            f"[verify] {name}: HOTA={m['HOTA']:.2f} MOTA={m['MOTA']:.2f} IDF1={m['IDF1']:.2f} "
            f"IDSW={m['IDSW']} FP={m['FP']} FN={m['FN']} -> {'OK' if perfect else 'FAIL'}"
        )
    if not ok:
        raise AssertionError("TrackEval selfcheck FAILED on VNTraffic_p1..p4")
    print("SELFCHECK OK (VNTraffic_p1..p4)")
    return True


def main():
    ap = argparse.ArgumentParser(description="Split VNTraffic into 4 disjoint 125-frame sequences + GT.")
    ap.add_argument("--data_root", default=None, help="override EMO_DATA_ROOT")
    ap.add_argument("--skip_existing", action="store_true", help="skip video re-encoding if mp4 already exists")
    ap.add_argument("--verify", action="store_true", help="verify decoded frame counts and TrackEval self-check")
    ap.add_argument("--require_trackeval", action="store_true", help="fail if TrackEval is not installed")
    a = ap.parse_args()
    split_dataset(data_root=a.data_root, skip_existing=a.skip_existing)
    if a.verify:
        verify_split(data_root=a.data_root, require_trackeval=a.require_trackeval)


if __name__ == "__main__":
    main()
