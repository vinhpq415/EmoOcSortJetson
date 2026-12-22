"""Build extended VNTraffic long/disjoint GStreamer validation suite from the 500 GT frames.

Outputs under <data_root>:
  1. VNTraffic_x21 : 21 cycles x 500 frames = 10,500 frames (350.0s @ 30 FPS), track_id += r * 1000
  2. 4 completely disjoint 2,500-frame (83.33s) clips sliced from VNTraffic_x21:
       VNTraffic_c1 : master frames    93..2592  -> re-indexed 1..2500 (offset  92f, 92 % 4 == 0)
       VNTraffic_c2 : master frames  2742..5241  -> re-indexed 1..2500 (offset 241f, 2741 % 4 == 1)
       VNTraffic_c3 : master frames  5363..7862  -> re-indexed 1..2500 (offset 362f, 5362 % 4 == 2)
       VNTraffic_c4 : master frames  7984..10483 -> re-indexed 1..2500 (offset 483f, 7983 % 4 == 3)

Usage:
    python tools/build_vntraffic_long_suite.py --verify
    python tools/build_vntraffic_long_suite.py --skip_existing --verify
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

BASE_SEQ = "VNTraffic"
BASE_FRAMES = 500
CYCLES = 21
MASTER_NAME = "VNTraffic_x21"
MASTER_FRAMES = BASE_FRAMES * CYCLES  # 10,500
TRACK_ID_STRIDE = 1000

CLIPS = (
    ("VNTraffic_c1", 93, 2592),
    ("VNTraffic_c2", 2742, 5241),
    ("VNTraffic_c3", 5363, 7862),
    ("VNTraffic_c4", 7984, 10483),
)

ALL_SEQS = (
    (MASTER_NAME, 1, MASTER_FRAMES),
    *CLIPS,
)


def build_master_gt_lines(src_gt_lines, cycles=CYCLES, base_frames=BASE_FRAMES, id_stride=TRACK_ID_STRIDE):
    """Repeat MOT GT rows in [1, base_frames] for `cycles` cycles with track_id += r * id_stride."""
    parsed = []
    for raw in src_gt_lines:
        line = raw.strip()
        if not line:
            continue
        parts = line.split(",")
        orig_fr = int(float(parts[0]))
        if 1 <= orig_fr <= base_frames:
            orig_tid = int(float(parts[1]))
            rest = parts[2:]
            parsed.append((orig_fr, orig_tid, rest))

    out = []
    unique_ids = set()
    for r in range(cycles):
        fr_off = r * base_frames
        id_off = r * id_stride
        for orig_fr, orig_tid, rest in parsed:
            new_fr = fr_off + orig_fr
            new_tid = orig_tid + id_off
            unique_ids.add(new_tid)
            out.append(",".join([str(new_fr), str(new_tid), *rest]))
    return out, len(unique_ids)


def slice_gt_lines(master_gt_lines, lo, hi):
    """Filter master MOT GT rows to [lo, hi] (1-based inclusive) and re-index frame to 1..(hi - lo + 1)."""
    out = []
    unique_ids = set()
    for raw in master_gt_lines:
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


def validate_gt_lines(gt_lines, seq_length):
    """Ensure all GT frame indices lie in [1, seq_length] and no (frame, track_id) is duplicated."""
    seen = set()
    min_fr, max_fr = None, None
    count = 0
    for raw in gt_lines:
        line = raw.strip()
        if not line:
            continue
        parts = line.split(",")
        fr = int(float(parts[0]))
        tid = int(float(parts[1]))
        if fr < 1 or fr > seq_length:
            raise AssertionError(f"GT frame {fr} out of bounds [1, {seq_length}]")
        key = (fr, tid)
        if key in seen:
            raise AssertionError(f"duplicate (frame, track_id) = {key} in GT")
        seen.add(key)
        min_fr = fr if min_fr is None else min(min_fr, fr)
        max_fr = fr if max_fr is None else max(max_fr, fr)
        count += 1
    if count == 0:
        raise AssertionError("GT has 0 rows")
    return {"rows": count, "min_frame": min_fr, "max_frame": max_fr}


def _open_frame_writer(out_path, width, height, fps):
    """Open an exact-frame H.264 encoder via ffmpeg (monotonic PTS, -bf 0), falling back to cv2.VideoWriter."""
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
            "-preset", "veryfast",
            "-crf", "18",
            "-g", "30",
            "-bf", "0",
            "-pix_fmt", "yuv420p",
            "-threads", "8",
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


def build_long_suite(data_root=None, skip_existing=False):
    import cv2

    root = Path(data_root) if data_root is not None else paths.data_root()
    seq_json_path = root / "sequences.json"
    meta = json.loads(seq_json_path.read_text(encoding="utf-8"))
    src_meta = meta["sequences"][BASE_SEQ]
    src_video = root / src_meta["video"]
    fps = float(src_meta["fps"])
    width = int(src_meta["width"])
    height = int(src_meta["height"])
    gt_root = root / "trackeval" / "gt" / "mot_challenge" / "VEHICLE-test"
    src_gt_path = gt_root / BASE_SEQ / "gt" / "gt.txt"

    if not src_video.is_file():
        raise FileNotFoundError(f"source video not found: {src_video}")
    if not src_gt_path.is_file():
        raise FileNotFoundError(f"source GT not found: {src_gt_path}")

    src_gt_lines = src_gt_path.read_text(encoding="utf-8").splitlines()

    need_encode = []
    for name, lo, hi in ALL_SEQS:
        out_vid = root / "videos" / f"{name}.mp4"
        if not (skip_existing and out_vid.is_file()):
            need_encode.append((name, lo, hi, out_vid))

    if need_encode:
        writers = {}
        counts = {}
        try:
            for r in range(CYCLES):
                cap = cv2.VideoCapture(str(src_video))
                if not cap.isOpened():
                    raise RuntimeError(f"cannot open source video: {src_video}")
                try:
                    for fid in range(1, BASE_FRAMES + 1):
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            raise RuntimeError(
                                f"source video ended early at frame {fid} in cycle {r + 1} (expected >= {BASE_FRAMES})"
                            )
                        if frame.shape[0] != height or frame.shape[1] != width:
                            raise RuntimeError(
                                f"unexpected frame shape {frame.shape[:2]} at frame {fid}, expected {(height, width)}"
                            )
                        master_fid = r * BASE_FRAMES + fid
                        for name, lo, hi, out_vid in need_encode:
                            if lo <= master_fid <= hi:
                                if name not in writers:
                                    writers[name] = _open_frame_writer(out_vid, width, height, fps)
                                    counts[name] = 0
                                _write_frame(writers[name], frame)
                                counts[name] += 1
                                if master_fid == hi:
                                    _close_writer(writers.pop(name), out_vid)
                                    print(f"[build] wrote {out_vid} ({counts[name]} frames)")
                finally:
                    cap.release()
                if (r + 1) % 5 == 0 or (r + 1) == CYCLES:
                    print(f"[build] encoded cycle {r + 1}/{CYCLES} (master frame {(r + 1) * BASE_FRAMES}/{MASTER_FRAMES})")
        finally:
            for name, handle in list(writers.items()):
                _close_writer(handle, root / "videos" / f"{name}.mp4")
    else:
        print("[build] all 5 long-suite videos already exist (--skip_existing)")

    # Write GT, seqinfo.ini, and update sequences.json idempotently (leave VNTraffic & seqmaps untouched).
    master_gt_lines, master_num_ids = build_master_gt_lines(src_gt_lines)
    master_dir = gt_root / MASTER_NAME
    (master_dir / "gt").mkdir(parents=True, exist_ok=True)
    (master_dir / "gt" / "gt.txt").write_text(
        "\n".join(master_gt_lines) + ("\n" if master_gt_lines else ""),
        newline="\n",
        encoding="utf-8",
    )
    _write_seqinfo_ini(master_dir / "seqinfo.ini", MASTER_NAME, fps, MASTER_FRAMES, width, height)
    meta["sequences"][MASTER_NAME] = {
        "video": f"videos/{MASTER_NAME}.mp4",
        "fps": fps,
        "width": width,
        "height": height,
        "video_num_frames": MASTER_FRAMES,
        "seq_length": MASTER_FRAMES,
        "eval_range": [1, MASTER_FRAMES],
        "gt_frame_to_video_index": "video_index = gt_frame - 1",
        "source_seq": BASE_SEQ,
        "source_base_frames": BASE_FRAMES,
        "cycles": CYCLES,
        "track_id_stride": TRACK_ID_STRIDE,
        "num_ids": master_num_ids,
        "num_boxes": len(master_gt_lines),
    }
    print(f"[build] {MASTER_NAME}: GT frames 1..{MASTER_FRAMES}, ids={master_num_ids}, boxes={len(master_gt_lines)}")

    for name, lo, hi in CLIPS:
        seg_len = hi - lo + 1
        out_gt_lines, num_ids = slice_gt_lines(master_gt_lines, lo, hi)
        seg_dir = gt_root / name
        (seg_dir / "gt").mkdir(parents=True, exist_ok=True)
        (seg_dir / "gt" / "gt.txt").write_text(
            "\n".join(out_gt_lines) + ("\n" if out_gt_lines else ""),
            newline="\n",
            encoding="utf-8",
        )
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
            "source_seq": MASTER_NAME,
            "source_frame_range": [lo, hi],
            "num_ids": num_ids,
            "num_boxes": len(out_gt_lines),
        }
        print(f"[build] {name}: GT frames 1..{seg_len} (master {lo}..{hi}), ids={num_ids}, boxes={len(out_gt_lines)}")

    seq_json_path.write_text(json.dumps(meta, indent=2) + "\n", newline="\n", encoding="utf-8")
    return [name for name, _, _ in ALL_SEQS]


def verify_long_suite(data_root=None, work_dir=None, require_trackeval=False):
    import cv2
    from filter_preds import filter_file

    root = Path(data_root) if data_root is not None else paths.data_root()
    seq_json_path = root / "sequences.json"
    meta = json.loads(seq_json_path.read_text(encoding="utf-8"))
    src_meta = meta["sequences"][BASE_SEQ]
    exp_shape = (int(src_meta["height"]), int(src_meta["width"]), 3)
    gt_root = root / "trackeval" / "gt" / "mot_challenge" / "VEHICLE-test"

    # 1. Verify exact decoded frame count and resolution for all 5 mp4 files.
    for name, lo, hi in ALL_SEQS:
        expected_n = hi - lo + 1
        vpath = root / "videos" / f"{name}.mp4"
        if not vpath.is_file():
            raise FileNotFoundError(f"missing video: {vpath}")
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video: {vpath}")
        count = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape != exp_shape:
                    raise AssertionError(f"{name} frame {count + 1}: shape {frame.shape} != {exp_shape}")
                count += 1
        finally:
            cap.release()
        if count != expected_n:
            raise AssertionError(f"{name}: decoded {count} frames, expected {expected_n}")
        print(f"[verify] {name}.mp4: exact {count} frames, {exp_shape[1]}x{exp_shape[0]} -> OK")

    # 2. Verify GT bounds, no duplicate IDs per frame, and filter_preds alignment (0 rows removed).
    work = Path(work_dir) if work_dir is not None else (paths.output_root() / "phase11_long_suite_selfcheck")
    work.mkdir(parents=True, exist_ok=True)
    tracker = "GT_SELF_P11S5"
    seq_names = [name for name, _, _ in ALL_SEQS]
    for name, lo, hi in ALL_SEQS:
        seg_len = hi - lo + 1
        gt_lines = (gt_root / name / "gt" / "gt.txt").read_text(encoding="utf-8").splitlines()
        stats = validate_gt_lines(gt_lines, seg_len)
        raw = work / f"{name}_raw.txt"
        raw.write_text(
            "".join(",".join(l.split(",")[:6]) + ",1,-1,-1,-1\n" for l in gt_lines if l.strip()),
            newline="\n",
            encoding="utf-8",
        )
        kept, removed = filter_file(
            raw,
            work / "trackers" / "VEHICLE-test" / tracker / "data" / f"{name}.txt",
            name,
            meta_path=str(seq_json_path),
        )
        if kept == 0 or removed != 0:
            raise AssertionError(f"{name}: filter_preds kept={kept}, removed={removed} (expected all kept, 0 removed)")
        print(
            f"[verify] {name}: {kept} GT rows [{stats['min_frame']}..{stats['max_frame']}], "
            f"0 dup IDs, {removed} removed -> OK"
        )

    # 3. TrackEval GT self-check (if TrackEval is available).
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
        raise AssertionError("TrackEval selfcheck FAILED on VNTraffic long suite")
    print("SELFCHECK OK (VNTraffic_x21 + VNTraffic_c1..c4)")
    return True


def main():
    ap = argparse.ArgumentParser(description="Build VNTraffic_x21 (350s) and 4 disjoint 83.3s clips + MOT GT.")
    ap.add_argument("--data_root", default=None, help="override EMO_DATA_ROOT")
    ap.add_argument("--skip_existing", action="store_true", help="skip video re-encoding if mp4 already exists")
    ap.add_argument("--verify", action="store_true", help="verify decoded frame counts, GT integrity, and TrackEval self-check")
    ap.add_argument("--require_trackeval", action="store_true", help="fail if TrackEval is not installed")
    a = ap.parse_args()
    build_long_suite(data_root=a.data_root, skip_existing=a.skip_existing)
    if a.verify:
        verify_long_suite(data_root=a.data_root, require_trackeval=a.require_trackeval)


if __name__ == "__main__":
    main()
