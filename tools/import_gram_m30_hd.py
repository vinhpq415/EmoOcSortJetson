"""Import GRAM-RTM M-30-HD (9,390 frames @ 30 FPS, 1200x720) into Vehicle_Tracking_MOT.

Produces under <data_root>:
  - videos/GRAM_M30_HD.mp4           : full 9,390 frames (313.0s @ 30 FPS, H.264 -bf 0 -g 30)
  - videos/GRAM_M30_HD_c1..c4.mp4    : 4 disjoint 2,250-frame (75.0s) real highway clips (optional, default on)
  - roi/GRAM_M30_HD_roi.png          : binary ROI mask matching official GRAM-RTM M-30-HD-map.jpg
  - trackeval/gt/mot_challenge/VEHICLE-test/GRAM_M30_HD*/{gt/gt.txt, seqinfo.ini}
  - sequences.json updated idempotently (VNTraffic & seqmaps untouched)

Usage:
    python tools/import_gram_m30_hd.py \
        --gram_root /home/tuan/emo/GRAM-RTMv4 \
        --images_dir /home/tuan/Downloads/M-30-HD \
        --verify
"""
import argparse
import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from emo_ocsort import paths  # noqa: E402

SEQ_NAME = "GRAM_M30_HD"
TOTAL_FRAMES = 9390
FPS = 30.0
WIDTH = 1200
HEIGHT = 720
VEHICLE_CLASSES = {"car", "truck", "van", "big-truck", "motorbike"}

# 4 strictly disjoint 2,250-frame (75.0s) clips covering mod 4 phases {0, 1, 2, 3}.
CLIPS = (
    ("GRAM_M30_HD_c1", 1, 2250),
    ("GRAM_M30_HD_c2", 2302, 4551),
    ("GRAM_M30_HD_c3", 4603, 6852),
    ("GRAM_M30_HD_c4", 6904, 9153),
)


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
    path.write_text(text, newline="\n", encoding="utf-8")


def _encode_image_range(images_dir, out_mp4, start_num, num_frames, fps=FPS):
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel", "error",
            "-framerate", f"{fps:.6f}",
            "-start_number", str(int(start_num)),
            "-i", str(Path(images_dir) / "image%06d.jpg"),
            "-frames:v", str(int(num_frames)),
            "-an",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "18",
            "-g", "30",
            "-bf", "0",
            "-pix_fmt", "yuv420p",
            "-threads", "8",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg failed ({res.returncode}) for {out_mp4}: {res.stderr}")
        return

    import cv2
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"cannot open cv2.VideoWriter for {out_mp4}")
    try:
        for i in range(start_num, start_num + num_frames):
            img_p = Path(images_dir) / f"image{i:06d}.jpg"
            frame = cv2.imread(str(img_p))
            if frame is None:
                raise FileNotFoundError(f"missing/unreadable image: {img_p}")
            writer.write(frame)
    finally:
        writer.release()


def parse_gram_xml_to_mot(xml_dir, total_frames=TOTAL_FRAMES, roi_mask=None):
    """Convert GRAM-RTM 0-based {0..N-1}.xml annotations to 1-based MOT GT lines."""
    xml_dir = Path(xml_dir)
    out = []
    unique_ids = set()
    dropped_outside_roi = 0
    mh, mw = (roi_mask.shape[:2] if roi_mask is not None else (HEIGHT, WIDTH))

    for idx in range(total_frames):
        xp = xml_dir / f"{idx}.xml"
        if not xp.is_file():
            raise FileNotFoundError(f"missing XML annotation: {xp}")
        root = ET.parse(xp).getroot()
        fr = idx + 1  # 1-based MOT frame index
        seen_ids = set()
        for obj in root.findall("object"):
            cls = (obj.findtext("class") or "").strip().lower()
            if cls not in VEHICLE_CLASSES:
                continue
            tid = int(obj.findtext("ID"))
            if tid in seen_ids:
                raise AssertionError(f"duplicate ID {tid} in frame {fr} ({xp})")
            seen_ids.add(tid)
            bb = obj.find("bndbox")
            xmin = float(bb.findtext("xmin"))
            ymin = float(bb.findtext("ymin"))
            xmax = float(bb.findtext("xmax"))
            ymax = float(bb.findtext("ymax"))
            w = max(0.0, xmax - xmin)
            h = max(0.0, ymax - ymin)
            if w <= 0.0 or h <= 0.0:
                continue
            if roi_mask is not None:
                xc = max(0, min(mw - 1, int(round(xmin + w / 2.0))))
                yc = max(0, min(mh - 1, int(round(ymin + h / 2.0))))
                if int(roi_mask[yc, xc]) <= 127:
                    dropped_outside_roi += 1
                    continue
            unique_ids.add(tid)
            out.append(f"{fr},{tid},{xmin:.2f},{ymin:.2f},{w:.2f},{h:.2f},1,1,1")
    return out, len(unique_ids), dropped_outside_roi


def slice_gt_lines(gt_lines, lo, hi):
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


def import_gram(gram_root, images_dir=None, data_root=None, with_4clips=True, skip_existing=False):
    import cv2

    gram_root = Path(gram_root)
    xml_dir = gram_root / "Annotations" / "M-30-HD" / "xml"
    roi_src = gram_root / "ROI" / "M-30-HD-map.jpg"
    if images_dir is None:
        images_dir = gram_root / "Images" / "M-30-HD"
    else:
        images_dir = Path(images_dir)

    if not xml_dir.is_dir():
        raise FileNotFoundError(f"XML directory not found: {xml_dir}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not roi_src.is_file():
        raise FileNotFoundError(f"ROI map not found: {roi_src}")

    # Verify all 9,390 images exist before encoding.
    missing = [i for i in range(1, TOTAL_FRAMES + 1) if not (images_dir / f"image{i:06d}.jpg").is_file()]
    if missing:
        raise RuntimeError(
            f"{images_dir} is missing {len(missing)}/{TOTAL_FRAMES} images (first 5: {missing[:5]})"
        )
    print(f"[gram] verified all {TOTAL_FRAMES} contiguous images in {images_dir}")

    root = Path(data_root) if data_root is not None else paths.data_root()
    seq_json_path = root / "sequences.json"
    meta = json.loads(seq_json_path.read_text(encoding="utf-8"))
    gt_root = root / "trackeval" / "gt" / "mot_challenge" / "VEHICLE-test"

    # Save clean binary ROI PNG mask (0/255) under <data_root>/roi/GRAM_M30_HD_roi.png.
    roi_gray = cv2.imread(str(roi_src), cv2.IMREAD_GRAYSCALE)
    if roi_gray is None or roi_gray.shape != (HEIGHT, WIDTH):
        raise RuntimeError(f"unexpected ROI mask shape {None if roi_gray is None else roi_gray.shape}")
    roi_bin = ((roi_gray > 127).astype("uint8") * 255)
    roi_rel = "roi/GRAM_M30_HD_roi.png"
    roi_dst = root / roi_rel
    roi_dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(roi_dst), roi_bin)
    print(f"[gram] wrote binary ROI mask -> {roi_dst}")

    # Parse full XML -> 1-based MOT GT.
    full_gt, full_ids, dropped_roi = parse_gram_xml_to_mot(xml_dir, TOTAL_FRAMES, roi_mask=roi_bin)
    print(
        f"[gram] parsed {len(full_gt)} GT boxes, {full_ids} IDs across {TOTAL_FRAMES} frames "
        f"(dropped {dropped_roi} boxes outside ROI)"
    )

    targets = [(SEQ_NAME, 1, TOTAL_FRAMES)]
    if with_4clips:
        targets.extend(CLIPS)

    for name, lo, hi in targets:
        seg_len = hi - lo + 1
        out_mp4 = root / "videos" / f"{name}.mp4"
        if skip_existing and out_mp4.is_file():
            print(f"[gram] skip existing {out_mp4}")
        else:
            print(f"[gram] encoding {out_mp4} (frames {lo}..{hi}, {seg_len} frames @ {FPS:g} FPS)...")
            _encode_image_range(images_dir, out_mp4, lo, seg_len, fps=FPS)
            size_mb = out_mp4.stat().st_size / (1024 * 1024)
            print(f"[gram] wrote {out_mp4} ({size_mb:.1f} MB)")

        seg_gt, seg_ids = (full_gt, full_ids) if (lo == 1 and hi == TOTAL_FRAMES) else slice_gt_lines(full_gt, lo, hi)
        seg_dir = gt_root / name
        (seg_dir / "gt").mkdir(parents=True, exist_ok=True)
        (seg_dir / "gt" / "gt.txt").write_text(
            "\n".join(seg_gt) + ("\n" if seg_gt else ""),
            newline="\n",
            encoding="utf-8",
        )
        _write_seqinfo_ini(seg_dir / "seqinfo.ini", name, FPS, seg_len, WIDTH, HEIGHT)
        meta["sequences"][name] = {
            "video": f"videos/{name}.mp4",
            "fps": FPS,
            "width": WIDTH,
            "height": HEIGHT,
            "video_num_frames": seg_len,
            "seq_length": seg_len,
            "eval_range": [1, seg_len],
            "roi_mask": roi_rel,
            "gt_frame_to_video_index": "video_index = gt_frame - 1",
            "source_dataset": "GRAM-RTMv4/M-30-HD",
            "source_frame_range": [lo, hi],
            "num_ids": seg_ids,
            "num_boxes": len(seg_gt),
        }
        print(f"[gram] {name}: GT frames 1..{seg_len}, ids={seg_ids}, boxes={len(seg_gt)}")

    seq_json_path.write_text(json.dumps(meta, indent=2) + "\n", newline="\n", encoding="utf-8")
    return [name for name, _, _ in targets]


def verify_gram(data_root=None, with_4clips=True, work_dir=None, require_trackeval=False):
    import cv2
    from filter_preds import filter_file

    root = Path(data_root) if data_root is not None else paths.data_root()
    seq_json_path = root / "sequences.json"
    gt_root = root / "trackeval" / "gt" / "mot_challenge" / "VEHICLE-test"

    targets = [(SEQ_NAME, 1, TOTAL_FRAMES)]
    if with_4clips:
        targets.extend(CLIPS)

    for name, lo, hi in targets:
        expected_n = hi - lo + 1
        vpath = root / "videos" / f"{name}.mp4"
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {vpath}")
        count = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape != (HEIGHT, WIDTH, 3):
                    raise AssertionError(f"{name} frame {count + 1}: shape {frame.shape} != {(HEIGHT, WIDTH, 3)}")
                count += 1
        finally:
            cap.release()
        if count != expected_n:
            raise AssertionError(f"{name}: decoded {count} frames, expected {expected_n}")
        print(f"[verify] {name}.mp4: exact {count} frames, {WIDTH}x{HEIGHT} -> OK")

    work = Path(work_dir) if work_dir is not None else (paths.output_root() / "gram_m30_hd_selfcheck")
    work.mkdir(parents=True, exist_ok=True)
    tracker = "GT_SELF_GRAM"
    seq_names = [name for name, _, _ in targets]
    for name, _, _ in targets:
        gt_lines = (gt_root / name / "gt" / "gt.txt").read_text(encoding="utf-8").splitlines()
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
            raise AssertionError(f"{name}: filter_preds kept={kept}, removed={removed}")
        print(f"[verify] {name}: {kept} GT rows kept, {removed} removed (with ROI mask) -> OK")

    try:
        import run_trackeval
    except ModuleNotFoundError as exc:
        if require_trackeval:
            raise
        print(f"[verify] [SKIP] TrackEval not installed locally ({exc}); video, GT & ROI verified OK")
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
    for name in seq_names:
        m = summary[name]
        perfect = (
            all(abs(m[k] - 100.0) < 1e-6 for k in ("HOTA", "DetA", "AssA", "LocA", "MOTA", "MOTP", "IDF1"))
            and m["IDSW"] == 0 and m["FP"] == 0 and m["FN"] == 0
        )
        print(f"[verify] {name}: HOTA={m['HOTA']:.2f} MOTA={m['MOTA']:.2f} IDF1={m['IDF1']:.2f} -> {'OK' if perfect else 'FAIL'}")
        if not perfect:
            raise AssertionError(f"TrackEval selfcheck FAILED on {name}")
    print("SELFCHECK OK (GRAM_M30_HD)")
    return True


def main():
    ap = argparse.ArgumentParser(description="Import GRAM-RTM M-30-HD into Vehicle_Tracking_MOT.")
    ap.add_argument("--gram_root", default="/home/tuan/emo/GRAM-RTMv4")
    ap.add_argument("--images_dir", default=None, help="override path to M-30-HD jpg folder")
    ap.add_argument("--data_root", default=None, help="override EMO_DATA_ROOT")
    ap.add_argument("--no_4clips", action="store_true", help="only build GRAM_M30_HD without c1..c4 clips")
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--require_trackeval", action="store_true")
    a = ap.parse_args()
    import_gram(
        gram_root=a.gram_root,
        images_dir=a.images_dir,
        data_root=a.data_root,
        with_4clips=not a.no_4clips,
        skip_existing=a.skip_existing,
    )
    if a.verify:
        verify_gram(
            data_root=a.data_root,
            with_4clips=not a.no_4clips,
            require_trackeval=a.require_trackeval,
        )


if __name__ == "__main__":
    main()
