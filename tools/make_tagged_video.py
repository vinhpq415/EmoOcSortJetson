"""Burn a frame-index barcode into a test video for RTSP accuracy / loss / latency runs.

The output keeps the source resolution and frame rate and is encoded with settings that
suit RTSP streaming: H.264, no B-frames, fixed GOP (one IDR per second by default), yuv420p.
Encoding goes through an ffmpeg pipe (libx264); ffmpeg must be on PATH (or --ffmpeg).

    # on the machine that holds the dataset (Jetson or publisher PC)
    python tools/make_tagged_video.py --seq VNTraffic --register
    python tools/make_tagged_video.py --seq GRAM_M30_HD_c1 --register

--register also adds a sequence "<seq>_tag" to sequences.json and copies its ground truth,
so run_multi.py can evaluate RTSP runs with --seq <seq>_tag --frame_tag 1 --frame_tag_mode absolute.
The barcode covers a small top-left corner (see emo_ocsort/frame_tag.py); compare RTSP runs against
gst_file runs of the same tagged sequence so both see identical pixels.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from emo_ocsort import paths  # noqa: E402
from emo_ocsort.frame_tag import TagSpec, draw_tag, read_tag  # noqa: E402


def ffmpeg_cmd(ffmpeg, w, h, fps, out, gop, crf, preset):
    return [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-",
        "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0", "-bf", "0",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
    ]


def encode(src, out, spec, ffmpeg="ffmpeg", gop=None, crf=18, preset="medium", max_frames=None):
    import cv2
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    gop = int(gop or round(fps))
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(ffmpeg_cmd(ffmpeg, w, h, fps, out, gop, crf, preset), stdin=subprocess.PIPE)
    n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if max_frames is not None and n >= max_frames:
                break
            if n > spec.max_index:
                raise SystemExit(f"video longer than {spec.max_index + 1} frames; increase TagSpec.bits")
            draw_tag(frame, n, spec)
            proc.stdin.write(frame.tobytes())
            n += 1
    finally:
        cap.release()
        if proc.stdin:
            proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"ffmpeg failed with exit code {rc}")
    return {"frames": n, "fps": float(fps), "width": w, "height": h, "gop": gop, "crf": crf, "preset": preset}


def verify(path, spec, expect_frames, downscale_hw=None, check_every=1):
    """Decode the tagged file and check every tag (optionally after a resize like --source_hw)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    bad, n = [], 0
    orig_w = None
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        orig_w = orig_w or frame.shape[1]
        if n % check_every == 0:
            f = frame
            if downscale_hw is not None:
                f = cv2.resize(frame, (downscale_hw[1], downscale_hw[0]), interpolation=cv2.INTER_LINEAR)
            got = read_tag(f, orig_width=orig_w, spec=spec)
            if got != n:
                bad.append((n, got))
        n += 1
    cap.release()
    return {"frames_decoded": n, "frames_expected": expect_frames, "mismatches": len(bad), "first_mismatches": bad[:10]}


def register(seq, tagged_name, out_video, info, spec):
    meta_path = paths.sequences_json()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    seqs = meta["sequences"]
    if seq not in seqs:
        raise SystemExit(f"{seq} not in {meta_path}")
    entry = dict(seqs[seq])
    try:
        entry["video"] = str(out_video.relative_to(paths.data_root())).replace("\\", "/")
    except ValueError:
        entry["video"] = str(out_video)
    entry["video_num_frames"] = info["frames"]
    entry["frame_tag"] = {"spec": spec.to_dict(), "period": info["frames"], "source_seq": seq,
                          "gop": info["gop"], "crf": info["crf"]}
    seqs[tagged_name] = entry
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    gt_root = paths.gt_folder() / "VEHICLE-test"
    src_gt, dst_gt = gt_root / seq, gt_root / tagged_name
    if not src_gt.is_dir():
        raise SystemExit(f"ground truth folder not found: {src_gt}")
    if dst_gt.exists():
        shutil.rmtree(dst_gt)
    shutil.copytree(src_gt, dst_gt)
    ini = dst_gt / "seqinfo.ini"
    if ini.is_file():
        lines = [f"name={tagged_name}" if l.startswith("name=") else l
                 for l in ini.read_text(encoding="utf-8").splitlines()]
        ini.write_text("\n".join(lines) + "\n", encoding="utf-8")
    seqmap = paths.gt_folder() / "seqmaps" / "VEHICLE-test.txt"
    names = seqmap.read_text(encoding="utf-8").split()
    if tagged_name not in names:
        with open(seqmap, "a", encoding="utf-8") as f:
            f.write(("" if seqmap.read_text(encoding="utf-8").endswith("\n") else "\n") + tagged_name + "\n")
    return {"sequence": tagged_name, "sequences_json": str(meta_path), "gt": str(dst_gt)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", help="sequence name in sequences.json (input = its video)")
    ap.add_argument("--input", help="explicit input video (instead of --seq)")
    ap.add_argument("--out", help="output mp4 (default: <videos>/<seq>_tag.mp4)")
    ap.add_argument("--suffix", default="_tag")
    ap.add_argument("--bits", type=int, default=TagSpec().bits)
    ap.add_argument("--gop", type=int, default=None, help="IDR interval in frames (default: fps, i.e. 1 s)")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--max_frames", type=int, default=None)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--register", action="store_true", help="add <seq><suffix> to sequences.json and copy its GT")
    ap.add_argument("--verify_hw", type=int, nargs=2, default=None,
                    help="also verify tags after resizing to H W (e.g. 360 640 like --source_hw)")
    a = ap.parse_args()
    if not a.seq and not a.input:
        raise SystemExit("give --seq or --input")
    if shutil.which(a.ffmpeg) is None and not Path(a.ffmpeg).is_file():
        raise SystemExit(f"ffmpeg not found ({a.ffmpeg}); install it or pass --ffmpeg")
    src = Path(a.input) if a.input else paths.video_path(a.seq)
    name = (a.seq or src.stem) + a.suffix
    out = Path(a.out) if a.out else src.with_name(name + ".mp4")
    spec = TagSpec(bits=a.bits)

    info = encode(src, out, spec, ffmpeg=a.ffmpeg, gop=a.gop, crf=a.crf, preset=a.preset, max_frames=a.max_frames)
    print(f"[tag] wrote {out}: {info}")
    chk = verify(out, spec, info["frames"])
    print(f"[tag] verify native: {chk}")
    report = {"source": str(src), "output": str(out), "spec": spec.to_dict(), "encode": info, "verify_native": chk}
    if a.verify_hw:
        chk2 = verify(out, spec, info["frames"], downscale_hw=tuple(a.verify_hw))
        print(f"[tag] verify resized {a.verify_hw}: {chk2}")
        report["verify_resized"] = chk2
    if chk["mismatches"] or chk["frames_decoded"] != info["frames"]:
        raise SystemExit("[tag] verification failed; do not use this file")
    if a.register:
        if not a.seq:
            raise SystemExit("--register needs --seq")
        report["register"] = register(a.seq, name, out, info, spec)
        print(f"[tag] registered {report['register']}")
    out.with_suffix(".tag.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
