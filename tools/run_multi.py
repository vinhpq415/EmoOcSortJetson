"""Phase 4+: N copies of one video tracked on one GPU, EMO skipping per stream, batched detection.

Production defaults (Phase 6–8): --policy periodic_est --k 2 --skip_oru False --tracker_procs 1
--gpu_preprocess 1 --gpu_postprocess 1 --imgsz 384 640 --async_gpu 1 --closed_form 1.

    python tools/run_multi.py --exp prod_4ch
    python tools/run_multi.py --exp RT_B1 --mode realtime --policy none
    python tools/run_multi.py --exp RT_B3k6 --mode realtime --policy periodic_est --k 6
    python tools/run_multi.py --exp RT_NCCk6 --mode realtime --policy ncc --k 6 --sim_thresh 0.75
    python tools/run_multi.py --exp OFF_B1 --mode offline --policy none

Output <output_root>/phase4/<exp>/: config.json, summary.json (speed, drops, batches, latency),
metrics.json (TrackEval per stream + mean/std), raw/s<i>.txt, trackers/VEHICLE-test/<exp>_s<i>/data/<seq>.txt
"""
import argparse
import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

# EMO: avoid BLAS/OpenMP thread contention in per-track Kalman operations.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
try:
    import cv2  # noqa: E402
    cv2.setNumThreads(1)
except ImportError:
    pass

import numpy as np  # noqa: E402

from emo_ocsort import paths  # noqa: E402
from emo_ocsort import dets_cache  # noqa: E402
from emo_ocsort.emo_policy import POLICIES  # noqa: E402
from emo_ocsort.multistream import MultiStreamRunner, predecode  # noqa: E402
from emo_ocsort.tracker import DEFAULT_OCSORT  # noqa: E402

METRICS = ["HOTA", "DetA", "AssA", "LocA", "MOTA", "IDF1", "IDSW", "FP", "FN"]
COCO_VEHICLES = (2, 3, 5, 7)
PTS_SAMPLE_CANDIDATES = (0, 30, 120, 240, 480, 1200, 2400, 5000, 10000)


def _pts_sample_indices(expected_total):
    """Select 0-based PTS verification indices that fit within expected_total."""
    if expected_total is None:
        return (0, 30, 120, 240)
    limit = int(expected_total)
    return tuple(idx for idx in PTS_SAMPLE_CANDIDATES if idx < limit)


class CachedMultiDetector:
    """Replay frame detections using the same batch interface as YoloV5Detector."""

    def __init__(self, frames, cached, frames_per_stream=None, cached_per_stream=None):
        self.frame_lookup = {}
        if frames_per_stream is not None and cached_per_stream is not None:
            for stream_frames, stream_cache in zip(frames_per_stream, cached_per_stream):
                for i, frame in enumerate(stream_frames):
                    self.frame_lookup[id(frame)] = (stream_cache, i + 1)
        else:
            for i, frame in enumerate(frames):
                self.frame_lookup[id(frame)] = (cached, i + 1)
        self.last_timing = {"pre_ms": 0.0, "infer_ms": 0.0, "post_ms": 0.0}

    def __call__(self, frames, orig_shapes=None):
        result = []
        for frame in frames:
            stream_cache, fid = self.frame_lookup[id(frame)]
            if fid not in stream_cache:
                raise KeyError(f"detection cache has no frame {fid}")
            result.append(stream_cache[fid])
        self.last_timing = {"pre_ms": 0.0, "infer_ms": 0.0, "post_ms": 0.0, "batch": len(frames)}
        return result


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--phase", default="phase4")
    ap.add_argument("--seq", default="VNTraffic")
    ap.add_argument("--seqs", nargs="+", default=None,
                    help="optional per-stream sequence names (1 or --streams values; overrides --seq)")
    ap.add_argument("--streams", type=int, default=4)
    ap.add_argument("--offsets", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75], help="start delay (s) per stream")
    ap.add_argument("--offset_step_frames", type=int, default=None,
                    help="start delay step in frames between streams (e.g. 7 for coprime stagger with k+1=2..6; overrides --offsets)")
    ap.add_argument("--mode", choices=["offline", "realtime"], default="realtime")
    ap.add_argument("--max_frames", type=int, default=None, help="debug: first N frames only (no eval)")
    ap.add_argument("--use_cache", action="store_true",
                    help="replay the run_single detection cache instead of loading a detector")
    ap.add_argument("--precision", choices=["auto", "fp16", "fp32"], default="auto")
    ap.add_argument("--policy", choices=POLICIES, default="periodic_est")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--skip_phase", type=int, default=0,
                    help="periodic skip phase offset 0..k (0 = default; rotates detect grid across k+1 phases)")
    ap.add_argument("--sim_thresh", type=float, default=0.75)
    ap.add_argument("--afd", type=int, choices=[0, 1], default=1)
    ap.add_argument("--drops_count", type=int, choices=[0, 1], default=0,
                    help="1 = dropped frames count toward the k-consecutive-skips limit (first Phase 4 run)")
    ap.add_argument("--async_gpu", type=int, choices=[0, 1], default=1,
                    help="O4: detection in a worker thread, overlapped with CPU work (0 = synchronous ticks)")
    ap.add_argument("--cuda_graph", type=int, choices=[0, 1], default=1,
                    help="O7: replay the YOLOv5 forward as a CUDA graph (one launch, barely needs the GIL)")
    ap.add_argument("--gpu_preprocess", type=int, choices=[0, 1], default=1,
                    help="upload uint8 frames once and run letterbox/resize/pad/norm on GPU (default 1; 0 = legacy CPU)")
    ap.add_argument("--gpu_postprocess", type=int, choices=[0, 1], default=1,
                    help="run batched GPU NMS and box rescale on GPU (default 1; 0 = legacy CPU)")
    ap.add_argument("--imgsz", type=int, nargs=2, default=[384, 640],
                    help="detector input H W (must be multiple of 32; default 384 640)")
    ap.add_argument("--weights", default=None,
                    help="override EMO_WEIGHTS / default weights path or engine directory")
    ap.add_argument("--switch_interval", type=float, default=0.0005,
                    help="O7: sys.setswitchinterval in seconds (Python default 0.005); 0 = leave the default")
    ap.add_argument("--closed_form", type=int, choices=[0, 1], default=1,
                    help="O3: one n-step Kalman prediction over n dropped frames (0 = n single steps)")
    ap.add_argument("--tracker_procs", type=int, choices=[0, 1], default=None,
                    help="run one spawned OC-SORT process per stream (default: 1; auto-falls back to 0 for --policy ncc or --async_gpu 0)")
    ap.add_argument("--sysmon", type=int, choices=[0, 1], default=0,
                    help="sample system metrics in a separate process around runner.run()")
    ap.add_argument("--sysmon_interval", type=float, default=0.5)
    ap.add_argument("--long_window_s", type=float, default=60.0)
    ap.add_argument("--temp_threshold_c", type=float, default=80.0)
    ap.add_argument("--duration_s", type=float, default=None,
                    help="repeat decoded frames to run a real-time experiment for this duration")
    ap.add_argument("--skip_eval", action="store_true", help="skip TrackEval after writing runner outputs")
    ap.add_argument("--pin_trackers", type=int, choices=[0, 1], default=0,
                    help="pin tracker workers to distinct available CPU cores")
    ap.add_argument("--source", choices=["predecode", "gst_file", "rtsp", "cv_file"], default="predecode",
                    help="frame source: predecode (default virtual clock), gst_file (NVDEC), rtsp, or cv_file")
    ap.add_argument("--codec", choices=["h264", "h265", "auto"], default="h264",
                    help="video codec for GStreamer pipeline")
    ap.add_argument("--rtsp_urls", nargs="+", default=None,
                    help="explicit RTSP URLs (one per stream) for --source rtsp")
    ap.add_argument("--rtsp_base", default="rtsp://127.0.0.1:8554/stream",
                    help="base RTSP URL (<rtsp_base>0..N-1) when --rtsp_urls is omitted")
    ap.add_argument("--rtsp_protocol", choices=["tcp", "udp"], default="tcp")
    ap.add_argument("--rtsp_latency", type=int, default=0, help="rtspsrc latency in ms")
    ap.add_argument("--rtsp_timeout_ms", type=int, default=0,
                    help="rtspsrc tcp-timeout/timeout in ms (0 = GStreamer default ~20 s); use ~2000 with --rtsp_reconnect 1")
    ap.add_argument("--rtsp_drop_on_latency", type=int, choices=[0, 1], default=0,
                    help="rtspsrc drop-on-latency=true: drop packets older than the jitter buffer")
    ap.add_argument("--rtsp_reconnect", type=int, choices=[0, 1], default=0,
                    help="retry the first RTSP connection and reconnect after a lost stream")
    ap.add_argument("--rtsp_connect_timeout_s", type=float, default=30.0,
                    help="with --rtsp_reconnect 1: how long the first connection is retried")
    ap.add_argument("--rtsp_reconnect_timeout_s", type=float, default=60.0,
                    help="with --rtsp_reconnect 1: how long a lost stream is retried before that stream ends")
    ap.add_argument("--frame_tag", type=int, choices=[0, 1], default=0,
                    help="read the frame index from the barcode drawn by tools/make_tagged_video.py (RTSP only)")
    ap.add_argument("--frame_tag_mode", choices=["relative", "absolute"], default="relative",
                    help="relative: first received frame = 0 (live runs); absolute: file frame index "
                         "(accuracy runs, publisher plays the file once, enables TrackEval)")
    ap.add_argument("--frame_tag_period", type=int, default=None,
                    help="frames per publisher loop (default: sequences.json frame_tag.period or seq_length)")
    ap.add_argument("--rtsp_arrivals", type=int, choices=[0, 1], default=None,
                    help="write rtsp_arrivals_s<i>.csv (idx, file idx, wall time) for tools/rtsp_e2e_latency.py "
                         "(default: on with --frame_tag 1)")
    ap.add_argument("--verify_pts", type=int, choices=[0, 1], default=0,
                    help="verify PTS->frame_idx mapping against direct file decode (gst_file/cv_file)")
    ap.add_argument("--source_hw", type=int, nargs=2, default=None,
                    help="early capture resize H W in source (e.g. 360 640 via nvvidconv), or 0 0 for auto-isotropic fit to --imgsz per stream")
    ap.add_argument("--reuse_buffers", type=int, choices=[0, 1], default=1,
                    help="reuse pre-allocated GPU preprocess buffers across batches (default 1)")
    ap.add_argument("--display", type=int, choices=[0, 1], default=0,
                    help="show live 2x2 tiled OpenCV display window (default 0)")
    ap.add_argument("--save_tiled_video", default=None,
                    help="optional output MP4 path for 2x2 tiled display sink (works headless over SSH)")
    ap.add_argument("--display_backend", choices=["auto", "gst", "opencv"], default="auto",
                    help="display/writer backend for TiledDisplaySink: auto (GStreamer NVENC/sink with OpenCV fallback), gst, or opencv")
    ap.add_argument("--tile_hw", type=int, nargs=2, default=None,
                    help="per-tile H W for TiledDisplaySink (default: 540 960; set 0 0 to auto-match resolved --source_hw for zero-resize)")
    for k, v in DEFAULT_OCSORT.items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k}", type=lambda s: s.lower() in ("1", "true", "yes"), default=v)
        else:
            ap.add_argument(f"--{k}", type=type(v), default=v)
    return ap.parse_args()


def resolve_tracker_procs(a):
    """Default to tracker_procs=1 unless an incompatible legacy flag (--policy ncc / --async_gpu 0) is active."""
    explicit = a.tracker_procs is not None
    if not explicit:
        if not a.async_gpu or a.policy == "ncc":
            return 0
        return 1
    if a.tracker_procs and not a.async_gpu:
        raise SystemExit("--tracker_procs 1 requires --async_gpu 1")
    if a.tracker_procs and a.policy == "ncc":
        raise SystemExit("--tracker_procs does not support policy ncc; use none, reuse, or periodic_est")
    return int(a.tracker_procs)


def _command_state(argv):
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=5)
        return {"returncode": r.returncode, "stdout": r.stdout.strip(), "stderr": r.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"unavailable": str(exc)}


def _resolve_offsets(raw_offsets, streams, fps, offset_step_frames=None):
    if offset_step_frames is not None:
        step = int(offset_step_frames)
        if step < 0:
            raise SystemExit(f"--offset_step_frames must be >= 0, got {step}")
        return [round(i * step / float(fps), 6) for i in range(int(streams))]
    offsets = [float(x) for x in raw_offsets]
    if len(offsets) < int(streams):
        raise SystemExit("--offsets needs one value per stream")
    return offsets[:int(streams)]


def _resolve_source_hws(raw_source_hw, source, seqs, seq_orig_hws, target_hw):
    n = len(seqs)
    if raw_source_hw is None:
        return [None] * n, None, []
    if source == "predecode":
        raise SystemExit("--source_hw is only supported with --source gst_file, rtsp, or cv_file")
    if len(raw_source_hw) != 2:
        raise SystemExit("--source_hw must be positive H W or 0 0 for auto-isotropic")
    h_s, w_s = int(raw_source_hw[0]), int(raw_source_hw[1])
    if (h_s, w_s) == (0, 0):
        if any(hw is None for hw in seq_orig_hws):
            raise SystemExit("--source_hw 0 0 requires sequence height/width metadata in sequences.json")
        from emo_ocsort.sources import compute_isotropic_source_hw
        source_hws = [compute_isotropic_source_hw(seq_orig_hws[i], target_hw) for i in range(n)]
        return source_hws, "auto_isotropic", []
    if h_s <= 0 or w_s <= 0:
        raise SystemExit("--source_hw must be positive H W or 0 0 for auto-isotropic")
    if any(hw is None for hw in seq_orig_hws):
        raise SystemExit("--source_hw requires sequence height/width metadata in sequences.json")
    source_hws = [(h_s, w_s)] * n
    warnings = []
    ar_src = float(w_s) / float(h_s)
    for i in range(n):
        oh, ow = seq_orig_hws[i]
        ar_orig = float(ow) / float(oh)
        if abs(ar_src - ar_orig) / ar_orig > 0.03:
            msg = (
                f"[WARN] stream {i} ({seqs[i]}): source_hw={source_hws[i]} aspect ratio "
                f"{ar_src:.4f} differs from native {seq_orig_hws[i]} ({ar_orig:.4f}) by >3%"
            )
            print(msg)
            warnings.append(msg)
    return source_hws, "explicit", warnings


def _resolve_rtsp_live_cfg(a, seq_metas):
    """Collect the RTSP live-source options (reconnect, frame tag, arrivals) for sources and config.json."""
    from emo_ocsort.sources import ReconnectPolicy

    frame_tag = bool(getattr(a, "frame_tag", 0))
    tag_mode = getattr(a, "frame_tag_mode", "relative")
    meta_tag = (seq_metas[0] or {}).get("frame_tag") or {}
    cli_period = getattr(a, "frame_tag_period", None)
    periods = []
    for m in seq_metas:
        mt = (m or {}).get("frame_tag") or {}
        periods.append(int(cli_period) if cli_period else (mt.get("period") or (m or {}).get("video_num_frames")))
    period = periods[0] if periods else None
    if frame_tag and tag_mode == "absolute" and not all(periods):
        raise SystemExit("--frame_tag_mode absolute needs --frame_tag_period or a registered tagged sequence "
                         "(tools/make_tagged_video.py --register)")
    if frame_tag and len({json.dumps(((m or {}).get("frame_tag") or {}).get("spec") or {}, sort_keys=True)
                          for m in seq_metas}) > 1:
        raise SystemExit("--frame_tag needs all streams to use the same barcode spec")
    record_arrivals = getattr(a, "rtsp_arrivals", None)
    record_arrivals = frame_tag if record_arrivals is None else bool(record_arrivals)
    reconnect = None
    if getattr(a, "rtsp_reconnect", 0):
        reconnect = ReconnectPolicy(connect_timeout_s=float(a.rtsp_connect_timeout_s),
                                    reconnect_timeout_s=float(a.rtsp_reconnect_timeout_s))
    return {
        "protocol": a.rtsp_protocol,
        "latency_ms": int(a.rtsp_latency),
        "timeout_ms": int(getattr(a, "rtsp_timeout_ms", 0) or 0),
        "drop_on_latency": bool(getattr(a, "rtsp_drop_on_latency", 0)),
        "reconnect": reconnect is not None,
        "reconnect_policy": reconnect,
        "frame_tag": frame_tag,
        "frame_tag_mode": tag_mode if frame_tag else None,
        "frame_tag_period": int(period) if (frame_tag and period) else None,
        "frame_tag_periods": [int(p) if p else None for p in periods] if frame_tag else None,
        "frame_tag_spec": meta_tag.get("spec") if frame_tag else None,
        "record_arrivals": record_arrivals,
    }


def _write_rtsp_arrivals(out, sources):
    """One CSV per stream: idx, file_idx, global_idx, wall_time_s (epoch), arrival_s (runner clock)."""
    written = []
    for i, src in enumerate(sources):
        rows = getattr(src, "arrivals", None)
        if not rows:
            continue
        path = out / f"rtsp_arrivals_s{i}.csv"
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("idx,file_idx,global_idx,wall_time_s,arrival_s\n")
            for idx, file_idx, global_idx, wall, arr in rows:
                f.write(f"{idx},{'' if file_idx is None else file_idx},"
                        f"{'' if global_idx is None else global_idx},{wall:.6f},{arr:.6f}\n")
        written.append(path.name)
    return written


def run_experiment(a, tracker_pool=None):
    if a.tracker_procs is None:
        a.tracker_procs = resolve_tracker_procs(a)
    if a.use_cache and a.precision != "auto":
        device = "cpu"
        fp16 = a.precision == "fp16"
    else:
        import torch
        from emo_ocsort.detector import auto_fp16
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        fp16 = auto_fp16(device) if a.precision == "auto" else a.precision == "fp16"
    trk_cfg = {k: getattr(a, k, v) for k, v in DEFAULT_OCSORT.items()}
    skip_phase = int(getattr(a, "skip_phase", 0))
    pol_cfg = {"name": a.policy, "k": a.k, "sim_thresh": a.sim_thresh, "afd": bool(a.afd),
               "drops_count": bool(a.drops_count), "skip_phase": skip_phase}
    out = paths.output_root() / a.phase / a.exp
    out.mkdir(parents=True, exist_ok=True)

    if a.switch_interval > 0:
        sys.setswitchinterval(a.switch_interval)
    raw_seqs = getattr(a, "seqs", None)
    if raw_seqs is None:
        seqs = [a.seq] * a.streams
    elif len(raw_seqs) == 1:
        seqs = [raw_seqs[0]] * a.streams
    elif len(raw_seqs) == a.streams:
        seqs = list(raw_seqs)
    else:
        raise SystemExit(f"--seqs needs 1 or {a.streams} sequence names, got {len(raw_seqs)}")
    all_seq_meta = json.loads(paths.sequences_json().read_text())["sequences"]
    seq_metas = [all_seq_meta[s] for s in seqs]
    seq_meta = seq_metas[0]
    fps_list = [float(m["fps"]) for m in seq_metas]
    fps = fps_list[0]
    offset_step_frames = getattr(a, "offset_step_frames", None)
    offsets = _resolve_offsets(a.offsets, a.streams, fps, offset_step_frames=offset_step_frames)
    seq_length = seq_meta.get("seq_length")
    seq_orig_hws = [
        (int(m["height"]), int(m["width"])) if "height" in m and "width" in m else None
        for m in seq_metas
    ]
    seq_orig_hw = seq_orig_hws[0]
    raw_source_hw = getattr(a, "source_hw", None)
    source_hws, source_hw_mode, source_hw_aspect_warnings = _resolve_source_hws(
        raw_source_hw, a.source, seqs, seq_orig_hws, tuple(a.imgsz)
    )
    source_hw = source_hws[0]
    reuse_buffers = bool(getattr(a, "reuse_buffers", 1))
    probed_video_frames, probed_method = None, None
    expected_frames_source = None
    expected_seq_frames = seq_length
    sources = None
    frames = None
    frames_per_stream = None
    rtsp_cfg = None
    if a.source == "predecode":
        from emo_ocsort.sources import probe_video_frame_count
        decoded_by_seq = {}
        decode_ms_list = []
        for s_name in seqs:
            if s_name not in decoded_by_seq:
                vp = paths.video_path(s_name)
                if probed_video_frames is None:
                    probed_video_frames, probed_method = probe_video_frame_count(vp)
                s_frames, s_decode_ms = predecode(vp, a.max_frames)
                decoded_by_seq[s_name] = s_frames
                decode_ms_list.append(s_decode_ms)
        decode_ms = float(np.mean(decode_ms_list)) if decode_ms_list else 0.0
        frames_per_stream = [decoded_by_seq[s_name] for s_name in seqs]
        if a.duration_s is not None:
            looped = []
            for s_frames, s_fps in zip(frames_per_stream, fps_list):
                if not s_frames:
                    raise RuntimeError("cannot build a duration run because the decoded source has no frames")
                target_frames = max(1, math.ceil(a.duration_s * s_fps))
                looped.append([s_frames[i % len(s_frames)] for i in range(target_frames)])
            frames_per_stream = looped
            expected_frames_source = "duration_loop"
        else:
            expected_frames_source = "predecode_eof" if a.max_frames is None else "predecode_max_frames"
        frames = frames_per_stream[0]
        source_frames_count = len(frames)
        expected_seq_frames = source_frames_count
    else:
        if a.use_cache:
            raise SystemExit("--use_cache is only supported with --source predecode")
        from emo_ocsort.sources import CvFileSource, GstFileSource, RtspSource, probe_video_frame_count
        frames, decode_ms = None, 0.0
        if a.source in ("gst_file", "cv_file"):
            vpaths = [paths.video_path(s_name) for s_name in seqs]
            probed_list = [probe_video_frame_count(vp) for vp in vpaths]
            probed_video_frames, probed_method = probed_list[0]
            expected_per_stream = []
            for i, ((p_cnt, _), m) in enumerate(zip(probed_list, seq_metas)):
                exp_i = p_cnt if p_cnt is not None else m.get("seq_length")
                if a.max_frames is not None:
                    exp_i = min(exp_i, a.max_frames) if exp_i is not None else a.max_frames
                expected_per_stream.append(exp_i)
            expected_seq_frames = expected_per_stream[0]
            if probed_video_frames is not None:
                expected_frames_source = "video_probe"
            elif seq_length is not None:
                expected_frames_source = "sequences_json"
            else:
                expected_frames_source = "observed_only"
            if a.max_frames is not None:
                expected_frames_source = f"{expected_frames_source}_capped_max_frames"
            source_frames_count = expected_seq_frames or 0
            sample_indices_per_stream = [
                _pts_sample_indices(expected_per_stream[i]) if a.verify_pts else None
                for i in range(a.streams)
            ]
            if a.source == "gst_file":
                sources = [
                    GstFileSource(vpaths[i], fps_list[i], offset_s=offsets[i], max_frames=a.max_frames,
                                  codec=a.codec, expected_total=expected_per_stream[i],
                                  sample_indices=sample_indices_per_stream[i],
                                  resize_hw=source_hws[i], orig_hw=seq_orig_hws[i] if source_hws[i] is not None else None)
                    for i in range(a.streams)
                ]
            else:
                sources = [
                    CvFileSource(vpaths[i], fps_list[i], offset_s=offsets[i], max_frames=a.max_frames,
                                 expected_total=expected_per_stream[i],
                                 sample_indices=sample_indices_per_stream[i],
                                 resize_hw=source_hws[i], orig_hw=seq_orig_hws[i] if source_hws[i] is not None else None)
                    for i in range(a.streams)
                ]
        elif a.source == "rtsp":
            expected_seq_frames = a.max_frames
            expected_frames_source = "rtsp_max_frames" if a.max_frames is not None else "rtsp_live_unbounded"
            urls = a.rtsp_urls if a.rtsp_urls else [f"{a.rtsp_base}{i}" for i in range(a.streams)]
            if len(urls) < a.streams:
                raise SystemExit("--rtsp_urls needs one URL per stream")
            rtsp_cfg = _resolve_rtsp_live_cfg(a, seq_metas)
            absolute_tag = rtsp_cfg["frame_tag"] and rtsp_cfg["frame_tag_mode"] == "absolute"
            max_frames_per_stream = []
            for i in range(a.streams):
                mf = a.max_frames
                if absolute_tag:
                    # accuracy run: stop each stream after one publisher loop, keep TrackEval possible
                    p = rtsp_cfg["frame_tag_periods"][i]
                    mf = p if a.max_frames is None else min(p, a.max_frames)
                max_frames_per_stream.append(mf)
            if absolute_tag:
                expected_seq_frames = max_frames_per_stream[0]
                expected_frames_source = "frame_tag_period"
            source_frames_count = expected_seq_frames or 0
            sources = []
            for i in range(a.streams):
                indexer = None
                if rtsp_cfg["frame_tag"]:
                    from emo_ocsort.frame_tag import TagIndexer, TagSpec
                    indexer = TagIndexer(TagSpec.from_dict(rtsp_cfg["frame_tag_spec"]),
                                         mode=rtsp_cfg["frame_tag_mode"],
                                         period=rtsp_cfg["frame_tag_periods"][i])
                max_frames_rtsp = max_frames_per_stream[i]
                sources.append(
                    RtspSource(urls[i], fps_list[i], offset_s=0.0, max_frames=max_frames_rtsp,
                               duration_s=a.duration_s, latency_ms=a.rtsp_latency,
                               protocol=a.rtsp_protocol, codec=a.codec,
                               resize_hw=source_hws[i],
                               orig_hw=seq_orig_hws[i] if source_hws[i] is not None else None,
                               timeout_ms=a.rtsp_timeout_ms,
                               drop_on_latency=bool(a.rtsp_drop_on_latency),
                               reconnect=rtsp_cfg["reconnect_policy"],
                               frame_indexer=indexer,
                               record_arrivals=rtsp_cfg["record_arrivals"],
                               expected_total=max_frames_rtsp if indexer is not None else None)
                )
    det_cfg = {"input_hw": list(a.imgsz), "fp16": fp16, "conf_thres": 0.1, "iou_thres": 0.45,
               "classes": list(COCO_VEHICLES), "agnostic_nms": True}
    tag = dets_cache.cache_tag(det_cfg)
    warmup_hw = None
    if frames:
        warmup_hw = tuple(int(v) for v in frames[0].shape[:2])
    elif source_hw is not None:
        warmup_hw = source_hw
    elif seq_orig_hw is not None:
        warmup_hw = seq_orig_hw
    if a.use_cache:
        if len(set(seqs)) == 1:
            det = CachedMultiDetector(frames, dets_cache.load(tag, seqs[0]))
        else:
            loaded_caches = {s_name: dets_cache.load(tag, s_name) for s_name in set(seqs)}
            det = CachedMultiDetector(
                frames,
                None,
                frames_per_stream=frames_per_stream,
                cached_per_stream=[loaded_caches[s_name] for s_name in seqs],
            )
    else:
        from emo_ocsort.detector import YoloV5Detector
        det = YoloV5Detector(weights=a.weights, device=device, fp16=fp16,
                             input_hw=tuple(a.imgsz), cuda_graph=bool(a.cuda_graph),
                             gpu_preprocess=bool(a.gpu_preprocess),
                             gpu_postprocess=bool(a.gpu_postprocess),
                             reuse_buffers=reuse_buffers)
    log_path = os.environ.get("EMO_TEGRASTATS_LOG")
    initial_tegra = None
    if log_path and Path(log_path).is_file():
        try:
            initial_tegra = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()[-1]
        except (OSError, IndexError):
            pass
    clock_status_file = os.environ.get("EMO_JETSON_CLOCKS_STATUS_FILE")
    if clock_status_file and Path(clock_status_file).is_file():
        jetson_clocks_status = {"source": "sudo jetson_clocks --show file",
                                "path": clock_status_file,
                                "stdout": Path(clock_status_file).read_text(encoding="utf-8", errors="replace").strip()}
    else:
        jetson_clocks_status = _command_state(["jetson_clocks", "--show"])
    show_display = bool(getattr(a, "display", 0))
    save_tiled_video = getattr(a, "save_tiled_video", None)
    display_backend = getattr(a, "display_backend", "auto")
    raw_tile_hw = getattr(a, "tile_hw", None)
    if raw_tile_hw is None:
        tile_hw = (540, 960)
    elif tuple(int(v) for v in raw_tile_hw) == (0, 0):
        tile_hw = source_hws[0] if source_hws[0] is not None else (540, 960)
    else:
        tile_hw = (int(raw_tile_hw[0]), int(raw_tile_hw[1]))
    display_sink = None
    if show_display or save_tiled_video:
        from emo_ocsort.vis import TiledDisplaySink
        display_sink = TiledDisplaySink(
            n_streams=a.streams,
            tile_hw=tile_hw,
            fps=fps,
            show_gui=show_display,
            save_path=save_tiled_video,
            seq_names=seqs,
            backend=display_backend,
        )
    config = {"exp": a.exp, "seq": seqs[0], "seqs": seqs, "streams": a.streams, "offsets_s": offsets,
              "offset_step_frames": int(offset_step_frames) if offset_step_frames is not None else None,
              "mode": a.mode,
              "source": a.source, "fps": fps, "fps_per_stream": fps_list,
              "display": show_display, "save_tiled_video": str(save_tiled_video) if save_tiled_video else None,
              "display_backend": display_backend, "tile_hw": list(tile_hw),
              "frames_per_stream": len(frames) if frames is not None else expected_seq_frames,
              "source_frames_count": source_frames_count,
              "frame_count_metadata": {
                  "seq_length": seq_length,
                  "probed_video_frames": probed_video_frames,
                  "probed_method": probed_method,
                  "actual_frames_read_to_eof": source_frames_count if a.source == "predecode" else None,
                  "expected_frames": len(frames) if frames is not None else expected_seq_frames,
                  "expected_frames_source": expected_frames_source,
                  "max_frames": a.max_frames,
                  "duration_s": a.duration_s,
              },
              "requested_duration_s": a.duration_s, "policy": pol_cfg, "tracker": trk_cfg, "fp16": fp16,
              "async_gpu": bool(a.async_gpu), "closed_form_advance": bool(a.closed_form),
              "cuda_graph": bool(a.cuda_graph), "gpu_preprocess": bool(a.gpu_preprocess),
              "gpu_postprocess": bool(a.gpu_postprocess), "reuse_buffers": reuse_buffers,
              "input_hw": list(a.imgsz), "source_hw": list(source_hw) if source_hw else None,
              "source_hw_mode": source_hw_mode,
              "source_hw_per_stream": [list(x) if x is not None else None for x in source_hws],
              "source_hw_aspect_warnings": source_hw_aspect_warnings,
              "weights_override": a.weights, "switch_interval_s": sys.getswitchinterval(),
              "device": torch.cuda.get_device_name(device) if getattr(device, "type", None) == "cuda" else "cpu",
              "decode_ms_per_frame_measured_separately": round(decode_ms, 2), "paths": paths.summary(),
              "tracker_procs": bool(a.tracker_procs), "pin_trackers": bool(a.pin_trackers),
              "use_cache": bool(a.use_cache), "dets_cache_tag": tag,
              "nvpmodel_status": _command_state(["nvpmodel", "-q"]),
              "jetson_clocks_status": jetson_clocks_status,
              "git_commit": _command_state(["git", "rev-parse", "HEAD"]),
              "git_status_porcelain": _command_state(["git", "status", "--porcelain"]),
              "detector_warmup": {"batch_sizes": list(range(1, a.streams + 1)), "iterations_per_batch": 3,
                                   "frame_hw": list(warmup_hw) if warmup_hw is not None else None,
                                   "worker_thread": bool(a.async_gpu),
                                   "excluded_from_run_timer": True},
              "temperature_initial_raw": initial_tegra,
              "sysmon": {"enabled": bool(a.sysmon), "interval_s": a.sysmon_interval,
                        "source": "log" if a.sysmon and log_path and Path(log_path).is_file() else
                                  ("live" if a.sysmon else None),
                        "log_path": log_path if a.sysmon and log_path and Path(log_path).is_file() else None,
                        "tegrastats_pid": os.environ.get("EMO_TEGRASTATS_PID")},
              "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    if rtsp_cfg is not None:
        config["rtsp"] = {k: (v.to_dict() if hasattr(v, "to_dict") else v) for k, v in rtsp_cfg.items()}
        config["rtsp_urls"] = [getattr(s, "url", None) for s in sources]
        config["rtsp_protocol"] = rtsp_cfg["protocol"]
        config["rtsp_latency"] = rtsp_cfg["latency_ms"]
        config["link_label"] = os.environ.get("EMO_LINK_LABEL") or None
        config["net_profile"] = os.environ.get("EMO_NET_PROFILE") or None
    (out / "config.json").write_text(json.dumps(config, indent=2), newline="\n")
    seq_label = seqs[0] if len(set(seqs)) == 1 else ",".join(seqs)
    n_frames_msg = len(frames) if frames is not None else (expected_seq_frames or "live")
    print(f"[{a.exp}] {a.streams} x [{seq_label}] ({n_frames_msg} frames, {fps:g} FPS), mode={a.mode}, source={a.source}, policy={pol_cfg}, "
          f"skip_mode={a.skip_mode}, skip_oru={a.skip_oru}, fp16={fp16}, async_gpu={bool(a.async_gpu)}, "
          f"tracker_procs={bool(a.tracker_procs)}, use_cache={bool(a.use_cache)}, "
          f"closed_form={bool(a.closed_form)}, cuda_graph={bool(a.cuda_graph)}, "
          f"gpu_pre={bool(a.gpu_preprocess)}, gpu_post={bool(a.gpu_postprocess)}, "
          f"display={show_display}, save_tiled={bool(save_tiled_video)}, "
          f"switch_interval={sys.getswitchinterval()}")

    runner = MultiStreamRunner(frames, fps, a.streams, offsets, det, trk_cfg, pol_cfg, a.mode,
                               async_gpu=bool(a.async_gpu), closed_form_advance=bool(a.closed_form),
                               tracker_procs=bool(a.tracker_procs), remote_trackers=tracker_pool,
                               record_frame_events=bool(a.sysmon), sources=sources,
                               frames_per_stream=frames_per_stream, fps_per_stream=fps_list,
                               seq_names=seqs, display_sink=display_sink)
    monitor = None
    stderr_file = None
    t_start_wall = None
    t_end_wall = None
    try:
        runner.warmup_runtime(
            warmup_hw=warmup_hw,
            batch_sizes=list(range(1, a.streams + 1)),
            iters=3,
        )
        if a.sysmon:
            source = "log" if log_path and Path(log_path).is_file() else "live"
            stderr_path = out / "sysmon.stderr.log"
            stderr_file = open(stderr_path, "w", encoding="utf-8")
            capture_cmd = [sys.executable, "-m", "emo_ocsort.sysmon", "capture",
                           "--out", str(out), "--pid", str(os.getpid()),
                           "--interval", str(a.sysmon_interval), "--source", source]
            if source == "log":
                capture_cmd.extend(["--log", str(log_path)])
            if getattr(a, "tracker_worker_pids", []):
                capture_cmd.extend(["--tracker-pids", *map(str, a.tracker_worker_pids)])
            tegrastats_pid = os.environ.get("EMO_TEGRASTATS_PID")
            if source == "log" and tegrastats_pid:
                capture_cmd.extend(["--tegrastats-pid", tegrastats_pid])
            monitor = subprocess.Popen(capture_cmd,
                                       cwd=ROOT, stdout=subprocess.DEVNULL, stderr=stderr_file)
            ready = out / "sysmon.ready"
            deadline = time.monotonic() + 10
            while not ready.exists() and monitor.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            if not ready.exists():
                monitor.terminate()
                monitor.wait(timeout=5)
                stderr_file.close()
                stderr_file = None
                raise RuntimeError(f"sysmon capture did not start; see {stderr_path}")
        pre_run_ping_ms = None
        if tracker_pool is not None:
            pre_run_ping_ms = tracker_pool.ping()
        t_start_wall = time.time()
        try:
            runner.run()
        finally:
            t_end_wall = time.time()
            if monitor is not None:
                monitor.send_signal(signal.SIGTERM)
                monitor_code = monitor.wait(timeout=10)
                if stderr_file is not None:
                    stderr_file.close()
                    stderr_file = None
                if monitor_code != 0:
                    raise RuntimeError(f"sysmon capture exited with status {monitor_code}; see {stderr_path}")
    finally:
        if stderr_file is not None:
            stderr_file.close()
        runner.close()
    summ = runner.summary()
    if "source_stats" in summ and summ["source_stats"]:
        decode_ms = float(np.mean([st["decode_ms_mean"] for st in summ["source_stats"]]))
    if a.verify_pts and sources is not None and a.source in ("gst_file", "cv_file"):
        from emo_ocsort.sources import load_pts_reference_frames, verify_pts_frame_mapping
        indices_by_vpath = {}
        stream_vpaths = [paths.video_path(seqs[i]) for i in range(len(sources))]
        for vpath_i, src_i in zip(stream_vpaths, sources):
            if src_i.samples:
                indices_by_vpath.setdefault(vpath_i, set()).update(idx for idx, _ in src_i.samples)
        ref_cache = {
            vp: load_pts_reference_frames(vp, sorted(idxs))
            for vp, idxs in indices_by_vpath.items()
        }
        per_stream_pts = []
        all_details = []
        total_checked = 0
        total_matched = 0
        for i in range(len(sources)):
            vp_i = stream_vpaths[i]
            res_i = verify_pts_frame_mapping(vp_i, sources[i].samples, ref_frames=ref_cache.get(vp_i))
            total_checked += int(res_i["checked"])
            total_matched += int(res_i["matched"])
            per_stream_pts.append({
                "sid": i,
                "seq": seqs[i],
                "checked": res_i["checked"],
                "matched": res_i["matched"],
                "all_matched": res_i["all_matched"],
                "details": res_i["details"],
            })
            for d in res_i["details"]:
                d_copy = dict(d)
                d_copy["sid"] = i
                d_copy["seq"] = seqs[i]
                all_details.append(d_copy)
        pts_res = {
            "checked": total_checked,
            "matched": total_matched,
            "all_matched": total_matched == total_checked and all(p["all_matched"] for p in per_stream_pts),
            "details": all_details,
            "per_stream": per_stream_pts,
        }
        (out / "pts_check.json").write_text(json.dumps(pts_res, indent=2), newline="\n")
        summ["pts_check"] = {
            "checked": pts_res["checked"],
            "matched": pts_res["matched"],
            "all_matched": pts_res["all_matched"],
            "per_stream": [
                {
                    "sid": p["sid"],
                    "seq": p["seq"],
                    "checked": p["checked"],
                    "matched": p["matched"],
                    "all_matched": p["all_matched"],
                }
                for p in per_stream_pts
            ],
        }
        print(f"[{a.exp}] PTS check ({len(per_stream_pts)} streams): {pts_res['matched']}/{pts_res['checked']} matched")
    frame_events = summ.pop("frame_events", [])
    if frame_events:
        event_path = out / "frame_events.jsonl"
        with open(event_path, "w", encoding="utf-8") as events_file:
            for event in frame_events:
                events_file.write(json.dumps(event, separators=(",", ":")) + "\n")
        summ["frame_events_file"] = event_path.name
        summ["frame_events_count"] = len(frame_events)
    summ["t_start_wall"] = t_start_wall
    summ["t_end_wall"] = t_end_wall
    if rtsp_cfg is not None and sources is not None:
        if rtsp_cfg["record_arrivals"]:
            summ["rtsp_arrival_files"] = _write_rtsp_arrivals(out, sources)
        src_stats = summ.get("source_stats") or []
        if rtsp_cfg["frame_tag"]:
            summ["frames_network_missing"] = int(sum(int(st.get("network_missing_frames", 0) or 0)
                                                     for st in src_stats))
            summ["frame_tag_failures"] = int(sum(int(st.get("frame_tag_failures", 0) or 0) for st in src_stats))
        if rtsp_cfg["reconnect"]:
            summ["rtsp_reconnects"] = int(sum(int(st.get("reconnects", 0) or 0) for st in src_stats))
            summ["rtsp_outage_max_s"] = max((float(st.get("outage_max_s", 0.0) or 0.0) for st in src_stats),
                                            default=0.0)
            summ["rtsp_reconnect_gave_up_streams"] = [i for i, st in enumerate(src_stats)
                                                      if st.get("reconnect_gave_up")]
    summ["decode_ms_per_frame"] = round(decode_ms, 2)
    summ["tracker_process_startup_s"] = getattr(a, "tracker_process_startup_s", None)
    summ["tracker_worker_warmup_s"] = getattr(tracker_pool, "warmup_s", None) if tracker_pool is not None else None
    if pre_run_ping_ms is not None:
        summ["tracker_worker_ping_ms"] = {
            "mean": round(float(np.mean(pre_run_ping_ms)), 3) if pre_run_ping_ms else None,
            "max": round(float(np.max(pre_run_ping_ms)), 3) if pre_run_ping_ms else None,
            "per_stream": [round(float(x), 3) for x in pre_run_ping_ms],
        }
    first_lats = [
        round(float(s.log[0]["latency_ms"]), 2)
        if s.log and s.log[0]["latency_ms"] is not None else None
        for s in runner.streams
    ]
    valid_first_lats = [x for x in first_lats if x is not None]
    def _log_idx(row):
        return int(row["idx"]) if "idx" in row else int(row["frame"]) - 1

    startup_drops_first_5 = []
    for s in runner.streams:
        if not s.log:
            startup_drops_first_5.append(min(5, s.n))
        else:
            seen = min(5, len(s.log))
            startup_drops_first_5.append(max(0, (_log_idx(s.log[seen - 1]) + 1) - seen))
    summ["startup_metrics"] = {
        "first_frame_idx_per_stream": [_log_idx(s.log[0]) if s.log else None for s in runner.streams],
        "first_frame_latency_ms_per_stream": first_lats,
        "first_frame_latency_ms_max": max(valid_first_lats) if valid_first_lats else None,
        "startup_dropped_first_5_per_stream": startup_drops_first_5,
        "startup_dropped_first_5_total": int(sum(startup_drops_first_5)),
    }
    if getattr(a, "tracker_worker_pids", None):
        summ["tracker_worker_pids"] = a.tracker_worker_pids
    from emo_ocsort.multistream import assess_denominator
    if sources is not None:
        actual_reads = [st.get("frames_read") for st in summ.get("source_stats", [])]
    else:
        actual_reads = [source_frames_count] * a.streams
    denom = assess_denominator(
        source_kind=a.source,
        expected_frames=len(frames) if frames is not None else expected_seq_frames,
        expected_frames_source=expected_frames_source,
        seq_length=seq_length,
        probed_video_frames=probed_video_frames,
        probed_method=probed_method,
        actual_frames_read_per_stream=actual_reads,
        observed_frames_per_stream=[s.observed_frames for s in runner.streams],
        max_frames=a.max_frames,
        duration_s=a.duration_s,
        source_stats=summ.get("source_stats") if sources is not None else None,
    )
    summ["denominator"] = denom
    config["frame_count_metadata"]["actual_frames_read_to_eof"] = actual_reads
    config["frame_count_metadata"]["denominator_status"] = denom["status"]
    config["frame_count_metadata"]["denominator_warnings"] = denom["warnings"]
    (out / "config.json").write_text(json.dumps(config, indent=2), newline="\n")
    (out / "summary.json").write_text(json.dumps(summ, indent=2), newline="\n")
    if a.sysmon:
        from emo_ocsort.sysmon import summarize_capture
        summarize_capture(out, t_start_wall, t_end_wall, a.sysmon_interval, a.long_window_s,
                          a.temp_threshold_c, log_path=log_path if log_path and Path(log_path).is_file() else None,
                          runner_summary=summ, config=config, frame_events=frame_events)
    drop_detail = f"dropped {summ['frames_dropped']}/{summ['frames_total']} ({summ['drop_ratio']:.2%})"
    if summ.get("frames_source_missing") is not None and summ.get("frames_processing_dropped") is not None:
        drop_detail += (f" [src_missing={summ['frames_source_missing']}, "
                        f"proc_dropped={summ['frames_processing_dropped']}]")
    print(f"[{a.exp}] wall {summ['wall_s']} s | processed {summ['frames_processed']}/{summ['frames_total']} "
          f"({drop_detail}) | skip {summ['skip_ratio_of_processed']:.1%} of processed | "
          f"throughput {summ['throughput_fps']} FPS (demand {summ['demand_fps']}) | batches {summ['batch_hist']}")
    if not denom["reliable"]:
        print(f"[{a.exp}] [WARN] denominator status={denom['status']} warnings={denom['warnings']}")
    if not summ.get("frame_index_reliable", True):
        print(f"[{a.exp}] [WARN] frame_index_reliable=False (PTS fallback or duplicate PTS index detected)")
    print(f"[{a.exp}] ms per processed frame: {summ['ms_per_processed_frame']}")
    print(f"[{a.exp}] det ms per batch: {summ['det_ms_per_batch']} (forward {summ['det_infer_ms_per_batch']})")
    print(f"[{a.exp}] detector pre/post ms per batch: {summ['det_pre_ms_per_batch']} / {summ['det_post_ms_per_batch']}")
    for s in summ["per_stream"]:
        print(f"[{a.exp}]   stream {s}")
    for s in runner.streams:
        raw = out / "raw" / f"s{s.sid}.txt"
        raw.parent.mkdir(exist_ok=True)
        raw.write_text("\n".join(s.rows) + ("\n" if s.rows else ""), newline="\n")
    if a.max_frames is not None or a.skip_eval or a.duration_s is not None:
        print(f"[{a.exp}] evaluation skipped (debug/long-window run)")
        return
    if a.source == "rtsp" and not (rtsp_cfg and rtsp_cfg["frame_tag"] and rtsp_cfg["frame_tag_mode"] == "absolute"):
        print(f"[{a.exp}] evaluation skipped (RTSP frame index is not tied to the ground truth; "
              f"use a tagged sequence with --frame_tag 1 --frame_tag_mode absolute)")
        return

    from filter_preds import filter_file
    trackers = []
    seq_to_trackers = {}
    for s in runner.streams:
        seq_i = seqs[s.sid]
        raw = out / "raw" / f"s{s.sid}.txt"
        name = f"{a.exp}_s{s.sid}"
        filter_file(raw, out / "trackers" / "VEHICLE-test" / name / "data" / f"{seq_i}.txt", seq_i)
        trackers.append(name)
        seq_to_trackers.setdefault(seq_i, []).append(name)
    import run_trackeval
    per = {}
    with open(out / "trackeval.log", "w") as log, contextlib.redirect_stdout(log):
        for seq_i, seq_trackers in seq_to_trackers.items():
            res, _ = run_trackeval.evaluate(
                out / "trackers",
                seq_trackers,
                seqs=[seq_i],
                output_folder=out / "trackeval",
            )
            for t in seq_trackers:
                per[t] = run_trackeval.summarize(res, t)[seq_i]
                per[t]["seq"] = seq_i
    agg = {m: {"mean": round(float(np.mean([per[t][m] for t in trackers])), 3),
               "std": round(float(np.std([per[t][m] for t in trackers])), 3)} for m in METRICS}
    (out / "metrics.json").write_text(json.dumps({"per_stream": per, "mean_std": agg}, indent=2), newline="\n")
    print(f"[{a.exp}] " + " | ".join(f"{m} {agg[m]['mean']:.2f}±{agg[m]['std']:.2f}" for m in METRICS))


def main():
    a = parse()
    a.tracker_procs = resolve_tracker_procs(a)
    if a.sysmon_interval <= 0 or a.long_window_s <= 0:
        raise SystemExit("--sysmon_interval and --long_window_s must be positive")
    if a.temp_threshold_c < 0:
        raise SystemExit("--temp_threshold_c must be non-negative")
    if a.source != "predecode" and a.mode != "realtime":
        raise SystemExit("--source gst_file/rtsp/cv_file requires --mode realtime")
    if a.duration_s is not None and (a.duration_s <= 0 or a.mode != "realtime" or a.max_frames is not None):
        raise SystemExit("--duration_s requires a positive duration, realtime mode, and no --max_frames")
    if a.pin_trackers and not a.tracker_procs:
        raise SystemExit("--pin_trackers 1 requires --tracker_procs 1")
    tracker_pool = None
    pool_started = time.perf_counter()
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def _raise_sigterm(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _raise_sigterm)
    if a.tracker_procs:
        from emo_ocsort.tracker_proc import TrackerProcessPool
        trk_cfg = {k: getattr(a, k) for k in DEFAULT_OCSORT}
        tracker_pool = TrackerProcessPool(a.streams, trk_cfg, pin_trackers=bool(a.pin_trackers))
        a.tracker_process_startup_s = getattr(tracker_pool, "startup_s", time.perf_counter() - pool_started)
        a.tracker_worker_pids = [p.pid for p in tracker_pool.processes]
    try:
        run_experiment(a, tracker_pool)
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        if tracker_pool is not None:
            tracker_pool.close()
            exp_dir = paths.output_root() / a.phase / a.exp
            summary_path = exp_dir / "summary.json"
            if summary_path.exists():
                data = json.loads(summary_path.read_text())
                data["tracker_worker_exitcodes"] = [p.exitcode for p in tracker_pool.processes]
                data["orphan_tracker_processes_after_close"] = sum(p.is_alive() for p in tracker_pool.processes)
                summary_path.write_text(json.dumps(data, indent=2), newline="\n")
                sysmon_path = exp_dir / "sysmon.json"
                if sysmon_path.exists():
                    sm = json.loads(sysmon_path.read_text())
                    sm["runner_summary"] = {key: value for key, value in data.items() if key != "frame_events"}
                    sysmon_path.write_text(json.dumps(sm, indent=2), newline="\n")


if __name__ == "__main__":
    main()
