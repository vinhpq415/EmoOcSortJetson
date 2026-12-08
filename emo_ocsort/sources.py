"""Live and GStreamer/NVDEC frame sources for multi-stream tracking.

Each source runs a dedicated reader thread per stream and keeps only the latest
decoded frame, matching the real-time drop semantics of MultiStreamRunner.
"""
from dataclasses import dataclass
import math
import threading
import time
from pathlib import Path


def _import_cv2():
    import cv2
    return cv2


def build_gst_file_pipeline(path, codec="h264", use_nvdec=True, sync=True):
    """Build an OpenCV CAP_GSTREAMER pipeline for reading a local video file."""
    loc = str(path)
    codec_l = (codec or "h264").lower()
    if codec_l in ("h264", "avc"):
        parser = "qtdemux ! h264parse"
        dec = "nvv4l2decoder" if use_nvdec else "avdec_h264"
    elif codec_l in ("h265", "hevc"):
        parser = "qtdemux ! h265parse"
        dec = "nvv4l2decoder" if use_nvdec else "avdec_h265"
    elif codec_l == "auto":
        parser = "decodebin"
        dec = ""
    else:
        raise ValueError(f"unsupported codec: {codec}")

    conv = (
        "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR"
        if use_nvdec and codec_l != "auto"
        else "videoconvert ! video/x-raw,format=BGR"
    )
    sync_str = "true" if sync else "false"
    parts = [f"filesrc location={loc}", parser]
    if dec:
        parts.append(dec)
    parts.append(conv)
    parts.append(f"appsink drop=true max-buffers=1 sync={sync_str}")
    return " ! ".join(parts)


def build_rtsp_pipeline(url, latency_ms=0, protocol="tcp", codec="h264", use_nvdec=True, sync=False):
    """Build an OpenCV CAP_GSTREAMER pipeline for an RTSP stream."""
    proto = (protocol or "tcp").lower()
    if proto not in ("tcp", "udp"):
        raise ValueError(f"unsupported RTSP protocol: {protocol}")
    codec_l = (codec or "h264").lower()
    if codec_l in ("h264", "avc"):
        depay = "rtph264depay" if use_nvdec else "rtph264depay ! h264parse"
        dec = "nvv4l2decoder" if use_nvdec else "avdec_h264"
    elif codec_l in ("h265", "hevc"):
        depay = "rtph265depay" if use_nvdec else "rtph265depay ! h265parse"
        dec = "nvv4l2decoder" if use_nvdec else "avdec_h265"
    else:
        raise ValueError(f"unsupported codec: {codec}")

    conv = (
        "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR"
        if use_nvdec
        else "videoconvert ! video/x-raw,format=BGR"
    )
    sync_str = "true" if sync else "false"
    return (
        f"rtspsrc location={url} latency={int(latency_ms)} protocols={proto} ! "
        f"{depay} ! {dec} ! {conv} ! appsink drop=true max-buffers=1 sync={sync_str}"
    )


def pts_ms_to_frame_idx(pts_ms, fps, base_pts_ms=0.0):
    """Map a presentation timestamp (ms) to a 0-based frame index."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    rel_s = (float(pts_ms) - float(base_pts_ms)) / 1000.0
    if rel_s <= 0.0:
        return 0
    return int(round(rel_s * float(fps)))


@dataclass
class FramePacket:
    frame_idx: int
    frame: object
    arrival_s: float
    pts_ms: float | None = None
    decode_ms: float = 0.0


class BaseFrameSource:
    """Abstract frame source consumed by MultiStreamRunner."""

    def start(self, t0):
        raise NotImplementedError

    def get_latest(self, after_idx):
        raise NotImplementedError

    def done(self, last_idx):
        raise NotImplementedError

    @property
    def expected_frames(self):
        return None

    def stats(self):
        return {}

    def close(self):
        pass


class ThreadedCaptureSource(BaseFrameSource):
    """Per-stream background reader keeping only the newest decoded frame."""

    def __init__(
        self,
        open_fn,
        fps,
        offset_s=0.0,
        max_frames=None,
        duration_s=None,
        use_pts=True,
        anchor_base_pts=False,
        pace_wall_clock=False,
        expected_total=None,
        sample_indices=None,
    ):
        self._open_fn = open_fn
        self.fps = float(fps)
        self.offset_s = float(offset_s)
        self.max_frames = max_frames
        self.duration_s = duration_s
        self.use_pts = bool(use_pts)
        self.anchor_base_pts = bool(anchor_base_pts)
        self.pace_wall_clock = bool(pace_wall_clock)
        self._expected_total = expected_total
        self._sample_indices = set(sample_indices or ())
        self.samples = []

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._cap = None
        self._t0 = None
        self._latest = None
        self._exhausted = False
        self._error = None

        self._frames_read = 0
        self._frames_overwritten = 0
        self._decode_ms_sum = 0.0
        self._pts_fallback_count = 0

    @property
    def expected_frames(self):
        if self._expected_total is not None:
            if self.max_frames is not None:
                return min(self._expected_total, self.max_frames)
            return self._expected_total
        return self.max_frames

    def start(self, t0):
        self._t0 = float(t0)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _sleep_until(self, target_perf):
        while not self._stop.is_set():
            rem = target_perf - time.perf_counter()
            if rem <= 0:
                return True
            time.sleep(min(rem, 0.02))
        return False

    def _run(self):
        cv2 = _import_cv2()
        pos_msec_prop = getattr(cv2, "CAP_PROP_POS_MSEC", 0)
        try:
            if self.offset_s > 0:
                if not self._sleep_until(self._t0 + self.offset_s):
                    return
            cap = self._open_fn()
            if cap is None or not cap.isOpened():
                raise RuntimeError("failed to open video capture source")
            self._cap = cap

            base_pts_ms = None if self.anchor_base_pts else 0.0
            prev_pts_ms = None
            seq_idx = -1
            deadline = (self._t0 + self.offset_s + self.duration_s) if self.duration_s is not None else None

            while not self._stop.is_set():
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                if self.max_frames is not None and self._frames_read >= self.max_frames:
                    break

                td0 = time.perf_counter()
                ok, frame = cap.read()
                decode_ms = 1e3 * (time.perf_counter() - td0)
                if not ok or frame is None:
                    break

                arrival_s = time.perf_counter() - self._t0
                pts_ms = None
                if self.use_pts:
                    raw_pts = cap.get(pos_msec_prop)
                    if raw_pts is not None and not math.isnan(raw_pts) and raw_pts >= 0.0:
                        pts_ms = float(raw_pts)
                        if base_pts_ms is None:
                            base_pts_ms = pts_ms

                if pts_ms is not None and (prev_pts_ms is None or pts_ms > prev_pts_ms):
                    idx = pts_ms_to_frame_idx(pts_ms, self.fps, base_pts_ms or 0.0)
                    prev_pts_ms = pts_ms
                else:
                    if self.use_pts and prev_pts_ms is not None:
                        self._pts_fallback_count += 1
                    seq_idx += 1
                    idx = seq_idx
                    if self.pace_wall_clock:
                        idx = max(idx, seq_idx)

                if self.pace_wall_clock:
                    target = self._t0 + self.offset_s + idx / self.fps
                    if not self._sleep_until(target):
                        break
                    arrival_s = time.perf_counter() - self._t0

                if self.max_frames is not None and idx >= self.max_frames:
                    break

                pkt = FramePacket(
                    frame_idx=idx,
                    frame=frame,
                    arrival_s=arrival_s,
                    pts_ms=pts_ms,
                    decode_ms=decode_ms,
                )
                with self._lock:
                    if self._latest is not None and self._latest.frame_idx < idx:
                        self._frames_overwritten += 1
                    if self._latest is None or idx > self._latest.frame_idx:
                        self._latest = pkt
                    self._frames_read += 1
                    self._decode_ms_sum += decode_ms

                if idx in self._sample_indices:
                    self.samples.append((idx, frame.copy() if hasattr(frame, "copy") else frame))

                seq_idx = max(seq_idx, idx)
        except Exception as exc:
            self._error = exc
        finally:
            with self._lock:
                self._exhausted = True
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

    def get_latest(self, after_idx):
        with self._lock:
            if self._error is not None:
                raise self._error
            if self._latest is None or self._latest.frame_idx <= after_idx:
                return None
            return self._latest

    def done(self, last_idx):
        with self._lock:
            if self._error is not None:
                raise self._error
            if not self._exhausted:
                return False
            if self._latest is None:
                return True
            return last_idx >= self._latest.frame_idx

    def stats(self):
        with self._lock:
            n = self._frames_read
            return {
                "frames_read": n,
                "frames_overwritten": self._frames_overwritten,
                "decode_ms_mean": round(self._decode_ms_sum / max(n, 1), 3),
                "pts_fallback_count": self._pts_fallback_count,
            }

    def close(self):
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None


class GstFileSource(ThreadedCaptureSource):
    """Read a local MP4 file with GStreamer + nvv4l2decoder (NVDEC) and sync=true."""

    def __init__(
        self,
        path,
        fps,
        offset_s=0.0,
        max_frames=None,
        codec="h264",
        use_nvdec=True,
        sync=True,
        expected_total=None,
        sample_indices=None,
    ):
        self.path = str(path)
        self.pipeline = build_gst_file_pipeline(self.path, codec=codec, use_nvdec=use_nvdec, sync=sync)

        def _open():
            cv2 = _import_cv2()
            return cv2.VideoCapture(self.pipeline, cv2.CAP_GSTREAMER)

        super().__init__(
            open_fn=_open,
            fps=fps,
            offset_s=offset_s,
            max_frames=max_frames,
            use_pts=True,
            anchor_base_pts=False,
            pace_wall_clock=False,
            expected_total=expected_total,
            sample_indices=sample_indices,
        )


class RtspSource(ThreadedCaptureSource):
    """Read a live RTSP stream via GStreamer rtspsrc + nvv4l2decoder."""

    def __init__(
        self,
        url,
        fps,
        offset_s=0.0,
        max_frames=None,
        duration_s=None,
        latency_ms=0,
        protocol="tcp",
        codec="h264",
        use_nvdec=True,
    ):
        self.url = str(url)
        self.pipeline = build_rtsp_pipeline(
            self.url,
            latency_ms=latency_ms,
            protocol=protocol,
            codec=codec,
            use_nvdec=use_nvdec,
            sync=False,
        )

        def _open():
            cv2 = _import_cv2()
            return cv2.VideoCapture(self.pipeline, cv2.CAP_GSTREAMER)

        super().__init__(
            open_fn=_open,
            fps=fps,
            offset_s=offset_s,
            max_frames=max_frames,
            duration_s=duration_s,
            use_pts=True,
            anchor_base_pts=True,
            pace_wall_clock=False,
            expected_total=None,
        )


class CvFileSource(ThreadedCaptureSource):
    """Threaded OpenCV VideoCapture file source with wall-clock pacing (PC testing)."""

    def __init__(
        self,
        path,
        fps,
        offset_s=0.0,
        max_frames=None,
        expected_total=None,
        sample_indices=None,
    ):
        self.path = str(path)

        def _open():
            cv2 = _import_cv2()
            return cv2.VideoCapture(self.path)

        super().__init__(
            open_fn=_open,
            fps=fps,
            offset_s=offset_s,
            max_frames=max_frames,
            use_pts=True,
            anchor_base_pts=False,
            pace_wall_clock=True,
            expected_total=expected_total,
            sample_indices=sample_indices,
        )


def _mean_abs_diff(a, b):
    try:
        import numpy as np
        return float(np.mean(np.abs(np.asarray(a, dtype=np.int16) - np.asarray(b, dtype=np.int16))))
    except ImportError:
        # Pure-Python fallback for small synthetic lists/arrays in unit tests
        if isinstance(a, list) and isinstance(b, list):
            diffs = [abs(int(x) - int(y)) for x, y in zip(a, b)]
            return sum(diffs) / max(len(diffs), 1)
        raise


def verify_pts_frame_mapping(video_path, samples, max_mae=8.0, cap_factory=None):
    """Compare captured (frame_idx, frame) samples against direct file decoding.

    Returns a dict reporting whether every sampled frame matches its target index
    better than neighboring frames (idx - 1, idx + 1) and within `max_mae`.
    """
    if not samples:
        return {"checked": 0, "matched": 0, "all_matched": True, "details": []}

    wanted = {}
    for idx, _ in samples:
        for nbr in (idx - 1, idx, idx + 1):
            if nbr >= 0:
                wanted[nbr] = None

    max_needed = max(wanted)
    if cap_factory is not None:
        cap = cap_factory(str(Path(video_path)))
    else:
        cv2 = _import_cv2()
        cap = cv2.VideoCapture(str(Path(video_path)))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_path} for PTS verification")

    try:
        cur = 0
        while cur <= max_needed:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if cur in wanted:
                wanted[cur] = frame.copy() if hasattr(frame, "copy") else frame
            cur += 1
    finally:
        cap.release()

    details = []
    matched = 0
    for idx, captured in samples:
        ref = wanted.get(idx)
        if ref is None:
            details.append({"frame_idx": idx, "ok": False, "reason": "missing_reference"})
            continue
        mae_exact = _mean_abs_diff(captured, ref)
        nbr_maes = {}
        for nbr in (idx - 1, idx + 1):
            if wanted.get(nbr) is not None:
                nbr_maes[nbr] = _mean_abs_diff(captured, wanted[nbr])
        best_nbr = min(nbr_maes.values()) if nbr_maes else float("inf")
        ok = mae_exact <= max_mae and mae_exact <= best_nbr
        if ok:
            matched += 1
        details.append({
            "frame_idx": idx,
            "ok": ok,
            "mae_exact": round(mae_exact, 3),
            "mae_best_neighbor": round(best_nbr, 3) if math.isfinite(best_nbr) else None,
        })

    return {
        "checked": len(samples),
        "matched": matched,
        "all_matched": matched == len(samples),
        "details": details,
    }
