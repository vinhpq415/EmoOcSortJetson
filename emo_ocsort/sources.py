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


def _normalize_hw(hw, name="resize_hw"):
    if hw is None:
        return None
    if len(hw) != 2:
        raise ValueError(f"{name} must be (height, width), got {hw!r}")
    h, w = int(hw[0]), int(hw[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"{name} dimensions must be positive, got {(h, w)}")
    return (h, w)


def compute_isotropic_source_hw(orig_hw, target_hw):
    """Compute even (H_s, W_s) fitting inside target_hw=(H_in, W_in) while preserving orig_hw=(H_0, W_0) aspect ratio.

    Examples with target_hw=(384, 640):
      - (1080, 1920) [16:9] -> gain=1/3    -> (360, 640)  (pads 12px top/bottom, 0% distortion, 0 GPU resize)
      - ( 720, 1200) [ 5:3] -> gain=0.5333 -> (384, 640)  (exact 384x640 fit, 0% pad, 0% distortion, 0 GPU resize)
      - ( 960, 1280) [ 4:3] -> gain=0.4    -> (384, 512)  (pads 64px left/right, 0% distortion, 0 GPU resize)
    Even dimensions are required by hardware NV12/YUV420 converters (nvvidconv / nvv4l2h264enc).
    """
    oh, ow = int(orig_hw[0]), int(orig_hw[1])
    th, tw = int(target_hw[0]), int(target_hw[1])
    if oh <= 0 or ow <= 0 or th <= 0 or tw <= 0:
        raise ValueError(f"dimensions must be positive, got orig_hw={orig_hw}, target_hw={target_hw}")
    gain = min(float(th) / float(oh), float(tw) / float(ow))
    hs = max(2, min(th, int(round((oh * gain) / 2.0)) * 2))
    ws = max(2, min(tw, int(round((ow * gain) / 2.0)) * 2))
    return (hs, ws)


def _build_conv_chain(use_nvdec, resize_hw=None):
    hw = _normalize_hw(resize_hw)
    if hw is None:
        if use_nvdec:
            return "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR"
        return "videoconvert ! video/x-raw,format=BGR"
    h_r, w_r = hw
    if use_nvdec:
        return (
            f"nvvidconv ! video/x-raw,width={w_r},height={h_r},format=BGRx ! "
            "videoconvert ! video/x-raw,format=BGR"
        )
    return f"videoscale ! video/x-raw,width={w_r},height={h_r} ! videoconvert ! video/x-raw,format=BGR"


def build_gst_file_pipeline(path, codec="h264", use_nvdec=True, sync=True, resize_hw=None):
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

    conv = _build_conv_chain(use_nvdec and codec_l != "auto", resize_hw=resize_hw)
    sync_str = "true" if sync else "false"
    parts = [f"filesrc location={loc}", parser]
    if dec:
        parts.append(dec)
    parts.append(conv)
    parts.append(f"appsink drop=true max-buffers=1 sync={sync_str}")
    return " ! ".join(parts)


def build_rtsp_pipeline(url, latency_ms=0, protocol="tcp", codec="h264", use_nvdec=True, sync=False, resize_hw=None,
                        timeout_ms=0, drop_on_latency=False):
    """Build an OpenCV CAP_GSTREAMER pipeline for an RTSP stream.

    ``timeout_ms`` > 0 sets rtspsrc ``tcp-timeout`` and ``timeout`` so a pulled cable or a dead
    publisher ends ``read()`` after that time instead of blocking for ~20 s (needed by reconnect).
    ``drop_on_latency`` drops packets that arrive later than the jitter buffer (bounded latency).
    With the defaults the pipeline string is unchanged.
    """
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

    conv = _build_conv_chain(use_nvdec, resize_hw=resize_hw)
    sync_str = "true" if sync else "false"
    extra = ""
    if timeout_ms and int(timeout_ms) > 0:
        us = int(timeout_ms) * 1000
        extra += f" tcp-timeout={us} timeout={us}"
    if drop_on_latency:
        extra += " drop-on-latency=true"
    return (
        f"rtspsrc location={url} latency={int(latency_ms)} protocols={proto}{extra} ! "
        f"{depay} ! {dec} ! {conv} ! appsink drop=true max-buffers=1 sync={sync_str}"
    )


@dataclass
class ReconnectPolicy:
    """Reconnect behaviour of a live source.

    connect_timeout_s: how long the first connection may be retried (e.g. receiver started
        before the publisher); after that the run fails with an error.
    reconnect_timeout_s: how long a lost stream is retried during the run; after that the
        source ends normally (``reconnect_gave_up``) so the other streams keep running.
    backoff_s: wait between attempts (the last value repeats).
    """
    connect_timeout_s: float = 30.0
    reconnect_timeout_s: float = 60.0
    backoff_s: tuple = (0.25, 0.5, 1.0, 2.0)

    def delay(self, attempt):
        seq = tuple(self.backoff_s) or (1.0,)
        return float(seq[min(max(int(attempt), 1), len(seq)) - 1])

    def to_dict(self):
        return {"connect_timeout_s": self.connect_timeout_s, "reconnect_timeout_s": self.reconnect_timeout_s,
                "backoff_s": list(self.backoff_s)}


def pts_ms_to_frame_idx(pts_ms, fps, base_pts_ms=0.0):
    """Map a presentation timestamp (ms) to a 0-based frame index."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    rel_s = (float(pts_ms) - float(base_pts_ms)) / 1000.0
    if rel_s <= 0.0:
        return 0
    return int(round(rel_s * float(fps)))


def probe_video_frame_count(path):
    """Best-effort frame count probe via OpenCV CAP_PROP_FRAME_COUNT.

    Returns (count_or_None, method_str). Callers should cross-check this against
    actual frames read to EOF because container headers can be inaccurate.
    """
    try:
        cv2 = _import_cv2()
        cap = cv2.VideoCapture(str(Path(path)))
        if not cap.isOpened():
            return None, "cv2.CAP_PROP_FRAME_COUNT:open_failed"
        try:
            raw = cap.get(getattr(cv2, "CAP_PROP_FRAME_COUNT", 7))
        finally:
            cap.release()
        if raw is not None and not math.isnan(raw) and raw > 0:
            return int(round(raw)), "cv2.CAP_PROP_FRAME_COUNT"
        return None, "cv2.CAP_PROP_FRAME_COUNT:unavailable"
    except Exception:
        return None, "cv2.CAP_PROP_FRAME_COUNT:error"


@dataclass
class FramePacket:
    frame_idx: int
    frame: object
    arrival_s: float
    pts_ms: float | None = None
    decode_ms: float = 0.0
    orig_hw: tuple[int, int] | None = None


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
        orig_hw=None,
        frame_transform=None,
        reconnect=None,
        frame_indexer=None,
        record_arrivals=False,
    ):
        """Optional live-source features (all off by default, legacy behaviour unchanged):

        reconnect: ReconnectPolicy -> retry the first open and reopen after a read failure.
        frame_indexer: object with ``assign(frame, orig_hw) -> int`` (e.g. frame_tag.TagIndexer)
            that replaces PTS/sequence indexing with an index read from the frame itself.
        record_arrivals: keep (idx, file_idx, global_idx, wall_time_s, arrival_s) per read frame
            for end-to-end latency analysis (tools/rtsp_e2e_latency.py).
        """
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
        self.orig_hw = _normalize_hw(orig_hw, name="orig_hw")
        self._frame_transform = frame_transform
        self.samples = []

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._cap = None
        self._t0 = None
        self._latest = None
        self._latest_consumed = True
        self._exhausted = False
        self._error = None

        self._frames_read = 0
        self._unique_frames_delivered = 0
        self._min_frame_idx = None
        self._max_frame_idx = -1
        self._source_gap_missing = 0
        self._source_gap_ranges = []
        self._latest_slot_updates = 0
        self._unread_overwritten = 0
        self._decode_ms_sum = 0.0
        self._pts_fallback_count = 0
        self._pts_valid_count = 0
        self._duplicate_idx_dropped = 0

        self._reconnect = reconnect
        self._frame_indexer = frame_indexer
        self._record_arrivals = bool(record_arrivals)
        self.arrivals = []
        self._open_attempts = 0
        self._reconnects = 0
        self._outages = []
        self._reconnect_gave_up = False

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

    @staticmethod
    def _release(cap):
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def _open_with_retry(self, first, deadline):
        """Open the capture; with a ReconnectPolicy keep retrying with backoff.

        Returns the opened capture, or None when stopped / past the deadline / (re)connect
        gave up during the run. Raises if the very first open fails (no policy or timeout).
        """
        pol = self._reconnect
        t_begin = time.perf_counter()
        attempt = 0
        while not self._stop.is_set():
            if deadline is not None and time.perf_counter() >= deadline:
                return None
            self._open_attempts += 1
            cap = self._open_fn()
            if cap is not None and cap.isOpened():
                return cap
            self._release(cap)
            attempt += 1
            if pol is None:
                raise RuntimeError("failed to open video capture source")
            limit = pol.connect_timeout_s if first else pol.reconnect_timeout_s
            if limit is not None and time.perf_counter() - t_begin >= float(limit):
                if first:
                    raise RuntimeError(f"failed to open video capture source after {attempt} attempts "
                                       f"({limit:g} s connect timeout)")
                self._reconnect_gave_up = True
                return None
            if not self._sleep_until(time.perf_counter() + pol.delay(attempt)):
                return None
        return None

    def _run(self):
        cv2 = _import_cv2()
        pos_msec_prop = getattr(cv2, "CAP_PROP_POS_MSEC", 0)
        try:
            if self.offset_s > 0:
                if not self._sleep_until(self._t0 + self.offset_s):
                    return
            deadline = (self._t0 + self.offset_s + self.duration_s) if self.duration_s is not None else None
            cap = self._open_with_retry(first=True, deadline=deadline)
            if cap is None:
                return
            self._cap = cap

            base_pts_ms = None if self.anchor_base_pts else 0.0
            prev_pts_ms = None
            seq_idx = -1

            while not self._stop.is_set():
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                if self.max_frames is not None and self._frames_read >= self.max_frames:
                    break

                td0 = time.perf_counter()
                ok, frame = cap.read()
                decode_ms = 1e3 * (time.perf_counter() - td0)
                if not ok or frame is None:
                    if self._reconnect is None or self._stop.is_set():
                        break
                    if deadline is not None and time.perf_counter() >= deadline:
                        break
                    t_lost = time.perf_counter()
                    self._release(cap)
                    self._cap = None
                    cap = self._open_with_retry(first=False, deadline=deadline)
                    if cap is None:
                        break
                    self._cap = cap
                    t_back = time.perf_counter()
                    self._reconnects += 1
                    self._outages.append({
                        "lost_at_s": round(t_lost - self._t0, 3),
                        "restored_at_s": round(t_back - self._t0, 3),
                        "outage_s": round(t_back - t_lost, 3),
                        "frames_est": int(round((t_back - t_lost) * self.fps)),
                    })
                    continue

                arrival_s = time.perf_counter() - self._t0
                pts_ms = None
                if self._frame_indexer is not None:
                    pass
                elif self.use_pts:
                    raw_pts = cap.get(pos_msec_prop)
                    if raw_pts is not None and not math.isnan(raw_pts) and raw_pts >= 0.0:
                        pts_ms = float(raw_pts)
                        if base_pts_ms is None:
                            base_pts_ms = pts_ms

                if self._frame_indexer is not None:
                    idx = int(self._frame_indexer.assign(frame, self.orig_hw))
                elif pts_ms is not None and (prev_pts_ms is None or pts_ms > prev_pts_ms):
                    idx = pts_ms_to_frame_idx(pts_ms, self.fps, base_pts_ms or 0.0)
                    prev_pts_ms = pts_ms
                    self._pts_valid_count += 1
                else:
                    if self.use_pts:
                        self._pts_fallback_count += 1
                    seq_idx += 1
                    idx = seq_idx

                if self.pace_wall_clock:
                    target = self._t0 + self.offset_s + idx / self.fps
                    if not self._sleep_until(target):
                        break
                    arrival_s = time.perf_counter() - self._t0

                if self._record_arrivals:
                    ix = self._frame_indexer
                    self.arrivals.append((
                        idx,
                        getattr(ix, "last_file_idx", None) if ix is not None else None,
                        getattr(ix, "last_global_idx", None) if ix is not None else None,
                        time.time(),
                        round(arrival_s, 6),
                    ))

                if self.max_frames is not None and idx >= self.max_frames:
                    break

                pkt_orig_hw = self.orig_hw
                if self._frame_transform is not None:
                    frame, pkt_orig_hw = self._frame_transform(frame, pkt_orig_hw)

                pkt = FramePacket(
                    frame_idx=idx,
                    frame=frame,
                    arrival_s=arrival_s,
                    pts_ms=pts_ms,
                    decode_ms=decode_ms,
                    orig_hw=pkt_orig_hw,
                )
                with self._lock:
                    if self._latest is not None and self._latest.frame_idx < idx:
                        self._latest_slot_updates += 1
                        if not self._latest_consumed:
                            self._unread_overwritten += 1
                    if self._latest is None or idx > self._latest.frame_idx:
                        if self._max_frame_idx < 0:
                            if idx > 0:
                                self._source_gap_ranges.append([1, idx])
                                self._source_gap_missing += idx
                        elif idx > self._max_frame_idx + 1:
                            self._source_gap_ranges.append([self._max_frame_idx + 2, idx])
                            self._source_gap_missing += idx - self._max_frame_idx - 1
                        if self._min_frame_idx is None:
                            self._min_frame_idx = idx
                        self._max_frame_idx = idx
                        self._unique_frames_delivered += 1
                        self._latest = pkt
                        self._latest_consumed = False
                    elif self._latest is not None and idx <= self._latest.frame_idx:
                        self._duplicate_idx_dropped += 1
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
            self._latest_consumed = True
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

    def source_missing_in_range(self, expected_n):
        """Count source-missing frames strictly within 1-based [1, expected_n]."""
        expected_n = max(int(expected_n), 0)
        if expected_n == 0:
            return 0
        with self._lock:
            if self._max_frame_idx < 0:
                return expected_n
            reached = min(self._max_frame_idx + 1, expected_n)
            in_range_gaps = sum(
                min(end, reached) - start + 1
                for start, end in self._source_gap_ranges
                if start <= reached
            )
            tail_missing = max(0, expected_n - reached)
            return in_range_gaps + tail_missing

    def stats(self):
        with self._lock:
            n = self._frames_read
            pts_reliable = (not self.use_pts) or (
                n > 0
                and self._pts_fallback_count == 0
                and self._pts_valid_count == n
                and self._duplicate_idx_dropped == 0
            )
            extra = {}
            if self._reconnect is not None:
                extra.update({
                    "reconnect_policy": self._reconnect.to_dict(),
                    "open_attempts": self._open_attempts,
                    "reconnects": self._reconnects,
                    "reconnect_gave_up": self._reconnect_gave_up,
                    "outage_total_s": round(sum(o["outage_s"] for o in self._outages), 3),
                    "outage_max_s": round(max((o["outage_s"] for o in self._outages), default=0.0), 3),
                    "outages": list(self._outages),
                })
            if self._frame_indexer is not None and hasattr(self._frame_indexer, "stats"):
                extra.update(self._frame_indexer.stats())
                # with a frame tag, index gaps are frames lost before the receiver (network/publisher)
                extra["network_missing_frames"] = self._source_gap_missing
            return {
                **extra,
                "frames_read": n,
                "unique_frames_delivered": self._unique_frames_delivered,
                "min_frame_idx": self._min_frame_idx,
                "max_frame_idx": self._max_frame_idx if self._max_frame_idx >= 0 else None,
                "source_gap_missing": self._source_gap_missing,
                "source_gap_ranges_1based": [list(r) for r in self._source_gap_ranges],
                "unread_frames_overwritten": self._unread_overwritten,
                "latest_slot_updates": self._latest_slot_updates,
                # Legacy alias now reflecting true unread overwrites (not every slot update).
                "frames_overwritten": self._unread_overwritten,
                "decode_ms_mean": round(self._decode_ms_sum / max(n, 1), 3),
                "pts_fallback_count": self._pts_fallback_count,
                "pts_valid_count": self._pts_valid_count,
                "duplicate_idx_dropped": self._duplicate_idx_dropped,
                "pts_reliable": pts_reliable,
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
        resize_hw=None,
        orig_hw=None,
    ):
        self.path = str(path)
        self.resize_hw = _normalize_hw(resize_hw)
        self.pipeline = build_gst_file_pipeline(
            self.path, codec=codec, use_nvdec=use_nvdec, sync=sync, resize_hw=self.resize_hw
        )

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
            orig_hw=orig_hw,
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
        resize_hw=None,
        orig_hw=None,
        use_pts=False,
        timeout_ms=0,
        drop_on_latency=False,
        reconnect=None,
        frame_indexer=None,
        record_arrivals=False,
        expected_total=None,
    ):
        self.url = str(url)
        self.resize_hw = _normalize_hw(resize_hw)
        self.pipeline = build_rtsp_pipeline(
            self.url,
            latency_ms=latency_ms,
            protocol=protocol,
            codec=codec,
            use_nvdec=use_nvdec,
            sync=False,
            resize_hw=self.resize_hw,
            timeout_ms=timeout_ms,
            drop_on_latency=drop_on_latency,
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
            use_pts=bool(use_pts),
            anchor_base_pts=bool(use_pts),
            pace_wall_clock=False,
            expected_total=expected_total,
            orig_hw=orig_hw,
            reconnect=reconnect,
            frame_indexer=frame_indexer,
            record_arrivals=record_arrivals,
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
        resize_hw=None,
        orig_hw=None,
    ):
        self.path = str(path)
        self.resize_hw = _normalize_hw(resize_hw)

        def _open():
            cv2 = _import_cv2()
            return cv2.VideoCapture(self.path)

        def _transform(frame, cur_orig_hw):
            resolved_orig = cur_orig_hw
            if hasattr(frame, "shape") and len(frame.shape) >= 2:
                if resolved_orig is None:
                    resolved_orig = (int(frame.shape[0]), int(frame.shape[1]))
                if self.resize_hw is not None and frame.shape[:2] != self.resize_hw:
                    cv2 = _import_cv2()
                    frame = cv2.resize(frame, (self.resize_hw[1], self.resize_hw[0]),
                                       interpolation=cv2.INTER_LINEAR)
            return frame, resolved_orig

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
            orig_hw=orig_hw,
            frame_transform=_transform if self.resize_hw is not None else None,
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


def load_pts_reference_frames(video_path, sample_indices, cap_factory=None):
    """Decode only the target and ±1 neighbor frames needed for PTS verification in one pass."""
    wanted = {}
    for idx in sample_indices:
        for nbr in (idx - 1, idx, idx + 1):
            if nbr >= 0:
                wanted[nbr] = None
    if not wanted:
        return wanted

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
    return wanted


def verify_pts_frame_mapping(video_path, samples, max_mae=8.0, cap_factory=None, ref_frames=None):
    """Compare captured (frame_idx, frame) samples against direct file decoding.

    Returns a dict reporting whether every sampled frame matches its target index
    better than neighboring frames (idx - 1, idx + 1) and within `max_mae`.
    """
    if not samples:
        return {"checked": 0, "matched": 0, "all_matched": True, "details": []}

    if ref_frames is not None:
        wanted = ref_frames
    else:
        wanted = load_pts_reference_frames(
            video_path,
            [idx for idx, _ in samples],
            cap_factory=cap_factory,
        )

    def _align_ref(ref_frame, target_frame):
        if (
            hasattr(target_frame, "shape")
            and hasattr(ref_frame, "shape")
            and len(target_frame.shape) >= 2
            and len(ref_frame.shape) >= 2
            and target_frame.shape[:2] != ref_frame.shape[:2]
        ):
            cv2 = _import_cv2()
            return cv2.resize(
                ref_frame,
                (int(target_frame.shape[1]), int(target_frame.shape[0])),
                interpolation=cv2.INTER_LINEAR,
            )
        return ref_frame

    details = []
    matched = 0
    for idx, captured in samples:
        ref = wanted.get(idx)
        if ref is None:
            details.append({"frame_idx": idx, "ok": False, "reason": "missing_reference"})
            continue
        mae_exact = _mean_abs_diff(captured, _align_ref(ref, captured))
        nbr_maes = {}
        for nbr in (idx - 1, idx + 1):
            if wanted.get(nbr) is not None:
                nbr_maes[nbr] = _mean_abs_diff(captured, _align_ref(wanted[nbr], captured))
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


def summarize_missing_frames(processed_1based, expected_n, max_explicit_indices=200, short_clip_limit=1000):
    """Audit processed 1-based frame indices against the full expected range [1, expected_n].

    Includes leading (start), internal (middle), and trailing (end) missing frames.
    Returns compact closed 1-based intervals [[start, end], ...] plus explicit indices
    for short clips when the missing count is small.
    """
    expected_n = max(int(expected_n), 0)
    proc_sorted = sorted({int(f) for f in processed_1based if 1 <= int(f) <= expected_n})
    proc_set = set(proc_sorted)

    ranges = []
    missing_count = 0
    explicit = [] if expected_n <= short_clip_limit else None
    run_start = None
    for fid in range(1, expected_n + 1):
        if fid not in proc_set:
            missing_count += 1
            if explicit is not None:
                if len(explicit) < max_explicit_indices:
                    explicit.append(fid)
                else:
                    explicit = None
            if run_start is None:
                run_start = fid
        elif run_start is not None:
            ranges.append([run_start, fid - 1])
            run_start = None
    if run_start is not None:
        ranges.append([run_start, expected_n])

    max_gap = max((end - start + 1 for start, end in ranges), default=0)
    first_frame = proc_sorted[0] if proc_sorted else None
    last_frame = proc_sorted[-1] if proc_sorted else None
    start_missing = (first_frame - 1) if first_frame is not None else expected_n
    end_missing = (expected_n - last_frame) if last_frame is not None else 0

    return {
        "index_base": 1,
        "expected_frames": expected_n,
        "first_frame": first_frame,
        "last_frame": last_frame,
        "unprocessed": missing_count,
        "start_missing": start_missing,
        "end_missing": end_missing,
        "max_frame_gap": max_gap,
        "unprocessed_frame_ranges": ranges,
        "unprocessed_frame_indices": explicit,
    }


def compute_observed_frames(last_idx, log_len, internal_dropped, source_stats=None):
    """Compute observed frame count for a stream without masking early stops with expected_frames."""
    if source_stats:
        if source_stats.get("max_frame_idx") is not None:
            src_max = int(source_stats["max_frame_idx"]) + 1
        else:
            src_max = int(source_stats.get("frames_read") or 0)
    else:
        src_max = 0
    return max(int(last_idx) + 1, int(log_len) + int(internal_dropped), src_max, 0)


def assess_denominator(
    *,
    source_kind,
    expected_frames,
    expected_frames_source,
    seq_length=None,
    probed_video_frames=None,
    probed_method=None,
    actual_frames_read_per_stream=None,
    observed_frames_per_stream=None,
    max_frames=None,
    duration_s=None,
    pts_fallback_per_stream=None,
    duplicate_idx_per_stream=None,
    source_stats=None,
):
    """Cross-check denominator provenance and flag mismatches or uncertainty."""
    warnings = []
    stats_list = list(source_stats) if source_stats is not None else []
    if actual_frames_read_per_stream is not None:
        reads = [int(v) for v in actual_frames_read_per_stream if v is not None]
    elif stats_list:
        reads = [int(st["frames_read"]) for st in stats_list if st.get("frames_read") is not None]
    else:
        reads = []
    observed = [int(v) for v in (observed_frames_per_stream or []) if v is not None]
    if pts_fallback_per_stream is not None:
        pts_fallbacks = [int(v) for v in pts_fallback_per_stream if v is not None]
    elif stats_list:
        pts_fallbacks = [int(st.get("pts_fallback_count", 0)) for st in stats_list]
    else:
        pts_fallbacks = []
    if duplicate_idx_per_stream is not None:
        dup_drops = [int(v) for v in duplicate_idx_per_stream if v is not None]
    elif stats_list:
        dup_drops = [int(st.get("duplicate_idx_dropped", 0)) for st in stats_list]
    else:
        dup_drops = []

    stream_eof_info = []
    for st in stats_list:
        has_gap = ("source_gap_missing" in st) and ("frames_read" in st)
        pts_ok = bool(st.get("pts_reliable", True))
        if has_gap:
            eof_i = (
                int(st["frames_read"])
                + int(st.get("source_gap_missing", 0))
                - int(st.get("duplicate_idx_dropped", 0))
            )
            max_idx_1based = (
                int(st["max_frame_idx"]) + 1 if st.get("max_frame_idx") is not None else None
            )
        else:
            eof_i = None
            max_idx_1based = None
        stream_eof_info.append((has_gap and pts_ok, eof_i, max_idx_1based))

    all_accountable = bool(stream_eof_info) and all(ok for ok, _, _ in stream_eof_info)
    accounted_eofs = [eof_i for _, eof_i, _ in stream_eof_info] if all_accountable else []

    def _reached_target(target_n):
        if not reads and not stream_eof_info:
            return True
        n_streams = max(len(reads), len(stream_eof_info))
        for i in range(n_streams):
            if i < len(stream_eof_info) and stream_eof_info[i][0]:
                _, eof_i, max_idx_1based = stream_eof_info[i]
                if eof_i != target_n:
                    return False
                if target_n > 0 and max_idx_1based != target_n:
                    return False
            elif i < len(reads):
                if reads[i] != target_n:
                    return False
        return True

    bounded_run = max_frames is not None or duration_s is not None

    if source_kind == "rtsp" or duration_s is not None or expected_frames is None:
        status = "uncertain"
        warnings.append("open_ended_or_live_source_without_eof_reference")
    else:
        mismatch = False
        if all_accountable:
            if len(set(accounted_eofs)) > 1:
                mismatch = True
                warnings.append(f"streams_read_different_frame_counts:{accounted_eofs}")
        elif reads and len(set(reads)) > 1:
            mismatch = True
            warnings.append(f"streams_read_different_frame_counts:{reads}")

        if not bounded_run:
            if probed_video_frames is not None and (reads or stream_eof_info) and not _reached_target(probed_video_frames):
                mismatch = True
                warnings.append(
                    f"probed_video_frames({probed_video_frames})!=actual_frames_read({reads})"
                )
            if (reads or stream_eof_info) and not _reached_target(expected_frames):
                mismatch = True
                warnings.append(
                    f"expected_frames({expected_frames})!=actual_frames_read({reads})"
                )
            if observed and any(o != expected_frames for o in observed):
                mismatch = True
                warnings.append(
                    f"expected_frames({expected_frames})!=observed_frames({observed})"
                )
            if seq_length is not None and expected_frames != seq_length:
                warnings.append(
                    f"seq_length_metadata({seq_length})!=expected_frames({expected_frames})"
                )
        else:
            if (reads or stream_eof_info) and not _reached_target(expected_frames):
                mismatch = True
                warnings.append(
                    f"bounded_expected_frames({expected_frames})!=actual_frames_read({reads})"
                )

        if mismatch:
            status = "mismatch"
        elif not reads and source_kind != "predecode":
            status = "uncertain"
            warnings.append("missing_actual_frames_read_count")
        elif warnings:
            status = "verified_with_metadata_warning"
        else:
            status = "verified"

    if source_kind in ("gst_file", "rtsp", "cv_file"):
        has_pts_issue = False
        if any(v > 0 for v in pts_fallbacks):
            warnings.append(f"pts_fallback_detected:{pts_fallbacks}")
            has_pts_issue = True
        if any(v > 0 for v in dup_drops):
            warnings.append(f"duplicate_pts_idx_dropped:{dup_drops}")
            has_pts_issue = True
        if has_pts_issue and status != "mismatch":
            status = "uncertain"

    return {
        "status": status,
        "reliable": status in ("verified", "verified_with_metadata_warning"),
        "source_kind": source_kind,
        "seq_length": seq_length,
        "probed_video_frames": probed_video_frames,
        "probed_method": probed_method,
        "expected_frames": expected_frames,
        "expected_frames_source": expected_frames_source,
        "actual_frames_read_per_stream": reads if reads else None,
        "observed_frames_per_stream": observed if observed else None,
        "pts_fallback_per_stream": pts_fallbacks if pts_fallbacks else None,
        "duplicate_idx_per_stream": dup_drops if dup_drops else None,
        "max_frames": max_frames,
        "duration_s": duration_s,
        "warnings": warnings,
    }
