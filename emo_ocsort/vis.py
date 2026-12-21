"""Draw tracks for visual inspection videos and multi-stream tiled display."""
import math
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np


def build_gst_writer_pipeline(out_path, fps, width, height, bitrate=8_000_000, use_nvenc=True):
    """Build a GStreamer appsrc -> H.264 MP4 writer pipeline for OpenCV VideoWriter."""
    loc = Path(out_path)
    if use_nvenc:
        return (
            "appsrc ! video/x-raw,format=BGR ! queue max-size-buffers=2 ! "
            "videoconvert ! video/x-raw,format=BGRx ! nvvidconv ! "
            "video/x-raw(memory:NVMM),format=NV12 ! "
            f"nvv4l2h264enc bitrate={int(bitrate)} insert-sps-pps=true ! "
            f"h264parse ! qtmux ! filesink location={loc} sync=false"
        )
    kbps = max(500, int(bitrate) // 1000)
    return (
        "appsrc ! video/x-raw,format=BGR ! queue max-size-buffers=2 ! "
        "videoconvert ! video/x-raw,format=I420 ! "
        f"x264enc bitrate={kbps} speed-preset=ultrafast tune=zerolatency ! "
        f"h264parse ! qtmux ! filesink location={loc} sync=false"
    )


def build_gst_display_pipeline(fps, width, height, sink="nveglglessink"):
    """Build a GStreamer appsrc -> live display sink pipeline for OpenCV VideoWriter."""
    if sink in ("nv3dsink", "nveglglessink"):
        return (
            "appsrc ! video/x-raw,format=BGR ! queue max-size-buffers=2 leaky=downstream ! "
            "videoconvert ! video/x-raw,format=BGRx ! nvvidconv ! "
            f"video/x-raw(memory:NVMM),format=NV12 ! {sink} sync=false"
        )
    if sink == "autovideosink":
        return (
            "appsrc ! video/x-raw,format=BGR ! queue max-size-buffers=2 leaky=downstream ! "
            "videoconvert ! autovideosink sync=false"
        )
    raise ValueError(f"unsupported GStreamer display sink: {sink!r}")


def _safe_release(writer):
    if writer is not None:
        try:
            writer.release()
        except Exception:
            pass


def id_color(tid):
    rng = np.random.default_rng(int(tid) * 7919)
    return tuple(int(c) for c in rng.integers(64, 256, 3))


def draw_tracks(frame, tracks, text=""):
    img = frame.copy()
    for x1, y1, x2, y2, tid in tracks:
        c = id_color(tid)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)
        cv2.putText(img, str(int(tid)), (int(x1), max(int(y1) - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2)
    if text:
        cv2.putText(img, text, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return img


class VideoSink:
    def __init__(self, path, fps, width=960):
        self.path, self.fps, self.width, self.w = str(path), fps, width, None

    def write(self, img):
        h, w = img.shape[:2]
        if self.width and w != self.width:
            img = cv2.resize(img, (self.width, int(round(h * self.width / w / 2)) * 2))
        if self.w is None:
            self.w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (img.shape[1], img.shape[0]))
        self.w.write(img)

    def close(self):
        if self.w is not None:
            self.w.release()


class TiledDisplaySink:
    """Compose N camera streams into a grid (2x2 for 4 streams) with track overlays.

    When async_display=True (default), update_tile() and present() only update the latest
    per-stream slot (non-blocking, drop-oldest) while a dedicated background thread renders
    tiles, composes the 2x2 canvas, and writes/shows frames at ~fps Hz so display never
    blocks real-time tracking.
    """

    def __init__(self, n_streams=4, tile_hw=(540, 960), fps=30.0, show_gui=False,
                 save_path=None, seq_names=None, window_name="EMO-OC-SORT Phase 11 (2x2)",
                 async_display=True, backend="auto", bitrate=8_000_000, writer_factory=None):
        if backend not in ("auto", "gst", "opencv"):
            raise ValueError(f"unsupported display backend: {backend!r} (expected 'auto', 'gst', or 'opencv')")
        self.n_streams = max(1, int(n_streams))
        self.tile_h, self.tile_w = int(tile_hw[0]), int(tile_hw[1])
        self.fps = max(1.0, float(fps))
        self.show_gui = bool(show_gui)
        self.save_path = str(save_path) if save_path is not None else None
        self.window_name = window_name
        self.async_display = bool(async_display)
        self.backend_requested = backend
        self.bitrate = int(bitrate)
        self._writer_factory = writer_factory if writer_factory is not None else cv2.VideoWriter
        self.writer_backend = None
        self.gui_backend = None
        self.gst_writer_pipeline = None
        self.gst_display_pipeline = None
        self.seq_names = (
            list(seq_names)
            if seq_names is not None and len(seq_names) == self.n_streams
            else [f"stream{i}" for i in range(self.n_streams)]
        )
        self.cols = max(1, math.ceil(math.sqrt(self.n_streams)))
        self.rows = max(1, math.ceil(self.n_streams / self.cols))
        self.canvas_h = self.rows * self.tile_h
        self.canvas_w = self.cols * self.tile_w
        self._canvas = np.zeros((self.canvas_h, self.canvas_w, 3), dtype=np.uint8)
        self._tiles = [self._make_placeholder(i) for i in range(self.n_streams)]
        self._writer = None
        self._gui_writer = None
        if self.save_path:
            self._open_file_writer(Path(self.save_path))
        if self.show_gui:
            self._open_gui_display()
        self.frames_presented = 0
        self.frames_enqueued = 0
        self.frames_display_dropped = 0
        self._bg_render_ms = []
        self._closed = False
        self._lock = threading.Lock()
        self._pending = [None] * self.n_streams
        self._dirty = False
        self._stop = False
        self._wakeup = threading.Event()
        self._stop_event = threading.Event()
        self._thread = None
        if self.async_display:
            self._thread = threading.Thread(
                target=self._worker_loop, name="emo-display", daemon=True
            )
            self._thread.start()

    def _open_file_writer(self, out_p):
        out_p.parent.mkdir(parents=True, exist_ok=True)
        size = (self.canvas_w, self.canvas_h)
        if self.backend_requested in ("auto", "gst"):
            for use_nvenc, tag in ((True, "gst_nvenc"), (False, "gst_x264")):
                pipe = build_gst_writer_pipeline(
                    out_p, self.fps, self.canvas_w, self.canvas_h,
                    bitrate=self.bitrate, use_nvenc=use_nvenc,
                )
                writer = None
                try:
                    writer = self._writer_factory(pipe, cv2.CAP_GSTREAMER, 0, self.fps, size, True)
                except Exception:
                    writer = None
                if writer is not None and writer.isOpened():
                    self._writer = writer
                    self.writer_backend = tag
                    self.gst_writer_pipeline = pipe
                    return
                _safe_release(writer)
            if self.backend_requested == "gst":
                raise RuntimeError(
                    f"Failed to open GStreamer VideoWriter (nvenc and x264) for {out_p}"
                )
        self._writer = self._writer_factory(
            str(out_p),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.fps,
            size,
        )
        self.writer_backend = "opencv_mp4v"
        self.gst_writer_pipeline = None

    def _open_gui_display(self):
        size = (self.canvas_w, self.canvas_h)
        if self.backend_requested in ("auto", "gst") and os.environ.get("DISPLAY"):
            for sink_name in ("nv3dsink", "nveglglessink", "autovideosink"):
                pipe = build_gst_display_pipeline(
                    self.fps, self.canvas_w, self.canvas_h, sink=sink_name
                )
                gw = None
                try:
                    gw = self._writer_factory(pipe, cv2.CAP_GSTREAMER, 0, self.fps, size, True)
                except Exception:
                    gw = None
                if gw is not None and gw.isOpened():
                    self._gui_writer = gw
                    self.gui_backend = f"gst_{sink_name}"
                    self.gst_display_pipeline = pipe
                    return
                _safe_release(gw)
        if self.backend_requested == "gst":
            raise RuntimeError(
                "Failed to open GStreamer display sink (nv3dsink/nveglglessink/autovideosink) "
                "or DISPLAY environment variable is unset"
            )
        self.gui_backend = "opencv_highgui"

    def _make_placeholder(self, sid):
        tile = np.zeros((self.tile_h, self.tile_w, 3), dtype=np.uint8)
        label = f"Cam {sid} ({self.seq_names[sid]}): waiting offset..."
        cv2.putText(tile, label, (24, self.tile_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)
        return tile

    def _render_tile(self, sid, frame, tracks, fid=None, skipped=False, orig_hw=None):
        fh, fw = frame.shape[:2]
        if orig_hw is not None:
            oh, ow = int(orig_hw[0]), int(orig_hw[1])
        else:
            oh, ow = fh, fw
        if fh != self.tile_h or fw != self.tile_w:
            tile = cv2.resize(frame, (self.tile_w, self.tile_h), interpolation=cv2.INTER_LINEAR)
            self._tiles[sid] = tile
        else:
            tile = self._tiles[sid]
            np.copyto(tile, frame)
        sx = self.tile_w / float(max(ow, 1))
        sy = self.tile_h / float(max(oh, 1))
        for x1, y1, x2, y2, tid in tracks:
            c = id_color(tid)
            px1 = int(round(x1 * sx))
            py1 = int(round(y1 * sy))
            px2 = int(round(x2 * sx))
            py2 = int(round(y2 * sy))
            cv2.rectangle(tile, (px1, py1), (px2, py2), c, 2)
            cv2.putText(tile, str(int(tid)), (px1, max(py1 - 4, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)
        mode_tag = "SKIP" if skipped else "DET"
        fid_str = f"f{int(fid)}" if fid is not None else ""
        header = f"Cam {sid} ({self.seq_names[sid]}) | {fid_str} | {mode_tag}"
        cv2.rectangle(tile, (0, 0), (min(self.tile_w, 460), 30), (0, 0, 0), -1)
        color = (0, 220, 255) if skipped else (80, 255, 120)
        cv2.putText(tile, header, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    def _compose_and_output(self):
        for i in range(self.n_streams):
            r = i // self.cols
            c = i % self.cols
            y0, y1 = r * self.tile_h, (r + 1) * self.tile_h
            x0, x1 = c * self.tile_w, (c + 1) * self.tile_w
            self._canvas[y0:y1, x0:x1] = self._tiles[i]
        if self._writer is not None:
            self._writer.write(self._canvas)
        if self.show_gui:
            if self._gui_writer is not None:
                self._gui_writer.write(self._canvas)
            else:
                cv2.imshow(self.window_name, self._canvas)
                cv2.waitKey(1)
        self.frames_presented += 1
        return self._canvas

    def _drain_and_render(self):
        with self._lock:
            if not self._dirty:
                return False
            batch = self._pending
            self._pending = [None] * self.n_streams
            self._dirty = False
        t0 = time.perf_counter()
        for sid, item in enumerate(batch):
            if item is not None:
                frame, tracks, fid, skipped, orig_hw = item
                self._render_tile(sid, frame, tracks, fid=fid, skipped=skipped, orig_hw=orig_hw)
        self._compose_and_output()
        self._bg_render_ms.append(1e3 * (time.perf_counter() - t0))
        return True

    def _worker_loop(self):
        period = 1.0 / self.fps
        while True:
            self._wakeup.wait(timeout=period)
            self._wakeup.clear()
            t_start = time.perf_counter()
            rendered = self._drain_and_render()
            if self._stop:
                break
            if rendered:
                rem = period - (time.perf_counter() - t_start)
                if rem > 0.001:
                    self._stop_event.wait(timeout=rem)

    def update_tile(self, sid, frame, tracks, fid=None, skipped=False, orig_hw=None):
        if frame is None or sid < 0 or sid >= self.n_streams or self._closed:
            return
        if not self.async_display:
            self._render_tile(sid, frame, tracks, fid=fid, skipped=skipped, orig_hw=orig_hw)
            return
        # Store lightweight copy of tracks + reference to frame (non-blocking, drop-oldest).
        tracks_copy = [tuple(t) for t in tracks] if tracks is not None else []
        with self._lock:
            if self._pending[sid] is not None:
                self.frames_display_dropped += 1
            self._pending[sid] = (frame, tracks_copy, fid, skipped, orig_hw)
            self._dirty = True
            self.frames_enqueued += 1

    def present(self):
        if self._closed:
            return self._canvas
        if not self.async_display:
            return self._compose_and_output()
        self._wakeup.set()
        return self._canvas

    def stats(self):
        return {
            "async_display": self.async_display,
            "frames_enqueued": int(self.frames_enqueued),
            "frames_presented": int(self.frames_presented),
            "frames_display_dropped": int(self.frames_display_dropped),
            "bg_render_ms_mean": round(float(np.mean(self._bg_render_ms)), 2) if self._bg_render_ms else 0.0,
            "bg_render_ms_p95": round(float(np.percentile(self._bg_render_ms, 95)), 2) if self._bg_render_ms else 0.0,
            "backend_requested": self.backend_requested,
            "writer_backend": self.writer_backend,
            "gui_backend": self.gui_backend,
            "tile_hw": [self.tile_h, self.tile_w],
            "canvas_hw": [self.canvas_h, self.canvas_w],
            "gst_writer_pipeline": self.gst_writer_pipeline,
        }

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._thread is not None:
            self._stop = True
            self._stop_event.set()
            self._wakeup.set()
            self._thread.join(timeout=5.0)
            self._thread = None
            # Flush any final pending update so short runs always write >= 1 valid tiled frame.
            self._drain_and_render()
        if self._writer is not None:
            _safe_release(self._writer)
            self._writer = None
        if self._gui_writer is not None:
            _safe_release(self._gui_writer)
            self._gui_writer = None
        if self.show_gui and self.gui_backend == "opencv_highgui":
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
