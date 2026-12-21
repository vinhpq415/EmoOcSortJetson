"""Draw tracks for visual inspection videos and multi-stream tiled display."""
import math
from pathlib import Path

import cv2
import numpy as np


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
    """Compose N camera streams into a grid (2x2 for 4 streams) with track overlays."""

    def __init__(self, n_streams=4, tile_hw=(540, 960), fps=30.0, show_gui=False,
                 save_path=None, seq_names=None, window_name="EMO-OC-SORT Phase 11 (2x2)"):
        self.n_streams = max(1, int(n_streams))
        self.tile_h, self.tile_w = int(tile_hw[0]), int(tile_hw[1])
        self.fps = float(fps)
        self.show_gui = bool(show_gui)
        self.save_path = str(save_path) if save_path is not None else None
        self.window_name = window_name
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
        if self.save_path:
            out_p = Path(self.save_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            self._writer = cv2.VideoWriter(
                str(out_p),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                (self.canvas_w, self.canvas_h),
            )
        self.frames_presented = 0
        self._closed = False

    def _make_placeholder(self, sid):
        tile = np.zeros((self.tile_h, self.tile_w, 3), dtype=np.uint8)
        label = f"Cam {sid} ({self.seq_names[sid]}): waiting offset..."
        cv2.putText(tile, label, (24, self.tile_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)
        return tile

    def update_tile(self, sid, frame, tracks, fid=None, skipped=False, orig_hw=None):
        if frame is None or sid < 0 or sid >= self.n_streams:
            return
        fh, fw = frame.shape[:2]
        if orig_hw is not None:
            oh, ow = int(orig_hw[0]), int(orig_hw[1])
        else:
            oh, ow = fh, fw
        if fh != self.tile_h or fw != self.tile_w:
            tile = cv2.resize(frame, (self.tile_w, self.tile_h), interpolation=cv2.INTER_LINEAR)
        else:
            tile = frame.copy()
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
        self._tiles[sid] = tile

    def present(self):
        for i in range(self.n_streams):
            r = i // self.cols
            c = i % self.cols
            y0, y1 = r * self.tile_h, (r + 1) * self.tile_h
            x0, x1 = c * self.tile_w, (c + 1) * self.tile_w
            self._canvas[y0:y1, x0:x1] = self._tiles[i]
        if self._writer is not None:
            self._writer.write(self._canvas)
        if self.show_gui:
            cv2.imshow(self.window_name, self._canvas)
            cv2.waitKey(1)
        self.frames_presented += 1
        return self._canvas

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self.show_gui:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
