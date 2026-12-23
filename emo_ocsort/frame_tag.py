"""Frame-index tag burned into video frames, for RTSP accuracy and loss accounting.

A small two-row black/white barcode is drawn in the top-left corner of every frame
of a pre-encoded test video (``tools/make_tagged_video.py``). After the video has
been streamed over RTSP, decoded and possibly down-scaled on the Jetson
(``--source_hw``), :func:`read_tag` recovers the original file frame index, so the
receiver knows exactly which frame it got. This gives:

* a reliable frame index for TrackEval (HOTA over RTSP),
* the number of frames lost on the network (gaps in the index),
* the publisher-side send time of each frame (for end-to-end latency).

Layout (``bits`` data bits, default 20; cell size scales with the frame width):

    row 0:  [W][B][b_{n-1}] ... [b_0]          white/black reference + index bits
    row 1:  [B][W][~b_{n-1}] ... [~b_0]        reversed references + complement bits

A frame is accepted only if both reference pairs have enough contrast and every
bit of row 1 is the complement of row 0, so a corrupted tag (packet loss,
artifacts) is rejected instead of producing a wrong index.
"""
from dataclasses import dataclass

DEFAULT_BITS = 20
REF_WIDTH_DIVISOR = 80      # cell = frame_width / 80  (1920 -> 24 px, 1200 -> 15 px)
MIN_CELL_PX = 8
MIN_CONTRAST = 60.0         # mean(white ref) - mean(black ref), on 0..255 grey


@dataclass(frozen=True)
class TagSpec:
    bits: int = DEFAULT_BITS
    cell_divisor: int = REF_WIDTH_DIVISOR
    min_cell_px: int = MIN_CELL_PX

    @property
    def cols(self):
        return self.bits + 2

    @property
    def max_index(self):
        return (1 << self.bits) - 1

    def cell_px(self, orig_width):
        return max(int(self.min_cell_px), int(round(float(orig_width) / float(self.cell_divisor))))

    def region(self, orig_width):
        """(x, y, w, h) of the tag, including a one-cell margin, in original-frame pixels."""
        c = self.cell_px(orig_width)
        return (0, 0, (self.cols + 2) * c, 4 * c)

    def to_dict(self):
        return {"bits": self.bits, "cell_divisor": self.cell_divisor, "min_cell_px": self.min_cell_px}

    @classmethod
    def from_dict(cls, d):
        d = d or {}
        return cls(bits=int(d.get("bits", DEFAULT_BITS)),
                   cell_divisor=int(d.get("cell_divisor", REF_WIDTH_DIVISOR)),
                   min_cell_px=int(d.get("min_cell_px", MIN_CELL_PX)))


def _row_values(index, bits, complement):
    data = [(index >> (bits - 1 - i)) & 1 for i in range(bits)]
    if complement:
        return [0, 1] + [1 - v for v in data]
    return [1, 0] + data


def draw_tag(frame, index, spec=None):
    """Draw the tag for ``index`` in place on a BGR/grey numpy frame and return it."""
    spec = spec or TagSpec()
    index = int(index)
    if not 0 <= index <= spec.max_index:
        raise ValueError(f"index {index} does not fit in {spec.bits} bits")
    h, w = frame.shape[:2]
    c = spec.cell_px(w)
    x0, y0 = c, c                      # one-cell margin from the frame edge
    if x0 + spec.cols * c > w or y0 + 2 * c > h:
        raise ValueError(f"frame {w}x{h} too small for a {spec.cols}-cell tag of {c} px")
    # quiet zone (mid grey) around the code keeps compression ringing off the cells
    frame[0:4 * c, 0:(spec.cols + 2) * c] = 128
    for row, comp in ((0, False), (1, True)):
        for col, v in enumerate(_row_values(index, spec.bits, comp)):
            ys, xs = y0 + row * c, x0 + col * c
            frame[ys:ys + c, xs:xs + c] = 255 if v else 0
    return frame


def _cell_means(grey, spec, orig_width, scale):
    """Mean grey value of the central half of every cell.

    ``grey`` may be a crop of the frame's top-left corner; ``scale`` is received width / orig width.
    """
    h, w = grey.shape[:2]
    c = spec.cell_px(orig_width) * scale
    x0 = y0 = c
    means = []
    for row in range(2):
        row_vals = []
        for col in range(spec.cols):
            cx = x0 + (col + 0.5) * c
            cy = y0 + (row + 0.5) * c
            r = max(1.0, c * 0.25)
            xa, xb = int(round(cx - r)), int(round(cx + r))
            ya, yb = int(round(cy - r)), int(round(cy + r))
            xa, ya = max(xa, 0), max(ya, 0)
            xb, yb = min(max(xb, xa + 1), w), min(max(yb, ya + 1), h)
            patch = grey[ya:yb, xa:xb]
            if patch.size == 0:
                return None
            row_vals.append(float(patch.mean()))
        means.append(row_vals)
    return means


def read_tag(frame, orig_width=None, spec=None):
    """Return the frame index encoded in ``frame`` or ``None`` if the tag is missing/corrupted.

    ``orig_width`` is the width of the frame as encoded in the file; pass it when the
    received frame was resized (``--source_hw``). Defaults to the frame's own width.
    """
    spec = spec or TagSpec()
    if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
        return None
    h, w = frame.shape[:2]
    ow = float(orig_width) if orig_width else float(w)
    if ow <= 0:
        return None
    scale = float(w) / ow
    c = spec.cell_px(ow) * scale
    hh = min(h, int(c * 4) + 2)
    ww = min(w, int(c * (spec.cols + 2)) + 2)
    corner = frame[:hh, :ww]
    # cheap grey: average of the channels, only over the tag area
    grey = corner.mean(axis=2) if len(frame.shape) == 3 else corner
    means = _cell_means(grey, spec, ow, scale)
    if means is None:
        return None
    top, bot = means
    white = (top[0] + bot[1]) / 2.0
    black = (top[1] + bot[0]) / 2.0
    if white - black < MIN_CONTRAST:
        return None
    thr = (white + black) / 2.0
    value = 0
    for a, b in zip(top[2:], bot[2:]):
        bit_a = a > thr
        bit_b = b > thr
        if bit_a == bit_b:          # complement check failed
            return None
        value = (value << 1) | int(bit_a)
    return value


class TagIndexer:
    """Turn decoded file indices into a monotonic stream index for ThreadedCaptureSource.

    * ``mode="relative"`` (live runs): the first decoded frame becomes index 0. Gaps
      between later indices are frames lost before the receiver (network/publisher).
    * ``mode="absolute"`` (accuracy runs): the index is the file frame index, so it
      matches the ground truth when the publisher plays the file once from frame 0.

    A loop of the publisher (``-stream_loop``) is detected when the file index jumps
    back by more than ``wrap_margin`` frames; the global index then keeps increasing
    by one period (``period`` if given, else the largest index seen + 1).
    If a tag cannot be read, the previous index + 1 is used and counted.
    """

    def __init__(self, spec=None, mode="relative", period=None, wrap_margin=30):
        if mode not in ("relative", "absolute"):
            raise ValueError("mode must be 'relative' or 'absolute'")
        self.spec = spec or TagSpec()
        self.mode = mode
        self.period = int(period) if period else None
        self.wrap_margin = int(wrap_margin)
        self._loop_base = 0
        self._prev_file_idx = None
        self._max_file_idx = -1
        self._first_global = None
        self._last_out = -1
        self.decoded = 0
        self.failures = 0
        self.loops = 0
        self.last_file_idx = None
        self.last_global_idx = None

    def assign(self, frame, orig_hw=None):
        """Return the stream index for ``frame`` (never None)."""
        orig_w = orig_hw[1] if orig_hw else None
        t = read_tag(frame, orig_width=orig_w, spec=self.spec)
        if t is None:
            self.failures += 1
            self.last_file_idx = None
            self._last_out += 1
            return self._last_out
        self.decoded += 1
        if self._prev_file_idx is not None and t + self.wrap_margin < self._prev_file_idx:
            period = self.period or (self._max_file_idx + 1)
            self._loop_base += period
            self.loops += 1
        self._prev_file_idx = t
        self._max_file_idx = max(self._max_file_idx, t)
        g = self._loop_base + t
        if self._first_global is None:
            self._first_global = g
        self.last_file_idx = t
        self.last_global_idx = g
        out = g if self.mode == "absolute" else g - self._first_global
        self._last_out = max(self._last_out, out)
        return out

    def stats(self):
        n = self.decoded + self.failures
        return {
            "frame_tag_mode": self.mode,
            "frame_tag_period": self.period,
            "frame_tag_decoded": self.decoded,
            "frame_tag_failures": self.failures,
            "frame_tag_failure_ratio": round(self.failures / n, 6) if n else None,
            "frame_tag_first_global_idx": self._first_global,
            "frame_tag_last_global_idx": self.last_global_idx,
            "frame_tag_loops": self.loops,
        }
