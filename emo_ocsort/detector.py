"""YOLOv5 (official COCO weights) detector wrapper used by every phase.

- Fixed letterbox input (default 384x640 = imgsz 640 for 16:9 video), so frames from any
  resolution can share one batch (multi-stream) and the TensorRT engine can use a fixed shape.
- Returns, per frame, an (N, 6) float32 array [x1, y1, x2, y2, score, cls] in ORIGINAL image
  pixels; score = objectness * class prob (what OC-SORT expects as the 5th column).
- Uses ultralytics/yolov5 code (DetectMultiBackend) so a .engine file can replace the .pt later.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    import torchvision.ops as _tv_ops
except ImportError:
    _tv_ops = None

from . import paths

COCO_VEHICLES = (2, 3, 5, 7)  # car, motorcycle, bus, truck


def _resolve_gpu_flag(device, env_name, explicit):
    """Default GPU pre/postprocess ON on CUDA, OFF on CPU unless overridden by env or arg."""
    if explicit is not None:
        return bool(explicit)
    default_val = "1" if torch.device(device).type == "cuda" else "0"
    return bool(int(os.environ.get(env_name, default_val)))


def _resolve_bool_flag(env_name, explicit, default=True):
    if explicit is not None:
        return bool(explicit)
    default_val = "1" if default else "0"
    return bool(int(os.environ.get(env_name, default_val)))


def _import_yolov5():
    yd = str(paths.yolov5_dir())
    if yd not in sys.path:
        sys.path.insert(0, yd)
    from models.common import DetectMultiBackend
    from utils.augmentations import letterbox
    from utils.general import non_max_suppression, scale_boxes
    return DetectMultiBackend, letterbox, non_max_suppression, scale_boxes


def auto_fp16(device):
    """FP16 only where it is fast: Tensor-Core GPUs (T4, Orin...). GTX 16xx has none and runs
    FP16 ~5x slower than FP32 (measured locally: 351 vs 73 ms/frame for yolov5x)."""
    if device.type != "cuda":
        return False
    name = torch.cuda.get_device_name(device)
    return torch.cuda.get_device_capability(device) >= (7, 0) and "GTX 16" not in name


class YoloV5Detector:
    def __init__(self, weights=None, device=None, fp16=None, input_hw=(384, 640),
                 conf_thres=0.1, iou_thres=0.45, classes=COCO_VEHICLES, agnostic_nms=True, max_det=300,
                 cuda_graph=False, gpu_preprocess=None, gpu_postprocess=None, reuse_buffers=None):
        DetectMultiBackend, self._letterbox, self._nms, self._scale_boxes = _import_yolov5()
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.fp16 = auto_fp16(self.device) if fp16 is None else bool(fp16)
        self.weights = str(weights or paths.weights())
        # TensorRT (Jetson, Phase 5): a directory of fixed-batch FP16 engines yolov5x_b<N>.engine made by
        # tools/export_engines.py (YOLOv5's exporter does not allow --half with --dynamic), or one .engine.
        self.engines = {}
        wp = Path(self.weights)
        if wp.is_dir() or wp.suffix == ".engine":
            files = sorted(wp.glob("*_b*.engine")) if wp.is_dir() else [wp]
            if not files:
                raise FileNotFoundError(f"no *_b<N>.engine files in {wp}")
            coco = str(paths.yolov5_dir() / "data" / "coco128.yaml")  # engines carry no class names
            for f in files:
                m = DetectMultiBackend(str(f), device=self.device, fp16=True, data=coco)
                self.engines[int(m.bindings["images"].shape[0])] = m
            self.model = self.engines[min(self.engines)]
            self.fp16 = bool(self.model.fp16)
            cuda_graph = False  # TensorRT runs a whole forward with one execute call already
        else:
            self.model = DetectMultiBackend(self.weights, device=self.device, fp16=self.fp16)
        self.backend = "tensorrt" if self.engines else "pytorch"
        self.names = self.model.names
        self.stride = int(self.model.stride)
        self.input_hw = tuple(input_hw)
        if any(s % self.stride for s in self.input_hw):
            raise ValueError(f"input_hw {self.input_hw} must be a multiple of stride {self.stride}")
        self.conf_thres, self.iou_thres = conf_thres, iou_thres
        self.classes = list(classes) if classes is not None else None
        self._classes_tensor = (
            torch.tensor(self.classes, device=self.device, dtype=torch.long)
            if self.classes is not None else None
        )
        self.agnostic_nms, self.max_det = agnostic_nms, max_det
        self.gpu_preprocess = _resolve_gpu_flag(self.device, "EMO_GPU_PREPROCESS", gpu_preprocess)
        self.gpu_postprocess = _resolve_gpu_flag(self.device, "EMO_GPU_POSTPROCESS", gpu_postprocess)
        self.reuse_buffers = _resolve_bool_flag("EMO_REUSE_PREPROCESS_BUFFERS", reuse_buffers, default=True)
        self._pre_out_buffers = {}
        self._pre_in_buffers = {}
        self.last_timing = {}
        # Phase 4 O7: CUDA graphs, one per batch size, captured lazily (capture_graphs / warmup)
        self.cuda_graph = bool(cuda_graph) and self.device.type == "cuda"
        self._graphs = {}  # batch -> (graph, static_in, static_out)

    def capture_graphs(self, batch_sizes):
        """Record the network forward as a CUDA graph per batch size. A replay is ONE launch instead of
        hundreds of Python-side kernel launches, so a detection thread barely needs the GIL (O7)."""
        if not self.cuda_graph:
            return
        net = self.model.model  # the YOLOv5 DetectionModel inside DetectMultiBackend
        dtype = torch.float16 if self.fp16 else torch.float32
        for b in batch_sizes:
            if b in self._graphs:
                continue
            static_in = torch.zeros((b, 3, *self.input_hw), device=self.device, dtype=dtype)
            side = torch.cuda.Stream(self.device)
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.no_grad(), torch.cuda.stream(side):
                for _ in range(3):  # warm-up on a side stream (also builds the Detect grids)
                    net(static_in)
            torch.cuda.current_stream(self.device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.no_grad(), torch.cuda.graph(graph):
                out = net(static_in)
            static_out = out[0] if isinstance(out, (list, tuple)) else out
            self._graphs[b] = (graph, static_in, static_out)
        torch.cuda.synchronize(self.device)

    def _forward(self, x):
        if self.engines:
            m = self.engines.get(x.shape[0])
            if m is None:
                raise ValueError(f"no TensorRT engine for batch {x.shape[0]} (have {sorted(self.engines)})")
            pred = m(x)
            return pred[0] if isinstance(pred, (list, tuple)) else pred
        g = self._graphs.get(x.shape[0]) if self.cuda_graph else None
        if g is None:
            pred = self.model(x)
            return pred[0] if isinstance(pred, (list, tuple)) else pred
        graph, static_in, static_out = g
        static_in.copy_(x)
        graph.replay()
        return static_out  # read by NMS before the next replay of this graph (same thread)

    def _engine_batch_sizes(self, batch_size):
        """Partition a requested batch into fixed TensorRT engine batches."""
        if not self.engines:
            return [batch_size]
        available = sorted(self.engines, reverse=True)
        sizes, remaining = [], batch_size
        while remaining:
            size = next((candidate for candidate in available if candidate <= remaining), None)
            if size is None:
                raise ValueError(f"cannot split batch {batch_size} with TensorRT engines {sorted(self.engines)}")
            sizes.append(size)
            remaining -= size
        return sizes

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _letterbox_params(self, orig_hw):
        """Compute resize and symmetric padding matching YOLOv5 letterbox(auto=False)."""
        h0, w0 = orig_hw[:2]
        h_out, w_out = self.input_hw
        gain = min(h_out / h0, w_out / w0)
        new_w, new_h = int(round(w0 * gain)), int(round(h0 * gain))
        dw, dh = (w_out - new_w) * 0.5, (h_out - new_h) * 0.5
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        return new_w, new_h, top, bottom, left, right

    def preprocess_cpu(self, frames):
        """Legacy CPU letterbox + HWC->CHW + BGR->RGB + upload + FP16/normalize."""
        batch = np.stack([self._letterbox(f, self.input_hw, stride=self.stride, auto=False)[0] for f in frames])
        x = torch.from_numpy(np.ascontiguousarray(batch[..., ::-1].transpose(0, 3, 1, 2))).to(self.device)
        x = x.half() if self.fp16 else x.float()
        return x / 255.0

    def _get_pre_out_buffer(self, key, b, h_out, w_out, pad_val, dtype, reset_pad=False):
        cache = self.__dict__.setdefault("_pre_out_buffers", {})
        buf = cache.get(key)
        if buf is None or buf.device != self.device:
            if len(cache) >= 16:
                cache.pop(next(iter(cache)))
            buf = torch.full((b, 3, h_out, w_out), pad_val, device=self.device, dtype=dtype)
            cache[key] = buf
        elif reset_pad:
            buf.fill_(pad_val)
        return buf

    def _get_pre_in_buffer(self, b, h0, w0):
        cache = self.__dict__.setdefault("_pre_in_buffers", {})
        key = (b, h0, w0)
        buf = cache.get(key)
        if buf is None or buf.device != self.device:
            if len(cache) >= 16:
                cache.pop(next(iter(cache)))
            buf = torch.empty((b, h0, w0, 3), dtype=torch.uint8, device=self.device)
            cache[key] = buf
        return buf

    def preprocess_gpu(self, frames):
        """Upload uint8 BGR frames once, then BGR->RGB, resize, pad, and normalize on GPU.
        When reuse_buffers=True, reuses pre-allocated output/staging tensors on the same worker thread."""
        dtype = torch.float16 if self.fp16 else torch.float32
        h_out, w_out = self.input_hw
        pad_val = 114.0 / 255.0
        b = len(frames)
        reuse = bool(getattr(self, "reuse_buffers", True))
        shapes = {f.shape[:2] for f in frames}
        if len(shapes) == 1:
            h0, w0 = next(iter(shapes))
            out = (
                self._get_pre_out_buffer((b, h_out, w_out, dtype, h0, w0), b, h_out, w_out, pad_val, dtype)
                if reuse
                else torch.full((b, 3, h_out, w_out), pad_val, device=self.device, dtype=dtype)
            )
            new_w, new_h, top, _, left, _ = self._letterbox_params((h0, w0))
            if b == 1:
                t = torch.from_numpy(np.ascontiguousarray(frames[0])).to(self.device).unsqueeze(0)
            else:
                t = (
                    self._get_pre_in_buffer(b, h0, w0)
                    if reuse
                    else torch.empty((b, h0, w0, 3), dtype=torch.uint8, device=self.device)
                )
                for i, f in enumerate(frames):
                    t[i].copy_(torch.from_numpy(np.ascontiguousarray(f)))
            t = t.flip(-1).permute(0, 3, 1, 2).to(dtype=dtype)
            if (h0, w0) != (new_h, new_w):
                t = F.interpolate(t, size=(new_h, new_w), mode="bilinear", align_corners=False)
            t.mul_(1.0 / 255.0)
            out[:, :, top:top + new_h, left:left + new_w].copy_(t)
            return out
        out = (
            self._get_pre_out_buffer((b, h_out, w_out, dtype, "mixed"), b, h_out, w_out, pad_val, dtype, reset_pad=True)
            if reuse
            else torch.full((b, 3, h_out, w_out), pad_val, device=self.device, dtype=dtype)
        )
        for i, f in enumerate(frames):
            h0, w0 = f.shape[:2]
            new_w, new_h, top, _, left, _ = self._letterbox_params((h0, w0))
            t = torch.from_numpy(np.ascontiguousarray(f)).to(self.device)
            t = t.flip(-1).permute(2, 0, 1).unsqueeze(0).to(dtype=dtype)
            if (h0, w0) != (new_h, new_w):
                t = F.interpolate(t, size=(new_h, new_w), mode="bilinear", align_corners=False)
            t.mul_(1.0 / 255.0)
            out[i:i + 1, :, top:top + new_h, left:left + new_w].copy_(t)
        return out

    def preprocess(self, frames):
        if self.gpu_preprocess:
            return self.preprocess_gpu(frames)
        return self.preprocess_cpu(frames)

    def postprocess_cpu(self, predictions, engine_batches, frames, orig_shapes=None):
        """Legacy per-batch YOLOv5 NMS + scale_boxes + CPU copy."""
        out = []
        offset = 0
        for pred, batch_size in zip(predictions, engine_batches):
            batch_frames = frames[offset:offset + batch_size]
            batch_orig = orig_shapes[offset:offset + batch_size] if orig_shapes is not None else None
            dets = self._nms(pred, self.conf_thres, self.iou_thres, classes=self.classes,
                             agnostic=self.agnostic_nms, max_det=self.max_det)
            for idx, (d, f) in enumerate(zip(dets, batch_frames)):
                if len(d):
                    d[:, :4] = self._scale_boxes(self.input_hw, d[:, :4], f.shape)
                    if batch_orig is not None and batch_orig[idx] is not None:
                        oh, ow = int(batch_orig[idx][0]), int(batch_orig[idx][1])
                        ch, cw = f.shape[:2]
                        if (oh, ow) != (ch, cw):
                            d[:, [0, 2]] = (d[:, [0, 2]] * (float(ow) / float(cw))).clamp(0.0, float(ow))
                            d[:, [1, 3]] = (d[:, [1, 3]] * (float(oh) / float(ch))).clamp(0.0, float(oh))
                out.append(d.float().cpu().numpy())
            offset += batch_size
        return out

    def postprocess_gpu(self, predictions, frames, orig_shapes=None):
        """Batched GPU NMS (torchvision.ops.batched_nms) + GPU box rescale + single CPU copy."""
        ops = _tv_ops
        if ops is None:
            import torchvision.ops as ops

        pred = predictions[0] if len(predictions) == 1 else torch.cat(predictions, dim=0)
        b = pred.shape[0]
        empty = [np.empty((0, 6), dtype=np.float32) for _ in range(b)]
        mask = pred[..., 4] > self.conf_thres
        batch_idx, anchor_idx = mask.nonzero(as_tuple=True)
        if batch_idx.numel() == 0:
            return empty
        cand = pred[batch_idx, anchor_idx]
        cls_conf, cls_id = cand[:, 5:].max(dim=1)
        scores = cand[:, 4] * cls_conf
        keep = scores > self.conf_thres
        if self._classes_tensor is not None:
            cls_tensor = self._classes_tensor.to(device=cls_id.device)
            keep = keep & (cls_id.unsqueeze(1) == cls_tensor.unsqueeze(0)).any(dim=1)
        if not keep.any():
            return empty
        cand = cand[keep]
        scores = scores[keep]
        cls_id = cls_id[keep]
        batch_idx = batch_idx[keep]

        if batch_idx.numel() > 30000 * b:
            order = scores.argsort(descending=True)[:30000 * b]
            cand, scores, cls_id, batch_idx = cand[order], scores[order], cls_id[order], batch_idx[order]

        cx, cy, w, h = cand[:, 0], cand[:, 1], cand[:, 2], cand[:, 3]
        hw, hh = w * 0.5, h * 0.5
        boxes = torch.stack((cx - hw, cy - hh, cx + hw, cy + hh), dim=1).float()
        scores = scores.float()
        if self.agnostic_nms:
            nms_idxs = batch_idx
        else:
            num_classes = pred.shape[-1] - 5
            nms_idxs = batch_idx * num_classes + cls_id
        keep_nms = ops.batched_nms(boxes, scores, nms_idxs, self.iou_thres)
        boxes = boxes[keep_nms]
        scores = scores[keep_nms]
        cls_id = cls_id[keep_nms]
        batch_idx = batch_idx[keep_nms]

        shapes = {f.shape[:2] for f in frames}
        h_in, w_in = self.input_hw
        if orig_shapes is None:
            if len(shapes) == 1:
                h0, w0 = next(iter(shapes))
                gain = min(h_in / h0, w_in / w0)
                pad_x = (w_in - w0 * gain) * 0.5
                pad_y = (h_in - h0 * gain) * 0.5
                boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - pad_x) / gain).clamp_(0.0, float(w0))
                boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - pad_y) / gain).clamp_(0.0, float(h0))
            else:
                h0s = torch.tensor([f.shape[0] for f in frames], device=boxes.device, dtype=torch.float32)
                w0s = torch.tensor([f.shape[1] for f in frames], device=boxes.device, dtype=torch.float32)
                gains = torch.minimum(h_in / h0s, w_in / w0s)
                pad_xs = (w_in - w0s * gains) * 0.5
                pad_ys = (h_in - h0s * gains) * 0.5
                g = gains[batch_idx].unsqueeze(1)
                px = pad_xs[batch_idx].unsqueeze(1)
                py = pad_ys[batch_idx].unsqueeze(1)
                h_lim = h0s[batch_idx].unsqueeze(1)
                w_lim = w0s[batch_idx].unsqueeze(1)
                boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - px) / g).clamp_(min=0.0).minimum(w_lim)
                boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - py) / g).clamp_(min=0.0).minimum(h_lim)
        else:
            resolved_orig = [
                (int(o[0]), int(o[1])) if o is not None else f.shape[:2]
                for f, o in zip(frames, orig_shapes)
            ]
            orig_set = set(resolved_orig)
            if len(shapes) == 1 and len(orig_set) == 1:
                h0, w0 = next(iter(shapes))
                oh, ow = next(iter(orig_set))
                gain = min(h_in / h0, w_in / w0)
                pad_x = (w_in - w0 * gain) * 0.5
                pad_y = (h_in - h0 * gain) * 0.5
                sx = float(ow) / (float(w0) * gain)
                sy = float(oh) / (float(h0) * gain)
                boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - pad_x) * sx).clamp_(0.0, float(ow))
                boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - pad_y) * sy).clamp_(0.0, float(oh))
            else:
                h0s = torch.tensor([f.shape[0] for f in frames], device=boxes.device, dtype=torch.float32)
                w0s = torch.tensor([f.shape[1] for f in frames], device=boxes.device, dtype=torch.float32)
                ohs = torch.tensor([o[0] for o in resolved_orig], device=boxes.device, dtype=torch.float32)
                ows = torch.tensor([o[1] for o in resolved_orig], device=boxes.device, dtype=torch.float32)
                gains = torch.minimum(h_in / h0s, w_in / w0s)
                pad_xs = (w_in - w0s * gains) * 0.5
                pad_ys = (h_in - h0s * gains) * 0.5
                sx = (ows / (w0s * gains))[batch_idx].unsqueeze(1)
                sy = (ohs / (h0s * gains))[batch_idx].unsqueeze(1)
                px = pad_xs[batch_idx].unsqueeze(1)
                py = pad_ys[batch_idx].unsqueeze(1)
                h_lim = ohs[batch_idx].unsqueeze(1)
                w_lim = ows[batch_idx].unsqueeze(1)
                boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - px) * sx).clamp_(min=0.0).minimum(w_lim)
                boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - py) * sy).clamp_(min=0.0).minimum(h_lim)

        det_all = torch.cat((boxes, scores.unsqueeze(1), cls_id.float().unsqueeze(1)), dim=1)
        if b == 1:
            return [det_all[:self.max_det].cpu().numpy()]
        det_cpu = det_all.cpu().numpy()
        b_cpu = batch_idx.cpu().numpy()
        return [det_cpu[b_cpu == i][:self.max_det] for i in range(b)]

    @torch.no_grad()
    def __call__(self, frames, orig_shapes=None):
        """frames: list of BGR uint8 images (any sizes). Returns list of (N, 6) arrays."""
        if len(frames) == 0:
            return []
        t0 = time.perf_counter()
        x = self.preprocess(frames)
        self._sync()
        t1 = time.perf_counter()
        engine_batches = self._engine_batch_sizes(len(frames))
        predictions = []
        offset = 0
        for batch_size in engine_batches:
            predictions.append(self._forward(x[offset:offset + batch_size]))
            offset += batch_size
        self._sync()
        t2 = time.perf_counter()
        if self.gpu_postprocess:
            out = (
                self.postprocess_gpu(predictions, frames)
                if orig_shapes is None
                else self.postprocess_gpu(predictions, frames, orig_shapes=orig_shapes)
            )
        else:
            out = (
                self.postprocess_cpu(predictions, engine_batches, frames)
                if orig_shapes is None
                else self.postprocess_cpu(predictions, engine_batches, frames, orig_shapes=orig_shapes)
            )
        t3 = time.perf_counter()
        self.last_timing = {"pre_ms": 1e3 * (t1 - t0), "infer_ms": 1e3 * (t2 - t1),
                            "post_ms": 1e3 * (t3 - t2), "batch": len(frames),
                            "engine_batches": engine_batches}
        return out

    @torch.no_grad()
    def _warmup_postprocess(self, dummy_frames):
        """Exercise NMS and box rescaling with synthetic boxes above conf_thres (avoids zero-det skip)."""
        b = len(dummy_frames)
        if b == 0:
            return []
        num_classes = max(80, (max(self.classes) + 1) if self.classes else 80)
        dtype = torch.float16 if self.fp16 else torch.float32
        pred = torch.zeros((b, 4, 5 + num_classes), device=self.device, dtype=dtype)
        h_in, w_in = self.input_hw
        cx, cy = w_in * 0.5, h_in * 0.5
        bw, bh = max(16.0, w_in * 0.12), max(16.0, h_in * 0.12)
        cls_idx = int(self.classes[0]) if self.classes else 0
        conf = min(0.999, max(0.95, float(self.conf_thres) + 0.2))
        pred[:, 0, 0], pred[:, 0, 1], pred[:, 0, 2], pred[:, 0, 3] = cx, cy, bw, bh
        pred[:, 0, 4], pred[:, 0, 5 + cls_idx] = conf, conf
        pred[:, 1, 0], pred[:, 1, 1], pred[:, 1, 2], pred[:, 1, 3] = cx + bw * 0.1, cy + bh * 0.1, bw, bh
        pred[:, 1, 4], pred[:, 1, 5 + cls_idx] = conf * 0.95, conf * 0.95
        pred[:, 2, 0], pred[:, 2, 1], pred[:, 2, 2], pred[:, 2, 3] = w_in * 0.25, h_in * 0.25, bw, bh
        pred[:, 2, 4], pred[:, 2, 5 + cls_idx] = conf * 0.9, conf * 0.9
        if self.gpu_postprocess:
            out = self.postprocess_gpu([pred], dummy_frames)
        else:
            engine_batches = self._engine_batch_sizes(b)
            preds = list(torch.split(pred, engine_batches, dim=0))
            out = self.postprocess_cpu(preds, engine_batches, dummy_frames)
        self._sync()
        return out

    def warmup(self, batch=1, iters=3, frame_hw=None):
        self.capture_graphs([batch])
        hw = tuple(frame_hw) if frame_hw is not None else self.input_hw
        dummy = [np.zeros((*hw, 3), np.uint8)] * batch
        for _ in range(iters):
            self(dummy)
        self._warmup_postprocess(dummy)
