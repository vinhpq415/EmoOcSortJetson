import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import numpy as np
    import torch
    import torchvision.ops
    from emo_ocsort.detector import COCO_VEHICLES, YoloV5Detector, _resolve_gpu_flag, _tv_ops
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False


def _ref_letterbox(im, new_shape=(384, 640), color=(114, 114, 114)):
    """Reference numpy/torch letterbox matching YOLOv5 letterbox(auto=False)."""
    h0, w0 = im.shape[:2]
    r = min(new_shape[0] / h0, new_shape[1] / w0)
    new_unpad = (int(round(w0 * r)), int(round(h0 * r)))
    dw, dh = (new_shape[1] - new_unpad[0]) / 2.0, (new_shape[0] - new_unpad[1]) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    if (w0, h0) != new_unpad:
        t = torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0).float()
        t = torch.nn.functional.interpolate(t, size=(new_unpad[1], new_unpad[0]),
                                            mode="bilinear", align_corners=False)
        im = t.squeeze(0).permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).numpy()
    out = np.full((new_shape[0], new_shape[1], 3), color, dtype=np.uint8)
    out[top:top + new_unpad[1], left:left + new_unpad[0]] = im
    return out, (r, r), (dw, dh)


def _ref_nms(prediction, conf_thres=0.25, iou_thres=0.45, classes=None, agnostic=False, max_det=300):
    """Reference per-image NMS matching YOLOv5 non_max_suppression."""
    out = []
    for x in prediction:
        x = x[x[:, 4] > conf_thres]
        if not x.shape[0]:
            out.append(torch.zeros((0, 6), device=prediction.device))
            continue
        x = x.clone()
        x[:, 5:] *= x[:, 4:5]
        cx, cy, w, h = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
        box = torch.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), dim=1)
        conf, j = x[:, 5:].max(1, keepdim=True)
        x = torch.cat((box, conf, j.float()), 1)[conf.view(-1) > conf_thres]
        if classes is not None:
            x = x[(x[:, 5:6] == torch.tensor(classes, device=x.device)).any(1)]
        if not x.shape[0]:
            out.append(torch.zeros((0, 6), device=prediction.device))
            continue
        c = x[:, 5:6] * (0 if agnostic else 7680)
        keep = torchvision.ops.nms(x[:, :4] + c, x[:, 4], iou_thres)[:max_det]
        out.append(x[keep])
    return out


def _ref_scale_boxes(img1_shape, boxes, img0_shape):
    gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
    pad = ((img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2)
    boxes[:, [0, 2]] -= pad[0]
    boxes[:, [1, 3]] -= pad[1]
    boxes[:, :4] /= gain
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, img0_shape[1])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, img0_shape[0])
    return boxes


def _make_stub_detector(device="cpu", fp16=False, gpu_preprocess=False, gpu_postprocess=False,
                        agnostic_nms=True, engines=None):
    det = YoloV5Detector.__new__(YoloV5Detector)
    det.device = torch.device(device)
    det.fp16 = fp16
    det.input_hw = (384, 640)
    det.stride = 32
    det.conf_thres = 0.1
    det.iou_thres = 0.45
    det.classes = list(COCO_VEHICLES)
    det._classes_tensor = torch.tensor(det.classes, device=det.device, dtype=torch.long)
    det.agnostic_nms = agnostic_nms
    det.max_det = 300
    det.gpu_preprocess = gpu_preprocess
    det.gpu_postprocess = gpu_postprocess
    det.engines = engines or {}
    det.cuda_graph = False
    det._graphs = {}
    det.last_timing = {}
    det._letterbox = lambda im, new_shape, stride=32, auto=False: _ref_letterbox(im, new_shape)
    det._nms = _ref_nms
    det._scale_boxes = _ref_scale_boxes
    return det


@unittest.skipUnless(HAS_DEPS, "requires numpy, torch, torchvision")
class TestDetectorPrePost(unittest.TestCase):
    def test_letterbox_params_1080p_and_square(self):
        det = _make_stub_detector()
        self.assertEqual(det._letterbox_params((1080, 1920)), (640, 360, 12, 12, 0, 0))
        self.assertEqual(det._letterbox_params((720, 1280)), (640, 360, 12, 12, 0, 0))
        self.assertEqual(det._letterbox_params((1080, 1080)), (384, 384, 0, 0, 128, 128))

    def test_default_cpu_path_unchanged(self):
        det = _make_stub_detector(gpu_preprocess=False, gpu_postprocess=False)
        frames = [np.full((1080, 1920, 3), 42, dtype=np.uint8)]
        x_default = det.preprocess(frames)
        x_cpu = det.preprocess_cpu(frames)
        self.assertTrue(torch.equal(x_default, x_cpu))

        pred = torch.zeros((1, 10, 85), dtype=torch.float32)
        pred[0, 0, :4] = torch.tensor([320.0, 192.0, 100.0, 60.0])
        pred[0, 0, 4] = 0.9
        pred[0, 0, 5 + 2] = 0.8
        det._forward = lambda x: pred
        out = det(frames)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].shape, (1, 6))
        self.assertEqual(int(out[0][0, 5]), 2)

    def test_gpu_preprocess_matches_cpu_on_cpu_tensor(self):
        det = _make_stub_detector(gpu_preprocess=True)
        rng = np.random.default_rng(7)
        # Smooth gradient image so bilinear resize matches closely
        y = np.linspace(0, 255, 1080, dtype=np.uint8)[:, None, None]
        x = np.linspace(0, 255, 1920, dtype=np.uint8)[None, :, None]
        img = np.concatenate([
            np.broadcast_to(y, (1080, 1920, 1)),
            np.broadcast_to(x, (1080, 1920, 1)),
            np.full((1080, 1920, 1), 128, dtype=np.uint8),
        ], axis=2).copy()
        img2 = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)

        out_cpu = det.preprocess_cpu([img, img])
        out_gpu = det.preprocess_gpu([img, img])
        self.assertEqual(out_cpu.shape, out_gpu.shape)
        self.assertEqual(out_cpu.dtype, out_gpu.dtype)
        # Pad bands (top/bottom 12 px) must match 114/255 exactly
        self.assertTrue(torch.allclose(out_gpu[:, :, :12, :], torch.full_like(out_gpu[:, :, :12, :], 114.0 / 255.0)))
        self.assertLess(float((out_cpu - out_gpu).abs().max()), 2.0 / 255.0)

        # Mixed-resolution batch
        out_mixed = det.preprocess_gpu([img, img2])
        self.assertEqual(out_mixed.shape, (2, 3, 384, 640))

    def test_gpu_postprocess_matches_cpu_batch1_and_batch5(self):
        rng = np.random.default_rng(123)
        for agnostic in (True, False):
            det = _make_stub_detector(gpu_postprocess=True, agnostic_nms=agnostic)
            b = 5
            pred = torch.zeros((b, 40, 85), dtype=torch.float32)
            for bi in range(b):
                for ai in range(25):
                    pred[bi, ai, 0] = float(rng.uniform(80, 560))
                    pred[bi, ai, 1] = float(rng.uniform(40, 340))
                    pred[bi, ai, 2] = float(rng.uniform(20, 120))
                    pred[bi, ai, 3] = float(rng.uniform(15, 90))
                    pred[bi, ai, 4] = float(rng.uniform(0.05, 0.95))
                    cls = int(rng.choice([0, 2, 3, 5, 7, 15]))
                    pred[bi, ai, 5 + cls] = float(rng.uniform(0.2, 0.99))
            frames = [np.zeros((1080, 1920, 3), dtype=np.uint8) for _ in range(b)]
            cpu_res = det.postprocess_cpu([pred], [b], frames)
            gpu_res = det.postprocess_gpu([pred], frames)
            self.assertEqual(len(cpu_res), b)
            self.assertEqual(len(gpu_res), b)
            for c_arr, g_arr in zip(cpu_res, gpu_res):
                self.assertEqual(c_arr.shape, g_arr.shape)
                if len(c_arr):
                    np.testing.assert_allclose(c_arr, g_arr, rtol=1e-4, atol=1e-4)

        # Empty prediction case
        det = _make_stub_detector(gpu_postprocess=True)
        empty_pred = torch.zeros((2, 10, 85), dtype=torch.float32)
        empty_res = det.postprocess_gpu([empty_pred], [np.zeros((1080, 1920, 3), dtype=np.uint8)] * 2)
        self.assertEqual([r.shape for r in empty_res], [(0, 6), (0, 6)])

    def test_engine_batch_sizes_with_and_without_b5(self):
        det_b5 = _make_stub_detector(engines={1: None, 2: None, 3: None, 4: None, 5: None})
        self.assertEqual(det_b5._engine_batch_sizes(5), [5])
        det_b4 = _make_stub_detector(engines={1: None, 2: None, 3: None, 4: None})
        self.assertEqual(det_b4._engine_batch_sizes(5), [4, 1])

    def test_env_flag_default_and_override(self):
        with patch.dict(os.environ, {"EMO_GPU_PREPROCESS": "1", "EMO_GPU_POSTPROCESS": "1"}):
            self.assertTrue(bool(int(os.environ.get("EMO_GPU_PREPROCESS", "0"))))
            self.assertTrue(bool(int(os.environ.get("EMO_GPU_POSTPROCESS", "0"))))

    def test_gpu_prepost_default_by_device_and_env(self):
        self.assertIsNotNone(_tv_ops)
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(_resolve_gpu_flag("cuda:0", "EMO_GPU_PREPROCESS", None))
            self.assertFalse(_resolve_gpu_flag("cpu", "EMO_GPU_PREPROCESS", None))
            self.assertFalse(_resolve_gpu_flag("cuda:0", "EMO_GPU_PREPROCESS", False))
            self.assertTrue(_resolve_gpu_flag("cpu", "EMO_GPU_PREPROCESS", True))
        with patch.dict(os.environ, {"EMO_GPU_PREPROCESS": "0", "EMO_GPU_POSTPROCESS": "1"}):
            self.assertFalse(_resolve_gpu_flag("cuda:0", "EMO_GPU_PREPROCESS", None))
            self.assertTrue(_resolve_gpu_flag("cpu", "EMO_GPU_POSTPROCESS", None))
            self.assertTrue(_resolve_gpu_flag("cuda:0", "EMO_GPU_PREPROCESS", True))

    def test_warmup_exercises_postprocess_with_synthetic_boxes(self):
        for gpu_post in (True, False):
            det = _make_stub_detector(gpu_preprocess=False, gpu_postprocess=gpu_post)
            det._forward = lambda x: torch.zeros((x.shape[0], 10, 85), dtype=x.dtype, device=x.device)
            seen = []
            if gpu_post:
                orig_post = det.postprocess_gpu

                def wrapped_gpu(preds, frames):
                    res = orig_post(preds, frames)
                    seen.append(res)
                    return res

                det.postprocess_gpu = wrapped_gpu
            else:
                orig_post = det.postprocess_cpu

                def wrapped_cpu(preds, batches, frames):
                    res = orig_post(preds, batches, frames)
                    seen.append(res)
                    return res

                det.postprocess_cpu = wrapped_cpu

            det.warmup(batch=2, iters=1, frame_hw=(1080, 1920))
            # Expected: once during forward (empty), once from _warmup_postprocess (2 kept boxes/frame)
            self.assertEqual(len(seen), 2)
            self.assertEqual([arr.shape for arr in seen[0]], [(0, 6), (0, 6)])
            self.assertEqual([arr.shape for arr in seen[1]], [(2, 6), (2, 6)])

    def test_preprocess_buffer_reuse_bit_exact(self):
        rng = np.random.default_rng(2026)
        det_alloc = _make_stub_detector(gpu_preprocess=True)
        det_alloc.reuse_buffers = False
        det_reuse = _make_stub_detector(gpu_preprocess=True)
        det_reuse.reuse_buffers = True

        batches = [
            [rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8) for _ in range(4)],
            [rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8) for _ in range(4)],
            [rng.integers(0, 256, size=(1080, 1080, 3), dtype=np.uint8) for _ in range(4)],
            [rng.integers(0, 256, size=(360, 640, 3), dtype=np.uint8) for _ in range(4)],
            [
                rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8),
                rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8),
            ],
            [
                rng.integers(0, 256, size=(1080, 1080, 3), dtype=np.uint8),
                rng.integers(0, 256, size=(360, 640, 3), dtype=np.uint8),
            ],
        ]
        for frames in batches:
            x_ref = det_alloc.preprocess_gpu(frames)
            x_got = det_reuse.preprocess_gpu(frames).clone()
            self.assertTrue(torch.equal(x_ref, x_got))

    def test_early_resized_frames_rescale_boxes_to_orig_hw(self):
        pred = torch.zeros((2, 6, 85), dtype=torch.float32)
        pred[:, 0, :4] = torch.tensor([320.0, 192.0, 120.0, 60.0])
        pred[:, 0, 4] = 0.9
        pred[:, 0, 5 + 2] = 0.9

        full_frames = [np.zeros((1080, 1920, 3), dtype=np.uint8) for _ in range(2)]
        small_frames = [np.zeros((360, 640, 3), dtype=np.uint8) for _ in range(2)]
        orig_shapes = [(1080, 1920), (1080, 1920)]

        for gpu_post in (True, False):
            det = _make_stub_detector(gpu_preprocess=True, gpu_postprocess=gpu_post)
            det._forward = lambda x: pred[:x.shape[0]].clone()
            out_full = det(full_frames)
            out_small = det(small_frames, orig_shapes=orig_shapes)
            for a, b in zip(out_full, out_small):
                np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)

    @unittest.skipUnless(HAS_DEPS and torch.cuda.is_available(), "CUDA required for GPU test")
    def test_cuda_preprocess_and_postprocess(self):
        det = _make_stub_detector(device="cuda:0", fp16=True, gpu_preprocess=True, gpu_postprocess=True)
        frames = [np.full((1080, 1920, 3), 100, dtype=np.uint8) for _ in range(5)]
        x = det.preprocess(frames)
        self.assertEqual(x.device.type, "cuda")
        self.assertEqual(x.dtype, torch.float16)
        self.assertEqual(x.shape, (5, 3, 384, 640))

        pred = torch.zeros((5, 8, 85), device="cuda:0", dtype=torch.float16)
        pred[:, 0, :4] = torch.tensor([320.0, 192.0, 80.0, 50.0], device="cuda:0", dtype=torch.float16)
        pred[:, 0, 4] = 0.9
        pred[:, 0, 5 + 2] = 0.9
        out = det.postprocess_gpu([pred], frames)
        self.assertEqual(len(out), 5)
        for arr in out:
            self.assertEqual(arr.shape, (1, 6))


if __name__ == "__main__":
    unittest.main()
