"""Đo chi tiết từng bước tiền xử lý, inference, hậu xử lý của YoloV5Detector theo batch 1..5
và so sánh đường CPU cũ với đường GPU (--gpu_preprocess 1, --gpu_postprocess 1).

Ví dụ chạy trên Jetson Orin AGX (MAXN, TensorRT 10.3):
    EMO_WEIGHTS=~/emo/engines python tools/detect_breakdown.py --mode both --batches 1 2 3 4 5
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from emo_ocsort import paths  # noqa: E402
from emo_ocsort.detector import YoloV5Detector  # noqa: E402
from emo_ocsort.video import VideoReader  # noqa: E402


CPU_STAGES = (
    "letterbox_cv2",
    "stack_channel_transpose",
    "upload_uint8",
    "half_and_normalize",
    "infer",
    "nms",
    "scale_boxes",
    "cpu_numpy",
)

GPU_STAGES = (
    "upload_uint8",
    "gpu_resize_pad_norm",
    "infer",
    "gpu_batched_nms",
    "gpu_scale_boxes",
    "cpu_numpy",
)


def synchronized_ms(detector, operation):
    """Chạy một bước và trả về (kết quả, thời gian wall đã sync CUDA theo ms)."""
    detector._sync()
    start = time.perf_counter()
    result = operation()
    detector._sync()
    return result, (time.perf_counter() - start) * 1e3


def _run_forward_batches(detector, x, batch_size):
    engine_batches = detector._engine_batch_sizes(batch_size)
    predictions = []
    offset = 0
    for bs in engine_batches:
        predictions.append(detector._forward(x[offset:offset + bs]))
        offset += bs
    return predictions, engine_batches


def measure_cpu_batch(detector, batch_frames):
    """Đo từng bước trên đường CPU cũ cho một batch ảnh BGR uint8."""
    stages = {}
    lb, stages["letterbox_cv2"] = synchronized_ms(
        detector,
        lambda: [detector._letterbox(f, detector.input_hw, stride=detector.stride, auto=False)[0]
                 for f in batch_frames],
    )
    host_t, stages["stack_channel_transpose"] = synchronized_ms(
        detector,
        lambda: torch.from_numpy(np.ascontiguousarray(np.stack(lb)[..., ::-1].transpose(0, 3, 1, 2))),
    )
    x_u8, stages["upload_uint8"] = synchronized_ms(
        detector, lambda: host_t.to(detector.device),
    )
    x, stages["half_and_normalize"] = synchronized_ms(
        detector, lambda: (x_u8.half() if detector.fp16 else x_u8.float()) / 255.0,
    )
    (predictions, engine_batches), stages["infer"] = synchronized_ms(
        detector, lambda: _run_forward_batches(detector, x, len(batch_frames)),
    )

    def run_nms():
        all_dets = []
        for pred in predictions:
            all_dets.append(detector._nms(
                pred, detector.conf_thres, detector.iou_thres,
                classes=detector.classes, agnostic=detector.agnostic_nms,
                max_det=detector.max_det,
            ))
        return all_dets

    dets_per_eb, stages["nms"] = synchronized_ms(detector, run_nms)

    def run_scale():
        scaled = []
        offset = 0
        for dets, bs in zip(dets_per_eb, engine_batches):
            sub_frames = batch_frames[offset:offset + bs]
            for d, f in zip(dets, sub_frames):
                if len(d):
                    d[:, :4] = detector._scale_boxes(detector.input_hw, d[:, :4], f.shape)
                scaled.append(d)
            offset += bs
        return scaled

    scaled_dets, stages["scale_boxes"] = synchronized_ms(detector, run_scale)
    cpu_dets, stages["cpu_numpy"] = synchronized_ms(
        detector, lambda: [d.float().cpu().numpy() for d in scaled_dets],
    )
    stages["pre_total"] = (
        stages["letterbox_cv2"] + stages["stack_channel_transpose"]
        + stages["upload_uint8"] + stages["half_and_normalize"]
    )
    stages["post_total"] = stages["nms"] + stages["scale_boxes"] + stages["cpu_numpy"]
    stages["total"] = stages["pre_total"] + stages["infer"] + stages["post_total"]
    return stages, cpu_dets


def measure_gpu_batch(detector, batch_frames):
    """Đo từng bước trên đường GPU mới cho một batch ảnh BGR uint8."""
    import torchvision.ops

    stages = {}
    b = len(batch_frames)
    dtype = torch.float16 if detector.fp16 else torch.float32
    h_out, w_out = detector.input_hw

    def upload_u8():
        shapes = {f.shape[:2] for f in batch_frames}
        if len(shapes) == 1:
            h0, w0 = next(iter(shapes))
            if b == 1:
                return torch.from_numpy(np.ascontiguousarray(batch_frames[0])).to(detector.device).unsqueeze(0)
            buf = torch.empty((b, h0, w0, 3), dtype=torch.uint8, device=detector.device)
            for i, f in enumerate(batch_frames):
                buf[i].copy_(torch.from_numpy(np.ascontiguousarray(f)))
            return buf
        return [torch.from_numpy(np.ascontiguousarray(f)).to(detector.device) for f in batch_frames]

    uploaded, stages["upload_uint8"] = synchronized_ms(detector, upload_u8)

    def gpu_pre():
        out = torch.full((b, 3, h_out, w_out), 114.0 / 255.0, device=detector.device, dtype=dtype)
        if isinstance(uploaded, torch.Tensor):
            h0, w0 = uploaded.shape[1], uploaded.shape[2]
            new_w, new_h, top, _, left, _ = detector._letterbox_params((h0, w0))
            t = uploaded.flip(-1).permute(0, 3, 1, 2).to(dtype=dtype)
            if (h0, w0) != (new_h, new_w):
                t = F.interpolate(t, size=(new_h, new_w), mode="bilinear", align_corners=False)
            t.mul_(1.0 / 255.0)
            out[:, :, top:top + new_h, left:left + new_w].copy_(t)
            return out
        for i, (t_u8, f) in enumerate(zip(uploaded, batch_frames)):
            h0, w0 = f.shape[:2]
            new_w, new_h, top, _, left, _ = detector._letterbox_params((h0, w0))
            t = t_u8.flip(-1).permute(2, 0, 1).unsqueeze(0).to(dtype=dtype)
            if (h0, w0) != (new_h, new_w):
                t = F.interpolate(t, size=(new_h, new_w), mode="bilinear", align_corners=False)
            t.mul_(1.0 / 255.0)
            out[i:i + 1, :, top:top + new_h, left:left + new_w].copy_(t)
        return out

    x, stages["gpu_resize_pad_norm"] = synchronized_ms(detector, gpu_pre)
    (predictions, _), stages["infer"] = synchronized_ms(
        detector, lambda: _run_forward_batches(detector, x, b),
    )

    def gpu_nms():
        pred = predictions[0] if len(predictions) == 1 else torch.cat(predictions, dim=0)
        mask = pred[..., 4] > detector.conf_thres
        batch_idx, anchor_idx = mask.nonzero(as_tuple=True)
        if batch_idx.numel() == 0:
            return None
        cand = pred[batch_idx, anchor_idx]
        cls_conf, cls_id = cand[:, 5:].max(dim=1)
        scores = cand[:, 4] * cls_conf
        keep = scores > detector.conf_thres
        if detector._classes_tensor is not None:
            cls_tensor = detector._classes_tensor.to(device=cls_id.device)
            keep = keep & (cls_id.unsqueeze(1) == cls_tensor.unsqueeze(0)).any(dim=1)
        if not keep.any():
            return None
        cand, scores, cls_id, batch_idx = cand[keep], scores[keep], cls_id[keep], batch_idx[keep]
        if batch_idx.numel() > 30000 * b:
            order = scores.argsort(descending=True)[:30000 * b]
            cand, scores, cls_id, batch_idx = cand[order], scores[order], cls_id[order], batch_idx[order]
        cx, cy, w, h = cand[:, 0], cand[:, 1], cand[:, 2], cand[:, 3]
        hw, hh = w * 0.5, h * 0.5
        boxes = torch.stack((cx - hw, cy - hh, cx + hw, cy + hh), dim=1).float()
        scores = scores.float()
        nms_idxs = batch_idx if detector.agnostic_nms else batch_idx * (pred.shape[-1] - 5) + cls_id
        keep_nms = torchvision.ops.batched_nms(boxes, scores, nms_idxs, detector.iou_thres)
        return boxes[keep_nms], scores[keep_nms], cls_id[keep_nms], batch_idx[keep_nms]

    nms_res, stages["gpu_batched_nms"] = synchronized_ms(detector, gpu_nms)

    def gpu_rescale():
        if nms_res is None:
            return None
        boxes, scores, cls_id, batch_idx = nms_res
        h0, w0 = batch_frames[0].shape[:2]
        h_in, w_in = detector.input_hw
        gain = min(h_in / h0, w_in / w0)
        pad_x = (w_in - w0 * gain) * 0.5
        pad_y = (h_in - h0 * gain) * 0.5
        boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - pad_x) / gain).clamp_(0.0, float(w0))
        boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - pad_y) / gain).clamp_(0.0, float(h0))
        return torch.cat((boxes, scores.unsqueeze(1), cls_id.float().unsqueeze(1)), dim=1), batch_idx

    scaled_res, stages["gpu_scale_boxes"] = synchronized_ms(detector, gpu_rescale)

    def to_cpu():
        if scaled_res is None:
            return [np.empty((0, 6), dtype=np.float32) for _ in range(b)]
        det_all, batch_idx = scaled_res
        if b == 1:
            return [det_all[:detector.max_det].cpu().numpy()]
        det_cpu = det_all.cpu().numpy()
        b_cpu = batch_idx.cpu().numpy()
        return [det_cpu[b_cpu == i][:detector.max_det] for i in range(b)]

    cpu_dets, stages["cpu_numpy"] = synchronized_ms(detector, to_cpu)
    stages["pre_total"] = stages["upload_uint8"] + stages["gpu_resize_pad_norm"]
    stages["post_total"] = stages["gpu_batched_nms"] + stages["gpu_scale_boxes"] + stages["cpu_numpy"]
    stages["total"] = stages["pre_total"] + stages["infer"] + stages["post_total"]
    return stages, cpu_dets


def summarize(samples):
    values = np.asarray(samples, dtype=np.float64)
    return {
        "mean_ms": round(float(values.mean()), 4),
        "p50_ms": round(float(np.percentile(values, 50)), 4),
        "p95_ms": round(float(np.percentile(values, 95)), 4),
    }


def _box_iou_matrix(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def compare_accuracy(detector_cpu, detector_gpu, frames):
    """So sánh kết quả detection (số box, IoU, score) giữa CPU và GPU pre/post trên cùng frames."""
    ious = []
    score_diffs = []
    cpu_counts = []
    gpu_counts = []
    exact_count = 0
    for f in frames:
        d_cpu = detector_cpu([f])[0]
        d_gpu = detector_gpu([f])[0]
        cpu_counts.append(len(d_cpu))
        gpu_counts.append(len(d_gpu))
        if len(d_cpu) == len(d_gpu):
            exact_count += 1
        if len(d_cpu) == 0 or len(d_gpu) == 0:
            continue
        iou_mat = _box_iou_matrix(d_cpu[:, :4], d_gpu[:, :4])
        same_cls = d_cpu[:, 5:6] == d_gpu[None, :, 5]
        iou_mat = np.where(same_cls, iou_mat, -1.0)
        used_g = set()
        for i in range(len(d_cpu)):
            order = np.argsort(-iou_mat[i])
            for j in order:
                if j in used_g or iou_mat[i, j] < 0:
                    continue
                if iou_mat[i, j] >= 0.5:
                    used_g.add(int(j))
                    ious.append(float(iou_mat[i, j]))
                    score_diffs.append(float(abs(d_cpu[i, 4] - d_gpu[j, 4])))
                break
    iou_arr = np.asarray(ious, dtype=np.float64) if ious else np.zeros(1)
    score_arr = np.asarray(score_diffs, dtype=np.float64) if score_diffs else np.zeros(1)
    return {
        "frames": len(frames),
        "cpu_det_mean": round(float(np.mean(cpu_counts)), 3),
        "gpu_det_mean": round(float(np.mean(gpu_counts)), 3),
        "exact_count_match_rate": round(float(exact_count / max(1, len(frames))), 4),
        "matched_boxes": len(ious),
        "iou_mean": round(float(iou_arr.mean()), 5),
        "iou_p05": round(float(np.percentile(iou_arr, 5)), 5),
        "iou_min": round(float(iou_arr.min()), 5),
        "frac_iou_ge_095": round(float((iou_arr >= 0.95).mean()), 4),
        "frac_iou_ge_099": round(float((iou_arr >= 0.99).mean()), 4),
        "score_abs_diff_mean": round(float(score_arr.mean()), 6),
        "score_abs_diff_max": round(float(score_arr.max()), 6),
    }


def benchmark_mode(detector, frames, batches, warmup, mode):
    stage_names = list(CPU_STAGES if mode == "cpu" else GPU_STAGES) + ["pre_total", "post_total", "total"]
    measure_fn = measure_cpu_batch if mode == "cpu" else measure_gpu_batch
    results = {}
    for b in batches:
        batch_dummy = [frames[j % len(frames)] for j in range(b)]
        for _ in range(warmup):
            detector(batch_dummy)
        detector._sync()

        samples = {s: [] for s in stage_names}
        e2e_pre, e2e_infer, e2e_post, e2e_total = [], [], [], []
        for idx in range(len(frames)):
            batch_frames = [frames[(idx + j) % len(frames)] for j in range(b)]
            measured, _ = measure_fn(detector, batch_frames)
            for s in stage_names:
                samples[s].append(measured[s])

            detector._sync()
            t0 = time.perf_counter()
            detector(batch_frames)
            detector._sync()
            t1 = time.perf_counter()
            e2e_pre.append(detector.last_timing["pre_ms"])
            e2e_infer.append(detector.last_timing["infer_ms"])
            e2e_post.append(detector.last_timing["post_ms"])
            e2e_total.append((t1 - t0) * 1e3)

        total_mean = float(np.mean(e2e_total))
        results[str(b)] = {
            "batch": b,
            "fps": round(1000.0 * b / total_mean, 2) if total_mean > 0 else 0.0,
            "stages": {s: summarize(samples[s]) for s in stage_names},
            "end_to_end": {
                "pre": summarize(e2e_pre),
                "infer": summarize(e2e_infer),
                "post": summarize(e2e_post),
                "total": summarize(e2e_total),
            },
        }
    return results


def print_mode_table(mode_name, mode_results, stage_list):
    print(f"\n=== Breakdown [{mode_name.upper()}] (mean ms / p95 ms) ===")
    for b_key, data in mode_results.items():
        print(f"\n-- Batch {b_key} (e2e total: {data['end_to_end']['total']['mean_ms']:.2f} ms, "
              f"FPS: {data['fps']:.1f}) --")
        print(f"{'stage':<26} {'mean_ms':>10} {'p50_ms':>10} {'p95_ms':>10}")
        for s in list(stage_list) + ["pre_total", "post_total", "total"]:
            st = data["stages"][s]
            print(f"{s:<26} {st['mean_ms']:>10.3f} {st['p50_ms']:>10.3f} {st['p95_ms']:>10.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["cpu", "gpu", "both"], default="both")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--video", default="VNTraffic", help="tên sequence hoặc đường dẫn video")
    ap.add_argument("--weights", default=None, help="override EMO_WEIGHTS")
    ap.add_argument("--imgsz", type=int, nargs=2, default=[384, 640], help="detector input H W (multiple of 32)")
    ap.add_argument("--compare_accuracy", type=int, default=1, help="so box CPU vs GPU khi --mode both")
    ap.add_argument("--output", type=Path,
                    default=paths.output_root() / "phase6" / "detect_breakdown.json")
    args = ap.parse_args()

    video_p = Path(args.video) if Path(args.video).exists() else paths.video_path(args.video)
    frames = [frame for _, frame, _ in VideoReader(video_p, max_frames=args.frames)]
    if len(frames) < args.frames:
        raise RuntimeError(f"{video_p} chỉ có {len(frames)} frame, cần {args.frames}")

    report = {
        "source": str(video_p),
        "input_hw": list(args.imgsz),
        "batches": args.batches,
        "warmup_frames": args.warmup,
        "measured_frames": len(frames),
        "modes": {},
    }

    det_cpu = None
    det_gpu = None
    if args.mode in ("cpu", "both"):
        det_cpu = YoloV5Detector(weights=args.weights, input_hw=tuple(args.imgsz),
                                 gpu_preprocess=False, gpu_postprocess=False)
        report["weights"] = str(det_cpu.weights)
        report["backend"] = det_cpu.backend
        report["device"] = str(det_cpu.device)
        report["fp16"] = det_cpu.fp16
        report["modes"]["cpu"] = benchmark_mode(det_cpu, frames, args.batches, args.warmup, "cpu")
        print_mode_table("cpu", report["modes"]["cpu"], CPU_STAGES)

    if args.mode in ("gpu", "both"):
        det_gpu = YoloV5Detector(weights=args.weights, input_hw=tuple(args.imgsz),
                                 gpu_preprocess=True, gpu_postprocess=True)
        report.setdefault("weights", str(det_gpu.weights))
        report.setdefault("backend", det_gpu.backend)
        report.setdefault("device", str(det_gpu.device))
        report.setdefault("fp16", det_gpu.fp16)
        report["modes"]["gpu"] = benchmark_mode(det_gpu, frames, args.batches, args.warmup, "gpu")
        print_mode_table("gpu", report["modes"]["gpu"], GPU_STAGES)

    if args.mode == "both":
        print("\n=== So sánh CPU vs GPU (end-to-end ms & FPS) ===")
        print(f"{'batch':>5} {'cpu_pre':>9} {'gpu_pre':>9} {'pre_drop':>9} "
              f"{'cpu_post':>9} {'gpu_post':>9} {'post_drop':>9} "
              f"{'cpu_tot':>9} {'gpu_tot':>9} {'cpu_fps':>9} {'gpu_fps':>9}")
        for b in args.batches:
            c = report["modes"]["cpu"][str(b)]["end_to_end"]
            g = report["modes"]["gpu"][str(b)]["end_to_end"]
            c_fps = report["modes"]["cpu"][str(b)]["fps"]
            g_fps = report["modes"]["gpu"][str(b)]["fps"]
            pre_drop = 100.0 * (1.0 - g["pre"]["mean_ms"] / max(1e-6, c["pre"]["mean_ms"]))
            post_drop = 100.0 * (1.0 - g["post"]["mean_ms"] / max(1e-6, c["post"]["mean_ms"]))
            print(f"{b:>5} {c['pre']['mean_ms']:>9.3f} {g['pre']['mean_ms']:>9.3f} {pre_drop:>8.1f}% "
                  f"{c['post']['mean_ms']:>9.3f} {g['post']['mean_ms']:>9.3f} {post_drop:>8.1f}% "
                  f"{c['total']['mean_ms']:>9.3f} {g['total']['mean_ms']:>9.3f} {c_fps:>9.1f} {g_fps:>9.1f}")
        if args.compare_accuracy and det_cpu is not None and det_gpu is not None:
            acc = compare_accuracy(det_cpu, det_gpu, frames)
            report["accuracy_comparison"] = acc
            print("\n=== Kiểm tra độ chính xác CPU vs GPU ===")
            print(json.dumps(acc, indent=2))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nJSON report: {args.output}")


if __name__ == "__main__":
    main()
