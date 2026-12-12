# HANDOFF — EmoOcSortJetson

## Goal
Theo dõi phương tiện đa luồng trên 1 GPU (`YOLOv5x` COCO `384×640` + `OC-SORT` + `EMO` skip) trên **Jetson Orin AGX** (TensorRT FP16 `b1..b5`), giữ `0%` rơi frame ở 4–5 luồng 30 FPS, tối ưu `HOTA` trên `VNTraffic` (30 FPS) & `AICC22-Custom` (10 FPS), và chuẩn bị triển khai nguồn thật GStreamer/RTSP ở Phase 10.

## Branch & HEAD
- Nhánh hiện tại: `work/phase10` @ `2eec2db` (chưa commit/push theo nguyên tắc Phase 10). Baseline bất biến: `main` @ `2eec2db` (**tag `phase9` @ `28c3827`**).

## State
- **Phase 1–9 (DONE — Baseline trên Orin AGX):** `FINAL SMOKE PASSED` (`sample_outputs/phase9_orin_smoke`): `RT4_VNTraffic` (`drop 0%`, `first_lat 27.92 ms`, `p95 33.3 ms`, `115.1 FPS`, `HOTA 70.94`, `MOTA 83.05`, `IDF1 84.20`, `RAM 6887 MB`, `~23.1 W`); `RT5_VNTraffic` (`drop 0%`, `first_lat 49.15 ms`, `p95 55.6 ms`, `143.5 FPS`, `HOTA 71.01`); `RT4_AICC22` (`drop 0%`, `p95 25.6 ms`, `38.7 FPS`, `HOTA 65.47`, `DetA 57.42`, `AssA 75.09`, `IDSW 0`); `Tj max <= 48.3 °C`, `orphans = 0`. (Nguồn live Phase 6 A3 `GstFileSource`/`RtspSource` 4 luồng có `p95 = 49.2–51.4 ms`).
- **Phase 10 (IN PROGRESS trên `work/phase10`):** Đã đối chiếu slide `VKIST_EdgeAI_2.pptx.pdf` trong `PHASE10.md`; cài đặt & pass `45/45` unit tests (11 skip GPU) + `18/18` Kalman equivalence + micro-benchmark host (`outputs/phase10_local_eval/results.json`): (#1) `reuse_buffers=True` đạt `bit_exact` (`max_diff=0.0`), giảm `-16.6%..-20.2%` staging host; (#2) `--source_hw 360 640` giảm `-88.89%` dữ liệu frame (`6.22->0.69 MB`), copy `b4` `-86.50%`, lệch BBox `0.00012 px`, `verify_pts=4/4`. Chờ đo GPU/NVDEC thực trên Orin AGX (`unverified`) và chờ xác nhận Mục #3 (fine-tune `YOLOv8/YOLO11`).

## Files Touched (uncommitted on `work/phase10`)
- `PHASE10.md` - báo cáo đối chiếu slide VKIST, bảng đánh giá 11 kỹ thuật, 7 điểm bổ sung và kết quả thử nghiệm Phase 10.
- `emo_ocsort/detector.py` - tái sử dụng pre-allocated buffers trong `preprocess_gpu` (`reuse_buffers`) và hỗ trợ `orig_shapes` khi scale BBox.
- `emo_ocsort/sources.py` - thêm `resize_hw` tại `nvvidconv`/`videoscale`, truyền `FramePacket.orig_hw` và căn chỉnh kích thước trong `verify_pts_frame_mapping`.
- `emo_ocsort/multistream.py` - lưu/giải phóng `_frame_orig_hw` theo frame và truyền `orig_shapes` sang detector/tracker cho cả `proc0` & `proc1`.
- `tools/run_multi.py` - thêm cờ CLI `--reuse_buffers` (mặc định `1`) và `--source_hw H W` (opt-in cho `gst_file`/`rtsp`/`cv_file`).
- `tests/test_detector.py`, `tests/test_sources.py` - thêm unit tests cho `preprocess_gpu` buffer reuse bit-exact, pipeline `resize_hw` và scale ngược `orig_hw`.

## Decisions
- Giữ nguyên mặc định Production Phase 9 (`384×640`, TensorRT FP16 `b1..b5`, `periodic_est k=2`, `afd=1`, `tracker_procs=1`, `skip_mode=V1`, `skip_oru=False`, `skip_confirm_thresh=0.45`, `gpu_pre/post=1`, `async_gpu=1`, `closed_form=1`).
- Để `--source_hw` dạng opt-in (`default=None`) nhằm bảo toàn 100% đường đi Phase 9 cho đến khi đo xác nhận `p95` & `HOTA` với VIC `nvvidconv` trên Orin thật.

## Tried and Rejected
- `1088×1920` với weights COCO-640 `yolov5x.pt` - lệch miền scale (`FP` tăng `2.95×–6.74×`, `HOTA` tụt `-11.8..-14.7`, infer chậm `~6×`).
- Hạ thêm `imgsz` xuống `256×256` / `320×320` hoặc đổi sang `OpenVINO` (slide VKIST) - Orin đã đạt `0%` drop ở `384×640` bằng TensorRT FP16, hạ phân giải làm tụt thêm `DetA` vật thể nhỏ (`AICC22`), còn OpenVINO dành cho CPU không GPU.
- `Depth Correction` nhân `L_cur/L_prev` & chấm điểm `IoU + 1 - cdist` thay Kalman/OC-SORT (slide VKIST) - tracker đã đạt `IDSW=0`, `AssA=75.09` trên `AICC22` (nút thắt là `DetA=57.42`), nhân tỉ lệ thô khuếch đại jitter BBox và phá tương đương Kalman.
- `skip_oru=True` / policy `ncc` real-time / `drops_count=True` / bật mặc định `--pin_trackers` - làm tụt `HOTA` hoặc gây quá tải CPU/dao động nhịp detect (`docs/PHASE7_RESULTS_SUMMARY.md`).

## Next Steps
1. Đưa nhánh `work/phase10` lên Jetson Orin AGX và đo A/B Thử nghiệm #1 & #2 với phần cứng TensorRT + NVDEC thật; lệnh kiểm chứng:
   `export EMO_WEIGHTS=~/emo/engines && python3 tools/run_multi.py --phase phase10_orin --exp GST4_base --seq VNTraffic --source gst_file --verify_pts 1 --sysmon 1 && python3 tools/run_multi.py --phase phase10_orin --exp GST4_src360p --seq VNTraffic --source gst_file --source_hw 360 640 --verify_pts 1 --sysmon 1 && python3 tools/summarize_multi.py --phase phase10_orin`
2. Chạy lại cổng chuẩn `EMO_WEIGHTS=~/emo/engines PHASE=phase10_smoke bash tools/jetson_final_smoke.sh` để xác nhận không hồi quy bất kỳ chỉ số Phase 9 nào.
3. Quyết định có thực hiện Mục #3 (fine-tune `YOLOv8m/l` hoặc `YOLO11m/l` ở `384×640` trên tập dữ liệu giao thông VN + export TensorRT `b1..b5`) để nâng `DetA` vật thể nhỏ trên `AICC22` hay không.
