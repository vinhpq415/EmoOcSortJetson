# HANDOFF — EmoOcSortJetson

## Goal
Theo dõi phương tiện đa luồng trên 1 GPU (`YOLOv5x` COCO `384×640` + `OC-SORT` + `EMO` skip) trên **Jetson Orin AGX** (TensorRT FP16 `b1..b5`), giữ `0%` rơi frame ở 4–5 luồng 30 FPS, tối ưu `HOTA` trên `VNTraffic` (30 FPS) & `AICC22-Custom` (10 FPS), và chuẩn bị triển khai nguồn thật GStreamer/RTSP ở Phase 10.

## Branch & HEAD
- Nhánh chính: `main` (đã merge `work/phase10` sau khi xác thực trên Jetson Orin AGX; kết quả gốc lưu tại `results/orin-phase10`, bản tóm tắt tại `sample_outputs/phase10_orin/` + `sample_outputs/phase10_smoke/`). Baseline trước đó: **tag `phase9` @ `28c3827`**.

## State
- **Phase 1–9 (DONE — Baseline trên Orin AGX):** `FINAL SMOKE PASSED` (`sample_outputs/phase9_orin_smoke`).
- **Phase 10 (DONE — Đã xác thực trên Orin AGX, merge vào `main` & hoàn thiện báo cáo/video):**
  - **Mục #2 (`--source_hw 360 640` tại `nvvidconv` VIC — `GST4_base` vs `GST4_src360p`):** `p95` tổng giảm `-36.7%` (`42.5 -> 26.9 ms`), worst-stream `44.7 -> 28.9 ms`, `first_lat_max` `29.97 -> 20.11 ms`, `det_pre_b1` `2.03 -> 0.73 ms`, CPU `max_core_mean` `27.73% -> 18.43%`, công suất `-1.41 W`, PSS `-137 MB`, `HOTA 70.94 -> 70.93` (`Δ=-0.01`), `drop 0%`, `pts_check 4/4`, `orphans 0`.
  - **Mục #1 (`reuse_buffers=1`):** `bit_exact` (`max_diff=0.0`); trên Orin giảm nhẹ `b1` `p95` (`1.824 -> 1.534 ms`), trung tính ở `b4/b5`, 0 hồi quy.
  - **Smoke gate (`sample_outputs/phase10_smoke`):** PASS 100%, khớp tuyệt đối Phase 9 (`RT4_VN HOTA 70.94 / p95 33.2 ms`, `RT5_VN HOTA 71.01 / p95 55.7 ms`, `RT4_AICC22 HOTA 65.47 / p95 25.5 ms`, `drop 0%`, `orphans 0`, `Tj max <= 50.5 °C`).
  - **Video kiểm chứng & Báo cáo:** Đã xuất & chuyển về local 3 video Phase 10 (`outputs/phase10_orin/GST4_base_s0.mp4`, `GST4_src360p_s0.mp4` — đã chuyển mã `h264 yuv420p` để phát được trên trình duyệt, và `GST4_base_vs_src360p_sbs.mp4`); cập nhật `outputs/comparison_vids/dual_video_player.html` và tạo bộ báo cáo `docs/PHASE7_8_9_10_REPORT.md` + `docs/PHASE7_8_9_10_COMPARISON.html`.
  - **Mục #3 (fine-tune `YOLOv8/YOLO11` ở `384×640`):** Hoãn sang phase sau theo quyết định người dùng.

## Key Files (Phase 10 merged)
- `PHASE10.md` - báo cáo đối chiếu slide VKIST, đánh giá 11 kỹ thuật, 7 điểm bổ sung và kết quả thực đo trên Orin AGX.
- `emo_ocsort/detector.py` - tái sử dụng pre-allocated buffers trong `preprocess_gpu` (`reuse_buffers`) và hỗ trợ `orig_shapes` khi scale BBox.
- `emo_ocsort/sources.py` - thêm `resize_hw` tại `nvvidconv`/`videoscale`, truyền `FramePacket.orig_hw` và căn chỉnh kích thước trong `verify_pts_frame_mapping`.
- `emo_ocsort/multistream.py` - lưu/giải phóng `_frame_orig_hw` theo frame và truyền `orig_shapes` sang detector/tracker cho cả `proc0` & `proc1`.
- `tools/run_multi.py` - thêm cờ CLI `--reuse_buffers` (mặc định `1`) và `--source_hw H W` (opt-in cho `gst_file`/`rtsp`/`cv_file`).
- `tests/test_detector.py`, `tests/test_sources.py` - unit tests cho `preprocess_gpu` buffer reuse bit-exact, pipeline `resize_hw` và scale ngược `orig_hw`.
- `sample_outputs/phase10_orin/`, `sample_outputs/phase10_smoke/` - bảng tổng hợp, sysmon và breakdown JSON đã xác thực trên Orin AGX.
- `docs/PHASE7_8_9_10_REPORT.md` & `docs/PHASE7_8_9_10_COMPARISON.html` - báo cáo tổng hợp Phase 7–10 (bao gồm 1088×1920, ORU fast vs exact & Q&A số lần gọi ORU), giải thích đại lượng và dashboard HTML tương tác.
- `outputs/comparison_vids/dual_video_player.html` - đã bổ sung tuỳ chọn phát đối chiếu video Phase 10 (`GST4_src360p` & `GST4_base`).

## Decisions
- Giữ nguyên mặc định Production Phase 9 (`384×640`, TensorRT FP16 `b1..b5`, `periodic_est k=2`, `afd=1`, `tracker_procs=1`, `skip_mode=V1`, `skip_oru=False`, `skip_confirm_thresh=0.45`, `gpu_pre/post=1`, `async_gpu=1`, `closed_form=1`).
- Để `--source_hw` dạng opt-in (`default=None`) nhằm bảo toàn 100% đường đi Phase 9 cho đến khi đo xác nhận `p95` & `HOTA` với VIC `nvvidconv` trên Orin thật.
- **Hoãn Mục #3 (fine-tune `YOLOv8/YOLO11` ở `384×640`) sang phase sau**; Phase 10 tập trung kiểm chứng thực tế Mục #1 (`reuse_buffers`) và Mục #2 (`--source_hw`) trên Orin AGX.
- **Quy ước video minh hoạ đa luồng (`*_s0.mp4`):** Các bài đo `GST4_base`/`GST4_src360p` (và `RT4`/`RT5`) luôn chạy đồng thời 4–5 luồng độc lập lệch pha (`s0..s3` / `s0..s4`, tổng `120–150 FPS`); video `*_s0.mp4` dựng từ `raw/s0.txt` là 1 luồng đại diện phản ánh kết quả thật dưới tải đa luồng đầy đủ (`0.00%` drop trên mọi luồng).

## Tried and Rejected
- `1088×1920` với weights COCO-640 `yolov5x.pt` - lệch miền scale (`FP` tăng `2.95×–6.74×`, `HOTA` tụt `-11.8..-14.7`, infer chậm `~6×`).
- Hạ thêm `imgsz` xuống `256×256` / `320×320` hoặc đổi sang `OpenVINO` (slide VKIST) - Orin đã đạt `0%` drop ở `384×640` bằng TensorRT FP16, hạ phân giải làm tụt thêm `DetA` vật thể nhỏ (`AICC22`), còn OpenVINO dành cho CPU không GPU.
- `Depth Correction` nhân `L_cur/L_prev` & chấm điểm `IoU + 1 - cdist` thay Kalman/OC-SORT (slide VKIST) - tracker đã đạt `IDSW=0`, `AssA=75.09` trên `AICC22` (nút thắt là `DetA=57.42`), nhân tỉ lệ thô khuếch đại jitter BBox và phá tương đương Kalman.
- `skip_oru=True` / policy `ncc` real-time / `drops_count=True` / bật mặc định `--pin_trackers` - làm tụt `HOTA` hoặc gây quá tải CPU/dao động nhịp detect (`docs/PHASE7_RESULTS_SUMMARY.md`).

## Next Steps
1. Push nhánh `main` lên `origin` (`git push origin main`) và gắn tag `phase10` nếu muốn chốt mốc mới.
2. (Tuỳ chọn) Lưu ý: `tools/render_tracks_video.py` xuất codec `mpeg4` (`mp4v`) của OpenCV — khi đưa vào trình duyệt HTML cần chuyển mã `ffmpeg -c:v libx264 -pix_fmt yuv420p -movflags +faststart`.
3. (Phase sau) Xem xét Mục #3 (fine-tune `YOLOv8m/l` hoặc `YOLO11m/l` ở `384×640` trên dữ liệu giao thông VN) nếu cần nâng `DetA` vật thể nhỏ trên `AICC22-Custom`.
