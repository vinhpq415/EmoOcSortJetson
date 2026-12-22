---
title: "Báo cáo tổng hợp: EMO + YOLOv5x + OC-SORT đa luồng trên Jetson Orin AGX"
subtitle: "Quá trình thực hiện, kết quả, vấn đề tồn đọng và hướng tiếp theo (Phase 0 → Phase 11)"
date: "Cập nhật: 23/12/2026"
lang: vi-VN
---

# Tóm tắt

Dự án áp dụng ý tưởng **EMO** (Ganesh và cộng sự, arXiv:2309.02666) — không chạy detector trên mọi frame, ở các frame bỏ qua thì dự đoán vị trí bằng bộ lọc Kalman — cho bộ **YOLOv5x (weights COCO gốc, không huấn luyện lại) + OC-SORT**, với mục tiêu chạy **4 luồng video 1080p 30 FPS real-time trên một Jetson Orin AGX**.

Kết quả chính sau 11 phase:

| Mốc | Cấu hình | Frame rơi | p95 | HOTA |
|---|---|---|---|---|
| Phase 4 lần 1 (T4) | 4 luồng, chưa tối ưu | 69–89% | — | 9–22 |
| Phase 4 lần 3 (T4) | B3 k = 3 + async + CUDA Graph | 0.5% | 53 ms | 68.18 |
| Orin lần 1 | TensorRT FP16, B3 k = 3 | 0.6% | 53 ms | 68.63 |
| Phase 6 | + tracker mỗi luồng một process (proc1), k = 2 | 0.10% | 40 ms | 70.00 |
| Phase 9 | + sửa lỗi tracking, R4, AFD | 0.00% | 33 ms | 70.94 |
| Phase 10 | + nguồn GStreamer/NVDEC, resize sớm 360×640 | 0.00% | 27 ms | 70.93 |
| Phase 11 (Stage 2) | + hiển thị/ghi video NVENC, k = 1 (`VNTraffic`, 1 pha) | 0.00% | 38 ms | 73.55 |
| **Phase 11 hoàn chỉnh (Đô thị)** | **GStreamer đầu-cuối + 4 bản vá, `VNTraffic` (đủ `k+1` pha): `k = 1` / `k = 2`** | **0.00%** | **37.3 / 38.3 ms** | **73.67 ± 0.12 / 72.05 ± 0.87** (`32.0 / 25.2 W`) |
| **Phase 11 hoàn chỉnh (Cao tốc)** | **`GRAM-RTM M-30-HD` thực 313s (`37,560` f): `k = 1` / `k = 2` (Production)** | **0.00%** | **29.5 / 27.6 ms** | **78.19 / 73.20** (`MOTA 93.79% / 90.21%`, `IDF1 96.35% / 94.74%`, `32.9 / 26.1 W`) |

Tham chiếu: chạy **1 luồng, detect mọi frame** đạt HOTA khoảng 74.4–74.9 trên VNTraffic. Như vậy, cấu hình 4 luồng hiện tại gần như không mất độ chính xác so với chạy một luồng không bỏ qua frame nào, đồng thời giữ `0.00%` rơi frame và công suất chỉ `25–26 W` ở điểm ngọt `k = 2`.

**Lưu ý quan trọng:** Các hạn chế phương pháp đo của giai đoạn đầu Phase 11 (đồng pha skip, 4 bản sao của 1 video ngắn, chưa bật `sysmon`) đã được giải quyết dứt điểm ở cuối Phase 11 bằng quét đủ `k+1` pha skip (`--skip_phase`), đánh giá trên 4 clip độc lập không giao nhau và kiểm chứng liên tục >5 phút (`313s`) trên tập độc lập **`GRAM-RTM M-30-HD`** có bật `sysmon` đầy đủ.

# 1. Mục tiêu và phạm vi

- **Bài toán:** theo dõi phương tiện (car, motorcycle, bus, truck) trên nhiều luồng camera cùng lúc, trên một thiết bị biên.
- **Detector:** YOLOv5x `yolov5x.pt` v7.0, COCO, ảnh vào 384×640 (letterbox), không huấn luyện lại.
- **Tracker:** OC-SORT (`det_thresh = 0.3`, `max_age = 30`, `min_hits = 3`, `kf_r_scale = 1.0`, `kf_q_scale_vel = 0.01`).
- **Dữ liệu:**
  - `VNTraffic` (đô thị, 1920×1080, 30 FPS, 510 frame = 17s; mở rộng bộ 4 clip rời 83.3s `VNTraffic_c1..c4` và chạy dài 350s `VNTraffic_x21`).
  - `AICC22-Custom` (10 FPS, 200 frame).
  - `GRAM-RTM M-30-HD` (cao tốc thực không cắt ghép, 1200×720, 30 FPS, 9,390 frame = 313s liền mạch + 4 clip rời 75s `GRAM_M30_HD_c1..c4`, lọc đánh giá bằng mask ROI chính thức `M-30-HD-map.jpg` để không tính nhầm xe ở làn đối diện chưa gán nhãn).
  - Toàn bộ GT chuyển về định dạng MOTChallenge, chấm bằng TrackEval (HOTA, DetA, AssA, LocA, MOTA, IDF1).
- **Kịch bản 4 luồng:** 4 luồng đồng thời khởi động lệch pha (tổng nhu cầu 120 frame/s); chế độ real-time luôn lấy frame mới nhất, frame đến lúc đang bận bị rơi và tính là bỏ sót.
- **Thiết bị:** Kaggle T4 (Phase 1–4), Jetson Orin AGX 32 GB, MAXN + `jetson_clocks`, TensorRT 10.3 FP16 (từ Orin lần 1 trở đi).

# 2. Quá trình thực hiện

## 2.1 Dòng thời gian

| Phase | Thời gian | Nội dung chính | Kết quả / quyết định |
|---|---|---|---|
| 0. Dữ liệu | 15/11 | Chuyển GT, kiểm tra căn frame (frame GT = chỉ số video + 1), sửa 2 lỗi nhãn trùng ở VNTraffic, TrackEval tự kiểm | GT vs GT: HOTA = 100 |
| 1. Môi trường | 15/11 | Kiểm tra môi trường local (GTX 1650) và Kaggle (T4), ghim commit YOLOv5 và TrackEval | T4 FP16 khoảng 58 ảnh/s; gom batch gần như không tăng thông lượng; 4 × 30 FPS = 120 ảnh/s nên không thể detect mọi frame |
| 2. Baseline B1 | 15/11 | Detect mọi frame, quét `det_thresh` | Chốt `det_thresh = 0.3`; HOTA gộp 73.84 (VNTraffic 74.61) |
| 3. EMO 1 luồng | 15–17/11 | 3 cách xử lý frame skip (V0/V1/V2), quét 25 cấu hình NCC và skip theo chu kỳ, bảng Pareto | Chọn V1 (V0 sụp còn 1.45); skip ≤ 50% thì skip chu kỳ (B3) thắng NCC; tốc độ thật trên T4 gần như không tăng |
| 4. 4 luồng (T4) | 17/11 | Bộ chạy nhiều luồng real-time/offline; tối ưu O1–O4, O7 (NCC vector hoá, ORU nhanh, dịch tracker một bước F^n, GPU/CPU bất đồng bộ, CUDA Graph) | Lần 1 sụp (rơi 69–89%); lần 3: B3 k = 3 rơi 0.5%, HOTA 68.18 |
| 5. Tổng kết, chuẩn bị Jetson | 17–18/11 | Engine TensorRT FP16 batch 1–4, script đo, repo gọn `emo-ocsort-jetson` | Sẵn sàng chạy trên Orin |
| Orin lần 1 | 20/11 | Chạy toàn bộ `jetson_run.sh` | TRT đúng (HOTA lệch PyTorch 0.12); B3 k = 3 rơi 0.6%, HOTA 68.63; PyTorch quá chậm; nút thắt là CPU/GIL |
| Kiểm toán tracker | 30/11–01/12 | Tách OC-SORT mỗi luồng thành một process (proc1), sysmon, ma trận A/B 3 lượt | proc1 k = 2: rơi 0.1%, HOTA 70.00 (proc0: 8.3%, 64.47) |
| 6. Ba account song song | ~06/12 | A1 kiểm chứng proc1 (5 luồng, AICC22, 10 phút); A2 tiền/hậu xử lý trên GPU, engine batch 5; A3 nguồn GStreamer/NVDEC và RTSP | Chốt proc1 + k = 2; 5 luồng rơi 0.12%; GPU pre −60%, post −46..−72%, IoU = 1.0 |
| 7. Phép thử loại trừ | 08/12 | Độ phân giải 1088×1920; ORU đầy đủ cho frame skip | Loại cả hai (HOTA −11.8..−14.7; ORU exact chậm +78% và tụt HOTA trên AICC22) |
| 8. Chốt Production | 11/12 | Khử spike khởi động 122 ms (warm-up NMS, warm-up runtime trước t0), cổng nghiệm thu 1 lệnh | 0 frame rơi, frame đầu 28 ms |
| 9. Sửa lỗi tracking | 11/12 | Sửa lỗi `det_frame_count`, lỗi lệch 1 frame khi render, AFD toàn cục, xác nhận sớm track trên luồng skip (R4) | VNTraffic +1.41 HOTA; AICC22 +6.04 HOTA, IDSW = 0 |
| 10. Nguồn live | ~14/12 | Tái dùng buffer, resize sớm 1080p → 360×640 bằng VIC (`--source_hw`), kiểm toán đếm frame rơi | Live 4 luồng p95 42.5 → 26.9 ms; 5 luồng live 0/2550 frame rơi |
| 11a. Hiển thị & GStreamer Stage 1–2 | 22/12 | Khâu hiển thị/ghi video 2×2; Stage 1 không GStreamer, Stage 2 NVDEC + NVENC; quét k = 0..5 | 4 luồng k = 1: rơi 0%, p95 38 ms, HOTA 73.55; hiển thị 63 → 14 ms/frame |
| 11b. Step 5 & GRAM-RTM + 4 bản vá | 22–23/12 | Quét đủ `k+1` pha skip (`--skip_phase`), 4 clip rời & chạy >5 phút (`350s` VNTraffic, `313s` cao tốc thực `GRAM-RTM M-30-HD`); 4 bản vá tổng quát (`kf_r_scale/kf_q_scale_vel`, `--source_hw 0 0`, `--tile_hw 0 0`, `--offset_step_frames 7`) | `VNTraffic` HOTA giảm đơn điệu (`73.67 / 72.05 / 70.38`); `GRAM M-30-HD` `313s`: `k = 1` HOTA `78.19` (`p95 29.5 ms`), `k = 2` HOTA `73.20` (`p95 27.6 ms`, `26.1 W`), `0.00%` rơi, video xuất `29.6 FPS` |

## 2.2 Kiến trúc hiện tại

```text
4 nguồn video: GStreamer NVDEC → VIC resize đẳng hướng tự động
  (--source_hw 0 0: 360×640 cho 1080p, 384×640 cho 1200×720)
  │ khởi động lệch pha nguyên tố 7 frame (0.233 s) để triệt tiêu cộng hưởng batch
  │ luôn lấy frame mới nhất; frame đến lúc bận = frame rơi
  ▼
Thread chính: skip B3 (detect 1 trong k+1 frame), AFD
  │
  ├─ frame skip:
  │    process tracker của luồng → dự đoán Kalman
  │    (V1, ORU nhanh, kf_r_scale=1.0, kf_q_scale_vel=0.01) → kết quả
  │
  └─ frame detect:
       thread GPU: gom batch 1–5 (100% b=1 với step 7f) → tiền xử lý GPU
       → YOLOv5x TensorRT FP16 → NMS GPU
       → process tracker: cập nhật OC-SORT → kết quả
  ▼
Kết quả từng luồng → hiển thị/ghi 2×2 (NVENC, --tile_hw 0 0, ~29.6 FPS)
                   → TrackEval
```

## 2.3 Cấu hình Production trên `main`

| Thành phần | Giá trị |
|---|---|
| Detector | YOLOv5x COCO 384×640, TensorRT 10.3 FP16 batch 1–5, `gpu_preprocess = 1`, `gpu_postprocess = 1`, `reuse_buffers = 1` |
| Tracker | OC-SORT, `det_thresh = 0.3`, V1, `skip_oru = False`, `skip_confirm_thresh = 0.45`, `kf_r_scale = 1.0`, `kf_q_scale_vel = 0.01` |
| Chính sách skip & lệch luồng | `periodic_est`, `k = 2` (điểm ngọt cân bằng ~`25–26 W`) hoặc `k = 1` (ưu tiên độ chính xác tối đa ~`33 W`), AFD toàn cục, `--offset_step_frames 7` |
| Thực thi | `async_gpu = 1`, `tracker_procs = 1`, `closed_form = 1`, warm-up trước khi bấm giờ |
| Nguồn & hiển thị | `--source gst_file/rtsp --source_hw 0 0 --display_backend auto --tile_hw 0 0` |

# 3. Kết quả và so sánh

## 3.1 Độ chính xác khi chạy 1 luồng, detect mọi frame

| Nền tảng | VNTraffic | AICC22-Custom | Gộp |
|---|---|---|---|
| Kaggle T4, PyTorch FP16 (Phase 2) | 74.61 | 65.61 | 73.84 |
| Orin, PyTorch FP16 (Orin lần 1) | 75.49 | 65.49 | 74.63 |
| Orin, TensorRT FP16 (Orin lần 1) | 75.37 | 65.39 | 74.51 |
| Orin, GStreamer 360×640 (Phase 11, real-time) | 74.37 | — | — |

FP16 không làm giảm độ chính xác (lệch FP32 tối đa 0.6 HOTA); TensorRT và PyTorch lệch 0.12.

## 3.2 Tốc độ detector (batch 1, trọn gói gồm tiền xử lý + forward + hậu xử lý)

| Cấu hình | Thời gian | Ảnh/s |
|---|---|---|
| GTX 1650 FP32 | 76.1 ms | 13.1 |
| T4 PyTorch FP16 | 17.4 ms | 57.6 |
| Orin PyTorch FP16 | 34.6 ms | 28.9 |
| Orin TensorRT FP16, tiền/hậu xử lý CPU | 16.2 ms | 62.5 |
| Orin TensorRT FP16, tiền/hậu xử lý GPU (Phase 6–7) | 13.5 ms | 74.0 |
| Orin, batch 5, tiền/hậu xử lý GPU | 43.3 ms / 5 ảnh | 115.3 |

## 3.3 Hành trình 4 luồng real-time (VNTraffic, 4 × 30 FPS)

| Mốc | Cấu hình | Frame rơi | p95 (ms) | HOTA |
|---|---|---|---|---|
| T4 lần 1 | B3 k = 6, đồng bộ, frame rơi tính vào k | 69–89% | — | 9–22 |
| T4 lần 2 | + O3, O4, frame rơi không tính vào k | 2.1% | — | 67.25 |
| T4 lần 3 | + O7 CUDA Graph, k = 3 | 0.5% | 53 | 68.18 |
| Orin lần 1 | TensorRT, k = 3 | 0.6% | 53 | 68.63 |
| Orin, PyTorch | k = 3 | 28.4% | 123 | 47.31 |
| Phase 6 proc0 → proc1 | k = 2, 3 lượt | 8.47% → 0.10% | 74 → 40 | 64.33 → 70.00 |
| Phase 6 proc1 | k = 1, 3 lượt | 0.10% | 37.9 | 73.47 |
| Phase 8 | khử spike khởi động, k = 2 | 0.00% | 33.6 | 69.53 |
| Phase 9 | sửa lỗi tracking + R4, k = 2 | 0.00% | 33.3 | 70.94 |
| Phase 10 | nguồn live NVDEC + resize 360×640, k = 2 | 0.00% | 26.9 | 70.93 |
| Phase 11 Stage 2 | GStreamer đầu-cuối + NVENC, k = 1 | 0.00% | 37.9 | 73.55 |
| Phase 11 Stage 2 | k = 2 / k = 3 | 0.00% | 39.9 / 30.7 | 70.93 / 71.80 |

Nhận xét:

- **Ba bước nhảy lớn nhất** đều nằm ở cách tổ chức hệ thống, không ở thuật toán chọn frame: cách tracker xử lý frame skip và frame rơi (Phase 3–4), GPU/CPU bất đồng bộ cùng CUDA Graph hoặc TensorRT (Phase 4–Orin), và tách tracker khỏi process chính (Phase 6).
- **Phase 9 là bước cải thiện độ chính xác thật** (sửa lỗi `det_frame_count` làm mất nhãn ở frame 4..9 khi skip), giảm 370 FN.
- **k = 1 đã đạt HOTA khoảng 73.5 từ Phase 6** (73.47) và được xác nhận lại ở Phase 11 (73.55). Cấu hình Production vẫn dùng k = 2 để chừa dư địa cho luồng thứ 5.

## 3.4 Năm luồng (5 × 30 FPS = 150 frame/s)

| Mốc | Cấu hình | Frame rơi | p95 (ms) | HOTA |
|---|---|---|---|---|
| Phase 6 proc0 → proc1 | k = 2 | 36.27% → 0.12% (3/2550) | 131 → 59 | 43.39 → 70.22 |
| Phase 10 | giải mã trước, k = 2 | 0/2550 | 55.7 (max 61) | 71.01 |
| Phase 10 | live NVDEC 360×640, k = 2 | 0/2550 | 41.8 (max 48.4) | 70.94 |

Với giải mã trước, độ trễ lớn nhất 61–63 ms đã sát ngưỡng rơi frame 66.7 ms; nguồn live có resize sớm còn dư khoảng 18 ms.

## 3.5 Camera 10 FPS (AICC22-Custom, 4 luồng)

| Mốc | Cấu hình | Frame rơi | HOTA |
|---|---|---|---|
| Phase 6 | k = 2 | 0% | 59.43 |
| Phase 9–10 | AFD: FPS < 15 thì k = 0 | 0% | 65.47 (IDSW = 0) |

Skip frame có hại với camera FPS thấp (mỗi bước nhảy thời gian dài); AFD tự tắt skip và tăng 6.04 HOTA.

## 3.6 Phase 11 — Stage 1 và Stage 2

| Cấu hình | Giải mã | Hiển thị (ms/frame) | Frame rơi | p95 (ms) | HOTA |
|---|---|---|---|---|---|
| Stage 1, tuần tự (SEQ), k = 3 | CPU | 77 | 59.2% | 137 | 28.44 |
| Stage 1, bất đồng bộ, k = 3 | CPU (5.7 ms/frame) | 63 (CPU mp4v) | 0.20% | 34.2 | 70.02 |
| Stage 2, GStreamer, k = 0 | NVDEC | 13.8 (NVENC) | 24.7% | 76.9 | 56.49 |
| **Stage 2, GStreamer, k = 1** | NVDEC | 11.4 | **0%** | **37.9** | **73.55** |
| Stage 2, GStreamer, k = 3 | NVDEC | 13.6 | 0% | 30.7 | 71.80 |

Tỉ lệ GPU bận ở Stage 2: k = 0: 94%, k = 1: 83%, k = 2: 51%, k = 3: 46%. Lưu ý: thông lượng ổn định đạt `Steady FPS = 120.0`, còn thời gian đọc nguồn `~33.2 ms/frame` của `gst_file` (`appsink sync=true`) là thời gian chờ khóa nhịp phát `30 FPS`, không phải tải CPU giải mã.

## 3.6b Phase 11 — Kiểm chứng mở rộng: Quét pha skip (Step 5) & Cao tốc thực >5 phút (`GRAM-RTM M-30-HD` + 4 bản vá tổng quát)

### 1) Quét đủ `k + 1` pha skip trên `VNTraffic` (`17s`, 4 luồng, `sysmon = 1`)

| `k` | Số pha | HOTA (mean ± std) | MOTA (mean ± std) | IDF1 (mean ± std) | p95 (ms) | GPU busy (%) | Công suất (W) | Tj max (°C) |
|---|---|---|---|---|---|---|---|---|
| `1` | 2/2 | **73.67 ± 0.12** | **85.04 ± 0.20** | **85.32 ± 1.02** | 37.3 | 48.0 | 32.0 | 46.3 |
| `2` | 3/3 | **72.05 ± 0.87** | 83.15 ± 0.14 | 84.96 ± 0.51 | 38.3 | 27.2 | **25.2** | 47.3 |
| `3` | 4/4 | 70.38 ± 0.82 | 81.17 ± 0.49 | 83.82 ± 1.09 | **30.4** | 23.8 | **22.5** | 48.5 |

Khi khử nhiễu pha skip bằng `--skip_phase`, HOTA giảm đơn điệu thực sự theo `k` (`73.67 → 72.05 → 70.38`), loại bỏ hoàn toàn nghịch lý cục bộ `k = 3 > k = 2` ở Stage 2. Ngoài ra, trên 4 clip rời `VNTraffic_c1..c4` (`83.3s`) và chạy dài `VNTraffic_x21` (`350s`, `42,000` frame), hệ thống giữ vững `Steady FPS = 120.0`, `Drop = 0.00%`, `PTS 36/36 (4/4 ch OK)`, `Tj <= 59.3 °C`, `Throttle = NO`.

### 2) 4 phát hiện & bản vá tổng quát cho mọi camera về sau

1. **Khử co rút hộp Kalman ở frame `SKIP`:** Trong OC-SORT gốc (`R_s = 10`, `Q_vs = 1e-4`), tỉ lệ `R_s / Q_vs = 100,000:1` khóa cứng vận tốc thu nhỏ diện tích `vs < 0` trên phương tiện chuyển động dọc chiều sâu theo phối cảnh `1/Z`. Chuẩn hóa `kf_r_scale = 1.0`, `kf_q_scale_vel = 0.01` và khóa `_multi_cache` theo `Q` giúp đối chứng trực tiếp `GST4_75s_k2_legacyKF → GST4_75s_k2` tăng **HOTA `57.37 → 73.43` (`+16.06`)**, **MOTA `54.62% → 90.45%` (`+35.83`)**, **IDF1 `75.67% → 94.91%` (`+19.24`)**, giảm **88% FP** (`1488 → 178`) và **72% FN** (`1834 → 519`), vượt qua `126/126` kịch bản `check_equivalence.py --mode kalman`.
2. **Tự động thu phóng sớm đẳng hướng `--source_hw 0 0` & `--tile_hw 0 0` (+ cảnh báo méo `> 3%`):** Tự chọn `384×640` cho `1200×720` (`5:3`) thay vì ép `360×640` (`16:9`), xóa lệch `LocA` giữa `GST4` và `CV4` từ `-1.06` xuống `-0.16..-0.17`.
3. **Bước lệch nguyên tố `--offset_step_frames 7` (`gcd(7, k+1) = 1` với `k = 1..5`):** Xóa cộng hưởng `offset = 9f` ở `k = 2`, đưa phân bố về **100% `batch = 1`**, hạ `p95` của `k = 2` từ `47.3 ms` xuống **`25.3 ms` (`75s`) / `27.6 ms` (`313s`)**.
4. **GStreamer đầu-cuối (`gst_file` NVDEC + `gst_nvenc`):** Giảm thời gian ghi nền `~69 ms → ~7.8 ms/frame`, nâng video xuất lưới `2×2` từ `14.5–15.6 FPS` (tua nhanh `2×`) lên chuẩn **`29.4–30.1 FPS` (`1×`)**, giảm gần **50% CPU nhân cao nhất** (`28–35% → 15.4–21.0%`), đạt **`0.00%` rơi** trên mọi cửa sổ `60s`, `PTS = 24/24` (`75s`) & `32/32` (`313s`) đều `4/4 ch OK`, `Tj <= 60.0 °C`, `Throttle = NO`.

### 3) Đối chiếu A/B Trước GStreamer (`CV4`) vs Sau GStreamer (`GST4`) trên `GRAM-RTM M-30-HD`

| Kịch bản & cấu hình | `k` | Drop (%) | p95 (ms) | Display Bg (ms/f) | Out Video FPS | HOTA | LocA | MOTA | IDF1 | CPU max% / Pwr / Tj°C |
|---|---|---|---|---|---|---|---|---|---|---|
| `CV4_75s_k1` (4 clip rời `9,000` f) | 1 | 0.03 | 37.6 | 65.99 (`mp4v`) | 15.3 | 78.80 | 85.59 | 94.05 | 96.86 | 35.0% / 33.2 W / 54.2 °C |
| `GST4_75s_k1` | 1 | **0.00** | **30.7** | **7.05** (`nvenc`) | **30.1** | 78.58 | 85.42 | 94.06 | 96.80 | **20.2%** / 32.8 W / 55.4 °C |
| `CV4_75s_k2` | 2 | 0.02 | 32.4 | 65.33 (`mp4v`) | 15.4 | 73.78 | 83.95 | 90.70 | 94.94 | 31.9% / 26.7 W / 55.5 °C |
| `GST4_75s_k2` | 2 | **0.00** | **25.3** | **7.40** (`nvenc`) | **30.1** | **73.43** | **83.78** | **90.45** | **94.91** | **18.9%** / **25.9 W** / 55.0 °C |
| `GST4_75s_k2_legacyKF` *(đối chứng KF cũ)* | 2 | 0.00 | 25.1 | 7.33 (`nvenc`) | 30.1 | *57.37* | *78.71* | *54.62* | *75.67* | 18.4% / 25.9 W / 55.2 °C |
| `CV4_75s_k3` | 3 | 0.03 | 35.6 | 64.48 (`mp4v`) | 15.6 | 66.13 | 83.57 | 80.45 | 89.31 | 35.1% / 24.2 W / 55.2 °C |
| `GST4_75s_k3` | 3 | **0.00** | **28.4** | **6.92** (`nvenc`) | **30.1** | 65.96 | 83.47 | 80.50 | 89.20 | **21.0%** / **22.8 W** / 54.7 °C |
| `CV4_313s_k1` (liền mạch `37,560` f) | 1 | 0.01 | 45.5 | 68.80 (`mp4v`) | 14.5 | 78.62 | 85.59 | 93.91 | 96.77 | 28.2% / 33.1 W / 60.2 °C |
| **`GST4_313s_k1`** | 1 | **0.00** | **29.5** | **8.20** (`nvenc`) | **29.4** | **78.19** | **85.43** | **93.79** | **96.35** | **16.3%** / 32.9 W / 60.0 °C |
| `CV4_313s_k2` | 2 | 0.01 | 32.2 | 69.54 (`mp4v`) | 14.6 | 73.57 | 83.97 | 90.45 | 94.96 | 29.5% / 26.5 W / 57.9 °C |
| **`GST4_313s_k2` (Production)** | 2 | **0.00** | **27.6** | **7.76** (`nvenc`) | **29.6** | **73.20** | **83.80** | **90.21** | **94.74** | **15.4%** / **26.1 W** / 56.7 °C |
| `CV4_313s_k3` | 3 | 0.01 | 37.7 | 65.11 (`mp4v`) | 15.4 | 65.95 | 83.60 | 80.38 | 89.19 | 29.2% / 23.8 W / 56.5 °C |
| `GST4_313s_k3` | 3 | **0.00** | **28.8** | **7.83** (`nvenc`) | **29.4** | 65.77 | 83.39 | 80.54 | 89.04 | **16.7%** / **22.6 W** / 55.0 °C |

## 3.7 Tài nguyên trên Orin (Phase 8–10, có sysmon)

| Kịch bản | GPU bận | CPU nhân cao nhất | Tổng công suất | Tj max |
|---|---|---|---|---|
| 4 luồng, giải mã trước | 0.43 | 11–16% | 23.1 W | 48.9 °C |
| 5 luồng, giải mã trước | 0.43 | 17.8% | 26.1 W | 50.5 °C |
| 4 luồng live NVDEC 360×640 | 0.52 | 18.4% | 24.7 W | 49.1 °C |
| 5 luồng live NVDEC 360×640 | 0.59 | 18.9% | 28.1 W | 52.0 °C |

Chạy 10 phút (Phase 6, proc1, k = 2): rơi tối đa 0.03% mỗi cửa sổ 60 s, Tj max 62.7 °C, không giảm xung nhịp.

## 3.8 Các phương án đã thử và loại bỏ

| Phương án | Phase | Lý do loại |
|---|---|---|
| V0: coi frame skip là frame không có detection | 3 | Track biến mất, HOTA 1.45 |
| V2: frame skip tính vào `max_age` | 3 | Kém V1 khoảng 1.1 HOTA |
| HOG | 1 | Người dùng loại; OpenCV 5 không có HOGDescriptor |
| NCC (quyết định skip theo độ giống ảnh như paper) | 3–4 | Tốn 5 ms CPU/frame, real-time HOTA chỉ khoảng 31–33 |
| PyTorch trên Orin | Orin lần 1 | Forward 27 ms so với 8.4 ms của TensorRT |
| Tracker chung một process | Kiểm toán | Vẫn là hàng đợi tuần tự |
| Ảnh vào 1088×1920 | 7 | Lệch miền kích thước với weights COCO-640: FP ×3–7, HOTA −11.8..−14.7, chậm 6 lần |
| ORU đầy đủ cho frame skip (`skip_oru = True`) | 7 | Chậm +78–81%, tụt HOTA trên AICC22 |
| Hiển thị đồng bộ trên vòng lặp chính | 11 | Rơi 57–62% frame, HOTA 24–29 |
| Lặp video `VNTraffic ×21` (`350s`) để chấm HOTA dài hạn | 11 | Dùng tốt để chứng minh `0.00%` drop trên `42,000` frame, nhưng 20 vết cắt nhảy cảnh làm tăng giả `461–567` IDSW → đổi sang video thật liền mạch `GRAM-RTM M-30-HD` |
| Giữ nguyên ma trận nhiễu Kalman diện tích gốc của OC-SORT (`R_s = 10, Q_vs = 1e-4`) khi skip `k >= 2` | 11 | Gây co rút hộp trên xe chạy xa dần theo phối cảnh `1/Z`, làm sụp `-16.06` HOTA trên cao tốc |
| Ép cứng `--source_hw 360 640` (`16:9`) cho nguồn video khác tỷ lệ khung hình (`1200×720`, `5:3`) | 11 | Gây méo chiều cao `6.7%`, mất `~1.0` điểm `LocA` |

# 4. Những vấn đề còn tồn đọng

## 4.1 Các tồn đọng của giai đoạn đầu Phase 11 đã được giải quyết dứt điểm

Trước khi gộp vào `main`, các hạn chế phương pháp đo và kỹ thuật ghi nhận ở giữa Phase 11 đã được xử lý trọn vẹn:

- **Nhiễu pha skip & cộng hưởng batch:** đã quét đủ `k + 1` pha skip (`--skip_phase`) trên `VNTraffic` (chứng minh HOTA giảm đơn điệu thực sự) và thay độ lệch `0.3s` (`9f`) bằng bước lệch nguyên tố `--offset_step_frames 7` (đạt `100% batch = 1`, triệt tiêu cộng hưởng ở `k = 2`).
- **4 luồng độc lập & tập kiểm chứng độc lập:** đã bổ sung 4 clip rời nhau (`VNTraffic_c1..c4`, `GRAM_M30_HD_c1..c4`) và tập cao tốc thực không cắt ghép `GRAM-RTM M-30-HD` (`313s`, không chọn tham số trên tập đánh giá).
- **Đo tài nguyên `sysmon` & kiểm tra PTS đầy đủ:** đã bật `sysmon = 1` đo đầy đủ CPU, GPU, công suất 3-rail và nhiệt độ `Tj` cho cả Step 5 và GRAM-RTM; kiểm tra PTS đủ 4 luồng (`24/24`, `28/28`, `32/32`, `36/36` đều `4/4 ch OK`).
- **Chuẩn hóa chỉ số & chạy bền >5 phút:** đã chuẩn hóa `Steady FPS`, `Out Video FPS`, giải thích rõ `Source Read ~33.2 ms/f` của `gst_file`; chạy bền `313s` (`37,560` f) và `350s` (`42,000` f) với `0.00%` rơi trên mọi cửa sổ `60s`, `Tj <= 60.0 °C`, `Throttle = NO`.
- **Gộp mã & dọn repo:** nhánh `work/phase11-step2` đã được gộp sạch vào `main`, đồng bộ tài liệu và lưu trữ các nhánh kết quả cũ bằng tag `archive/*`.

## 4.2 Các hạng mục còn mở (chủ đích hoãn sang giai đoạn sau)

1. **Trần sức chứa 5–6 luồng GStreamer & chạy bền dài hạn (soak test):** chưa đo 5–6 luồng với cấu hình GStreamer đầu-cuối (`k = 1, 2, 3`) và chưa chạy soak test 30–60 phút.
2. **Nguồn RTSP qua mạng LAN thật & camera IP thực tế:** RTSP mới thử qua MediaMTX trên cùng máy; chưa kiểm chứng qua mạng có trễ/jitter/mất gói (`tc netem`) hay camera IP ngoài thực địa.
3. **Chất lượng phát hiện vật thể nhỏ ở xa:** `DetA` vẫn bị giới hạn bởi weights COCO gốc ở `384×640` (ví dụ xe máy ở xa trong `VNTraffic`, `AICC22` `DetA = 57.42`).
4. **Khảo sát DeepStream:** đã chủ đích hoãn cho kịch bản mở rộng quy mô lớn hơn (nhiều luồng hơn trên một thiết bị).

# 5. Hướng giải quyết tiếp theo

| Ưu tiên | Hạng mục | Cách làm | Tiêu chí đạt |
|---|---|---|---|
| 1 | **Tìm trần sức chứa 5–6 luồng GStreamer + soak test 30–60 phút** | Chạy cấu hình cuối (`--source gst_file --source_hw 0 0 --tile_hw 0 0 --offset_step_frames 7`) ở 5–6 luồng (`k = 1, 2, 3`) và chạy dài 30–60 phút theo cửa sổ `60s` | Biết số luồng tối đa ứng với mỗi `k` (rơi ≤ 1%, `p95 ≤ 100 ms`), hàng đợi không tăng, không giảm xung nhịp |
| 2 | **Thử nghiệm RTSP qua mạng LAN thật & camera IP** | Tách máy phát RTSP độc lập qua mạng LAN, dùng `tc netem` mô phỏng trễ/jitter/mất gói, sau đó nối camera IP thực tế | Đo được mức suy giảm theo điều kiện mạng và xác nhận phục hồi kết nối ổn định |
| 3 | **Nâng chất lượng detector cho vật thể nhỏ ở xa** | Fine-tune YOLOv8/YOLO11 (`m`/`l`) ở `384×640` trên dữ liệu giao thông mục tiêu, export TensorRT batch 1–5 (cân nhắc INT8) | Tăng `DetA` vật thể nhỏ mà vẫn giữ `0.00%` rơi frame |
| 4 | **Khảo sát DeepStream khi mở rộng quy mô lớn hơn** | Đánh giá chuyển đổi sang DeepStream SDK (zero-copy NVMM toàn tuyến) khi cần vượt ngưỡng 6–8 luồng trên một Jetson | So sánh trực tiếp thông lượng, độ trễ và độ phức tạp bảo trì với pipeline Python/GStreamer hiện tại |

# Phụ lục: nguồn số liệu

| Nội dung | Nguồn |
|---|---|
| Phase 0–10 (tổng kết chi tiết) | `D:\Lab\Report\EMO_OCSORT_report.md` (mục 3–10 cho Phase 0–5 và Orin lần 1, mục 12 cho Phase 6–10) |
| Phase 0–5 (T4, local) | `D:\Lab\Project\EMO_OCSORT\results\` |
| Orin lần 1 | tag `archive/results/jetson-orin-agx-run1` |
| Kiểm toán tracker process | `outputs/tracker_process_full_20261201_114654/` (lịch sử `work/tracker-process-audit`) |
| Phase 6 | tag `archive/results/orin-phase6-acc1`, `-acc2`, `-acc3`; `docs/PHASE7_RESULTS_SUMMARY.md` |
| Phase 7 | tag `archive/results/orin-exp-res-1920x1088`, `archive/results/orin-exp-oru-ab` |
| Phase 8–10 | tag `archive/results/orin-phase8-smoke`, `-phase9-smoke`, `-phase10`, `archive/results/orin-audit-afa35da`; `docs/PHASE7_8_9_10_REPORT.md` |
| Phase 11 (đã gộp vào `main`) | nhánh `main`: `docs/phase11_gram_m30_hd_report.md`, `outputs/phase11_step2/summary_step2.md`, `outputs/phase11_step4_gst/summary_step4_gst.md`, `outputs/phase11_step5_val/summary_step5.md`, `outputs/phase11_gram_m30_hd/summary_gram.md`, `HANDOFF.md` |

*(Ghi chú: các nhánh kết quả lịch sử `results/*` và thử nghiệm `exp/*` đã được lưu trữ cố định dưới dạng Git tag `archive/*` để giữ danh sách nhánh trên GitHub gọn gàng chỉ còn `main`.)*
