---
title: "Báo cáo Đầy đủ: EMO + YOLOv5x + OC-SORT Đa Luồng Real-time trên Jetson Orin AGX"
subtitle: "Tổng hợp toàn diện Quá trình thực hiện, Kiến trúc GStreamer, 4 Bản vá Tổng quát, Kết quả Thực nghiệm (Phase 0 → Phase 11) & Từ điển Chỉ số"
date: "Cập nhật: 23/12/2026"
lang: vi-VN
---

# 1. Tóm tắt Điều hành (Executive Summary)

Dự án áp dụng ý tưởng **EMO** (Ganesh và cộng sự, arXiv:2309.02666) — không chạy detector trên mọi frame, ở các frame bỏ qua thì dự đoán vị trí bằng bộ lọc Kalman — cho bộ **YOLOv5x (weights COCO gốc, không huấn luyện lại) + OC-SORT**, với mục tiêu chạy **4 luồng video 1080p 30 FPS real-time trên một Jetson Orin AGX** (`MAXN` + `jetson_clocks`, TensorRT 10.3 FP16).

### Tiến hóa kết quả chính sau 11 Phase

| Mốc | Cấu hình | Frame rơi | p95 | HOTA |
|---|---|---|---|---|
| Phase 4 lần 1 (T4) | 4 luồng, chưa tối ưu | 69–89% | — | 9–22 |
| Phase 4 lần 3 (T4) | B3 `k = 3` + async + CUDA Graph | 0.5% | 53 ms | 68.18 |
| Orin lần 1 | TensorRT FP16, B3 `k = 3` | 0.6% | 53 ms | 68.63 |
| Phase 6 | + tracker mỗi luồng một process (`proc1`), `k = 2` | 0.10% | 40 ms | 70.00 |
| Phase 9 | + sửa lỗi tracking, R4, AFD | 0.00% | 33 ms | 70.94 |
| Phase 10 | + nguồn GStreamer/NVDEC, resize sớm `360×640` | 0.00% | 27 ms | 70.93 |
| Phase 11 (Stage 2) | + hiển thị/ghi video NVENC, `k = 1` (`VNTraffic`, 1 pha) | 0.00% | 38 ms | 73.55 |
| **Phase 11 hoàn chỉnh (Đô thị)** | **GStreamer đầu-cuối + 4 bản vá, `VNTraffic` (đủ `k+1` pha): `k = 1` / `k = 2`** | **0.00%** | **37.3 / 38.3 ms** | **73.67 ± 0.12 / 72.05 ± 0.87** (`32.0 / 25.2 W`) |
| **Phase 11 hoàn chỉnh (Cao tốc)** | **`GRAM-RTM M-30-HD` thực 313s (`37,560` f): `k = 1` / `k = 2` (Production)** | **0.00%** | **29.5 / 27.6 ms** | **78.19 / 73.20** (`MOTA 93.79% / 90.21%`, `IDF1 96.35% / 94.74%`, `32.9 / 26.1 W`) |
| **Phase 11 Stage 3 (RTSP Live)** | **4 luồng RTSP live từ máy phát rời (`GRAM_M30_HD`, `300s`, `35,940` f, `k = 2`)** | **0.00%** (`0/35,940`) | **35.8 ms** (`max 47.0 ms`) | `119.8 FPS`, `25.7 W`, `Tj = 55.8°C`, `Throttle = NO` (không chấm GT do live mid-stream) |

> **Điểm mấu chốt:** Tham chiếu chạy **1 luồng, detect mọi frame** đạt HOTA khoảng `74.4–74.9` trên `VNTraffic`. Cấu hình 4 luồng hiện tại gần như không mất độ chính xác so với chạy 1 luồng không bỏ qua frame nào, đồng thời giữ **`0.00%` rơi frame**, video lưới 2×2 xuất **`29.4–30.1 FPS`** (mượt `1×`), `Tj <= 60.0°C` (`Throttle = NO`), và công suất chỉ **`25–26 W`** ở điểm ngọt `k = 2`.

---

# 2. Mục tiêu, Phạm vi & Dữ liệu Thực nghiệm

- **Bài toán:** Theo dõi phương tiện (`car`, `motorcycle`, `bus`, `truck`) trên nhiều luồng camera đồng thời trên một thiết bị biên.
- **Detector:** `YOLOv5x` (`yolov5x.pt` v7.0, COCO, ảnh vào `384×640` letterbox), không huấn luyện lại.
- **Tracker:** `OC-SORT` (`det_thresh = 0.3`, `max_age = 30`, `min_hits = 3`, `kf_r_scale = 1.0`, `kf_q_scale_vel = 0.01`).
- **Tập dữ liệu kiểm chứng:**
  1. **`VNTraffic`** (đô thị ~30–50 km/h, `1920×1080`, `30 FPS`, `510` frames = `17s`; mở rộng bộ 4 clip rời `83.3s` `VNTraffic_c1..c4` và chạy dài `350s` `VNTraffic_x21`).
  2. **`AICC22-Custom`** (camera FPS thấp `10 FPS`, `200` frames).
  3. **`GRAM-RTM M-30-HD`** (cao tốc thực M-30 Madrid ~100 km/h, không cắt ghép, `1200×720`, `30 FPS`, 5 lớp phương tiện `car/truck/van/big-truck/motorbike`, `9,390` frames = `313s` liền mạch + 4 clip rời `75s` `GRAM_M30_HD_c1..c4`, lọc đánh giá bằng mask ROI nhị phân chính thức `M-30-HD-map.jpg` theo chuẩn `inROI.m`).
  - Toàn bộ GT chuyển về định dạng MOTChallenge, chấm bằng **TrackEval** (`HOTA`, `DetA`, `AssA`, `LocA`, `MOTA`, `IDF1`, `FP`, `FN`, `IDSW`).
- **Kịch bản 4 luồng:** 4 luồng đồng thời khởi động lệch pha (tổng nhu cầu `120 frame/s`); chế độ `realtime` luôn lấy frame mới nhất, frame đến lúc đang bận bị rơi và tính là bỏ sót.
- **Thiết bị:** Kaggle T4 (Phase 1–4), **NVIDIA Jetson Orin AGX 32 GB**, `MAXN` + `jetson_clocks`, TensorRT 10.3 FP16 (từ Orin lần 1 trở đi).

---

# 3. Quá trình Thực hiện (Phase 0 → Phase 11)

## 3.1. Dòng thời gian

| Phase | Thời gian | Nội dung chính | Kết quả / Quyết định |
|---|---|---|---|
| 0. Dữ liệu | 15/11 | Chuyển GT, kiểm tra căn frame (frame GT = chỉ số video + 1), sửa 2 lỗi nhãn trùng ở `VNTraffic`, TrackEval tự kiểm | GT vs GT: `HOTA = 100` |
| 1. Môi trường | 15/11 | Kiểm tra môi trường local (GTX 1650) và Kaggle (T4), ghim commit YOLOv5 và TrackEval | T4 FP16 ~58 ảnh/s; gom batch gần như không tăng thông lượng; 4×30 FPS = 120 ảnh/s nên không thể detect mọi frame |
| 2. Baseline B1 | 15/11 | Detect mọi frame, quét `det_thresh` | Chốt `det_thresh = 0.3`; HOTA gộp `73.84` (`VNTraffic` `74.61`) |
| 3. EMO 1 luồng | 15–17/11 | 3 cách xử lý frame skip (`V0/V1/V2`), quét 25 cấu hình NCC và skip chu kỳ, bảng Pareto | Chọn `V1` (`V0` sụp còn `1.45`); skip ≤ 50% thì skip chu kỳ (`B3`) thắng NCC |
| 4. 4 luồng (T4) | 17/11 | Bộ chạy nhiều luồng real-time/offline; tối ưu O1–O4, O7 (NCC vector hoá, ORU nhanh, dịch tracker `F^n`, GPU/CPU bất đồng bộ, CUDA Graph) | Lần 1 sụp (rơi 69–89%); lần 3: B3 `k = 3` rơi `0.5%`, HOTA `68.18` |
| 5. Chuẩn bị Jetson | 17–18/11 | Engine TensorRT FP16 batch 1–4, script đo, repo gọn `emo-ocsort-jetson` | Sẵn sàng chạy trên Orin |
| Orin lần 1 | 20/11 | Chạy toàn bộ `jetson_run.sh` | TRT đúng (lệch PyTorch `0.12` HOTA); B3 `k = 3` rơi `0.6%`, HOTA `68.63`; nút thắt là CPU/GIL |
| Kiểm toán tracker | 30/11–01/12 | Tách OC-SORT mỗi luồng thành một process (`proc1`), `sysmon`, ma trận A/B 3 lượt | `proc1 k = 2`: rơi `0.1%`, HOTA `70.00` (`proc0`: `8.3%`, `64.47`) |
| 6. Ba account song song | ~06/12 | A1 kiểm chứng `proc1` (5 luồng, AICC22, 10 phút); A2 tiền/hậu xử lý GPU, engine batch 5; A3 nguồn GStreamer/NVDEC & RTSP | Chốt `proc1 + k = 2`; 5 luồng rơi `0.12%`; GPU pre `−60%`, post `−46..−72%`, `IoU = 1.0` |
| 7. Phép thử loại trừ | 08/12 | Độ phân giải `1088×1920`; ORU đầy đủ cho frame skip | Loại cả hai (`HOTA −11.8..−14.7`; ORU exact chậm `+78%` và tụt HOTA trên AICC22) |
| 8. Chốt Production | 11/12 | Khử spike khởi động `122 ms` (warm-up NMS, warm-up runtime trước `t0`), cổng nghiệm thu 1 lệnh | `0` frame rơi, frame đầu `28 ms` |
| 9. Sửa lỗi tracking | 11/12 | Sửa lỗi `det_frame_count`, lỗi lệch 1 frame khi render, AFD toàn cục, xác nhận sớm track trên luồng skip (`R4`) | `VNTraffic +1.41` HOTA; `AICC22 +6.04` HOTA, `IDSW = 0` |
| 10. Nguồn live | ~14/12 | Tái dùng buffer, resize sớm `1080p → 360×640` bằng VIC (`--source_hw`), kiểm toán đếm frame rơi | Live 4 luồng `p95`: `42.5 → 26.9 ms`; 5 luồng live `0/2550` frame rơi |
| 11a. GStreamer Stage 1–2 | 22/12 | Khâu hiển thị/ghi video 2×2; Stage 1 không GStreamer vs Stage 2 NVDEC + NVENC; quét `k = 0..5` | 4 luồng `k = 1`: rơi `0%`, `p95 = 38 ms`, HOTA `73.55`; hiển thị `63 → 14 ms/f` |
| 11b. Step 5 & GRAM-RTM + 4 bản vá | 22–23/12 | Quét đủ `k+1` pha skip (`--skip_phase`), 4 clip rời & chạy >5 phút (`350s` VNTraffic, `313s` cao tốc thực `GRAM-RTM M-30-HD`); 4 bản vá tổng quát (`kf_r_scale/kf_q_scale_vel`, `--source_hw 0 0`, `--tile_hw 0 0`, `--offset_step_frames 7`) | `VNTraffic` HOTA giảm đơn điệu (`73.67 / 72.05 / 70.38`); `GRAM M-30-HD` `313s`: `k = 1` HOTA `78.19` (`p95 29.5 ms`), `k = 2` HOTA `73.20` (`p95 27.6 ms`, `26.1 W`), `0.00%` rơi, video xuất `29.6 FPS` |
| 11c. Stage 3 — RTSP Live qua dây | 23/12 | Tách máy phát RTSP độc lập (MediaMTX v1.23.0 + `ffmpeg -re -c copy` trên PC qua USB-Ethernet `192.168.55.100`); vá `RtspSource(..., use_pts=False)` khử `duplicate_pts_idx_dropped` + jitter buffer `150 ms`; chạy 8 bài (`VNTraffic` + `GRAM_M30_HD`, `60s k=1..3` & soak `300s k=2`) | `GRAM_M30_HD` (`30 Mbps`, `0 B-frames`): `60s` rơi `0.00–0.03%`, soak `300s k=2` đạt **`0.00%` rơi (`0/35,940` f)**, `119.8 FPS`, `p95 = 35.8 ms`, `25.7 W`, `55.8°C`, `Throttle = NO`; `VNTraffic` (`has_b_frames=2`) rơi `1.28–1.73%` ở `k=2..3` |

## 3.2. Các phương án đã thử và loại bỏ

| Phương án | Phase | Lý do loại |
|---|---|---|
| `V0`: coi frame skip là frame không có detection | 3 | Track biến mất, `HOTA = 1.45` |
| `V2`: frame skip tính vào `max_age` | 3 | Kém `V1` khoảng `1.1` HOTA |
| HOG | 1 | Người dùng loại; OpenCV 5 không có `HOGDescriptor` |
| NCC (quyết định skip theo độ giống ảnh như paper) | 3–4 | Tốn `5 ms` CPU/frame, real-time HOTA chỉ `~31–33` |
| PyTorch trên Orin | Orin lần 1 | Forward `27 ms` so với `8.4 ms` của TensorRT |
| Tracker chung một process (`proc0`) | Kiểm toán | Vẫn là hàng đợi tuần tự (nghẽn GIL) |
| Ảnh vào `1088×1920` | 7 | Lệch miền kích thước với weights COCO-640: FP `×3–7`, HOTA `−11.8..−14.7`, chậm 6 lần |
| ORU đầy đủ cho frame skip (`skip_oru = True`) | 7 | Chậm `+78–81%`, tụt HOTA trên AICC22 |
| Hiển thị đồng bộ trên vòng lặp chính | 11 | Rơi `57–62%` frame, HOTA `24–29` |
| Lặp video `VNTraffic ×21` (`350s`) để chấm HOTA dài hạn | 11 | Chứng minh tốt `0.00%` drop trên `42,000` frame, nhưng 20 vết cắt nhảy cảnh làm tăng giả `461–567` IDSW → đổi sang video thật liền mạch `GRAM-RTM M-30-HD` |
| Giữ nguyên ma trận nhiễu Kalman diện tích gốc của OC-SORT (`R_s = 10, Q_vs = 1e-4`) khi skip `k >= 2` | 11 | Gây co rút hộp trên xe chạy xa dần theo phối cảnh `1/Z`, sụp `−16.06` HOTA trên cao tốc |
| Ép cứng `--source_hw 360 640` (`16:9`) cho nguồn video khác tỷ lệ (`1200×720`, `5:3`) | 11 | Gây méo chiều cao `6.7%`, mất `~1.0` điểm `LocA` |

---

# 4. Kiến trúc Hệ thống & Sơ đồ Trực quan

## 4.1. Sơ đồ Tách Luồng Song Song GStreamer (Sau vs Trước Tích Hợp)

![Sau tích hợp GStreamer — Kiến trúc 5 Swimlanes tách C-Threads qua appsink / appsrc + GstQueue & Giản đồ gối đầu Frame N+2..N-1](../outputs/phase11_step4_gst/gstreamer_pipeline_stage2.png)

![Trước tích hợp GStreamer — Kiến trúc 5 cột nối tiếp với 2 điểm nghẽn CPU Decode & CPU mp4v](../outputs/phase11_step2/current_pipeline_stage1.png)

## 4.2. Luồng Dữ liệu End-to-End Hoàn chỉnh (Sau 4 Bản vá Cuối Phase 11)

```mermaid
flowchart LR
  S["4x MP4 / RTSP @ 30 FPS\n(stagger 7f = 0.233s)"] --> DEC["NVDEC + nvvidconv (VIC)\n--source_hw 0 0 (0% distortion)\n360x640 (16:9) | 384x640 (5:3)"]
  DEC --> POL["SkipPolicy (periodic_est k=1..3 + AFD)\n100% b=1 (no k=2 resonance)"]
  POL --> GPU["YOLOv5x TRT FP16 (async_gpu=1)\nPre 0.85ms | Infer 8.66ms | Post 4.85ms"]
  GPU --> TRK["4x OC-SORT Procs (tracker_procs=1)\nkf_r_scale=1.0, kf_q_scale_vel=0.01"]
  TRK --> ENC["TiledDisplaySink 2x2 (async)\n--tile_hw 0 0 (zero-resize)\nNVENC 7.8ms/f -> 29.6 FPS"]
```

## 4.3. Cấu hình Production trên `main` & Lệnh Triển khai Chuẩn

| Thành phần | Giá trị |
|---|---|
| **Detector** | YOLOv5x COCO `384×640`, TensorRT 10.3 FP16 batch 1–5, `gpu_preprocess = 1`, `gpu_postprocess = 1`, `reuse_buffers = 1` |
| **Tracker** | OC-SORT, `det_thresh = 0.3`, V1, `skip_oru = False`, `skip_confirm_thresh = 0.45`, `kf_r_scale = 1.0`, `kf_q_scale_vel = 0.01` |
| **Chính sách skip & lệch luồng** | `periodic_est`, `k = 2` (điểm ngọt cân bằng `~25–26 W`) hoặc `k = 1` (ưu tiên độ chính xác tối đa `~33 W`), AFD toàn cục, `--offset_step_frames 7` |
| **Thực thi** | `async_gpu = 1`, `tracker_procs = 1`, `closed_form = 1`, warm-up trước khi bấm giờ |
| **Nguồn & hiển thị** | `--source gst_file/rtsp --source_hw 0 0 --display_backend auto --tile_hw 0 0` |

```bash
python3 tools/run_multi.py \
  --exp prod_4ch_gst \
  --mode realtime \
  --source gst_file --source_hw 0 0 \
  --display_backend auto --tile_hw 0 0 \
  --async_gpu 1 --tracker_procs 1 \
  --streams 4 --offset_step_frames 7 \
  --policy periodic_est --k 2 \
  --sysmon 1
```
*(Đã vượt qua cổng kiểm định offline `check_equivalence.py --mode kalman` `126/126` kịch bản và `34/34` unit test hồi quy.)*

---

# 5. Kết quả Thực nghiệm Chi tiết

## 5.1. Baseline 1 Luồng (Detect mọi frame) & Tốc độ Detector

| Nền tảng (1 luồng, detect 100%) | VNTraffic | AICC22-Custom | Gộp |
|---|---|---|---|
| Kaggle T4, PyTorch FP16 (Phase 2) | 74.61 | 65.61 | 73.84 |
| Orin, PyTorch FP16 (Orin lần 1) | 75.49 | 65.49 | 74.63 |
| Orin, TensorRT FP16 (Orin lần 1) | 75.37 | 65.39 | 74.51 |
| Orin, GStreamer `360×640` (Phase 11, real-time) | 74.37 | — | — |

| Cấu hình Detector (trọn gói Pre + Forward + Post) | Thời gian | Ảnh/s |
|---|---|---|
| GTX 1650 FP32 (batch 1) | 76.1 ms | 13.1 |
| T4 PyTorch FP16 (batch 1) | 17.4 ms | 57.6 |
| Orin PyTorch FP16 (batch 1) | 34.6 ms | 28.9 |
| Orin TensorRT FP16, Pre/Post CPU (batch 1) | 16.2 ms | 62.5 |
| Orin TensorRT FP16, Pre/Post GPU (batch 1, Phase 6–7) | 13.5 ms | 74.0 |
| Orin TensorRT FP16, Pre/Post GPU (batch 5) | 43.3 ms / 5 ảnh | 115.3 |

## 5.2. Hành trình 4 Luồng, 5 Luồng & Camera 10 FPS (Phase 4 → Phase 10)

### 4 luồng real-time (`VNTraffic`, 4 × 30 FPS)
| Mốc | Cấu hình | Frame rơi | p95 (ms) | HOTA |
|---|---|---|---|---|
| T4 lần 1 | B3 `k = 6`, đồng bộ, frame rơi tính vào `k` | 69–89% | — | 9–22 |
| T4 lần 2 | + O3, O4, frame rơi không tính vào `k` | 2.1% | — | 67.25 |
| T4 lần 3 | + O7 CUDA Graph, `k = 3` | 0.5% | 53 | 68.18 |
| Orin lần 1 | TensorRT, `k = 3` | 0.6% | 53 | 68.63 |
| Orin, PyTorch | `k = 3` | 28.4% | 123 | 47.31 |
| Phase 6 `proc0 → proc1` | `k = 2`, 3 lượt | `8.47% → 0.10%` | `74 → 40` | `64.33 → 70.00` |
| Phase 6 `proc1` | `k = 1`, 3 lượt | 0.10% | 37.9 | 73.47 |
| Phase 8 | Khử spike khởi động, `k = 2` | 0.00% | 33.6 | 69.53 |
| Phase 9 | Sửa lỗi tracking + R4, `k = 2` | 0.00% | 33.3 | 70.94 |
| Phase 10 | Nguồn live NVDEC + resize `360×640`, `k = 2` | 0.00% | 26.9 | 70.93 |

### 5 luồng (`5 × 30 FPS = 150 frame/s`, `VNTraffic`) & Camera 10 FPS (`AICC22-Custom`, 4 luồng)
| Kịch bản & Mốc | Cấu hình | Frame rơi | p95 (ms) | HOTA |
|---|---|---|---|---|
| **5 luồng** — Phase 6 `proc0 → proc1` | `k = 2` | `36.27% → 0.12%` (`3/2550`) | `131 → 59` | `43.39 → 70.22` |
| **5 luồng** — Phase 10 (giải mã trước) | `k = 2` | `0/2550` (`0.00%`) | 55.7 (max 61) | 71.01 |
| **5 luồng** — Phase 10 (live NVDEC `360×640`) | `k = 2` | `0/2550` (`0.00%`) | **41.8** (max 48.4) | 70.94 |
| **10 FPS (`AICC22`)** — Phase 6 | `k = 2` | `0%` | — | 59.43 |
| **10 FPS (`AICC22`)** — Phase 9–10 | **AFD**: FPS < 15 → `k = 0` | `0%` | — | **65.47** (`+6.04`, `IDSW = 0`) |

## 5.3. Phase 11 Stage 1 vs Stage 2 — Tích hợp GStreamer Đầu-Cuối (`VNTraffic`, 17s @ 30 FPS)

### GStreamer 1 luồng (`GST1_k0..k5`) & 4 luồng (`GST4_k0..k5`, `offset = 0.3s`)

| Exp | `k` | Tỷ lệ Detect | Batch Hist | GPU Busy | FPS | Drop (%) | Mean / p95 Lat (ms) | Bg Display (`gst_nvenc`) | HOTA | MOTA | IDF1 | ΔHOTA vs 1 luồng |
| :--- | :-: | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `GST1_k0` | 0 | 100.0% | `{"1":510}` | — | 29.8 | **0.00%** | 22.1 / 24.6 | 3.97 ms/f | **74.37** | **86.85** | 83.21 | — |
| `GST1_k1` | 1 | 50.0% | `{"1":255}` | — | 29.8 | **0.00%** | 13.5 / 25.4 | 3.69 ms/f | **73.56** | **85.24** | 84.30 | — |
| `GST1_k2` | 2 | 33.3% | `{"1":170}` | — | 29.8 | **0.00%** | 10.5 / 25.9 | 3.54 ms/f | 70.93 | 82.98 | 84.50 | — |
| `GST1_k3` | 3 | 25.1% | `{"1":128}` | — | 29.8 | **0.00%** | 9.1 / 26.5 | 3.60 ms/f | 71.80 | 81.93 | 85.65 | — |
| `GST1_k4` | 4 | 20.0% | `{"1":102}` | — | 29.8 | **0.00%** | 9.6 / 29.7 | 3.41 ms/f | 68.37 | 76.73 | 81.84 | — |
| `GST1_k5` | 5 | 16.7% | `{"1":85}` | — | 29.8 | **0.00%** | 10.9 / 35.6 | 3.25 ms/f | 65.80 | 70.76 | 77.95 | — |
| `GST4_k0` | 0 | 100.0% | `{"1":70,"2":733}` | ~100% | 85.1 | 24.71% | 60.1 / 76.9 | 13.83 ms/f | 56.49 | 64.88 | 71.11 | -17.88 |
| **`GST4_k1`** | **1** | 50.0% | `{"1":896,"2":62}` | 82.6% | **113.1** | **0.00%** | 17.0 / 37.9 | **11.43 ms/f** | **73.55** | **85.24** | 84.30 | **-0.01** |
| `GST4_k2` | 2 | 33.3% | `{"1":350,"2":165}` | ~57% | **113.1** | **0.00%** | 14.8 / 39.9 | **11.80 ms/f** | 70.93 | 82.98 | 84.50 | **0.00** |
| **`GST4_k3`** | **3** | 25.1% | `{"1":512}` | **45.6%** | **113.1** | **0.00%** | **10.2 / 30.7** | **13.55 ms/f** | **71.80** | 81.93 | **85.65** | **0.00** |
| `GST4_k4` | 4 | 20.0% | `{"1":408}` | ~36% | **113.1** | **0.00%** | 11.2 / 38.4 | **12.42 ms/f** | 68.37 | 76.73 | 81.84 | **0.00** |
| `GST4_k5` | 5 | 16.7% | `{"1":340}` | ~30% | **113.1** | **0.00%** | 12.0 / 39.0 | **11.99 ms/f** | 65.80 | 70.76 | 77.95 | **0.00** |

```mermaid
xychart-beta
    title "Đường cong đánh đổi HOTA vs p95 Latency trên GStreamer 4 Luồng (k = 0..5)"
    x-axis ["k=0 (no skip)", "k=1", "k=2", "k=3", "k=4", "k=5"]
    y-axis "Giá trị (HOTA % / Latency ms)" 20 --> 85
    bar [56.49, 73.55, 70.93, 71.80, 68.37, 65.80]
    line [76.9, 37.9, 39.9, 30.7, 38.4, 39.0]
```

### Đối chiếu trực tiếp Stage 1 (Không GStreamer) vs Stage 2 (GStreamer End-to-End)

| Chỉ số đo trên Orin AGX (4 luồng) | Stage 1: `SEQ_CV_k3` | Stage 1: `ASYNC_CV_k3` | Stage 2: `GST4_k3` | Stage 1: `ASYNC_CV_k2` | Stage 2: `GST4_k2` | Stage 2 Mới: `GST4_k1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nguồn Decode** | CPU `cv2` | CPU `cv2` | **HW `nvv4l2decoder` + VIC** | CPU `cv2` | **HW `nvv4l2decoder` + VIC** | **HW `nvv4l2decoder` + VIC** |
| **GPU Preprocess (`ms/f`)** | — | 0.76 (`1080p`) | **0.26 (`-65.8%`)** | 0.62 | **0.27 (`-56.5%`)** | **0.41** |
| **Display Bg (`ms/f`, backend)** | 77.0 (`mp4v`) | 62.85 (`mp4v`) | **13.55 (`gst_nvenc`, 4.6×)** | 58.39 (`mp4v`) | **11.80 (`gst_nvenc`, 4.9×)** | **11.43 (`gst_nvenc`, 5.5×)** |
| **Video Preview 2×2 thực tế** | Giật | ~15.7 FPS (giật) | **29.7 FPS (mượt 30Hz)** | ~16 FPS (giật) | **29.7 FPS (H.264 trực tiếp)** | **29.7 FPS (H.264 trực tiếp)** |
| **Drop (%)** | 59.2% | 0.20% (4f đầu) | **0.00% (0/2040)** | 0.20% (4f đầu) | **0.00% (0/2040)** | **0.00% (0/2040)** |
| **p95 Latency (`ms`)** | 137.0 | 34.2 | **30.7 (`-10.2%`)** | 54.7 | **39.9 (`-27.1%`)** | **37.9** |
| **HOTA / MOTA / IDF1** | 28.44 | 70.02 / 80.55 / 83.98 | **71.80 / 81.93 / 85.65** | 72.67\* / 83.37 / 85.64 | 70.93 / 82.98 / 84.50 | **73.55 / 85.24 / 84.30** |

> **Ghi chú kỹ thuật:** Với `gst_file` (`appsink sync=true`), cột `Source Read ≈ 33.2 ms/f` là thời gian chờ khóa nhịp `30 FPS` (`1000/30 = 33.33 ms/f`), **không phải tải CPU decode**. Khi tắt skip (`GST4_k0`), GPU bão hòa làm rơi `24.71%` frame (`HOTA = 56.49`); chỉ cần bật `k = 1`, `Drop = 0.00%` và HOTA nhảy vọt `+17.06` điểm lên `73.55`.

## 5.4. Phase 11 Step 5 — Quét đủ `k + 1` Pha Skip trên `VNTraffic` (`sysmon = 1`)

| `k` | Số pha | HOTA (mean ± std) | MOTA (mean ± std) | IDF1 (mean ± std) | p95 (ms) | GPU busy (%) | Công suất (W) | Tj max (°C) |
|---|---|---|---|---|---|---|---|---|
| `1` | 2/2 | **73.67 ± 0.12** | **85.04 ± 0.20** | **85.32 ± 1.02** | 37.3 | 48.0 | 32.0 | 46.3 |
| `2` | 3/3 | **72.05 ± 0.87** | 83.15 ± 0.14 | 84.96 ± 0.51 | 38.3 | 27.2 | **25.2** | 47.3 |
| `3` | 4/4 | 70.38 ± 0.82 | 81.17 ± 0.49 | 83.82 ± 1.09 | **30.4** | 23.8 | **22.5** | 48.5 |

- Khử nhiễu pha skip bằng `--skip_phase` chứng minh HOTA giảm đơn điệu thực sự theo `k` (`73.67 → 72.05 → 70.38`), loại bỏ nghịch lý cục bộ `k = 3 > k = 2` ở Stage 2.
- Trên 4 clip rời `VNTraffic_c1..c4` (`83.3s`) và chạy dài `VNTraffic_x21` (`350s`, `42,000` frames): giữ vững `Steady FPS = 120.0`, `Drop = 0.00%`, `PTS 36/36 (4/4 ch OK)`, `Tj <= 59.3°C`, `Throttle = NO`.

## 5.5. Phase 11 — Cao tốc Thực `GRAM-RTM M-30-HD` (`5:13`) & 4 Bản vá Tổng quát

### 4 vấn đề gốc được phát hiện và khắc phục triệt để

| # | Vấn đề gốc (Trước vá) | Bản vá tổng quát | Kết quả đo thực tế trên Jetson Orin AGX |
| :---: | :--- | :--- | :--- |
| **1** | Co rút hộp Kalman khi `k >= 2` trên xe chạy dọc chiều sâu `1/Z` (`R_s / Q_vs = 100,000:1`) | Chuẩn hóa `kf_r_scale=1.0`, `kf_q_scale_vel=0.01` (`ocsort.py`, `tracker.py`) + cô lập `_multi_cache` | Đối chứng `GST4_75s_k2`: **HOTA `57.37 → 73.43` (`+16.06`)**, **MOTA `54.62% → 90.45%` (`+35.83`)**, **IDF1 `75.67% → 94.91%` (`+19.24`)**, giảm **88% FP** & **72% FN** |
| **2** | Ép cố định `--source_hw 360 640` (`16:9`) lên video `1200×720` (`5:3`) gây nén méo chiều cao `6.7%` | Tự động tính kích thước chẵn đẳng hướng `--source_hw 0 0` & `--tile_hw 0 0` + cảnh báo lệch `> 3%` | Tự chọn `384×640` cho `M-30-HD` (`360×640` cho `1080p`), xóa sạch lệch `LocA` giữa `GST4` vs `CV4` (`−1.0 → −0.17`) |
| **3** | Độ lệch `offset = 0.3s` (`9 frames`) cộng hưởng với `k = 2` (`9 % 3 == 0`) làm `p95` nhô lên `47.3 ms` | Bước lệch nguyên tố `--offset_step_frames 7` (`gcd(7, k+1)=1` với mọi `k=1..5`) | **100% `batch = 1`** trên cả `k=1, 2, 3`; cắt `p95` `k=2` từ **`47.0 → 25.3 ms`** (`75s`) và **`47.3 → 27.6 ms`** (`313s`) |
| **4** | `opencv_mp4v` (`65–70 ms/f`) chỉ ghi kịp `~15 FPS` làm video lưới `2×2` tua nhanh `2×`; cột `Disp Drop` gây hiểu nhầm | GStreamer phần cứng `gst_nvenc` (`6.9–8.2 ms/f`) + đổi chỉ số sang **`Out Video FPS`** | Video lưới `2×2` đạt **`29.4–30.1 FPS`** (`1×`), CPU max core giảm gần **50%** (`29–35% → 15.4–21.0%`), **`0.00%` drop**, `Tj <= 60.0°C`, `Throttle = NO` |

### Bảng A/B — 4 Luồng × 4 Clip Rời Nhau `75s` (`GRAM_M30_HD_c1..c4`, `9,000` frames/lượt)

| Exp | Giai đoạn | k | Wall / Steady FPS | Drop (%) | Mean / p95 / p99 Lat (ms) | Source Read (ms/f) | Display Bg (ms/f, backend) | Out Video FPS | PTS Check | HOTA (±std) | LocA | MOTA | IDF1 | FP / FN | IDSW | GPU% / CPU max% / Pwr W / Tj°C |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CV4_75s_k1` | Trước GST | 1 | 118.9 / 120.0 | 0.03 | 18.9 / 37.6 / 39.9 | 2.71 | 65.99 (`opencv_mp4v`) | 15.3 | `24/24 (4/4 OK)` | 78.80 ± 1.09 | 85.59 | 94.05 | 96.86 | 172 / 261 | 0.5 | 43.9% / 35.0% / 33.2W / 54.2°C |
| `GST4_75s_k1` | **Sau GST** | 1 | 118.7 / 119.8 | **0.00** | 13.9 / **30.7** / 33.2 | 33.25 | **7.05** (`gst_nvenc`) | **30.1** | `24/24 (4/4 OK)` | **78.58 ± 0.80** | **85.42** | **94.06** | **96.80** | 173 / 260 | **0.5** | 50.4% / **20.2%** / 32.8W / 55.4°C |
| `CV4_75s_k2` | Trước GST | 2 | 118.9 / 120.0 | 0.02 | 13.0 / 32.4 / 34.8 | 2.68 | 65.33 (`opencv_mp4v`) | 15.4 | `-` | 73.78 ± 0.97 | 83.95 | 90.70 | 94.94 | 178 / 502 | 1.5 | 29.5% / 31.9% / 26.7W / 55.5°C |
| `GST4_75s_k2` | **Sau GST** | 2 | 118.7 / 119.8 | **0.00** | 9.8 / **25.3** / 27.7 | 33.25 | **7.40** (`gst_nvenc`) | **30.1** | `-` | **73.43 ± 0.86** | **83.78** | **90.45** | **94.91** | **178 / 519** | **1.0** | 34.2% / **18.9%** / **25.9W** / 55.0°C |
| `GST4_75s_k2_legacyKF` | _Đối chứng KF cũ_ | 2 | 118.7 / 119.8 | 0.00 | 9.8 / 25.1 / 27.4 | 33.25 | 7.33 (`gst_nvenc`) | 30.1 | `-` | _57.37 ± 0.94_ | _78.71_ | _54.62_ | _75.67_ | _1488 / 1834_ | _3.2_ | 33.3% / 18.4% / 25.9W / 55.2°C |
| `CV4_75s_k3` | Trước GST | 3 | 118.9 / 120.0 | 0.03 | 11.8 / 35.6 / 40.3 | 2.68 | 64.48 (`opencv_mp4v`) | 15.6 | `-` | 66.13 ± 1.26 | 83.57 | 80.45 | 89.31 | 168 / 1264 | 3.0 | 24.1% / 35.1% / 24.2W / 55.2°C |
| `GST4_75s_k3` | **Sau GST** | 3 | 118.7 / 119.8 | **0.00** | 9.7 / **28.4** / 33.0 | 33.25 | **6.92** (`gst_nvenc`) | **30.1** | `-` | **65.96 ± 1.26** | **83.47** | **80.50** | **89.20** | 157 / 1273 | 3.0 | 26.1% / **21.0%** / **22.8W** / 54.7°C |

### Bảng A/B — 4 Luồng × Video Liền Mạch Thật `313s` (`GRAM_M30_HD`, `5:13`, `37,560` frames/lượt)

| Exp | Giai đoạn | k | Wall / Steady FPS | Drop (%) | Mean / p95 / p99 Lat (ms) | Display Bg (ms/f, backend) | Out Video FPS | PTS Check | HOTA (±std) | LocA | MOTA | IDF1 | FP / FN | IDSW | GPU% / CPU max% / Pwr W / Tj°C | 60s Max Drop (%) | Throttle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CV4_313s_k1` | Trước GST | 1 | 119.7 / 120.0 | 0.01 | 27.6 / 45.5 / 47.8 | 68.80 (`opencv_mp4v`) | 14.5 | `32/32 (4/4 OK)` | 78.62 ± 0.11 | 85.59 | 93.91 | 96.77 | 786 / 1062 | 1.5 | 40.7% / 28.2% / 33.1W / 60.2°C | 0.03 | `NO` |
| **`GST4_313s_k1`** | **Sau GST** | 1 | 119.7 / 120.0 | **0.00** | 13.8 / **29.5** / 31.6 | **8.20** (`gst_nvenc`) | **29.4** | `32/32 (4/4 OK)` | **78.19 ± 0.00** | **85.43** | **93.79** | **96.35** | 792 / 1088 | 4.0 | 50.7% / **16.3%** / 32.9W / 60.0°C | **0.00** | `NO` |
| `CV4_313s_k2` | Trước GST | 2 | 119.7 / 120.0 | 0.01 | 12.9 / 32.2 / 34.9 | 69.54 (`opencv_mp4v`) | 14.6 | `-` | 73.57 ± 0.10 | 83.97 | 90.45 | 94.96 | 790 / 2104 | 4.0 | 30.6% / 29.5% / 26.5W / 57.9°C | 0.03 | `NO` |
| **`GST4_313s_k2` (Prod)** | **Sau GST** | 2 | 119.7 / 120.0 | **0.00** | 10.0 / **27.6** / 30.7 | **7.76** (`gst_nvenc`) | **29.6** | `-` | **73.20 ± 0.00** | **83.80** | **90.21** | **94.74** | 789 / 2177 | 5.0 | 34.4% / **15.4%** / **26.1W** / 56.7°C | **0.00** | `NO` |
| `CV4_313s_k3` | Trước GST | 3 | 119.7 / 120.0 | 0.01 | 12.9 / 37.7 / 42.2 | 65.11 (`opencv_mp4v`) | 15.4 | `-` | 65.95 ± 0.04 | 83.60 | 80.38 | 89.19 | 748 / 5196 | 8.5 | 22.2% / 29.2% / 23.8W / 56.5°C | 0.03 | `NO` |
| `GST4_313s_k3` | **Sau GST** | 3 | 119.7 / 120.0 | **0.00** | 9.7 / **28.8** / 32.9 | **7.83** (`gst_nvenc`) | **29.4** | `-` | **65.77 ± 0.00** | **83.39** | **80.54** | **89.04** | 776 / 5118 | 11.0 | 25.2% / **16.7%** / **22.6W** / 55.0°C | **0.00** | `NO` |

### Phân rã 5 khâu & Phân bố Batch (`GST4`, `--offset_step_frames 7`)

| Exp | Phân bố Batch | Pre / Infer / Post (`ms/batch`) | Det (`ms/f`) | Est (`ms/f`) | Track (`ms/f`) | IPC (`ms/f`) | Main Display (`ms/f`) | Bg NVENC (`ms/f`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GST4_75s_k1` | **100% `b=1`** (`4,500`) | `0.74 / 8.65 / 4.85` (`14.29`) | 7.15 | 0.74 | 2.54 | 0.19 | 0.04 | 7.05 |
| `GST4_75s_k2` | **100% `b=1`** (`3,000`) | `0.89 / 8.70 / 4.98` (`14.63`) | 4.88 | 1.22 | 1.94 | 0.17 | 0.04 | 7.40 |
| `GST4_75s_k3` | **100% `b=1`** (`2,252`) | `0.97 / 8.67 / 5.02` (`14.74`) | 3.69 | 2.18 | 2.36 | 0.15 | 0.03 | 6.92 |
| `GST4_313s_k2` | **100% `b=1`** (`12,520`) | `0.85 / 8.66 / 4.85` (`14.42`) | 4.81 | 1.23 | 1.94 | 0.17 | 0.03 | 7.76 |

### Tác động Trước vs Sau 4 Bản vá trên `GRAM_M30_HD` (`GST4`, `313s`)

| Cấu hình (`313s`) | Chỉ số | Trước 4 bản vá (`legacyKF`, `360×640`, `offset=0.3s`) | Sau 4 bản vá (`newKF`, `384×640`, `step=7f`) | Chênh lệch (Delta) |
| :---: | :--- | :---: | :---: | :---: |
| **`GST4_313s_k1`** | HOTA / MOTA / IDF1 / LocA | `63.75 / 71.45 / 83.68 / 80.19` | **`78.19 / 93.79 / 96.35 / 85.43`** | **`+14.44 / +22.34 / +12.67 / +5.24`** |
| | `p95 Lat (ms)` / `IDSW` | `32.8 ms / 26.0` | **`29.5 ms / 4.0`** | **`−3.3 ms / −85% IDSW`** |
| **`GST4_313s_k2`** | HOTA / MOTA / IDF1 / LocA | `55.96 / 53.65 / 74.80 / 77.77*` | **`73.20 / 90.21 / 94.74 / 83.80`** | **`+17.24 / +36.56 / +19.94 / +6.03`** |
| | `p95 Lat (ms)` / `IDSW` | `47.3 ms / 22.5` | **`27.6 ms / 5.0`** | **`−19.7 ms / −78% IDSW`** |
| **`GST4_313s_k3`** | HOTA / MOTA / IDF1 / LocA | `51.22 / 52.97 / 73.49 / 76.93*` | **`65.77 / 80.54 / 89.04 / 83.39`** | **`+14.55 / +27.57 / +15.55 / +6.46`** |
| | `p95 Lat (ms)` / `IDSW` | `28.8 ms / 22.0` | **`28.8 ms / 11.0`** | **`0.0 ms / −50% IDSW`** |

### Khuyến nghị Triển khai Production theo Bối cảnh Camera

| Bối cảnh camera | Đại diện | Cấu hình khuyến nghị | HOTA | MOTA | IDF1 | p95 Lat | Drop | Out Video FPS | Power / Tj max |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cao tốc tốc độ cao** (~100 km/h) | `GRAM M-30-HD` (`5:13`) | **`GST4` (`k = 1`)** — Ưu tiên độ chính xác tối đa | **78.19** | **93.79%** | **96.35%** | 29.5 ms | 0.00% | 29.4 FPS | 32.9W / 60.0°C |
| **Cao tốc tốc độ cao** (~100 km/h) | `GRAM M-30-HD` (`5:13`) | **`GST4` (`k = 2`)** — **Điểm ngọt cân bằng (Production)** | **73.20** | **90.21%** | **94.74%** | **27.6 ms** | **0.00%** | **29.6 FPS** | **26.1W / 56.7°C** |
| **Đô thị / giao lộ** (~30–50 km/h) | `VNTraffic` (`17s–350s`) | **`GST4` (`k = 2..3`)** — Tối ưu công suất & độ trễ | 70.38–72.05 | 81.17–83.15% | 83.82–84.96% | 30.4 ms | 0.00% | ~30 FPS | 22.5–25.2W / 55–59°C |

## 5.6. Phase 11 Stage 3 — Thử nghiệm RTSP Live 4 Luồng từ Máy Phát Độc Lập (`VNTraffic` + `GRAM-RTM M-30-HD`)

- **Mô hình kiểm thử:** Tách hoàn toàn máy phát RTSP sang PC độc lập (`MediaMTX v1.23.0` + `ffmpeg -re -stream_loop -1 -c copy` qua `tools/rtsp_publish.sh --suite lan 0.233 8554`), phát đồng thời `vn0..vn3` (`VNTraffic.mp4`, `1920×1080`, `~13 Mbps`) và `gram0..gram3` (4 clip rời `GRAM_M30_HD_c1..c4.mp4`, `1200×720`, `~30 Mbps`), truyền có dây trực tiếp qua USB-Ethernet (`192.168.55.100` ↔ Orin `192.168.55.1`). Phía Orin chạy `tools/jetson_phase11_stage3_lan_rtsp.sh` (`--source rtsp --rtsp_protocol tcp --rtsp_latency 150 --source_hw 0 0 --display_backend auto --tile_hw 0 0 --skip_eval --sysmon 1`).
- **Bản vá thực chiến của Stage 3 (`emo_ocsort/sources.py`):** Trên luồng RTSP live, `CAP_PROP_POS_MSEC` của OpenCV GStreamer chịu jitter mạng khiến 2 frame thật đến sát nhau bị làm tròn về cùng một `idx` và bị loại oan (`duplicate_pts_idx_dropped` làm drop giả lên `19.62%` ở `VNTraffic` và `43.42%` ở `GRAM` trong lần smoke test đầu). Chuyển mặc định `RtspSource(..., use_pts=False)` (đếm tuần tự đơn điệu từng frame thật từ `rtspsrc`, vẫn bắt đúng drop xử lý thật qua `_unread_overwritten`) kết hợp nâng `rtsp_latency = 150 ms` đã triệt tiêu hoàn toàn drop giả.

### Bảng Tổng hợp 8 Bài Test RTSP Live (4 Luồng, `sysmon = 1`, `gst_nvenc` 2×2)

| Exp | Dataset | k | FPS (Wall/Steady) | Drop (%) | Mean / p95 / p99 / max Lat (ms) | Display Bg (ms/f, backend) | Out Video FPS | GPU% / CPU max% / Pwr W / Tj°C | 60s Max Drop (%) | Throttle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RTSP4_GRAM_60s_k1` | GRAM (`~30 Mbps`) | 1 | 118.8 / 118.8 | **0.01** (`1/7,133`) | 18.4 / 41.0 / 45.9 / 51.6 | 5.91 (`gst_nvenc`) | **29.8** | 45.2% / 19.1% / 31.8W / 53.2°C | 0.01 | `NO` |
| `RTSP4_GRAM_60s_k2` | GRAM (`~30 Mbps`) | 2 | 118.6 / 118.6 | **0.03** (`2/7,125`) | 9.5 / **24.4** / 27.1 / **37.2** | 9.02 (`gst_nvenc`) | 28.2 | 34.6% / 18.8% / **26.0W** / 53.7°C | 0.03 | `NO` |
| `RTSP4_GRAM_60s_k3` | GRAM (`~30 Mbps`) | 3 | 119.0 / 119.0 | **0.00** (`0/7,145`) | 10.7 / 34.7 / 39.7 / 51.7 | 6.31 (`gst_nvenc`) | **29.8** | 24.9% / 21.4% / **22.8W** / 53.7°C | **0.00** | `NO` |
| **`RTSP4_GRAM_300s_k2`** | **GRAM (Soak 5p)** | **2** | **119.8 / 119.8** | **0.00** (**`0/35,940`**) | 11.6 / **35.8** / 39.2 / **47.0** | 8.63 (`gst_nvenc`) | 28.3 | 33.9% / **19.4%** / **25.7W** / **55.8°C** | **0.00** | **`NO`** |
| `RTSP4_VN_60s_k1` | VN (`~13 Mbps`) | 1 | 101.5 / 101.5 | 7.20 | 25.3 / 43.2 / 48.5 / 61.1 | 10.98 (`gst_nvenc`) | 27.4 | 43.2% / 20.0% / 29.6W / 48.4°C | 7.21 | `NO` |
| `RTSP4_VN_60s_k2` | VN (`~13 Mbps`) | 2 | 109.4 / 109.4 | 1.28 | 16.4 / 36.4 / 42.2 / 58.6 | 11.03 (`gst_nvenc`) | 27.7 | 30.0% / 20.2% / 25.1W / 49.6°C | 1.28 | `NO` |
| `RTSP4_VN_60s_k3` | VN (`~13 Mbps`) | 3 | 116.6 / 116.6 | 1.73 | 14.5 / 35.0 / 41.8 / 53.2 | 9.53 (`gst_nvenc`) | **29.6** | 26.6% / 20.4% / 23.0W / 50.8°C | 1.73 | `NO` |
| `RTSP4_VN_300s_k2` | VN (Soak 5p) | 2 | 115.6 / 115.5 | 1.67 | 16.6 / 36.9 / 43.6 / 62.0 | 11.84 (`gst_nvenc`) | 28.9 | 33.5% / 19.6% / 26.4W / 56.4°C | 1.90 | `NO` |

### Đối chiếu Stage 2 (`gst_file`) vs Stage 3 (`rtsp` live) & Cơ chế B-frames
- **Stage 2 vs Stage 3 trên `GRAM_M30_HD` (~5 phút, `k = 2`):**
  - Stage 2 (`gst_file` 313s): `120.0 FPS`, `0.00%` drop, `p95 = 27.6 ms`, `26.1 W`, `Tj = 56.7°C`.
  - Stage 3 (`rtsp` 300s): **`119.8 FPS`, `0.00%` drop (`0/35,940` f), `p95 = 35.8 ms` (`+8.2 ms` từ tầng RTSP/TCP), `25.7 W`, `Tj = 55.8°C`, `Throttle = NO`**.
- **Vì sao `VNTraffic` (`~13 Mbps`) rơi `1.28–1.73%` (và `7.20%` ở `k=1`) trong khi `GRAM_M30_HD` (`~30 Mbps`) đạt `0.00%`?**
  - File nguồn `VNTraffic.mp4` được mã hóa offline có **`has_b_frames = 2`** (khác với `GRAM_M30_HD` và camera IP thực tế luôn có **`has_b_frames = 0`**). Khi đẩy RTSP `-c copy`, `nvv4l2decoder` phải chờ P-frame rồi nhả dồn 2–3 frame B+P trong `< 2 ms`, gây ghi đè 1–2 frame (`max_frame_gap = 2`) đúng lúc GPU đang bận 1 tick `~15 ms`, cộng thêm vết lặp ngắn mỗi `510` frame (`17s`).

## 5.7. Tài nguyên Phần cứng trên Jetson Orin AGX (Phase 8–10, `sysmon`)

| Kịch bản | GPU bận | CPU nhân cao nhất | Tổng công suất | Tj max |
|---|---|---|---|---|
| 4 luồng, giải mã trước | 0.43 | 11–16% | 23.1 W | 48.9°C |
| 5 luồng, giải mã trước | 0.43 | 17.8% | 26.1 W | 50.5°C |
| 4 luồng live NVDEC `360×640` | 0.52 | 18.4% | 24.7 W | 49.1°C |
| 5 luồng live NVDEC `360×640` | 0.59 | 18.9% | 28.1 W | 52.0°C |

*(Chạy 10 phút ở Phase 6 `proc1 k = 2`: rơi tối đa `0.03%` mỗi cửa sổ `60s`, `Tj max = 62.7°C`, không giảm xung nhịp.)*

---

# 6. Từ điển Đại lượng Đánh giá & Ghi chú Hỏi–Đáp (Metrics Glossary)

## 6.1. Nhóm chỉ số Độ chính xác Tracking (TrackEval / MOT)

| Đại lượng | Ý nghĩa | Ngưỡng tốt |
|---|---|---|
| **HOTA** | *Higher Order Tracking Accuracy* — chỉ số tổng hợp cân bằng phát hiện (**DetA**) và giữ ID (**AssA**): `HOTA = √(DetA × AssA)` (0–100). | Càng cao càng tốt (`VNTraffic ≥ 70`, `AICC22 ≥ 65`). |
| **DetA** | *Detection Accuracy* — đo chất lượng khung bao (phạt cả `FN` và `FP`, 0–100). | Càng cao càng tốt (`VNTraffic ~71.3`, `AICC22 57.4`). |
| **AssA** | *Association Accuracy* — đo độ bền và nhất quán của ID theo thời gian (0–100). | `> 70` là ổn định (`AICC22 75.09`). |
| **LocA** | *Localization Accuracy* — độ khớp vị trí IoU trung bình của các khung phát hiện đúng. | Càng cao càng tốt (`GRAM M-30-HD ~83.8–85.4`). |
| **MOTA** | `1 − (FP + FN + IDSW) / tổng GT`. Nhạy mạnh với `FP` và `FN` (có thể âm nếu `FP` lớn). | Càng cao càng tốt, tối đa `100`. |
| **IDF1** | *ID F1-Score* — tỉ lệ điều hòa đo mức độ giữ 1 ID duy nhất cho mỗi xe xuyên suốt video (0–100). | `> 80` là rất tốt (`VNTraffic ~84–85`, `GRAM ~95–96`). |
| **IDSW / FN / FP** | Số lần đổi ID / số lượt bỏ sót xe thật (xe × frame) / số khung báo giả. | Càng thấp càng tốt (`0` là lý tưởng). |

## 6.2. Nhóm chỉ số Hiệu năng Thời gian thực & Tài nguyên

| Đại lượng | Ý nghĩa | Ngưỡng tốt |
|---|---|---|
| **frames_dropped / drop%** | Số nguyên (và %) khung hình bị bỏ rơi do không kịp tốc độ camera. | **`0` (`0.00%`)** là chuẩn bắt buộc. |
| **FPS / Steady FPS / Out Video FPS** | Tổng thông lượng xử lý (`4×30 ≈ 120 FPS`) và tốc độ khung hình thực tế của video lưới 2×2 xuất ra. | `Steady FPS ≈ 120`, `Out Video FPS ≈ 29.4–30.1`. |
| **first_lat / p95 / p99 / max (ms)** | Độ trễ frame đầu và các phân vị đuôi. Ở `30 FPS`, frame rơi khi `max ≥ 66.67 ms`. | `first_lat < 45 ms`, `p95 < 40 ms`, `max < 66.67 ms`. |
| **det / est / track (ms)** | Thời gian chạy YOLO (`pre + infer + post`), ngoại suy Kalman ở frame skip (`est ~1.5 ms`), và cập nhật OC-SORT (`track ~2–3 ms`). | Càng thấp càng tốt (`384×640 b=1 ~13.5–14.5 ms`). |
| **pts_check / Orphans** | Kiểm tra khớp dấu thời gian `PTS` từ NVDEC (`4/4` luồng) và số tiến trình worker còn sót sau khi thoát. | `pts_check = 4/4 OK`, `Orphans = 0`. |
| **det_busy / CPU max_core / PSS / W / Tj max** | Tải GPU detector (`< 0.7–0.8`), nhân CPU bận nhất (`< 80%`), RAM thực tế (`1.5–4.6 GB`), công suất 3-rail (`22–33 W` / trần `60 W`), nhiệt độ tiếp giáp (`< 80°C`, `Throttle = NO`). | Ổn định dài hạn không giảm xung. |

## 6.3. Q&A: Vì sao `FN` trên `VNTraffic` ở mức ~2,066 (và ~1,426 ở B1)?

`FN` là tổng cộng dồn trên **toàn bộ xe × toàn bộ frame** (`VNTraffic` có `~16,000` lượt GT = `510f × ~31 xe/f`), nên cần xét theo tỷ lệ `FN / GT`:
1. **Mật độ giao thông dày (`~16,000` lượt GT):** Trung bình chỉ cần 3–4 xe bị che khuất/hụt mỗi frame là tổng đã `~1,500–2,000` FN (trên `AICC22` tổng GT nhỏ hơn `13.5×`, `FN` chỉ là `106` dù tỷ lệ `8.95%` tương đương `VNTraffic B1` `8.9%`).
2. **Phần nền `1,426` FN (`8.9%`)** là giới hạn của detector pretrained COCO-640 (`YOLOv5x` ở `384×640`, chưa fine-tune cho xe máy/giao thông Việt Nam).
3. **Phần tăng thêm `~640` FN (`+4.0%` GT)** là đánh đổi có chủ đích của EMO Skip (`k=2`, bỏ qua `66.7%` lần chạy YOLO để chạy mượt 4–5 luồng `0%` drop, cộng thêm quy tắc xác nhận `R4` cần khớp tối thiểu 2 kỳ detect để tránh `FP`).

---

# 7. Vấn đề Đã Giải quyết, Hạng mục Còn mở & Hướng Tiếp theo

## 7.1. Các tồn đọng giữa Phase 11 đã giải quyết dứt điểm
- **Nhiễu pha skip & cộng hưởng batch:** Đã quét đủ `k + 1` pha (`--skip_phase`) và chuyển sang bước lệch nguyên tố `--offset_step_frames 7` (`100% b = 1`).
- **4 luồng độc lập & tập kiểm chứng độc lập:** Đã đánh giá trên 4 clip rời nhau (`VNTraffic_c1..c4`, `GRAM_M30_HD_c1..c4`) và video cao tốc thực liền mạch `313s` (`GRAM-RTM M-30-HD`).
- **Đo `sysmon` & `PTS Check` đầy đủ:** Đã bật `sysmon = 1` và kiểm tra `PTS` (`24/24`, `28/28`, `32/32`, `36/36` đều `4/4 ch OK`).
- **Gộp mã & dọn repo:** Đã gộp sạch `work/phase11-step2` vào `main`, lưu trữ nhánh lịch sử bằng Git tag `archive/*`.
- **RTSP live từ máy phát rời (Stage 3):** Đã chạy kiểm chứng 4 luồng RTSP live (`MediaMTX` + `ffmpeg`) cho cả `VNTraffic` và `GRAM_M30_HD` qua đường dây USB-Ethernet (`192.168.55.100`), đạt **`0.00%` rơi (`0/35,940` f)** trên `GRAM_M30_HD` 5 phút (`k = 2`), `25.7 W`, `55.8°C`.

## 7.2. Hạng mục còn mở & Kế hoạch ưu tiên

| Ưu tiên | Hạng mục | Cách làm | Tiêu chí đạt |
|---|---|---|---|
| 1 | **Tìm trần sức chứa 5–6 luồng GStreamer + soak test 30–60 phút** | Chạy cấu hình cuối (`--source gst_file --source_hw 0 0 --tile_hw 0 0 --offset_step_frames 7`) ở 5–6 luồng (`k = 1, 2, 3`) và chạy dài 30–60 phút theo cửa sổ `60s` | Biết số luồng tối đa ứng với mỗi `k` (rơi `≤ 1%`, `p95 ≤ 100 ms`), hàng đợi không tăng, không giảm xung nhịp |
| 2 | **Thử nghiệm RTSP qua Ethernet RJ45 1 Gbps + `tc netem` & camera IP thật** | Nối dây Ethernet RJ45 qua switch/router LAN, chạy thêm kịch bản `tc netem` (trễ/jitter/mất gói) trên bộ `jetson_phase11_stage3_lan_rtsp.sh`, sau đó nối camera IP thực tế | Đo được mức suy giảm theo điều kiện mạng và xác nhận phục hồi kết nối ổn định |
| 3 | **Nâng chất lượng detector cho vật thể nhỏ ở xa** | Fine-tune YOLOv8/YOLO11 (`m`/`l`) ở `384×640` trên dữ liệu giao thông mục tiêu, export TensorRT batch 1–5 (cân nhắc INT8) | Tăng `DetA` vật thể nhỏ mà vẫn giữ `0.00%` rơi frame |
| 4 | **Khảo sát DeepStream khi mở rộng quy mô lớn hơn** | Đánh giá chuyển đổi sang DeepStream SDK (zero-copy NVMM toàn tuyến) khi cần vượt ngưỡng 6–8 luồng trên một Jetson | So sánh trực tiếp thông lượng, độ trễ và độ phức tạp bảo trì với pipeline Python/GStreamer hiện tại |

---

# 8. Phụ lục: Nguồn Số liệu

| Nội dung | Nguồn |
|---|---|
| Phase 0–10 (tổng kết chi tiết) | `D:\Lab\Report\EMO_OCSORT_report.md` (mục 3–10 cho Phase 0–5 và Orin lần 1, mục 12 cho Phase 6–10) |
| Phase 0–5 (T4, local) | `D:\Lab\Project\EMO_OCSORT\results\` |
| Orin lần 1 | tag `archive/results/jetson-orin-agx-run1` |
| Kiểm toán tracker process | `outputs/tracker_process_full_20261201_114654/` (lịch sử `work/tracker-process-audit`) |
| Phase 6 | tag `archive/results/orin-phase6-acc1`, `-acc2`, `-acc3`; `docs/PHASE7_RESULTS_SUMMARY.md` |
| Phase 7 | tag `archive/results/orin-exp-res-1920x1088`, `archive/results/orin-exp-oru-ab` |
| Phase 8–10 | tag `archive/results/orin-phase8-smoke`, `-phase9-smoke`, `-phase10`, `archive/results/orin-audit-afa35da`; `docs/PHASE7_8_9_10_REPORT.md` |
| Phase 11 (đã gộp vào `main`) | `outputs/phase11_step2/summary_step2.md`, `outputs/phase11_step4_gst/summary_step4_gst.md`, `outputs/phase11_step5_val/summary_step5.md`, `outputs/phase11_gram_m30_hd/summary_gram.md`, `outputs/phase11_stage3_lan_rtsp/summary_lan_rtsp.md`, `HANDOFF.md` |
