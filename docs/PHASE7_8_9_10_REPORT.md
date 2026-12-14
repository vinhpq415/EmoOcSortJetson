# Báo cáo Tổng hợp & So sánh Kết quả Phase 7, Phase 8, Phase 9 và Phase 10
**Dự án:** EmoOcSortJetson — Theo dõi phương tiện đa luồng trên 1 GPU (`YOLOv5x` + `OC-SORT` + `EMO`)  
**Mục đích tài liệu:** Báo cáo kỹ thuật đầy đủ phục vụ làm slide thuyết trình & nghiệm thu (đầy đủ số liệu thực đo, phân tích phương án chọn/loại và giải thích đại lượng).  
**Thiết bị nghiệm thu:** NVIDIA Jetson Orin AGX (`sm_87`, 30 GB unified RAM, `MAXN` + `jetson_clocks`, TensorRT `10.3` FP16 `b1..b5`, PyTorch `2.8`, CUDA `12.6`, GStreamer NVDEC)  
**Tập dữ liệu chuẩn:** `VNTraffic` (`1920×1080`, 30 FPS, 510 frames) và `AICC22-Custom` (`1920×1080`, 10 FPS, 200 frames)  
**Xem trực quan trên trình duyệt:** [docs/PHASE7_8_9_10_COMPARISON.html](PHASE7_8_9_10_COMPARISON.html) · [outputs/comparison_vids/dual_video_player.html](../outputs/comparison_vids/dual_video_player.html)

---

## 1. Tổng quan công việc đã thực hiện ở Phase 8, Phase 9 và Phase 10

| Giai đoạn | Mục tiêu cốt lõi | Công việc kỹ thuật đã triển khai | Nguồn kết quả Orin |
|---|---|---|---|
| **Nền tảng Phase 6–7** *(Mốc đối chiếu)* | Chuyển sang TensorRT FP16, GPU pre/post, đa tiến trình `proc1`, kiểm định độ phân giải & ORU | - `tracker_procs=1` (tách GIL ARM): giảm drop `8.47% → 0.10%` (4 luồng), `36.27% → 0.10%` (5 luồng).<br>- GPU pre/postprocess: giảm ~60% pre và 45–72% post (`IoU=1.0000`).<br>- Nguồn `GstFileSource`/`RtspSource` NVDEC (`p95 = 49.2–51.4 ms`).<br>- Bác bỏ `1088×1920` COCO-640 (`HOTA` tụt `-11.8..-14.7`) và `skip_oru=True` (tụt HOTA `AICC22`). | `results/orin-phase6-acc1..3`, `results/orin-exp-*` |
| **Phase 8** (`tag: phase8`) | **Chốt Production & Triệt tiêu Cold-Start Spike** | - Đưa `torchvision.ops` lên đầu module + `_warmup_postprocess()` dùng synthetic boxes để khởi tạo trước CUDA kernel `batched_nms`.<br>- Chạy `MultiStreamRunner.warmup_runtime()` trong worker thread **trước** `t0` → xoá spike `122–128 ms` ở frame đầu `s0`.<br>- Chốt mặc định Production (`384×640`, `periodic_est k=2`, `tracker_procs=1`, `skip_oru=False`, `gpu_pre/post=1`, `async_gpu=1`, `closed_form=1`).<br>- Xây dựng cổng nghiệm thu 1 lệnh `tools/jetson_final_smoke.sh`. | `results/orin-phase8-smoke` |
| **Phase 9** (`tag: phase9`) | **Sửa Bug Tracking & Tối ưu Độ chính xác Đa FPS** | - **WP1 (Bug #1 — `det_frame_count`):** Tách bộ đếm kỳ detect khỏi `frame_count` để xoá khoảng mù mất sạch nhãn ở frame `4..9` khi bật skip.<br>- **WP1 (Bug #3 — Off-by-one):** Sửa lỗi cộng thừa `+1` chỉ số frame trong `tools/render_tracks_video.py`.<br>- **WP2 (`AFD` toàn cục):** Áp dụng Adaptive Forced Detection cho `periodic_est`/`reuse` → camera `< 15 FPS` (`AICC22` 10 FPS) tự giảm `k=2 → 0`.<br>- **WP2 (`R4` skip-aware confirmation):** Xác nhận sớm track mới trên luồng skip khi `score >= 0.45` (`skip_confirm_thresh=0.45`), giảm mạnh `FN` mà không tăng `FP`.<br>- **WP3:** Mở rộng `jetson_final_smoke.sh` thêm kịch bản `RT4_AICC22_B3_k2`. | `results/orin-phase9-smoke`, `sample_outputs/phase9_orin_smoke/` |
| **Phase 10** *(đã merge `main`)* | **Đối chiếu Slide VKIST & Tối ưu Nguồn Live GStreamer/NVDEC** | - Đánh giá hệ thống 11 kỹ thuật từ slide `VKIST_EdgeAI_2.pptx.pdf` + 7 điểm bổ sung trong `PHASE10.md`.<br>- **Mục #1 (`--reuse_buffers 1`):** Tái sử dụng tensor staging & letterbox trong `preprocess_gpu` (`bit_exact`, `max_diff=0.0`).<br>- **Mục #2 (`--source_hw 360 640`, opt-in):** Resize sớm `1080p → 360×640` ngay tại chip phần cứng VIC (`nvvidconv`) của Orin (giảm `88.9%` dữ liệu frame qua CPU/upload) và truyền `orig_hw` để scale ngược BBox về `1080p`.<br>- **Mục #3 (Fine-tune `YOLOv8/YOLO11`):** Hoãn sang phase sau theo quyết định người dùng. | `results/orin-phase10`, `sample_outputs/phase10_orin/`, `sample_outputs/phase10_smoke/` |

---

## 1.5. Chi tiết Phase 7 — Các phép thử loại trừ (`1088×1920` & A/B ORU `fast` vs `exact`)

Trước khi chốt cấu hình Production ở Phase 8, Phase 7 đã thực hiện **2 phép thử đối chứng lớn trên Jetson Orin AGX** để trả lời 2 câu hỏi kỹ thuật cốt lõi: *(A) Có nên tăng độ phân giải đầu vào YOLO lên gần Full HD `1088×1920` để bắt xe nhỏ tốt hơn không?* và *(B) Có nên bật cơ chế ORU đầy đủ (`skip_oru=True`) cho các frame bị EMO skip không?* Cả hai phương án đều được **đo thực tế và loại bỏ có bằng chứng**.

### A. Phép thử A — Độ phân giải đầu vào `384×640` vs `1088×1920` (1 luồng)
*Nguồn dữ liệu Orin: `results/orin-exp-res-1920x1088` (`outputs/exp_res_20261208_162323`, TensorRT FP16 GPU pre/post).*

#### 1) Tốc độ Detector thuần (Batch 1, `VNTraffic`)
| Độ phân giải | Đường xử lý | Pre (ms) | Infer (ms) | Post (ms) | Tổng (ms) | FPS tối đa |
|---|---|---:|---:|---:|---:|---:|
| **`384×640` (Chọn)** | GPU pre/post | **1.58** | **8.43** | **3.47** | **13.49** | **74.2 FPS** |
| `1088×1920` (Loại) | GPU pre/post | 1.94 | **50.35** *(chậm ~6×)* | 3.50 | **55.78** | **17.9 FPS** |

#### 2) Kết quả Tracking 1 luồng (`--tracker_procs 1`)
| Kịch bản | Input HW | `drop%` | FPS | `p95` (ms) | HOTA | MOTA | FP (báo giả) | FN (bỏ sót) | GPU Power |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `AICC22_OFF_B1` (offline) | **`384×640`** | 0.00% | 54.9 | — | **65.39** | **48.27** | **503** | **110** | 20.25 W |
| `AICC22_OFF_B1` (offline) | `1088×1920` | 0.00% | 12.9 | — | 50.68 *(-14.71)* | **-35.87** | **1485** *(2.95×)* | 125 *(tăng)* | 35.71 W |
| `VNTraffic_OFF_B1` (offline) | **`384×640`** | 0.00% | 42.0 | — | **75.37** | **87.29** | **563** | **1426** | 17.46 W |
| `VNTraffic_OFF_B1` (offline) | `1088×1920` | 0.00% | 14.4 | — | 63.57 *(-11.80)* | 66.95 | **3792** *(6.74×)* | 1460 *(tăng)* | 39.35 W |
| `VNTraffic_RT1_B1` (1×30 FPS) | **`384×640`** | 0.39% | 29.9 | 22.7 | **74.87** | **86.58** | **552** | **1551** | 14.25 W |
| `VNTraffic_RT1_B1` (1×30 FPS) | `1088×1920` | **55.29%** | 13.4 | **105.6** | **30.75** | 30.18 | 1487 | 9655 | 37.08 W |
| `VNTraffic_RT1_B3_k2` (1×30 FPS, skip) | **`384×640`** | 0.39% | 29.9 | 24.9 | **71.31** | — | — | 2449 | — |
| `VNTraffic_RT1_B3_k2` (1×30 FPS, skip) | `1088×1920` | **24.71%** | 22.6 | **72.5** | **47.67** | — | — | 5697 | — |

- **Phân tích nguyên nhân & Lý do LOẠI BỎ `1088×1920`:**
  1. **Lệch miền tỷ lệ huấn luyện (Scale-Domain Mismatch):** Weights `yolov5x.pt` được huấn luyện trên tập COCO ở kích thước chuẩn `640`. Khi ép chạy ở `1088×1920`, các anchor và receptive field bị lệch kích thước vật thể, sinh ra lượng báo giả **FP tăng vọt `2.95×` (`AICC22`) đến `6.74×` (`VNTraffic`)**, khiến `MOTA` rơi xuống âm (`-35.87`) và `HOTA` tụt `-11.80` đến `-14.71` điểm — trong khi **FN (bỏ sót) thậm chí còn tăng nhẹ** (`110→125`, `1426→1460`), hoàn toàn không đạt mục tiêu bắt xe nhỏ.
  2. **Vỡ ngân sách Real-time & Điện năng:** Thời gian infer tăng `~6×` (`8.43 → 50.35 ms`), ngay cả **1 luồng** 30 FPS đã rơi `24.7%–55.3%` frame (không thể mở rộng 4–5 luồng), còn công suất GPU tăng hơn gấp đôi (`17.5 → 39.4 W`).
  3. **Quyết định:** **LOẠI BỎ `1088×1920`** (và không thử `640×1280` với weights COCO-640); giữ cố định **`384×640`**.

---

### B. Phép thử B — A/B cơ chế ORU (`--skip_oru False` giữ nguyên `fast` vs `--skip_oru True` thay đổi `exact`)
*Nguồn dữ liệu Orin: `results/orin-exp-oru-ab` (`outputs/exp_oru_ab_20261208_165929`, `n = 3` lượt xen kẽ trên Orin).*

- **Giải thích 2 chế độ ORU (Observation-centric Re-Update trong OC-SORT):**
  - **Giữ nguyên (`--skip_oru False`, chế độ `fast`):** Khi frame bị bỏ qua có chủ đích do EMO skip (`k=2`), tracker chỉ ngoại suy Kalman nhanh, **không** chạy quy trình đóng băng/rã đông (`freeze/unfreeze`) và vòng lặp nội suy quỹ đạo ảo ORU.
  - **Thay đổi (`--skip_oru True`, chế độ `exact`):** Coi các frame EMO skip giống như bị khuất thật — đóng băng trạng thái Kalman trong các frame skip rồi kích hoạt vòng lặp nội suy ORU đầy đủ khi gặp frame detect tiếp theo.

| Kịch bản (`n=3` ở RT) | HOTA (`fast → exact`) | `ΔHOTA` | `ΔIDF1` | `ΔIDSW` | `est` ms (`fast → exact`) | `track` ms (`fast → exact`) | `p95` ms (`fast → exact`) |
|---|---|---:|---:|---:|---|---|---|
| `OFF_CACHE_AICC22_k2` | 59.43 → 58.60 | **-0.83** | -0.16 | 0.0 | 0.570 → 0.674 | 1.177 → 1.722 | — |
| `OFF_CACHE_AICC22_k3` | 58.13 → 57.12 | **-1.01** | **-2.97** | 0.0 | 0.888 → 0.993 | 1.134 → 1.559 | — |
| `RT4_AICC22_B3_k2` (4×10 FPS) | 59.43 → 58.60 | **-0.83** | -0.16 | 0.0 | 0.700 → 0.837 | 1.374 → 1.901 *(+38%)* | 20.9 → 22.5 |
| `RT4_AICC22_B3_k3` (4×10 FPS) | 58.13 → 57.12 | **-1.01** | **-2.97** | 0.0 | 1.056 → 1.193 | 1.286 → 1.709 *(+33%)* | 21.6 → 23.4 |
| **`RT4_VNTraffic_B3_k2` (4×30 FPS)** | 70.00 → 70.43 | +0.43 | +0.06 | 0.0 | 1.528 → 1.958 *(+28%)* | **2.877 → 5.109 (+77.6%)** | **39.8 → 47.1 (+7.3 ms)** |
| `RT5_VNTraffic_B3_k2` (5×30 FPS) | 70.61 → 71.04 | +0.43 | +0.03 | -0.2 | 1.504 → 1.946 *(+29%)* | **2.841 → 5.146 (+81.1%)** | 51.9 → 54.9 *(+3.0 ms)* |

- **Phân tích nguyên nhân & Lý do LOẠI BỎ `--skip_oru True` (`exact`):**
  1. **Không ổn định giữa các tập dữ liệu (được ít, mất nhiều):** Chỉ tăng nhẹ `+0.43` HOTA trên `VNTraffic` (`IDF1` gần như không đổi `≤ +0.06`, `IDSW` giữ nguyên), nhưng lại làm **giảm mạnh `-0.83` đến `-1.01` HOTA** và tụt tới **`-2.97` IDF1** trên `AICC22-Custom` (vì nội suy tuyến tính ORU trên bước nhảy thời gian dài ở camera 10 FPS tạo quỹ đạo giả sai hướng khi xe rẽ).
  2. **Đội nặng chi phí CPU & độ trễ đuôi (`p95`):** Làm chậm bước `track` tới **`+77.6% – 81.1%`** (`2.88 → 5.11 ms/frame`), tăng `est` `+28%`, đẩy `p95` 4 luồng vượt ngưỡng mục tiêu `40 ms` (`39.8 → 47.1 ms`).
  3. **Quyết định:** **LOẠI BỎ `--skip_oru True` (`exact`)**, giữ nguyên và chốt **`--skip_oru False` (`fast`)** làm mặc định Production.

#### Giải đáp 4 câu hỏi trọng tâm về ORU trong OC-SORT (dành cho phần Q&A / Slide)
1. **ORU trong OC-SORT có bị thay đổi không? Nếu thay đổi thì sao?**
   - **KHÔNG thay đổi bản thân thuật toán ORU (`freeze()` / `unfreeze()` trong `kalmanfilter.py`):** Công thức nội suy quỹ đạo ảo tuyến tính của OC-SORT gốc được **giữ nguyên 100%** khi một phương tiện thực sự bị che khuất hoặc detect hụt (`kf.observed == False`).
   - Điểm khác nhau giữa `--skip_oru False` (`fast`) và `--skip_oru True` (`exact`) **chỉ nằm ở điều kiện kích hoạt** trong `predict_skip()` (`ocsort.py:239-242`): với `fast`, frame bị EMO skip có chủ đích không gọi `kf.update(None)` (không đóng băng track đang được quan sát bình thường), mà chỉ ghi `history_obs.append(None)` để giữ đúng bộ đếm khoảng cách frame. Nếu chuyển sang `exact` (ép kích hoạt ORU cho cả frame skip), chi phí tracker tăng `+78–81%` và HOTA tụt tới `-1.01` trên `AICC22`.
2. **Nếu thay đổi ORU có phải là thay đổi OC-SORT không? Có tối ưu được ORU không?**
   - **Có** — nếu sửa thuật toán nội suy trong `unfreeze()` thì là thay đổi cốt lõi của OC-SORT, nên dự án chủ động **không sửa công thức ORU** để giữ tương đương toán học với OC-SORT gốc.
   - Về tối ưu tốc độ: dù vòng lặp `predict-update` trong `unfreeze()` có thể viết gọn hơn, **việc tối ưu nó không mang lại lợi ích thực tế** vì: (i) ở chế độ Production `skip_oru=False`, ORU chỉ chạy khi có che khuất thật (rất hiếm, không phải nút thắt); (ii) ở chế độ `skip_oru=True`, kể cả khi chạy nhanh hơn thì **vấn đề tụt HOTA (`-0.83..-1.01`) trên `AICC22`** vẫn còn nguyên. Do đó đã chốt dừng hướng tối ưu ORU.
3. **Không skip frame và có skip frame thì gọi ORU mấy lần?** *(Ví dụ trên 1 luồng `VNTraffic` 510 frames, trung bình $M \approx 25\text{–}30$ xe/frame)*:

| Chế độ chạy | Điều kiện gọi ORU (`unfreeze`) | Số lần gọi ORU trong 1 video 510 frames | Hệ quả lên thời gian `track` |
|---|---|---|---|
| **Không skip (`k = 0`)** *(OC-SORT gốc / `AFD` 10 FPS)* | Chỉ gọi khi 1 xe bị **che khuất / detect hụt thật** rồi xuất hiện lại | **0 lần** cho xe chạy bình thường; chỉ vài chục lần cho các ca che khuất thật | Rất thấp (chuẩn OC-SORT) |
| **Có skip (`k = 2`) + `skip_oru=False` (`fast` — Production)** | **Giống hệt không skip:** chỉ gọi khi xe bị che khuất/detect hụt thật tại frame detect | **0 lần** qua các nhịp EMO skip; chỉ vài chục lần cho các ca che khuất thật | Nhanh (`2.88 ms/frame`, `p95 = 33.2–39.8 ms`) |
| **Có skip (`k = 2`) + `skip_oru=True` (`exact` — Loại)** | Bị gọi ở **MỌI kỳ detect** cho **TẤT CẢ** $M$ track đang chạy (mỗi lần lặp `k+1 = 3` bước `update+predict`) | **$\approx 170 \times M \approx 4{,}200\text{–}5{,}100$ lần gọi ORU** (~13,000–15,000 phép Kalman update thừa!) | Chậm **+78–81%** (`5.11 ms/frame`, `p95` vọt `+7.3 ms`) |

### C. Bảng tổng hợp nhanh các phương án đã thử/đánh giá và LOẠI BỎ (Tóm tắt cho Slide)
| Phương án bị loại | Phase đánh giá | Lý do loại bỏ ngắn gọn (có số liệu) |
|---|---|---|
| Nâng input lên `1088×1920` (weights COCO-640) | Phase 7 A | Scale-Domain Mismatch: FP tăng `2.95×–6.74×`, HOTA tụt `-11.8..-14.7`, infer chậm `~6×`, 1 luồng đã rơi `24.7–55.3%`, GPU `39.4 W`. |
| Bật `--skip_oru True` (`exact` ORU khi skip) | Phase 7 B | Tụt `-0.83..-1.01` HOTA trên `AICC22`, làm chậm `track` `+78–81%`, đẩy `p95` 4 luồng `39.8 → 47.1 ms` (`+7.3 ms`). |
| Hạ `imgsz` xuống `256×256` / `320×320` | Phase 10 | Orin đã đạt `0%` drop ở `384×640` (`det_busy ~0.43`); hạ tiếp làm tụt thêm `DetA` vật thể nhỏ mà không có lợi tốc độ. |
| Đổi runtime sang OpenVINO / thay Kalman bằng Depth Correction | Phase 10 | OpenVINO cho CPU (kém xa TensorRT FP16 trên GPU Orin); tracker OC-SORT đã đạt `IDSW=0` trên `AICC22`. |

---

## 2. So sánh kết quả định lượng qua các Phase (Trên Jetson Orin AGX)

### 2.1. Chế độ `predecode` — Cổng nghiệm thu chuẩn (Phase 6 → 8 → 9 → 10)

#### A. `RT4_VNTraffic_B3_k2` (4 luồng × 30 FPS = 120 FPS demand)

| Chỉ số | Phase 6 A1 (`proc1`) | Phase 8 (`smoke`) | Phase 9 (`smoke`) | Phase 10 (`smoke`) | Biến thiên (P6 → P10) |
|---|---:|---:|---:|---:|---|
| **Startup drops (5f đầu)** | 2 | **0** | **0** | **0** | Xoá hoàn toàn |
| **First-frame lat max (ms)** | ~125 ms | 28.06 | 27.92 | **27.98** | **-77.6%** (xoá spike) |
| **Drop %** | 0.10% | **0.00%** | **0.00%** | **0.00%** | Đạt tuyệt đối 0% |
| **Throughput (FPS)** | 115.0 | 115.1 | 115.1 | **115.1** | Ổn định |
| **Latency `p95` (ms)** | 40.0 | 33.6 | 33.3 | **33.2** | **-6.8 ms (-17.0%)** |
| **HOTA** | 70.00 | 69.53 | **70.94** | **70.94** | **+0.94** (+1.41 từ P8) |
| **DetA / AssA** | — | 69.72 / 69.66 | **71.29 / 70.93** | **71.29 / 70.93** | +1.57 / +1.27 từ P8 |
| **MOTA / IDF1** | — | 80.94 / 83.17 | **83.05 / 84.20** | **83.05 / 84.20** | +2.11 / +1.03 từ P8 |
| **FN / IDSW** | — | 2436 / 22 | **2066 / 23** | **2066 / 23** | **-370 FN (-15.2%)** |
| **Orphans** | 0 | 0 | 0 | **0** | Sạch tuyệt đối |

#### B. `RT5_VNTraffic_B3_k2` (5 luồng × 30 FPS = 150 FPS demand)

| Chỉ số | Phase 6 A1 (`proc1`) | Phase 8 (`smoke`) | Phase 9 (`smoke`) | Phase 10 (`smoke`) | Biến thiên (P6 → P10) |
|---|---:|---:|---:|---:|---|
| **Drop %** | 0.10% | **0.00%** | **0.00%** | **0.00%** | Đạt tuyệt đối 0% |
| **First-frame lat max (ms)** | ~128 ms | 49.79 | 49.15 | **49.75** | Đạt ngưỡng `< 60 ms` |
| **Throughput (FPS)** | 143.3 | 143.5 | 143.5 | **143.5** | Ổn định |
| **Latency `p95` (ms)** | 58.67 | 55.6 | 55.6 | **55.7** | **-3.0 ms** |
| **HOTA** | 70.22 | 69.59 | **71.01** | **71.01** | **+1.42 từ P8** |
| **MOTA / IDF1 / FN** | — | 81.00 / 83.21 / 2424 | **83.10 / 84.24 / 2055** | **83.10 / 84.24 / 2055** | **-369 FN (-15.2%)** |

#### C. `RT4_AICC22_B3_k2` (4 luồng × 10 FPS = 40 FPS demand)

| Chỉ số | Phase 6 A1 (`k=2`, chưa AFD) | Phase 8 *(chưa vào gate)* | Phase 9 (`AFD k_eff=0`) | Phase 10 (`AFD k_eff=0`) | Biến thiên (P6 → P10) |
|---|---:|---|---:|---:|---|
| **Skip % thực tế** | 66.7% (`k=2`) | 66.7% | **0.0%** (`k_eff=0`) | **0.0%** (`k_eff=0`) | Tự tắt skip khi FPS < 15 |
| **Drop %** | 0.00% | — | **0.00%** | **0.00%** | Đạt tuyệt đối 0% |
| **Throughput (FPS)** | 38.7 | — | 38.7 | **38.7** | Ổn định |
| **Latency `p95` (ms)** | 20.9 | — | 25.6 | **25.5** | Sâu dưới ngưỡng `< 60 ms` |
| **HOTA** | 59.43 | — | **65.47** | **65.47** | **+6.04 điểm HOTA!** |
| **DetA / AssA / IDSW / FN** | — | — | **57.42 / 75.09 / 0 / 106** | **57.42 / 75.09 / 0 / 106** | `IDSW = 0` tuyệt đối |

> **Nhận xét P8 → P9 → P10 trên `predecode`:**
> - **Phase 8** đặt nền móng tốc độ (`0.00%` drop, xoá startup spike).
> - **Phase 9** tạo bước nhảy lớn về độ chính xác: `+1.41` HOTA trên `VNTraffic` (giảm `370` FN nhờ sửa Bug `det_frame_count` + `R4`) và `+6.04` HOTA trên `AICC22` (nhờ `AFD` toàn cục).
> - **Phase 10** bảo toàn **100% độ chính xác và tốc độ của Phase 9** (khớp tuyệt đối đến 2 chữ số thập phân ở cả 3 kịch bản, zero regression).

---

### 2.2. Chế độ nguồn Live thật `gst_file` NVDEC (4×30 FPS `VNTraffic`) — Đột phá của Phase 10

| Chỉ số | Phase 6 A3 (`GST_B3k2`, cũ) | Phase 10 `GST4_base` (1080p) | Phase 10 `GST4_src360p` (`--source_hw 360 640`) | Cải thiện (`GST4_base → src360p`) |
|---|---:|---:|---:|---|
| **Drop %** | 0.10% *(s0 rơi 2f)* | **0.00%** | **0.00%** | Giữ 0% |
| **`pts_check`** | 4/4 | **4/4** | **4/4** | Khớp 100% |
| **First-frame lat max (ms)** | ~125 ms | 29.97 | **20.11** | **-9.86 ms (-32.9%)** |
| **Latency mean (ms)** | — | 14.6 | **10.8** | **-3.8 ms (-26.0%)** |
| **Latency `p95` tổng (ms)** | 51.4 | 42.5 | **26.9** | **-15.6 ms (-36.7%)** |
| **Latency `p95` worst-stream (ms)** | 51.4 | 44.7 | **28.9** | **-15.8 ms (-35.3%)** |
| **Latency `p99` / `max` (ms)** | — | 45.2 / 50.6 | **29.8 / 38.2** | **-34.1% / -24.5%** |
| **GPU preprocess `b1` (ms)** | — | 2.03 | **0.73** | **-1.30 ms (-64.0%)** |
| **CPU `max_core_mean` (%)** | — | 27.73% | **18.43%** | **-9.3 điểm % (-33.5%)** |
| **Công suất tổng (CPU+GPU+SYS)** | — | 26.08 W | **24.67 W** | **-1.41 W (-5.4%)** |
| **PSS RAM max (MB)** | — | 1606 | **1469** | **-137 MB (-8.5%)** |
| **HOTA** | 69.99 | 70.94 | **70.93** | **Δ = -0.01 (bất biến)** |
| **MOTA / IDF1 / IDSW / FN** | 80.88 / 83.72 / — | 82.98 / 84.5 / 21 / 2084 | **82.98 / 84.5 / 21 / 2084** | **Trùng khớp 100%** |

- **Điểm nổi bật:** Trước Phase 10, khi chuyển từ `predecode` sang nguồn thật `gst_file`/`rtsp`, độ trễ `p95` bị đội lên `42.5–51.4 ms` do CPU phải gánh 4 luồng ảnh `1920×1080` (`6.22 MB/frame`). Với `--source_hw 360 640`, chip VIC `nvvidconv` thu gọn khung hình ngay sau NVDEC xuống `0.69 MB/frame` (`-88.9%`), kéo `p95` xuống **`26.9 ms`** (thấp hơn cả `predecode` `33.2 ms`!), giảm 1/3 tải CPU và `1.41 W` điện năng mà không đánh đổi độ chính xác.

#### Cách hiểu các video minh hoạ đa luồng (`*_s0.mp4` & Side-by-Side)
- Trong cả 2 kịch bản `GST4_base` và `GST4_src360p`, Jetson Orin AGX luôn chạy **đồng thời 4 luồng `VNTraffic` 30 FPS** (tổng nhu cầu `120 FPS`, lệch pha khởi chạy `0.0s / 0.25s / 0.5s / 0.75s`) qua **4 pipeline GStreamer + NVDEC độc lập**, và xuất ra **4 file tọa độ track riêng**: `raw/s0.txt`, `raw/s1.txt`, `raw/s2.txt`, `raw/s3.txt`. *(Tương tự, `RT5_VNTraffic` chạy đồng thời 5 luồng `s0..s4`, tổng `150 FPS`).*
- Khi xuất video kiểm tra trực quan (`GST4_src360p_s0.mp4`, `GST4_base_s0.mp4`), màn hình hiển thị **1 luồng đại diện (`s0`)** (hoặc ghép 2 khung cạnh nhau trong file `*_sbs.mp4`), nhưng toàn bộ BBox và ID trong video đó là **kết quả thật được sinh ra khi GPU đang gánh đủ 4 luồng 30 FPS song song** (`drop = 0.00%` trên cả 4 luồng).

---

### 2.2.5. Kiểm toán kết quả `0.00%` drop, biên an toàn độ trễ & giới hạn artifact

1. **Xác nhận bằng số nguyên `frames_dropped` (không chỉ dựa trên `%` làm tròn):**
   - Trong toàn bộ artifact Phase 8–10 (`sample_outputs/phase9_orin_smoke/`, `sample_outputs/phase10_smoke/`, `sample_outputs/phase10_orin/`), trường nguyên `frames_dropped` đều bằng **`0`** (`2040/2040` ở 4 luồng `VNTraffic`, `2550/2550` ở 5 luồng `VNTraffic`, `800/800` ở 4 luồng `AICC22-Custom`), và ở live `gst_file` có `frames_read = 510/luồng`, `pts_fallback_count = 0`, `pts_check = 4/4`.
2. **Tại sao `p95 > 33.3 ms` nhưng vẫn `0` drop — và biên an toàn (`headroom`) thực tế:**
   - Theo cơ chế real-time trong `emo_ocsort/multistream.py`, một frame chỉ bị bỏ rơi khi frame `i+2` đã kịp đến trong lúc frame `i` chưa xử lý xong (`latency >= 2 × 33.33 ms = 66.67 ms` ở 30 FPS). Với `periodic_est k=2`, chỉ 1/3 frame là detect, còn 2 frame kế tiếp là skip (`~1.5 ms/frame`), nên miễn `latency_ms_max < 66.67 ms`, hàng đợi được xả sạch ngay trước frame `i+2`.
   - Đối chiếu `latency_ms_max` thực đo:
     - **4 luồng `VNTraffic` (`predecode` `RT4`):** `max = 39.0–39.6 ms` → biên an toàn rộng **`~27 ms`**.
     - **4 luồng Live NVDEC (`GST4_base` / `GST4_src360p`):** `max = 37.3–50.6 ms` / `38.2–41.3 ms` → biên an toàn **`16.1–29.4 ms` / `25.4–28.5 ms`**.
     - **5 luồng `VNTraffic` (`predecode` `RT5`):** `max = 61.0–63.4 ms` → biên an toàn **mỏng (`3.3–5.7 ms`)**.
     - **5 luồng Live NVDEC (`GST5_src360p`, `--source_hw 360 640`, TRT FP16, commit `afa35da`):** `0/2550` drop, `p95 = 41.8 ms`, `max = 48.4 ms` → biên an toàn mở rộng lên **`+18.3 ms`** nhờ chip VIC giảm tải copy/preprocess và nhịp phát PTS đều giữa 5 luồng.
3. **Tách bạch nguyên nhân tăng `HOTA` qua 2 chặng giảm drop:**
   - **Chặng 1 — Giảm drop lớn (`41.47% → 7.99% → 0.10%`, Phase 5 → Phase 6 A1):** Đây là chặng giảm drop trực tiếp kéo `HOTA` tăng mạnh nhờ xóa bỏ sót `FN`: 4 luồng `VNTraffic` tăng `39.12 → 64.85 → 70.00` (`+25.73` rồi `+5.67` so với `proc0` `64.33`); 5 luồng `RT5` tăng `43.39 → 70.22` (`+26.83`).
   - **Chặng 2 — Xóa 2 frame drop khởi động (`0.10% → 0.00%`, Phase 6 → Phase 8 → Phase 9):** Xóa 2 frame drop đầu ở Phase 8 không tự làm tăng `HOTA` (thậm chí giảm nhẹ `70.00 → 69.53` do cả 4 luồng đồng pha và làm lộ đầy đủ Bug #1 `frame 4..9`); bước nhảy tiếp theo `+1.41` (`VNTraffic`) và `+6.04` (`AICC22`) ở Phase 9 đến từ sửa bug tracking (`det_frame_count`, `R4`, `AFD`).
4. **Nghiệm thu bản vá kiểm toán trên Jetson Orin AGX (commit `afa35da`, nhánh `results/orin-audit-afa35da`, TensorRT FP16):**
   - Bản vá kiểm toán (`5255b98` + `afa35da`, 27/27 unit tests pure-Python pass) đã xử lý triệt để các giới hạn của artifact cũ: giữ nguyên `frames_dropped` & `drop_ratio` không làm tròn sớm, kiểm định mẫu số (`denominator.status`), tách `source_missing` vs `processing_dropped` trong phạm vi `[1, expected_n]`, phân biệt `unread_frames_overwritten` (đã sửa từ `509` về đúng `0`) với `latest_slot_updates`, và kiểm tra độ tin cậy chỉ số PTS (`pts_reliable`, `duplicate_idx_dropped`, `frame_index_reliable`).
   - **Kết quả kiểm toán thực đo trên Jetson Orin AGX (`outputs/gst_audit_trt_20261214_224057/`):**

| Kịch bản (`gst_file`, TRT FP16, `afa35da`) | `frames_dropped` | `src_miss` / `proc_drop` | `max_gap` | `unread_ovr` / `slot_upd` | `idx_ok` / `pts_check` | `denom_status` (`reliable`) | `p95` / `max` (ms) | FPS | HOTA |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| **`GST4_base`** (4×30 FPS, 1080p) | **0 / 2040** | 0 / 0 | **0** | **0** / 509 | **1** / 4/4 | `verified_with_metadata_warning` (`True`*) | 30.2 / **37.3** | 114.0 | **70.93** |
| **`GST4_src360p`** (4×30 FPS, VIC 360p) | **0 / 2040** | 0 / 0 | **0** | **0** / 509 | **1** / 4/4 | `verified_with_metadata_warning` (`True`*) | 35.2 / **41.3** | 114.1 | **70.93** |
| **`GST5_src360p`** (5×30 FPS, VIC 360p) | **0 / 2550** | 0 / 0 | **0** | **0** / 509 | **1** / 4/4 | `verified_with_metadata_warning` (`True`*) | **41.8** / **48.4** | **142.3** | **70.94** |

   *\*Cảnh báo metadata duy nhất là `seq_length_metadata(500)!=expected_frames(510)` do file `sequences.json` ghi `500` trong khi video thật `probed_video_frames = actual_frames_read = observed_frames = 510` trên mọi luồng (`pts_fallback = 0`, `duplicate_idx_dropped = 0`).*

---

### 2.3. Tài nguyên hệ thống, Công suất & Nhiệt độ trên Jetson Orin AGX

| Kịch bản | Phase | `det_busy` | CPU `max_core` | RAM max (MB) | PSS max (MB) | `VDD_GPU_SOC` | `VDD_CPU_CV` | `VIN_SYS_5V0` | Tổng công suất | `Tj max` (°C) | Throttle |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `RT4_VNTraffic` | P8 | 0.433 | 14.8% | 6938 | 4525 | 16.34 W | 2.38 W | 4.76 W | 23.48 W | 48.2 | 0 |
| `RT4_VNTraffic` | P9 | 0.428 | 16.4% | 6887 | 4513 | 16.00 W | 2.34 W | 4.73 W | 23.07 W | 47.0 | 0 |
| `RT4_VNTraffic` | P10 | 0.429 | **11.2%** | 7238 | 4530 | 16.01 W | 2.34 W | 4.73 W | 23.08 W | 48.9 | 0 |
| `RT5_VNTraffic` | P9 | 0.427 | 16.7% | 7050 | 4568 | 18.61 W | 2.33 W | 4.98 W | 25.92 W | 48.1 | 0 |
| `RT5_VNTraffic` | P10 | 0.428 | 17.8% | 7310 | 4568 | 18.79 W | 2.34 W | 5.01 W | 26.14 W | 50.5 | 0 |
| `RT4_AICC22` | P10 | 0.391 | 16.5% | 4709 | 1968 | 15.99 W | 1.63 W | 4.53 W | 22.15 W | 50.2 | 0 |
| `GST4_base` (live) | P10 | 0.505 | 27.7% | 4302 | 1606 | 16.95 W | 3.51 W | 5.62 W | 26.08 W | 48.6 | 0 |
| **`GST4_src360p` (live)** | **P10** | 0.517 | **18.4%** | **4173** | **1469** | **16.62 W** | **2.93 W** | **5.12 W** | **24.67 W** | 49.1 | **0** |
| **`GST5_src360p` (live, 5ch)** | **P10 (`afa35da`)** | **0.590** | **18.9%** | **4447** | **1546** | **19.39 W** | **3.20 W** | **5.51 W** | **28.10 W** | **52.0** | **0** |

---

## 3. Giải thích chi tiết các đại lượng đánh giá

### 3.1. Nhóm chỉ số Độ chính xác Tracking (MOT / TrackEval)
- **`HOTA` (Higher Order Tracking Accuracy — 0..100, càng cao càng tốt):** Chỉ số tổng hợp chuẩn hiện đại của TrackEval, cân bằng cả độ chính xác phát hiện (`DetA`) lẫn độ chính xác gắn kết quỹ đạo (`AssA`) theo công thức $\text{HOTA} = \sqrt{\text{DetA} \times \text{AssA}}$.
- **`DetA` (Detection Accuracy — 0..100, cao hơn tốt hơn):** Đo chất lượng phát hiện đối tượng (khớp BBox với Ground Truth, phạt cả bỏ sót `FN` và báo giả `FP`).
- **`AssA` (Association Accuracy — 0..100, cao hơn tốt hơn):** Đo độ bền và độ nhất quán của ID theo thời gian (xe không bị đổi ID, không bị gãy quỹ đạo).
- **`MOTA` (Multiple Object Tracking Accuracy — cao hơn tốt hơn):** Chỉ số kinh điển tính dựa trên tổng lỗi `FP + FN + IDSW` chia cho tổng số đối tượng GT; nhạy mạnh với `FP` và `FN`.
- **`IDF1` (ID F1-Score — 0..100, cao hơn tốt hơn):** Tỉ lệ trung bình điều hoà giữa số frame gán đúng ID và tổng số frame GT/dự đoán; đánh giá khả năng giữ nguyên ID xuyên suốt video.
- **`IDSW` (ID Switches — càng thấp càng tốt):** Số lần một phương tiện đang chạy bị hệ thống đổi sang một ID mới.
- **`FN` (False Negatives — càng thấp càng tốt):** Số lần bỏ sót phương tiện thật có trong Ground Truth (bao gồm cả độ trễ nhận nhãn xe mới).
- **`FP` (False Positives — càng thấp càng tốt):** Số khung dự đoán sai (báo nhầm nền hoặc trùng lặp không có xe thật).

### 3.2. Nhóm chỉ số Hiệu năng Real-time & Độ trễ
- **`frames_dropped` & `drop%` (`drop_ratio`):** Số nguyên và tỷ lệ khung hình chưa được xử lý so với tổng số khung kỳ vọng (mục tiêu Production: **`frames_dropped = 0`**, `0.00%`). Luôn đối chiếu số nguyên `frames_dropped` (tránh làm tròn `1/2040 = 0.049%` thành `0.0%`) và kiểm tra trạng thái mẫu số `denominator.status` khi chạy nguồn live.
- **`startup_drops` (5 frame đầu):** Số frame bị rơi ngay lúc khởi động ở 5 frame đầu tiên (dùng để phát hiện cold-start spike).
- **`first_frame_latency` (ms):** Độ trễ xử lý của frame đầu tiên ở từng luồng (mốc đánh giá hiệu quả warmup trước `t0`).
- **`latency_mean`, `p95`, `p99`, `max` (ms):** Độ trễ từ lúc frame đến cho đến khi có kết quả track; trong đó **`p95`** (phân vị thứ 95) và **`p99`** phản ánh độ ổn định thực tế ở đuôi phân phối (tail latency) — quan trọng hơn nhiều so với trung bình.
- **`throughput_fps` vs `demand_fps`:** Tổng số frame/giây hệ thống xử lý được trên tất cả các luồng so với tổng nhu cầu đầu vào (ví dụ 4 luồng × 30 FPS = `120 FPS`).
- **`det_busy_ratio` (0..1):** Tỷ lệ thời gian GPU detector bận; giá trị `0.39–0.52` nghĩa là GPU mới dùng khoảng 40–52% công suất, vẫn còn dư địa lớn.
- **`skip%` (`skip%_of_processed`):** Tỷ lệ frame được nội suy nhanh bằng Kalman (`EMO`) thay vì chạy YOLO; với `periodic_est k=2` là `66.7%` (detect 1/3 frame), còn khi `AFD` kích hoạt cho camera `10 FPS` là `0.0%` (detect 100%).
- **`pts_check` (`checked / matched`):** Phép kiểm tra độ chính xác ánh xạ dấu thời gian `PTS` của GStreamer NVDEC về đúng số thứ tự frame gốc (`4/4` = không lệch khung trên cả 4 luồng).

### 3.3. Nhóm chỉ số Phần cứng & Ổn định Jetson Orin AGX (`sysmon`)
- **`max_core_mean_pct` (%):** Mức sử dụng trung bình của nhân CPU bận nhất trong suốt phiên chạy (phát hiện nghẽn đơn luồng/GIL).
- **`RAM max` & `PSS max` (MB):** `RAM max` là tổng bộ nhớ toàn hệ điều hành; `PSS` (Proportional Set Size) là bộ nhớ thực tế riêng tiến trình tracking + worker chiếm dụng (trên Orin 30 GB, `1.5–4.6 GB` rất nhẹ).
- **`VDD_GPU_SOC`, `VDD_CPU_CV`, `VIN_SYS_5V0` (W):** Công suất tiêu thụ thực tế trên 3 đường nguồn chính của bo mạch Jetson Orin AGX (GPU/SoC, CPU/CV/VIC, và nguồn hệ thống 5V).
- **`Tj max` (°C) & `throttle_suspected`:** Nhiệt độ tiếp giáp (junction) cao nhất đo được trên chip SoC; `throttle_suspected = 0` xác nhận hệ thống không hề bị giảm xung do quá nhiệt (ngưỡng an toàn Orin là `< 80 °C`, thực đo chỉ `47–50.5 °C`).
- **`orphans` (`orphan_tracker_processes_after_close`):** Số tiến trình worker OC-SORT còn sót lại sau khi kết thúc chương trình (bắt buộc `= 0` để tránh rò rỉ tài nguyên).

---

## 4. Kết quả tổng (Baseline cuối trên nhánh `main` sau Phase 10)

### 4.1. Cấu hình Production chính thức
- **Detector:** `YOLOv5x` COCO `384×640`, TensorRT `10.3` FP16 static batch `b1..b5`, `gpu_preprocess=1`, `gpu_postprocess=1`, `reuse_buffers=1`.
- **Tracker & EMO:** `OC-SORT` (`det_thresh=0.3`, `skip_mode=V1`, `skip_oru=False`, `det_frame_count`, `skip_confirm_thresh=0.45`), `periodic_est k=2` + `AFD` toàn cục (`fps < 15 → k=0`), `closed_form=1`.
- **Thực thi đa luồng:** `async_gpu=1`, `tracker_procs=1` (tách GIL bằng `mp.Pipe`, warmup worker & CUDA kernel trước `t0`), giới hạn `OPENBLAS/OMP/cv2 threads = 1`.
- **Nguồn live GStreamer/RTSP (Khuyến nghị Phase 10):** Bật `--source_hw 360 640` để dùng chip VIC `nvvidconv` resize sớm và giữ `orig_hw` scale ngược BBox về `1080p`.

### 4.2. Chỉ số tổng đạt được trên Jetson Orin AGX
- **4 luồng 30 FPS (`VNTraffic` — `predecode`):** `0/2040` (`0.00%`) drop, `115.1 FPS`, `first_lat 27.98 ms`, `p95 33.2 ms` (`max 39.6 ms`), **`HOTA 70.94`**, `MOTA 83.05`, `IDF1 84.20`, `~23.1 W`, `Tj 48.9 °C`.
- **5 luồng 30 FPS (`VNTraffic` — `predecode`):** `0/2550` (`0.00%`) drop, `143.5 FPS`, `first_lat 49.75 ms`, `p95 55.7 ms` (`max 61.0 ms`, biên an toàn mỏng `~5.7 ms` so với ngưỡng `66.67 ms`), **`HOTA 71.01`**, `MOTA 83.10`, `IDF1 84.24`, `~26.1 W`, `Tj 50.5 °C`.
- **4 luồng 10 FPS (`AICC22-Custom` — `predecode`):** `0/800` (`0.00%`) drop, `38.7 FPS`, `first_lat 22.99 ms`, `p95 25.5 ms` (`max 26.7 ms`), **`HOTA 65.47`**, `AssA 75.09`, **`IDSW 0`**, `~22.2 W`, `Tj 50.2 °C`.
- **4 luồng 30 FPS nguồn Live NVDEC (`VNTraffic` — `gst_file --source_hw 360 640`):** `0/2040` (`0.00%`) drop, `pts_check 4/4`, `114.2 FPS`, `first_lat 20.11 ms`, **`p95 26.9 ms`** (worst-stream `28.9 ms`, `max 38.2 ms`), **`HOTA 70.93`**, CPU `18.4%`, `~24.7 W`, PSS `1469 MB`.
- **5 luồng 30 FPS nguồn Live NVDEC (`VNTraffic` — `gst_file --source_hw 360 640`, kiểm toán `afa35da`):** `0/2550` (`0.00%`) drop (`src_missing=0`, `proc_dropped=0`, `max_gap=0`, `idx_ok=1`, `pts_check 4/4`), **`142.3 FPS`**, `first_lat 20.96 ms`, **`p95 41.8 ms`** (`max 48.4 ms`, biên an toàn **`+18.3 ms`**), **`HOTA 70.94`**, `det_busy 0.590`, CPU `18.9%`, `~28.1 W`, PSS `1546 MB`, `Tj 52.0 °C`.

---

## 5. Kết luận tổng
1. **Hoàn thiện trọn vẹn chuỗi tối ưu Hệ thống → Thuật toán → Đường ống nguồn Live (Phase 8 → 9 → 10):**
   - **Phase 8** chốt kiến trúc real-time ổn định (`0.00%` drop ở 4–5 luồng, xoá sạch cold-start spike `122 ms`).
   - **Phase 9** giải quyết dứt điểm các lỗi tracking (`det_frame_count`, `render_tracks_video`) và bài toán đa FPS (`AFD` + `R4`), nâng `HOTA` lên `70.94–71.01` (`VNTraffic`) và `65.47` (`AICC22`, `+6.04` điểm, `IDSW=0`).
   - **Phase 10** giải quyết triệt để nút thắt băng thông khi chạy nguồn video thật GStreamer/NVDEC: `--source_hw 360 640` kéo `p95` live 4 luồng giảm **36.7%** (`42.5 → 26.9 ms`), giảm **33.5%** tải CPU và **`1.41 W`** điện năng mà giữ nguyên chất lượng tracking (`ΔHOTA = -0.01`); đồng thời mở rộng thành công sang **5 luồng live 30 FPS (`GST5_src360p`)** vẫn đạt **`0/2550` drop**, `p95 = 41.8 ms` (`max = 48.4 ms`), `HOTA = 70.94`, đã kiểm toán đầy đủ qua bản vá `afa35da`.
2. **Độ tin cậy vận hành cao:** Toàn bộ cổng kiểm định không hồi quy (`jetson_final_smoke.sh`) và kiểm toán live (`gst_audit_trt`, `denom_status = verified_with_metadata_warning`, `idx_ok = 1`, `unread_overwritten = 0`) PASS 100%, `0` tiến trình mồ côi, `0` thermal throttling (`Tj <= 52.0 °C`), GPU mới sử dụng `~39–59%` công suất.
3. **Hướng phát triển tiếp theo (Phase sau — đã hoãn có chủ đích):** Nút thắt duy nhất còn lại là `DetA = 57.42` đối với vật thể nhỏ ở xa trên `AICC22-Custom` (do dùng `YOLOv5x` pretrained COCO). Khi có nhu cầu nâng tiếp `HOTA` trên tập camera góc rộng/xe máy Việt Nam, hướng đi đúng đắn là **fine-tune `YOLOv8m/l` hoặc `YOLO11m/l` trực tiếp ở `384×640`** trên dữ liệu giao thông Việt Nam và export lại 5 TensorRT engines `b1..b5`.
