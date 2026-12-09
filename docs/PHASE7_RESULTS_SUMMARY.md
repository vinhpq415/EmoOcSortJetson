# Tổng kết Thực nghiệm & Chốt Cấu hình Production (Phase 6 – Phase 8)

Tài liệu này tổng hợp các kết quả thực nghiệm chính thức trên **Jetson Orin AGX** (`MAXN`, `jetson_clocks`, TensorRT FP16, Python 3.10, PyTorch 2.8, TensorRT 10.3) từ Phase 6 (`results/orin-phase6-acc1..3`) và Phase 7 (`results/orin-exp-res-1920x1088`, `results/orin-exp-oru-ab`), cùng cơ sở kỹ thuật cho cấu hình mặc định Production (Phase 8).

---

## 1. Cấu hình Production đã chốt (`tools/run_multi.py` mặc định)

| Tham số | Giá trị mặc định | Nguồn kiểm chứng | Lý do kỹ thuật |
|---|---:|---|---|
| `--imgsz` | `384 640` | Phase 6 A2 + Phase 7 Phép thử A | `1088×1920` với weights COCO-640 gây Scale-Domain Mismatch (FP tăng 2.95×–6.74×, HOTA tụt -11.8 đến -14.7, infer chậm ~6×, điện GPU 37–39 W). |
| `--tracker_procs` | `1` *(fallback `0` cho `ncc` / `async_gpu 0`)* | Phase 6 A1 | Loại bỏ nghẽn GIL trên ARM: 4 luồng giảm drop `8.47% → 0.10%`, `p95` `74.0 → 40.0 ms`, HOTA `64.33 → 70.00`; mở rộng được lên 5 luồng (`70.22`). |
| `--policy` / `--k` | `periodic_est` / `2` | Phase 6 A1 | Điểm tối ưu trên Orin cho 4–5 luồng 30 FPS (`k=2` giữ `HOTA ≥ 70.0`, 10 phút soak `throttle=False`, `p95 ~ 40 ms`). |
| `--skip_mode` | `V1` | Phase 3 / Phase 6 | Không cộng dồn `max_age` khi bỏ qua frame có chủ đích. |
| `--skip_oru` | `False` (`fast`) | Phase 7 Phép thử B | `True` (`exact`) làm tụt `-0.83` đến `-1.01` HOTA trên `AICC22-Custom`, chỉ tăng `+0.43` trên `VNTraffic` nhưng tốn `+78%` `track_ms` và `+7.3 ms` `p95`. |
| `--gpu_preprocess` / `--gpu_postprocess` | `1` / `1` | Phase 6 A2 + Phase 7 Phép thử A | Giảm ~60% preprocess và 45.6%–72.5% postprocess (batch 2–5), `IoU mean = 1.0000` so với CPU, giữ nguyên/tăng nhẹ HOTA. |
| `--async_gpu` / `--closed_form` | `1` / `1` | Phase 4 / Phase 6 | Chồng lấp GPU/CPU và tiến Kalman n-step khép kín qua các frame bị rơi. |
| Backend | TensorRT FP16 (`b1..b5`) | Phase 5 / Phase 6 A2 | Mỗi batch 1 engine cố định xây dựng trực tiếp trên Orin (`tools/export_engines.py`). |

---

## 2. Tổng hợp kết quả Phase 6 trên Jetson Orin AGX

### 2.1 Kiến trúc đa tiến trình tracker (`proc0` vs `proc1`) — Phase 6 A1
Nguồn: `origin/results/orin-phase6-acc1` (`outputs/phase6_acc1_20261206_223038`, `n = 3` lượt xen kẽ trên `VNTraffic` 1080p 30 FPS và `AICC22-Custom` 10 FPS).

| Cấu hình | `tracker_procs` | `drop%` | FPS | `p95` (ms) | `est` (ms/f) | `track` (ms/f) | HOTA |
|---|---:|---:|---:|---:|---:|---:|---:|
| `OFF_B1` (4 luồng offline) | 0 → 1 | 0.00 → 0.00 | 49.30 → 68.23 | — | 0.00 → 0.00 | 6.84 → 6.84 | 75.55 → 75.49 |
| `OFF_B3_k3_fast` (4 luồng offline) | 0 → 1 | 0.00 → 0.00 | 145.33 → 264.80 | — | 1.98 → 1.73 | 2.42 → 2.35 | 69.86 → 69.86 |
| `OFF_B3_k6_fast` (4 luồng offline) | 0 → 1 | 0.00 → 0.00 | 109.83 → 343.37 | — | 4.67 → 4.29 | 3.05 → 3.01 | 60.50 → 60.46 |
| `RT_B1` (4 luồng real-time) | 0 → 1 | 76.53 → 41.60 | 27.00 → 67.13 | 191.9 → 84.5 | 0.00 → 0.00 | 18.49 → 11.36 | 17.44 → 44.62 |
| `RT_B3_k1_fast` (4 luồng) | 1 | 0.10 | 115.00 | 37.90 | 1.00 | 3.83 | 73.47 ± 0.01 |
| **`RT_B3_k2_fast` (4 luồng)** | **0 → 1** | **8.47 → 0.10** | **105.43 → 115.00** | **74.03 → 40.00** | **1.71 → 1.51** | **3.01 → 2.83** | **64.33 → 70.00** |
| `RT_B3_k3_fast` (4 luồng) | 0 → 1 | 0.43 → 0.10 | 114.57 → 115.00 | 51.00 → 29.17 | 2.14 → 1.84 | 2.47 → 2.34 | 68.53 → 69.39 |
| `RT_B3_k4_fast` (4 luồng) | 0 → 1 | 4.10 → 0.10 | 110.37 → 115.00 | 67.70 → 44.20 | 3.20 → 2.63 | 2.78 → 2.47 | 62.45 → 66.57 |
| `RT_B3_k6_fast` (4 luồng) | 0 → 1 | 28.47 → 0.10 | 82.27 → 115.00 | 111.00 → 42.53 | 4.89 → 4.30 | 3.43 → 2.96 | 42.75 → 60.33 |
| **`RT5_B3_k2` (5 luồng, 150 FPS)** | **0 → 1** | **36.27 → 0.10** | **91.33 → 143.30** | **131.30 → 58.67** | **2.03 → 1.50** | **3.71 → 2.85** | **43.39 → 70.22** |
| `RT5_B3_k3` (5 luồng, 150 FPS) | 0 → 1 | 30.00 → 0.10 | 100.40 → 143.40 | 135.07 → 53.43 | 2.74 → 1.80 | 3.34 → 2.33 | 46.25 → 69.48 |
| `AICC22-Custom_RT_B3_k2_fast` (4 luồng) | 0 → 1 | 0.00 → 0.00 | 38.70 → 38.70 | 21.50 → 20.93 | 0.64 → 0.70 | 1.33 → 1.38 | 59.43 → 59.43 |
| `LONG_B3_k2` (10 phút soak, `n=1`) | 0 → 1 | 18.57 → 0.00 | — | 82.6 → 40.5 | — | — | — |

- Soak test 10 phút `LONG_B3_k2__proc1`: tỷ lệ rơi cửa sổ 60s tối đa `0.03%`, `p95` đầu → cuối `40.0 → 37.2 ms`, `Tj max = 62.7°C`, `throttle_suspected = False`.
- Lưu ý trong A1: tỷ lệ rơi `0.10%` ở 4–5 luồng (`2/2040` frame) đến từ **startup spike `122–128 ms`** làm rơi đúng 2 frame đầu của `s0` (`startup_dropped_first_5_total = 2.0`), đã được triệt tiêu ở Phase 8 (Mục 5).

### 2.2 Tăng tốc Detector GPU Pre/Postprocess (`batch 1..5`) — Phase 6 A2
Nguồn: `origin/results/orin-phase6-acc2` (`outputs/phase6_acc2/detect_breakdown.json`, 200 frame `VNTraffic`, `384×640` TensorRT FP16).

| Batch | CPU pre (ms) | GPU pre (ms) | Giảm pre | CPU infer / GPU infer (ms) | CPU post (ms) | GPU post (ms) | Giảm post | CPU total (ms / FPS) | GPU total (ms / FPS) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.01 | 1.60 | -60.1% | 8.47 / 8.43 | 3.68 | 3.50 | -4.9% | 16.16 / 62.5 | **13.52 / 74.0** |
| 2 | 7.59 | 2.97 | -60.9% | 14.43 / 14.26 | 6.81 | 3.70 | -45.6% | 28.83 / 69.7 | **20.93 / 95.5** |
| 3 | 11.04 | 4.36 | -60.5% | 19.95 / 19.66 | 9.85 | 3.92 | -60.2% | 40.84 / 73.6 | **27.93 / 107.5** |
| 4 | 14.42 | 5.93 | -58.9% | 26.02 / 25.76 | 12.69 | 4.06 | -68.0% | 53.13 / 75.4 | **35.75 / 111.9** |
| 5 | 17.76 | 7.34 | -58.7% | 32.02 / 31.75 | 15.45 | 4.24 | -72.5% | 65.23 / 76.7 | **43.33 / 115.3** |

- Đối chiếu độ chính xác CPU vs GPU (200 frame, `10,196` box khớp): `exact_count_match_rate = 1.0`, `iou_mean = 1.0000`, `iou_min = 1.0000`, `score_abs_diff_max = 0.0`.

### 2.3 Nguồn video thật (`GstFileSource` NVDEC & `RtspSource`) — Phase 6 A3
Nguồn: `origin/results/orin-phase6-acc3` (`outputs/phase6_acc3/`).
- `GST_B3k2_proc1` (4 luồng `nvv4l2decoder`): HOTA `69.99 ± 0.69`, MOTA `80.88`, IDF1 `83.72`, `p95 = 51.4 ms`, `pts_check = 4/4 matched (100%)`, `s1..s3` rơi `0` frame (`s0` rơi 2 frame đầu do startup spike trước khi có bản vá Phase 8).
- `RTSP_B3k2_proc1` (MediaMTX + 4 luồng `ffmpeg`, 30s): `wall = 30.07 s`, `p95 = 49.2 ms`, `orphan_tracker_processes_after_close = 0`. Xuất video minh hoạ qua `tools/render_tracks_video.py`.

---

## 3. Kết quả Phase 7 Phép thử A — Độ phân giải `384×640` vs `1088×1920` (1 luồng)
Nguồn: `origin/results/orin-exp-res-1920x1088` (`outputs/exp_res_20261208_162323`, commit `0981c8b`).

### 3.1 Detector breakdown (batch 1, `VNTraffic`)
| Độ phân giải | Mode | Pre (ms) | Infer (ms) | Post (ms) | Tổng (ms) | FPS | IoU mean (CPU vs GPU) |
|---|---|---:|---:|---:|---:|---:|---:|
| `384×640` | CPU | 4.00 | 8.52 | 3.60 | 16.12 | 62.5 | — |
| **`384×640`** | **GPU** | **1.58** | **8.43** | **3.47** | **13.49** | **74.2** | **1.0000** |
| `1088×1920` | CPU | 5.21 | 50.34 | 3.85 | 59.40 | 16.9 | — |
| `1088×1920` | GPU | 1.94 | 50.35 | 3.50 | 55.78 | 17.9 | 1.0000 |

### 3.2 Kết quả tracking 1 luồng (`--tracker_procs 1`)
| Thí nghiệm | Seq | Input HW | `drop%` | FPS | `det b1` (ms) | `p95` (ms) | HOTA | MOTA | FP | FN | IDSW | GPU mean (W) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `AICC22_OFF_B1` | AICC22-Custom | `384×640` | 0.00 | 54.9 | 14.53 | — | **65.39** | **48.27** | **503** | **110** | 0.0 | 20.25 |
| `AICC22_OFF_B1` | AICC22-Custom | `1088×1920` | 0.00 | 12.9 | 72.90 | — | 50.68 | -35.87 | 1485 | 125 | 0.0 | 35.71 |
| `AICC22_RT1_B1_gpu` | AICC22-Custom | `384×640` | 0.00 | 10.0 | 13.69 | 18.3 | **65.45** | — | — | 106 | 0.0 | — |
| `AICC22_RT1_B1_gpu` | AICC22-Custom | `1088×1920` | 0.00 | 10.0 | 56.49 | 62.5 | 50.69 | — | — | 125 | 0.0 | — |
| `VNTraffic_OFF_B1` | VNTraffic | `384×640` | 0.00 | 42.0 | 16.33 | — | **75.37** | **87.29** | **563** | **1426** | 44.0 | 17.46 |
| `VNTraffic_OFF_B1` | VNTraffic | `1088×1920` | 0.00 | 14.4 | 59.78 | — | 63.57 | 66.95 | 3792 | 1460 | 36.0 | 39.35 |
| `VNTraffic_RT1_B1_gpu` | VNTraffic | `384×640` | 0.39 | 29.9 | 14.10 | 22.7 | **74.87** | **86.58** | **552** | **1551** | 44.0 | 14.25 |
| `VNTraffic_RT1_B1_gpu` | VNTraffic | `1088×1920` | 55.29 | 13.4 | 57.06 | 105.6 | 30.75 | 30.18 | 1487 | 9655 | 28.0 | 37.08 |
| `VNTraffic_RT1_B3_k2_gpu` | VNTraffic | `384×640` | 0.39 | 29.9 | 14.75 | 24.9 | **71.31** | — | — | 2449 | 22.0 | — |
| `VNTraffic_RT1_B3_k2_gpu` | VNTraffic | `1088×1920` | 24.71 | 22.6 | 57.30 | 72.5 | 47.67 | — | — | 5697 | 31.0 | — |

**Kết luận Phép thử A:** Ngay tại Offline B1 (`drop = 0%`), dùng `1088×1920` trên weights `yolov5x.pt` (COCO-640) làm FP tăng vọt **2.95×** (`503 → 1485`, MOTA tụt `48.27 → -35.87`) trên `AICC22-Custom` và **6.74×** (`563 → 3792`, MOTA tụt `87.29 → 66.95`) trên `VNTraffic`, trong khi FN không cải thiện (`110 → 125`, `1426 → 1460`), kéo HOTA giảm `-11.80` đến `-14.71` điểm. Trên real-time 30 FPS, infer chậm ~6× (`50.35 ms` vs `8.43 ms`) khiến `RT1_B1` rơi `55.29%` và điện GPU tăng lên `37.1–39.4 W`. **Loại bỏ `1088×1920` và không thử `640×1280` với weights hiện tại; chốt `384×640` + `--gpu_preprocess 1 --gpu_postprocess 1`.**

---

## 4. Kết quả Phase 7 Phép thử B — A/B ORU (`--skip_oru False` fast vs `True` exact)
Nguồn: `origin/results/orin-exp-oru-ab` (`outputs/exp_oru_ab_20261208_165929`, commit `18d4857`).

### 4.1 Đối chiếu cặp Offline cache & Real-time Orin (`n = 3` ở real-time)
*(Cột `Δ = exact - fast`: dương ở HOTA/AssA/IDF1 là `exact` tốt hơn; dương ở `est`/`track`/`p95` là `exact` chậm hơn.)*

| Cấu hình | n | HOTA (fast → exact) | ΔHOTA | ΔAssA | ΔIDF1 | ΔIDSW | `est` ms (fast → exact) | `track` ms (fast → exact) | `p95` ms (fast → exact) | `drop%` |
|---|---:|---|---:|---:|---:|---:|---|---|---|---:|
| `OFF_CACHE_AICC22_k1` | 1 | 62.18 → 61.66 | -0.52 | -0.04 | +0.46 | 0.0 | 0.410 → 0.531 | 1.620 → 2.174 | — | 0.00 |
| `OFF_CACHE_AICC22_k2` | 1 | 59.43 → 58.60 | -0.83 | +0.17 | -0.16 | 0.0 | 0.570 → 0.674 | 1.177 → 1.722 | — | 0.00 |
| `OFF_CACHE_AICC22_k3` | 1 | 58.13 → 57.12 | -1.01 | +1.32 | -2.97 | 0.0 | 0.888 → 0.993 | 1.134 → 1.559 | — | 0.00 |
| `OFF_CACHE_VNTraffic_k2` | 1 | 69.64 → 70.06 | +0.42 | +0.41 | +0.05 | 0.0 | 1.397 → 1.778 | 2.543 → 4.748 | — | 0.00 |
| `OFF_CACHE_VNTraffic_k3` | 1 | 69.88 → 70.44 | +0.56 | +0.59 | +0.10 | 0.0 | 1.701 → 2.027 | 2.138 → 4.145 | — | 0.00 |
| `RT4_AICC22_B3_k2` | 3 | 59.43 → 58.60 | -0.83 | +0.17 | -0.16 | 0.0 | 0.700 → 0.837 | 1.374 → 1.901 | 20.9 → 22.5 | 0.00 |
| `RT4_AICC22_B3_k3` | 3 | 58.13 → 57.12 | -1.01 | +1.32 | -2.97 | 0.0 | 1.056 → 1.193 | 1.286 → 1.709 | 21.6 → 23.4 | 0.00 |
| **`RT4_VNTraffic_B3_k2`** | **3** | **70.00 → 70.43** | **+0.43** | **+0.43** | **+0.06** | **0.0** | **1.528 → 1.958** | **2.877 → 5.109** | **39.8 → 47.1** | **0.10** |
| `RT4_VNTraffic_B3_k3` | 3 | 69.39 → 69.86 | +0.48 | +0.41 | -0.05 | -0.2 | 1.855 → 2.273 | 2.364 → 4.417 | 28.8 → 38.0 | 0.10 |
| `RT5_VNTraffic_B3_k2` | 3 | 70.61 → 71.04 | +0.43 | +0.36 | +0.03 | -0.2 | 1.504 → 1.946 | 2.841 → 5.146 | 51.9 → 54.9 | 0.18 → 0.16 |

### 4.2 Micro-benchmark thuần tracker (`tools/bench_tracker.py`)
| `k` | `skip` mean (fast → exact, ms) | `update` mean (fast → exact, ms) | `live_tracks` mean (fast → exact) |
|---:|---|---|---|
| 1 | 16.486 → 17.867 (+8.4%) | 50.739 → 56.405 (+11.2%) | 410.59 → 410.19 |
| 2 | 15.070 → 16.139 (+7.1%) | 48.714 → 55.779 (+14.5%) | 387.02 → 386.93 |
| 3 | 13.885 → 14.695 (+5.8%) | 45.064 → 53.677 (+19.1%) | 360.83 → 360.98 |
| 6 | 10.936 → 11.492 (+5.1%) | 32.996 → 44.925 (+36.2%) | 291.66 → 292.02 |

**Kết luận Phép thử B:** `--skip_oru True` (`exact`) chỉ tăng `+0.43` HOTA trên `VNTraffic` (`IDF1` đổi `≤ 0.06`, `IDSW` không đổi `22.0`) nhưng làm **giảm `-0.83` đến `-1.01` HOTA** và tới `-2.97` IDF1 trên `AICC22-Custom`, đồng thời làm tăng `est_ms` `+28%`, `track_ms` `+78–87%` (`2.88 → 5.11 ms`) và kéo `p95` RT4 `k=2` từ `39.8 ms` lên `47.1 ms` (`+7.3 ms`). **Chốt `--skip_oru False` (ORU fast) làm mặc định toàn hệ thống (`DEFAULT_OCSORT["skip_oru"] = False`) và dừng hướng tối ưu thêm ORU.**

---

## 5. Khử Startup Spike `~122 ms` (Phase 8 WP1) & Nghiệm thu trên Orin

Ở mọi lượt đo Phase 6–7 trên Orin, `s1..s3` rơi `0` frame nhưng `s0` (`offset_s = 0.0`) bị `first_frame_latency ≈ 121.8–128 ms` làm rơi đúng 2 frame đầu (`2/2040 = 0.10%`). Hai nguyên nhân gốc đã được vá triệt để trong Phase 8:
1. **`emo_ocsort/detector.py`**: đưa `import torchvision.ops` lên đầu module và bổ sung `_warmup_postprocess()` dùng tensor tổng hợp vượt `conf_thres` trong `warmup()` để khởi tạo trước kernel `batched_nms` và đường rescale box.
2. **`emo_ocsort/multistream.py` & `tools/run_multi.py`**: tạo sẵn `ThreadPoolExecutor(max_workers=1)` và `mp.Pipe(duplex=False)` bền vững, đồng thời chạy `runner.warmup_runtime()` (gọi `det.warmup` ngay trong chính worker thread thực thi `det_job`) **trước** `self.t0 = time.perf_counter()`.

Kiểm chứng nhanh toàn bộ cấu hình Production sau khi merge `main` trên Jetson Orin AGX bằng 1 lệnh:

```bash
cd ~/emo/EmoOcSortJetson
git checkout main && git pull origin main
bash tools/jetson_final_smoke.sh
```
