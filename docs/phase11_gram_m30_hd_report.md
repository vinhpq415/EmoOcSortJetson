# Báo cáo Đánh giá Phase 11 — GRAM-RTM `M-30-HD` (Cao tốc thực 5:13) & 4 Cải tiến Tổng quát

- **Nhánh Git:** `work/phase11-step2` (`HEAD: 1e38dd5`)
- **Nền tảng đo:** NVIDIA Jetson AGX Orin (`MAXN` + `jetson_clocks`), YOLOv5x TensorRT FP16 (`384×640`), `async_gpu=1`, `tracker_procs=1`, 4 luồng đồng thời (`120 FPS` tổng cầu).
- **Nguồn số liệu:** [`outputs/phase11_gram_m30_hd/summary_gram.md`](../outputs/phase11_gram_m30_hd/summary_gram.md), `summary_gram.csv`, `{config,summary,metrics,sysmon,pts_check}.json`.

---

## 1. Tóm tắt Điều hành (Executive Summary)

Để kiểm chứng hệ thống theo dõi đa luồng trên **dữ liệu giao thông thực 100% không cắt ghép** dài hơn 5 phút, hệ thống được đánh giá A/B **Trước GStreamer (`CV4`)** vs **Sau GStreamer (`GST4`)** trên tập cao tốc **GRAM-RTM `M-30-HD`** (`9,390` frames = `313.0s` @ `30 FPS`, `1200×720`, lọc đánh giá theo ROI chính thức `M-30-HD-map.jpg`).

Qua phân tích sâu đợt chạy đầu, **4 vấn đề kỹ thuật tổng quát** đã được phát hiện và khắc phục triệt để cho mọi tập dữ liệu/camera về sau:

| # | Vấn đề gốc (Trước vá) | Bản vá tổng quát | Kết quả đo thực tế trên Jetson Orin AGX |
| :---: | :--- | :--- | :--- |
| **1** | Co rút hộp Kalman khi `k >= 2` trên xe chạy dọc chiều sâu `1/Z` (`R_s / Q_vs = 100,000:1`) | Chuẩn hóa `kf_r_scale=1.0`, `kf_q_scale_vel=0.01` (`ocsort.py`, `tracker.py`) + cô lập `_multi_cache` | Đối chứng `GST4_75s_k2`: **HOTA `57.37 → 73.43` (`+16.06`)**, **MOTA `54.62% → 90.45%` (`+35.83`)**, **IDF1 `75.67% → 94.91%` (`+19.24`)**, giảm **88% FP** & **72% FN** |
| **2** | Ép cố định `--source_hw 360 640` (`16:9`) lên video `1200×720` (`5:3`) gây nén méo chiều cao `6.7%` | Tự động tính kích thước chẵn đẳng hướng `--source_hw 0 0` & `--tile_hw 0 0` + cảnh báo lệch `> 3%` | Tự chọn `384×640` cho `M-30-HD` (`360×640` cho `1080p`), xóa sạch lệch `LocA` giữa `GST4` vs `CV4` (`−1.0 → −0.17`) |
| **3** | Độ lệch `offset = 0.3s` (`9 frames`) cộng hưởng với `k = 2` (`9 % 3 == 0`) làm `p95` nhô lên `47.3 ms` | Bước lệch nguyên tố `--offset_step_frames 7` (`gcd(7, k+1)=1` với mọi `k=1..5`) | **100% `batch = 1`** trên cả `k=1, 2, 3`; cắt `p95` `k=2` từ **`47.0 → 25.3 ms`** (`75s`) và **`47.3 → 27.6 ms`** (`313s`) |
| **4** | `opencv_mp4v` (`65–70 ms/f`) chỉ ghi kịp `~15 FPS` làm video lưới `2×2` tua nhanh `2×`; cột `Disp Drop` gây hiểu nhầm | GStreamer phần cứng `gst_nvenc` (`6.9–8.2 ms/f`) + đổi chỉ số sang **`Out Video FPS`** | Video lưới `2×2` đạt **`29.4–30.1 FPS`** (đúng tốc độ thực `1×`), CPU max core giảm gần **50%** (`29–35% → 15.4–21.0%`), **`0.00%` drop**, `Tj <= 60.0°C`, `Throttle = NO` |

---

## 2. Dữ liệu & Kịch bản Thực nghiệm

- **Tập dữ liệu:** `GRAM-RTM M-30-HD` (`1200×720`, `30 FPS`, đường cao tốc M-30 Madrid, tốc độ phương tiện ~100 km/h, 5 lớp phương tiện `car/truck/van/big-truck/motorbike`, lọc đánh giá bằng mask ROI nhị phân `GRAM_M30_HD_roi.png` theo chuẩn `inROI.m`).
- **2 tải đo thực tế:**
  1. **Part 1 (`75s`, 4 clip rời nhau):** 4 luồng chạy đồng thời 4 đoạn không giao nhau `GRAM_M30_HD_c1..c4` (`2,250` frames/luồng, tổng `9,000` frames/lượt, phủ đủ 4 pha `mod 4 = {0,1,2,3}`).
  2. **Part 2 (`313s = 5:13`, video liền mạch):** 4 luồng chạy trọn `GRAM_M30_HD` (`9,390` frames/luồng, tổng `37,560` frames/lượt), giám sát `sysmon` theo cửa sổ `60s`.
- **2 cấu hình đối chiếu A/B:**
  - **Trước GStreamer (`CV4_*`):** `--source cv_file --display_backend opencv --tile_hw 540 960`
  - **Sau GStreamer (`GST4_*`):** `--source gst_file --source_hw 0 0 --display_backend auto --tile_hw 0 0` (tự giải ra `384×640` cho cả `NVDEC/VIC` và `NVENC`)
  - **Dùng chung:** `--mode realtime --async_gpu 1 --tracker_procs 1 --streams 4 --offset_step_frames 7 --policy periodic_est --k {1,2,3} --sysmon 1`.

```mermaid
flowchart LR
  S["4x MP4 1200x720 @ 30 FPS\n(stagger 7f = 0.233s)"] --> DEC["NVDEC + nvvidconv\n--source_hw 0 0 -> 384x640\n(0% distortion)"]
  DEC --> POL["SkipPolicy (periodic_est k=1..3)\n100% b=1 (no k=2 resonance)"]
  POL --> GPU["YOLOv5x TRT FP16 (async_gpu=1)\nPre 0.85ms | Infer 8.66ms | Post 4.85ms"]
  GPU --> TRK["4x OC-SORT Procs (tracker_procs=1)\nkf_r_scale=1.0, kf_q_scale_vel=0.01"]
  TRK --> ENC["TiledDisplaySink 2x2 (async)\n--tile_hw 0 0 (zero-resize)\nNVENC 7.8ms/f -> 29.6 FPS"]
```

---

## 3. Kết quả Thực nghiệm Đầy đủ trên Jetson Orin AGX

### 3.1. Bảng 1 — 4 Luồng × 4 Clip Rời Nhau `75s` (`GRAM_M30_HD_c1..c4`, `9,000` frames/lượt)

| Exp | Giai đoạn | k | Wall / Steady FPS | Drop (%) | Mean / p95 / p99 Lat (ms) | Source Read (ms/f) | Display Bg (ms/f, backend) | Out Video FPS | PTS Check | HOTA (±std) | LocA | MOTA | IDF1 | FP / FN | IDSW | GPU% / CPU max% / Pwr W / Tj°C |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CV4_75s_k1` | Trước GST | 1 | 118.9 / 120.0 | 0.03 | 18.9 / 37.6 / 39.9 | 2.71 | 65.99 (`opencv_mp4v`) | 15.3 | `24/24 (4/4 OK)` | 78.80 ± 1.09 | 85.59 | 94.05 | 96.86 | 172 / 261 | 0.5 | 43.9% / 35.0% / 33.2W / 54.2°C |
| `GST4_75s_k1` | **Sau GST** | 1 | 118.7 / 119.8 | **0.00** | 13.9 / **30.7** / 33.2 | 33.25 | **7.05** (`gst_nvenc`) | **30.1** | `24/24 (4/4 OK)` | **78.58 ± 0.80** | **85.42** | **94.06** | **96.80** | 173 / 260 | **0.5** | 50.4% / **20.2%** / 32.8W / 55.4°C |
| `CV4_75s_k2` | Trước GST | 2 | 118.9 / 120.0 | 0.02 | 13.0 / 32.4 / 34.8 | 2.68 | 65.33 (`opencv_mp4v`) | 15.4 | `-` | 73.78 ± 0.97 | 83.95 | 90.70 | 94.94 | 178 / 502 | 1.5 | 29.5% / 31.9% / 26.7W / 55.5°C |
| `GST4_75s_k2` | **Sau GST** | 2 | 118.7 / 119.8 | **0.00** | 9.8 / **25.3** / 27.7 | 33.25 | **7.40** (`gst_nvenc`) | **30.1** | `-` | **73.43 ± 0.86** | **83.78** | **90.45** | **94.91** | **178 / 519** | **1.0** | 34.2% / **18.9%** / **25.9W** / 55.0°C |
| `GST4_75s_k2_legacyKF` | _Đối chứng KF cũ_ | 2 | 118.7 / 119.8 | 0.00 | 9.8 / 25.1 / 27.4 | 33.25 | 7.33 (`gst_nvenc`) | 30.1 | `-` | _57.37 ± 0.94_ | _78.71_ | _54.62_ | _75.67_ | _1488 / 1834_ | _3.2_ | 33.3% / 18.4% / 25.9W / 55.2°C |
| `CV4_75s_k3` | Trước GST | 3 | 118.9 / 120.0 | 0.03 | 11.8 / 35.6 / 40.3 | 2.68 | 64.48 (`opencv_mp4v`) | 15.6 | `-` | 66.13 ± 1.26 | 83.57 | 80.45 | 89.31 | 168 / 1264 | 3.0 | 24.1% / 35.1% / 24.2W / 55.2°C |
| `GST4_75s_k3` | **Sau GST** | 3 | 118.7 / 119.8 | **0.00** | 9.7 / **28.4** / 33.0 | 33.25 | **6.92** (`gst_nvenc`) | **30.1** | `-` | **65.96 ± 1.26** | **83.47** | **80.50** | **89.20** | 157 / 1273 | 3.0 | 26.1% / **21.0%** / **22.8W** / 54.7°C |

### 3.2. Bảng 2 — 4 Luồng × Video Liền Mạch Thật `313s` (`GRAM_M30_HD`, `5:13`, `37,560` frames/lượt)

| Exp | Giai đoạn | k | Wall / Steady FPS | Drop (%) | Mean / p95 / p99 Lat (ms) | Display Bg (ms/f, backend) | Out Video FPS | PTS Check | HOTA (±std) | LocA | MOTA | IDF1 | FP / FN | IDSW | GPU% / CPU max% / Pwr W / Tj°C | 60s Max Drop (%) | Throttle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CV4_313s_k1` | Trước GST | 1 | 119.7 / 120.0 | 0.01 | 27.6 / 45.5 / 47.8 | 68.80 (`opencv_mp4v`) | 14.5 | `32/32 (4/4 OK)` | 78.62 ± 0.11 | 85.59 | 93.91 | 96.77 | 786 / 1062 | 1.5 | 40.7% / 28.2% / 33.1W / 60.2°C | 0.03 | `NO` |
| `GST4_313s_k1` | **Sau GST** | 1 | 119.7 / 120.0 | **0.00** | 13.8 / **29.5** / 31.6 | **8.20** (`gst_nvenc`) | **29.4** | `32/32 (4/4 OK)` | **78.19 ± 0.00** | **85.43** | **93.79** | **96.35** | 792 / 1088 | 4.0 | 50.7% / **16.3%** / 32.9W / 60.0°C | **0.00** | `NO` |
| `CV4_313s_k2` | Trước GST | 2 | 119.7 / 120.0 | 0.01 | 12.9 / 32.2 / 34.9 | 69.54 (`opencv_mp4v`) | 14.6 | `-` | 73.57 ± 0.10 | 83.97 | 90.45 | 94.96 | 790 / 2104 | 4.0 | 30.6% / 29.5% / 26.5W / 57.9°C | 0.03 | `NO` |
| `GST4_313s_k2` | **Sau GST** | 2 | 119.7 / 120.0 | **0.00** | 10.0 / **27.6** / 30.7 | **7.76** (`gst_nvenc`) | **29.6** | `-` | **73.20 ± 0.00** | **83.80** | **90.21** | **94.74** | 789 / 2177 | 5.0 | 34.4% / **15.4%** / **26.1W** / 56.7°C | **0.00** | `NO` |
| `CV4_313s_k3` | Trước GST | 3 | 119.7 / 120.0 | 0.01 | 12.9 / 37.7 / 42.2 | 65.11 (`opencv_mp4v`) | 15.4 | `-` | 65.95 ± 0.04 | 83.60 | 80.38 | 89.19 | 748 / 5196 | 8.5 | 22.2% / 29.2% / 23.8W / 56.5°C | 0.03 | `NO` |
| `GST4_313s_k3` | **Sau GST** | 3 | 119.7 / 120.0 | **0.00** | 9.7 / **28.8** / 32.9 | **7.83** (`gst_nvenc`) | **29.4** | `-` | **65.77 ± 0.00** | **83.39** | **80.54** | **89.04** | 776 / 5118 | 11.0 | 25.2% / **16.7%** / **22.6W** / 55.0°C | **0.00** | `NO` |

> **Ghi chú:** Với `gst_file` (`appsink sync=true`), cột `Source Read ≈ 33.25 ms/f` là thời gian chờ khóa nhịp `30 FPS`, không phải tải CPU decode. `HOTA ± 0.00` trên cả 3 lượt `GST4_313s_*` cho thấy cả 4 luồng chạy hoàn toàn tất định, không rớt dù chỉ 1/37,560 frame.

### 3.3. Bảng 3 — Phân rã 5 Khâu & Phân bố Batch (`GST4`, `--offset_step_frames 7`)

| Exp | Phân bố Batch | Pre / Infer / Post (`ms/batch`) | Det (`ms/f`) | Est (`ms/f`) | Track (`ms/f`) | IPC (`ms/f`) | Main Display (`ms/f`) | Bg NVENC (`ms/f`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GST4_75s_k1` | **100% `b=1`** (`4,500`) | `0.74 / 8.65 / 4.85` (`14.29`) | 7.15 | 0.74 | 2.54 | 0.19 | 0.04 | 7.05 |
| `GST4_75s_k2` | **100% `b=1`** (`3,000`) | `0.89 / 8.70 / 4.98` (`14.63`) | 4.88 | 1.22 | 1.94 | 0.17 | 0.04 | 7.40 |
| `GST4_75s_k3` | **100% `b=1`** (`2,252`) | `0.97 / 8.67 / 5.02` (`14.74`) | 3.69 | 2.18 | 2.36 | 0.15 | 0.03 | 6.92 |
| `GST4_313s_k2` | **100% `b=1`** (`12,520`) | `0.85 / 8.66 / 4.85` (`14.42`) | 4.81 | 1.23 | 1.94 | 0.17 | 0.03 | 7.76 |

---

## 4. Phân tích Chuyên sâu Tác động của 4 Bản vá

### 4.1. Trước vs Sau 4 Bản vá trên cùng dữ liệu `GRAM_M30_HD` (`GST4`, `313s`)

| Cấu hình (`313s`) | Chỉ số | Trước 4 bản vá (`legacyKF`, `360×640`, `offset=0.3s`) | Sau 4 bản vá (`newKF`, `384×640`, `step=7f`) | Chênh lệch (Delta) |
| :---: | :--- | :---: | :---: | :---: |
| **`GST4_313s_k1`** | HOTA / MOTA / IDF1 / LocA | `63.75 / 71.45 / 83.68 / 80.19` | **`78.19 / 93.79 / 96.35 / 85.43`** | **`+14.44 / +22.34 / +12.67 / +5.24`** |
| | `p95 Lat (ms)` / `IDSW` | `32.8 ms / 26.0` | **`29.5 ms / 4.0`** | **`−3.3 ms / −85% IDSW`** |
| **`GST4_313s_k2`** | HOTA / MOTA / IDF1 / LocA | `55.96 / 53.65 / 74.80 / 77.77*` | **`73.20 / 90.21 / 94.74 / 83.80`** | **`+17.24 / +36.56 / +19.94 / +6.03`** |
| | `p95 Lat (ms)` / `IDSW` | `47.3 ms / 22.5` | **`27.6 ms / 5.0`** | **`−19.7 ms / −78% IDSW`** |
| **`GST4_313s_k3`** | HOTA / MOTA / IDF1 / LocA | `51.22 / 52.97 / 73.49 / 76.93*` | **`65.77 / 80.54 / 89.04 / 83.39`** | **`+14.55 / +27.57 / +15.55 / +6.46`** |
| | `p95 Lat (ms)` / `IDSW` | `28.8 ms / 22.0` | **`28.8 ms / 11.0`** | **`0.0 ms / −50% IDSW`** |

*(\* `LocA` tham chiếu từ lượt `75s` tương ứng trước bản vá.)*

### 4.2. Vì sao độ chính xác tăng vượt bậc?
1. **Khử co rút hộp Kalman ở frame `SKIP`:** Trong OC-SORT gốc (`R_s = 10`, `Q_vs = 0.0001`), tỷ lệ `R_s / Q_vs = 100,000:1` khóa cứng vận tốc thu nhỏ diện tích `vs < 0` từ lúc xe ở gần. Khi bật skip, `kf.update()` thưa đi `k+1` lần khiến hộp bị co nhỏ liên tiếp rơi xuống `IoU < 0.5`. Hạ về `kf_r_scale = 1.0`, `kf_q_scale_vel = 0.01` giúp Kalman bám sát biến thiên phối cảnh `1/Z` thực tế, giảm **88% FP** và **72% FN** ở `k = 2`.
2. **Triệt tiêu hoàn toàn méo tỷ lệ khung hình:** `--source_hw 0 0` tính chính xác `384×640` cho `1200×720` (`5:3`) và `360×640` cho `1920×1080` (`16:9`), giúp `nvvidconv` thu phóng đẳng hướng 0% méo hình và không phải đệm viền xám dư thừa trên `GRAM_M30_HD`.
3. **Triệt tiêu cộng hưởng batch ở `k = 2`:** Bước lệch nguyên tố `7 frames` (`gcd(7, k+1) = 1` với `k = 1..5`) chuyển phân bố batch của `k = 2` từ `~50% b=3` sang **`100% b=1`** (`12,520/12,520` batch), kéo `p95` từ `47.3 ms` xuống `25.3–27.6 ms`.

---

## 5. Đối chiếu Liên kịch bản & Khuyến nghị Triển khai Production

| Bối cảnh camera | Đại diện | Cấu hình khuyến nghị | HOTA | MOTA | IDF1 | p95 Lat | Drop | Out Video FPS | Power / Tj max |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cao tốc tốc độ cao** (~100 km/h) | `GRAM M-30-HD` (`5:13`) | **`GST4` (`k = 1`)** — Ưu tiên độ chính xác tối đa | **78.19** | **93.79%** | **96.35%** | 29.5 ms | 0.00% | 29.4 FPS | 32.9W / 60.0°C |
| **Cao tốc tốc độ cao** (~100 km/h) | `GRAM M-30-HD` (`5:13`) | **`GST4` (`k = 2`)** — **Điểm ngọt cân bằng (Production)** | **73.20** | **90.21%** | **94.74%** | **27.6 ms** | **0.00%** | **29.6 FPS** | **26.1W / 56.7°C** |
| **Đô thị / giao lộ** (~30–50 km/h) | `VNTraffic` (`17s–350s`) | **`GST4` (`k = 2..3`)** — Tối ưu công suất & độ trễ | 70.38–72.05 | 81.17–83.15% | 83.82–84.96% | 30.4 ms | 0.00% | ~30 FPS | 22.5–25.2W / 55–59°C |

### Câu lệnh triển khai chuẩn cho mọi camera (đô thị & cao tốc)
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
*(Độ chính xác và độ ổn định đã qua cổng kiểm định offline `check_equivalence.py --mode kalman` `126/126` kịch bản và `34/34` unit test hồi quy.)*
