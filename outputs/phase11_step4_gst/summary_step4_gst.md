# Phase 11 — Stage 2 Summary (GStreamer End-to-End Pipeline, `offset = 0.3s`, `k = 0..5`)

## 1. Bảng 1 — GStreamer 1 Luồng (`GST1_k0` .. `GST1_k5`)

| Exp | k | Batch Hist | Wall / Steady FPS | Drop (%) | Mean / p95 Lat (ms) | Source Read/Pacing (ms/f) | Display Bg (ms/f, backend) | HOTA | MOTA | IDF1 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GST1_k0` | 0 | `{"1":510}` | 29.8 / 29.8 | 0.00 | 22.1 / 24.6 | 33.22 | 3.97 (`gst_nvenc`) | 74.37 | 86.85 | 83.21 |
| `GST1_k1` | 1 | `{"1":255}` | 29.8 / 29.8 | 0.00 | 13.5 / 25.4 | 33.22 | 3.69 (`gst_nvenc`) | 73.56 | 85.24 | 84.30 |
| `GST1_k2` | 2 | `{"1":170}` | 29.8 / 29.8 | 0.00 | 10.5 / 25.9 | 33.21 | 3.54 (`gst_nvenc`) | 70.93 | 82.98 | 84.50 |
| `GST1_k3` | 3 | `{"1":128}` | 29.8 / 29.8 | 0.00 | 9.1 / 26.5 | 33.21 | 3.60 (`gst_nvenc`) | 71.80 | 81.93 | 85.65 |
| `GST1_k4` | 4 | `{"1":102}` | 29.8 / 29.8 | 0.00 | 9.6 / 29.7 | 33.23 | 3.41 (`gst_nvenc`) | 68.37 | 76.73 | 81.84 |
| `GST1_k5` | 5 | `{"1":85}` | 29.8 / 29.8 | 0.00 | 10.9 / 35.6 | 33.22 | 3.25 (`gst_nvenc`) | 65.80 | 70.76 | 77.95 |

> _Ghi chú: Với `--source gst_file` (`appsink sync=true`), cột `Source Read/Pacing` (~33.2 ms/f) là thời gian chờ khóa nhịp `30 FPS` giữa các frame, không phải chi phí CPU decode._

Gợi ý `k` tối ưu cho 1 luồng: **`k=1` (`GST1_k1`)** — HOTA `73.56`, Drop `0.00%`, Throughput `29.8 FPS`, p95 `25.4 ms`.

## 2. Bảng 2 — GStreamer 4 Luồng (`offset = 0.3s`, `GST4_k0` .. `GST4_k5`)

| Exp | k | Batch Hist | Wall / Steady FPS | Drop (%) | Mean / p95 Lat (ms) | Source Read/Pacing (ms/f) | Display Bg (ms/f, backend) | PTS Check | HOTA | MOTA | IDF1 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GST4_k0` | 0 | `{"1":70,"2":733}` | 85.1 / 89.6 | 24.71 | 60.1 / 76.9 | 33.19 | 13.83 (`gst_nvenc`) | `4/4 OK` | 56.49 | 64.88 | 71.11 |
| `GST4_k1` | 1 | `{"1":896,"2":62}` | 113.1 / 119.1 | 0.00 | 17.0 / 37.9 | 33.19 | 11.43 (`gst_nvenc`) | `-` | 73.55 | 85.24 | 84.30 |
| `GST4_k2` | 2 | `{"1":350,"2":165}` | 113.1 / 119.0 | 0.00 | 14.8 / 39.9 | 33.19 | 11.80 (`gst_nvenc`) | `-` | 70.93 | 82.98 | 84.50 |
| `GST4_k3` | 3 | `{"1":512}` | 113.1 / 119.1 | 0.00 | 10.2 / 30.7 | 33.19 | 13.55 (`gst_nvenc`) | `-` | 71.80 | 81.93 | 85.65 |
| `GST4_k4` | 4 | `{"1":408}` | 113.1 / 119.0 | 0.00 | 11.2 / 38.4 | 33.19 | 12.42 (`gst_nvenc`) | `-` | 68.37 | 76.73 | 81.84 |
| `GST4_k5` | 5 | `{"1":340}` | 113.1 / 119.1 | 0.00 | 12.0 / 39.0 | 33.19 | 11.99 (`gst_nvenc`) | `-` | 65.80 | 70.76 | 77.95 |

> _Ghi chú: `Steady FPS = frames_processed / (wall_s - max(offsets_s))` loại trừ độ trễ khởi động `0.9s` của luồng cuối; `Source Read/Pacing` (~33.2 ms/f) là thời gian chờ khóa nhịp `30 FPS` của `appsink sync=true`, không phải tải CPU decode._

**Phân tích chế độ gom batch thực tế (4 luồng, `offset = 0.3s` = 9 frame @ 30 FPS):**
- `GST4_k0` (`k=0`, chu kỳ detect `k+1=1`): ưu thế **`b=2`** (91.3% trong 803 detect ticks, `hist={"1":70,"2":733}`).
- `GST4_k1` (`k=1`, chu kỳ detect `k+1=2`): ưu thế **`b=1`** (93.5% trong 958 detect ticks, `hist={"1":896,"2":62}`).
- `GST4_k2` (`k=2`, chu kỳ detect `k+1=3`): ưu thế **`b=1`** (68.0% trong 515 detect ticks, `hist={"1":350,"2":165}`).
- `GST4_k3` (`k=3`, chu kỳ detect `k+1=4`): ưu thế **`b=1`** (100.0% trong 512 detect ticks, `hist={"1":512}`).
- `GST4_k4` (`k=4`, chu kỳ detect `k+1=5`): ưu thế **`b=1`** (100.0% trong 408 detect ticks, `hist={"1":408}`).
- `GST4_k5` (`k=5`, chu kỳ detect `k+1=6`): ưu thế **`b=1`** (100.0% trong 340 detect ticks, `hist={"1":340}`).

## 3. Bảng 3 — Phân rã 5 Khâu (`ms/batch` / `ms/frame` + `Bg Display ms/f`)

| Exp | Preprocess (batch / f) | Inference (batch / f) | Postprocess (batch / f) | OC-SORT (batch / f) | Display Main (batch / f) | Bg Display (ms/f) | Tổng Main (batch / f) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GST1_k0` | 0.75 / 0.75 | 8.57 / 8.57 | 4.38 / 4.38 | 6.81 / 6.81 | 0.05 / 0.05 | 3.97 | **20.55** / 20.55 |
| `GST1_k1` | 1.02 / 0.51 | 8.61 / 4.30 | 4.06 / 2.03 | 8.07 / 5.13 | 0.05 / 0.05 | 3.69 | **21.81** / 12.03 |
| `GST1_k2` | 1.05 / 0.35 | 8.62 / 2.88 | 4.14 / 1.38 | 8.63 / 4.50 | 0.05 / 0.05 | 3.54 | **22.49** / 9.15 |
| `GST1_k3` | 1.10 / 0.28 | 8.61 / 2.16 | 4.14 / 1.04 | 9.45 / 4.25 | 0.05 / 0.05 | 3.60 | **23.36** / 7.78 |
| `GST1_k4` | 1.00 / 0.20 | 8.62 / 1.72 | 4.22 / 0.84 | 13.09 / 5.47 | 0.05 / 0.05 | 3.41 | **26.98** / 8.29 |
| `GST1_k5` | 1.02 / 0.17 | 8.63 / 1.44 | 4.14 / 0.69 | 17.94 / 6.91 | 0.06 / 0.05 | 3.25 | **31.79** / 9.26 |
| `GST4_k0` | 1.03 / 0.54 | 13.93 / 7.28 | 6.08 / 3.18 | 14.40 / 8.06 | 0.10 / 0.06 | 13.83 | **35.54** / 19.11 |
| `GST4_k1` | 0.87 / 0.41 | 9.03 / 4.24 | 5.60 / 2.63 | 8.67 / 5.21 | 0.06 / 0.06 | 11.43 | **24.21** / 12.54 |
| `GST4_k2` | 1.05 / 0.27 | 10.62 / 2.68 | 6.08 / 1.54 | 11.96 / 4.68 | 0.07 / 0.05 | 11.80 | **29.79** / 9.21 |
| `GST4_k3` | 1.02 / 0.26 | 8.72 / 2.19 | 6.25 / 1.57 | 9.89 / 4.56 | 0.05 / 0.05 | 13.55 | **25.93** / 8.62 |
| `GST4_k4` | 1.01 / 0.20 | 8.71 / 1.74 | 6.30 / 1.26 | 12.61 / 5.43 | 0.05 / 0.05 | 12.42 | **28.67** / 8.69 |
| `GST4_k5` | 1.07 / 0.18 | 8.68 / 1.45 | 5.99 / 1.00 | 18.32 / 7.17 | 0.05 / 0.05 | 11.99 | **34.11** / 9.84 |

## 4. Bảng 4 & Sơ đồ Mermaid — Đối chiếu Stage 1 (`ASYNC_PRE` / `ASYNC_CV`) vs Stage 2 (`GST4`)

| Cấu hình (Stage 1 -> Stage 2) | Source Read/Pacing (ms/f) | Display Bg (ms/f) | p95 Lat (ms) | Drop (%) | HOTA |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ASYNC_PRE_k2` -> `GST4_k2` | 5.64 -> **33.19** (+27.55) | 54.72 -> **11.80** (-42.92) | 50.1 -> **39.9** (-10.2) | 0.00 -> 0.00 | 71.01 -> **70.93** (-0.08) |
| `ASYNC_PRE_k3` -> `GST4_k3` | 5.63 -> **33.19** (+27.56) | 59.19 -> **13.55** (-45.64) | 28.5 -> **30.7** (+2.2) | 0.00 -> 0.00 | 71.78 -> **71.80** (+0.01) |
| `ASYNC_CV_k2` -> `GST4_k2` | 5.45 -> **33.19** (+27.74) | 58.39 -> **11.80** (-46.59) | 54.7 -> **39.9** (-14.8) | 0.20 -> 0.00 | 72.67 -> **70.93** (-1.74) |
| `ASYNC_CV_k3` -> `GST4_k3` | 5.70 -> **33.19** (+27.49) | 62.85 -> **13.55** (-49.30) | 34.2 -> **30.7** (-3.5) | 0.20 -> 0.00 | 70.02 -> **71.80** (+1.78) |

> _Lưu ý về HOTA: Chênh lệch ±1.7 HOTA ở `ASYNC_CV` xuất phát từ việc rơi 1 frame `fid=2` lúc khởi động làm dịch pha lưới skip; khi không rơi frame (`0%` drop, so sánh `ASYNC_PRE` vs `GST4`), HOTA khớp trong phạm vi `< 0.1` điểm._

```mermaid
flowchart LR
    subgraph S1["Stage 1: ASYNC_CV_k3 (cv_file + CPU mp4v)"]
        S1_DEC["Decode CPU\n5.70 ms/f"] --> S1_GPU["Pre+Inf+Post\n4.28 ms/f"] --> S1_TRK["OC-SORT\n4.80 ms/f"] --> S1_DISP["Display Bg (-)\n62.85 ms/f"]
    end
    subgraph S2["Stage 2: GST4_k3 (gst_file NVDEC + gst_nvenc)"]
        S2_DEC["Source Read/Pacing (NVDEC)\n33.19 ms/f"] --> S2_GPU["Pre+Inf+Post\n4.01 ms/f"] --> S2_TRK["OC-SORT\n4.56 ms/f"] --> S2_DISP["Display Bg (gst_nvenc)\n13.55 ms/f"]
    end
```
