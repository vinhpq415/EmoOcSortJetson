# Phase 11 — Bước 2 Summary (4 luồng `VNTraffic`, Offset `0.3s`, Không GStreamer)

## 1. Bảng Tổng hợp Độ chính xác & Hiệu năng

| Exp | Source | Mode | k | Batch Hist | Throughput (FPS) | Drop (%) | Mean / p95 Lat (ms) | HOTA | MOTA | IDF1 | HOTA từng luồng |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `SEQ_PRE_k3` | `predecode` | `SEQ` | 3 | `{"0":21,"1":255}` | 56.5 | 50.44 | 52.1 / 118.0 | 35.92 | 35.20 | 51.68 | VNTraffic:37.56, VNTraffic:36.45, VNTraffic:35.11, VNTraffic:34.58 |
| `SEQ_PRE_k2` | `predecode` | `SEQ` | 2 | `{"0":232,"1":6,"2":5,"3":6,"4":99}` | 72.1 | 36.86 | 49.7 / 103.9 | 44.58 | 49.21 | 63.03 | VNTraffic:45.69, VNTraffic:44.59, VNTraffic:44.15, VNTraffic:43.90 |
| `SEQ_PRE_k0` | `predecode` | `SEQ` | 0 | `{"1":18,"2":14,"3":10,"4":194}` | 47.6 | 58.24 | 83.9 / 109.8 | 32.06 | 35.35 | 49.34 | VNTraffic:33.38, VNTraffic:31.87, VNTraffic:31.71, VNTraffic:31.30 |
| `SEQ_CV_k3` | `cv_file` | `SEQ` | 3 | `{"0":25,"1":209}` | 46.5 | 59.22 | 64.8 / 137.2 | 28.44 | 26.62 | 42.12 | VNTraffic:30.10, VNTraffic:29.36, VNTraffic:27.64, VNTraffic:26.67 |
| `SEQ_CV_k2` | `cv_file` | `SEQ` | 2 | `{"0":102,"1":12,"2":160}` | 55.5 | 51.32 | 57.9 / 119.9 | 35.10 | 36.52 | 52.23 | VNTraffic:36.87, VNTraffic:35.57, VNTraffic:34.46, VNTraffic:33.49 |
| `SEQ_CV_k0` | `cv_file` | `SEQ` | 0 | `{"1":20,"2":13,"3":11,"4":183}` | 45.3 | 60.25 | 87.1 / 115.1 | 30.52 | 33.60 | 47.49 | VNTraffic:31.82, VNTraffic:30.23, VNTraffic:30.18, VNTraffic:29.87 |
| `ASYNC_PRE_k3` | `predecode` | `ASYNC` | 3 | `{"1":512}` | 114.2 | 0.00 | 9.3 / 28.5 | 71.78 | 81.87 | 85.29 | VNTraffic:71.78, VNTraffic:71.78, VNTraffic:71.78, VNTraffic:71.78 |
| `ASYNC_PRE_k2` | `predecode` | `ASYNC` | 2 | `{"1":6,"2":6,"3":6,"4":161}` | 114.2 | 0.00 | 22.6 / 50.1 | 71.01 | 83.10 | 84.24 | VNTraffic:71.02, VNTraffic:71.01, VNTraffic:71.01, VNTraffic:71.01 |
| `ASYNC_CV_k3` | `cv_file` | `ASYNC` | 3 | `{"1":512}` | 113.8 | 0.20 | 12.5 / 34.2 | 70.02 | 80.55 | 83.98 | VNTraffic:70.02, VNTraffic:70.02, VNTraffic:70.02, VNTraffic:70.02 |
| `ASYNC_CV_k2` | `cv_file` | `ASYNC` | 2 | `{"1":10,"2":8,"3":6,"4":159}` | 113.9 | 0.20 | 26.2 / 54.7 | 72.67 | 83.37 | 85.64 | VNTraffic:72.67, VNTraffic:72.67, VNTraffic:72.67, VNTraffic:72.67 |

## 2. Phân rã 5 Khâu Nối tiếp (ms/detect-tick và ms/processed-frame)

| Exp | Decode (ms/f) | Preprocess (batch / f) | Inference (batch / f) | Postprocess (batch / f) | OC-SORT (batch / f) | Display 2x2 (batch / f) | Tổng nối tiếp (batch / f) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SEQ_PRE_k3` | 5.63 | 2.10 / 0.53 | 8.64 / 2.18 | 4.55 / 1.15 | 50.92 / 13.05 | 0.19 / 0.05 | **66.40** / 16.96 |
| `SEQ_PRE_k2` | 5.62 | 6.01 / 0.54 | 24.30 / 2.19 | 5.99 / 0.54 | 53.44 / 9.52 | 0.20 / 0.05 | **89.94** / 12.84 |
| `SEQ_PRE_k0` | 5.62 | 5.88 / 1.63 | 23.70 / 6.57 | 4.71 / 1.31 | 40.00 / 11.08 | 0.20 / 0.05 | **74.49** / 20.63 |
| `SEQ_CV_k3` | 5.31 | 2.22 / 0.56 | 8.79 / 2.21 | 4.83 / 1.21 | 64.95 / 16.67 | 0.20 / 0.05 | **80.99** / 20.70 |
| `SEQ_CV_k2` | 5.42 | 3.68 / 0.64 | 14.25 / 2.47 | 5.55 / 0.96 | 54.60 / 13.00 | 0.22 / 0.06 | **78.30** / 17.12 |
| `SEQ_CV_k0` | 5.32 | 6.11 / 1.71 | 23.96 / 6.71 | 4.91 / 1.38 | 42.19 / 11.81 | 0.21 / 0.06 | **77.39** / 21.66 |
| `ASYNC_PRE_k3` | 5.63 | 1.98 / 0.50 | 8.64 / 2.17 | 4.82 / 1.21 | 9.55 / 4.42 | 0.06 / 0.05 | **25.05** / 8.35 |
| `ASYNC_PRE_k2` | 5.64 | 6.09 / 0.54 | 24.80 / 2.18 | 5.12 / 0.45 | 33.66 / 4.56 | 0.20 / 0.05 | **69.87** / 7.76 |
| `ASYNC_CV_k3` | 5.70 | 3.02 / 0.76 | 8.83 / 2.22 | 5.17 / 1.30 | 9.93 / 4.80 | 0.06 / 0.06 | **27.01** / 9.14 |
| `ASYNC_CV_k2` | 5.45 | 6.89 / 0.62 | 24.89 / 2.24 | 6.75 / 0.61 | 32.09 / 4.57 | 0.20 / 0.05 | **70.81** / 8.09 |

## 3. Biểu đồ Pipeline Nối tiếp cho Phân tích Bước 4

### Pipeline Nối tiếp — `SEQ_PRE_k3` (Source: predecode (RAM), per-detect-tick / per-processed-frame)

```mermaid
flowchart LR
    PRE["1. Preprocess\n2.10 ms/batch\n(0.53 ms/f)"] --> INF["2. Inference\n8.64 ms/batch\n(2.18 ms/f)"] --> POST["3. Postprocess\n4.55 ms/batch\n(1.15 ms/f)"] --> OCS["4. OC-SORT\n50.92 ms/batch\n(13.05 ms/f)"] --> DISP["5. Display 2x2\n0.19 ms/batch\n(0.05 ms/f)"]
```

Tổng chuỗi chính (detect tick): **66.40 ms** | Trung bình trên mỗi frame xử lý: **16.96 ms/frame** | `e2e p95`: **118.0 ms** | `batch_hist`: `{"0":21,"1":255}`. (Display thread (async 30Hz): **77.59 ms/frame**)

### Pipeline Nối tiếp — `SEQ_CV_k3` (Source: cv_file (decode 5.31 ms/f), per-detect-tick / per-processed-frame)

```mermaid
flowchart LR
    PRE["1. Preprocess\n2.22 ms/batch\n(0.56 ms/f)"] --> INF["2. Inference\n8.79 ms/batch\n(2.21 ms/f)"] --> POST["3. Postprocess\n4.83 ms/batch\n(1.21 ms/f)"] --> OCS["4. OC-SORT\n64.95 ms/batch\n(16.67 ms/f)"] --> DISP["5. Display 2x2\n0.20 ms/batch\n(0.05 ms/f)"]
```

Tổng chuỗi chính (detect tick): **80.99 ms** | Trung bình trên mỗi frame xử lý: **20.70 ms/frame** | `e2e p95`: **137.2 ms** | `batch_hist`: `{"0":25,"1":209}`. (Display thread (async 30Hz): **77.09 ms/frame**)

