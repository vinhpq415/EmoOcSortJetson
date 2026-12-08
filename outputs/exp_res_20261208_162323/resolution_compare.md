# So sánh độ phân giải 1 luồng — exp_res_20261208_162323

## 1. Detector breakdown (batch 1, VNTraffic)

| Độ phân giải | Mode | Pre (ms) | Infer (ms) | Post (ms) | Tổng (ms) | FPS | IoU mean (CPU vs GPU) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1088x1920 | CPU | 5.21 | 50.34 | 3.85 | 59.40 | 16.9 | — |
| 1088x1920 | GPU | 1.94 | 50.35 | 3.50 | 55.78 | 17.9 | 1.0000 |
| 384x640 | CPU | 4.00 | 8.52 | 3.60 | 16.12 | 62.5 | — |
| 384x640 | GPU | 1.58 | 8.43 | 3.47 | 13.49 | 74.2 | 1.0000 |

## 2. Kết quả tracking 1 luồng (HOTA vs Latency)

| Thí nghiệm | Seq | Input HW | Mode | Policy | GPU pre/post | drop% | FPS | det b1 (ms) | p95 (ms) | HOTA | DetA | AssA | FN | IDSW | PSS max (MB) |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AICC22-Custom_1088x1920_OFF_B1 | AICC22-Custom | 1088x1920 | offline | B1 | 0/0 | 0.00 | 12.9 | 72.90 | — | 50.68 | 35.64 | 72.23 | 125 | 0.0 | — |
| AICC22-Custom_1088x1920_RT1_B1_cpu | AICC22-Custom | 1088x1920 | realtime | B1 | 0/0 | 0.00 | 10.0 | 72.77 | 79.2 | 50.68 | 35.64 | 72.23 | 125 | 0.0 | — |
| AICC22-Custom_1088x1920_RT1_B1_gpu | AICC22-Custom | 1088x1920 | realtime | B1 | 1/1 | 0.00 | 10.0 | 56.49 | 62.5 | 50.69 | 35.64 | 72.23 | 125 | 0.0 | — |
| AICC22-Custom_1088x1920_RT1_B3_k1_gpu | AICC22-Custom | 1088x1920 | realtime | periodic_est k=1 | 1/1 | 0.00 | 10.0 | 57.12 | 63.4 | 47.82 | 33.41 | 68.69 | 199 | 0.0 | — |
| AICC22-Custom_1088x1920_RT1_B3_k2_gpu | AICC22-Custom | 1088x1920 | realtime | periodic_est k=2 | 1/1 | 0.00 | 10.0 | 57.61 | 63.4 | 46.65 | 32.27 | 67.71 | 263 | 1.0 | — |
| AICC22-Custom_384x640_OFF_B1 | AICC22-Custom | 384x640 | offline | B1 | 0/0 | 0.00 | 54.9 | 14.53 | — | 65.39 | 57.24 | 75.18 | 110 | 0.0 | — |
| AICC22-Custom_384x640_RT1_B1_cpu | AICC22-Custom | 384x640 | realtime | B1 | 0/0 | 0.00 | 10.0 | 14.63 | 19.3 | 65.39 | 57.24 | 75.18 | 110 | 0.0 | — |
| AICC22-Custom_384x640_RT1_B1_gpu | AICC22-Custom | 384x640 | realtime | B1 | 1/1 | 0.00 | 10.0 | 13.69 | 18.3 | 65.45 | 57.39 | 75.09 | 106 | 0.0 | — |
| AICC22-Custom_384x640_RT1_B3_k1_gpu | AICC22-Custom | 384x640 | realtime | periodic_est k=1 | 1/1 | 0.00 | 10.0 | 14.21 | 19.2 | 62.25 | 54.80 | 71.25 | 188 | 0.0 | — |
| AICC22-Custom_384x640_RT1_B3_k2_gpu | AICC22-Custom | 384x640 | realtime | periodic_est k=2 | 1/1 | 0.00 | 10.0 | 15.05 | 19.7 | 59.45 | 51.68 | 69.08 | 255 | 0.0 | — |
| VNTraffic_1088x1920_OFF_B1 | VNTraffic | 1088x1920 | offline | B1 | 0/0 | 0.00 | 14.4 | 59.78 | — | 63.57 | 60.83 | 67.12 | 1460 | 36.0 | — |
| VNTraffic_1088x1920_RT1_B1_cpu | VNTraffic | 1088x1920 | realtime | B1 | 0/0 | 57.06 | 12.8 | 60.04 | 108.8 | 29.54 | 29.36 | 29.98 | 9933 | 26.0 | — |
| VNTraffic_1088x1920_RT1_B1_gpu | VNTraffic | 1088x1920 | realtime | B1 | 1/1 | 55.29 | 13.4 | 57.06 | 105.6 | 30.75 | 30.50 | 31.30 | 9655 | 28.0 | — |
| VNTraffic_1088x1920_RT1_B3_k1_gpu | VNTraffic | 1088x1920 | realtime | periodic_est k=1 | 1/1 | 32.16 | 20.3 | 57.07 | 71.0 | 44.06 | 43.40 | 45.06 | 6522 | 32.0 | — |
| VNTraffic_1088x1920_RT1_B3_k2_gpu | VNTraffic | 1088x1920 | realtime | periodic_est k=2 | 1/1 | 24.71 | 22.6 | 57.30 | 72.5 | 47.67 | 46.57 | 49.12 | 5697 | 31.0 | — |
| VNTraffic_384x640_OFF_B1 | VNTraffic | 384x640 | offline | B1 | 0/0 | 0.00 | 42.0 | 16.33 | — | 75.37 | 77.16 | 73.84 | 1426 | 44.0 | — |
| VNTraffic_384x640_RT1_B1_cpu | VNTraffic | 384x640 | realtime | B1 | 0/0 | 0.39 | 29.9 | 16.52 | 25.4 | 74.87 | 76.57 | 73.42 | 1551 | 44.0 | — |
| VNTraffic_384x640_RT1_B1_gpu | VNTraffic | 384x640 | realtime | B1 | 1/1 | 0.39 | 29.9 | 14.10 | 22.7 | 74.87 | 76.57 | 73.42 | 1551 | 44.0 | — |
| VNTraffic_384x640_RT1_B3_k1_gpu | VNTraffic | 384x640 | realtime | periodic_est k=1 | 1/1 | 0.39 | 29.9 | 14.36 | 23.4 | 73.08 | 73.87 | 72.44 | 2013 | 27.0 | — |
| VNTraffic_384x640_RT1_B3_k2_gpu | VNTraffic | 384x640 | realtime | periodic_est k=2 | 1/1 | 0.39 | 29.9 | 14.75 | 24.9 | 71.31 | 71.46 | 71.28 | 2449 | 22.0 | — |
