# Phase 11 Stage 3 — Real LAN RTSP Validation Summary (VNTraffic + GRAM_M30_HD)

## Bảng Tổng hợp Hiệu năng & Tài nguyên qua RTSP LAN Thật

| Exp | Dataset | Net | k | FPS (Wall/Steady) | Drop (%) | Mean / p95 / p99 / max Lat (ms) | Display Bg (ms/f, backend) | Out Video FPS | GPU% / CPU max% / Pwr W / Tj°C | 60s Max Drop (%) | Throttle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RTSP4_GRAM_60s_k1` | GRAM | clean | 1 | 118.8 / 118.8 | 0.01 | 18.4 / 41.0 / 45.9 / 51.6 | 5.91 (`gst_nvenc`) | 29.8 | 45.2% / 19.1% / 31.8W / 53.2°C | 0.01 | `NO` |
| `RTSP4_GRAM_60s_k2` | GRAM | clean | 2 | 118.6 / 118.6 | 0.03 | 9.5 / 24.4 / 27.1 / 37.2 | 9.02 (`gst_nvenc`) | 28.2 | 34.6% / 18.8% / 26.0W / 53.7°C | 0.03 | `NO` |
| `RTSP4_GRAM_60s_k3` | GRAM | clean | 3 | 119.0 / 119.0 | 0.00 | 10.7 / 34.7 / 39.7 / 51.7 | 6.31 (`gst_nvenc`) | 29.8 | 24.9% / 21.4% / 22.8W / 53.7°C | 0.00 | `NO` |
| `RTSP4_VN_60s_k1` | VN | clean | 1 | 101.5 / 101.5 | 7.20 | 25.3 / 43.2 / 48.5 / 61.1 | 10.98 (`gst_nvenc`) | 27.4 | 43.2% / 20.0% / 29.6W / 48.4°C | 7.21 | `NO` |
| `RTSP4_VN_60s_k2` | VN | clean | 2 | 109.4 / 109.4 | 1.28 | 16.4 / 36.4 / 42.2 / 58.6 | 11.03 (`gst_nvenc`) | 27.7 | 30.0% / 20.2% / 25.1W / 49.6°C | 1.28 | `NO` |
| `RTSP4_VN_60s_k3` | VN | clean | 3 | 116.6 / 116.6 | 1.73 | 14.5 / 35.0 / 41.8 / 53.2 | 9.53 (`gst_nvenc`) | 29.6 | 26.6% / 20.4% / 23.0W / 50.8°C | 1.73 | `NO` |
| `RTSP4_GRAM_300s_k2` | GRAM | clean | 2 | 119.8 / 119.8 | 0.00 | 11.6 / 35.8 / 39.2 / 47.0 | 8.63 (`gst_nvenc`) | 28.3 | 33.9% / 19.4% / 25.7W / 55.8°C | 0.00 | `NO` |
| `RTSP4_VN_300s_k2` | VN | clean | 2 | 115.6 / 115.5 | 1.67 | 16.6 / 36.9 / 43.6 / 62.0 | 11.84 (`gst_nvenc`) | 28.9 | 33.5% / 19.6% / 26.4W / 56.4°C | 1.90 | `NO` |
