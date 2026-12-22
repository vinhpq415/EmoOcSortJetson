# Phase 11 — GRAM-RTM `M-30-HD` Before vs After GStreamer Summary

> _So sánh trực tiếp **Trước GStreamer** (`cv_file` + `opencv_mp4v` 540×960) vs **Sau GStreamer** (`gst_file` NVDEC `--source_hw 0 0` đẳng hướng + `gst_nvenc` `--tile_hw 0 0`) trên dữ liệu giao thông cao tốc thật 100% không cắt ghép (`1200×720 @ 30 FPS`, lọc đánh giá theo ROI chính thức `M-30-HD-map.jpg`)._

## 1. Bảng 1 — 4 Luồng × 4 Clip Rời Nhau `75s` (`GRAM_M30_HD_c1..c4`)

| Exp | Giai đoạn | k | Wall / Steady FPS | Drop (%) | Mean / p95 Lat (ms) | Source Read (ms/f) | Display Bg (ms/f, backend) | Out Video FPS | PTS Check | HOTA | LocA | MOTA | IDF1 | FP / FN | IDSW | GPU% / CPU max% / Pwr W / Tj°C |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CV4_75s_k1` | Trước GST (`cv_file`) | 1 | 118.9 / 120.0 | 0.03 | 18.9 / 37.6 | 2.71 | 65.99 (`opencv_mp4v`) | 15.3 | `24/24 (4/4 ch OK)` | 78.80 | 85.59 | 94.05 | 96.86 | 172 / 261 | 0.5 | 43.9% / 35.0% / 33.2W / 54.2°C |
| `GST4_75s_k1` | Sau GST (`gst_file`) | 1 | 118.7 / 119.8 | 0.00 | 13.9 / 30.7 | 33.25 | 7.05 (`gst_nvenc`) | 30.1 | `24/24 (4/4 ch OK)` | 78.58 | 85.42 | 94.06 | 96.80 | 173 / 260 | 0.5 | 50.4% / 20.2% / 32.8W / 55.4°C |
| `CV4_75s_k2` | Trước GST (`cv_file`) | 2 | 118.9 / 120.0 | 0.02 | 13.0 / 32.4 | 2.68 | 65.33 (`opencv_mp4v`) | 15.4 | `-` | 73.78 | 83.95 | 90.70 | 94.94 | 178 / 502 | 1.5 | 29.5% / 31.9% / 26.7W / 55.5°C |
| `GST4_75s_k2` | Sau GST (`gst_file`) | 2 | 118.7 / 119.8 | 0.00 | 9.8 / 25.3 | 33.25 | 7.40 (`gst_nvenc`) | 30.1 | `-` | 73.43 | 83.78 | 90.45 | 94.91 | 178 / 519 | 1.0 | 34.2% / 18.9% / 25.9W / 55.0°C |
| `GST4_75s_k2_legacyKF` | Sau GST (`gst_file`) [legacyKF] | 2 | 118.7 / 119.8 | 0.00 | 9.8 / 25.1 | 33.25 | 7.33 (`gst_nvenc`) | 30.1 | `-` | 57.37 | 78.71 | 54.62 | 75.67 | 1488 / 1834 | 3.2 | 33.3% / 18.4% / 25.9W / 55.2°C |
| `CV4_75s_k3` | Trước GST (`cv_file`) | 3 | 118.9 / 120.0 | 0.03 | 11.8 / 35.6 | 2.68 | 64.48 (`opencv_mp4v`) | 15.6 | `-` | 66.13 | 83.57 | 80.45 | 89.31 | 168 / 1264 | 3.0 | 24.1% / 35.1% / 24.2W / 55.2°C |
| `GST4_75s_k3` | Sau GST (`gst_file`) | 3 | 118.7 / 119.8 | 0.00 | 9.7 / 28.4 | 33.25 | 6.92 (`gst_nvenc`) | 30.1 | `-` | 65.96 | 83.47 | 80.50 | 89.20 | 157 / 1273 | 3.0 | 26.1% / 21.0% / 22.8W / 54.7°C |

## 2. Bảng 2 — 4 Luồng × Video Liền Mạch Thật `313s` (`GRAM_M30_HD`, `5:13`, `37,560` frames)

| Exp | Giai đoạn | k | Wall / Steady FPS | Drop (%) | Mean / p95 Lat (ms) | Source Read (ms/f) | Display Bg (ms/f, backend) | Out Video FPS | PTS Check | HOTA | LocA | MOTA | IDF1 | FP / FN | IDSW | GPU% / CPU max% / Pwr W / Tj°C | 60s Max Drop (%) | Throttle |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CV4_313s_k1` | Trước GST (`cv_file`) | 1 | 119.7 / 120.0 | 0.01 | 27.6 / 45.5 | 2.43 | 68.80 (`opencv_mp4v`) | 14.5 | `32/32 (4/4 ch OK)` | 78.62 | 85.59 | 93.91 | 96.77 | 786 / 1062 | 1.5 | 40.7% / 28.2% / 33.1W / 60.2°C | 0.03 | `NO` |
| `GST4_313s_k1` | Sau GST (`gst_file`) | 1 | 119.7 / 120.0 | 0.00 | 13.8 / 29.5 | 33.25 | 8.20 (`gst_nvenc`) | 29.4 | `32/32 (4/4 ch OK)` | 78.19 | 85.43 | 93.79 | 96.35 | 792 / 1088 | 4.0 | 50.7% / 16.3% / 32.9W / 60.0°C | 0.00 | `NO` |
| `CV4_313s_k2` | Trước GST (`cv_file`) | 2 | 119.7 / 120.0 | 0.01 | 12.9 / 32.2 | 2.65 | 69.54 (`opencv_mp4v`) | 14.6 | `-` | 73.57 | 83.97 | 90.45 | 94.96 | 790 / 2104 | 4.0 | 30.6% / 29.5% / 26.5W / 57.9°C | 0.03 | `NO` |
| `GST4_313s_k2` | Sau GST (`gst_file`) | 2 | 119.7 / 120.0 | 0.00 | 10.0 / 27.6 | 33.25 | 7.76 (`gst_nvenc`) | 29.6 | `-` | 73.20 | 83.80 | 90.21 | 94.74 | 789 / 2177 | 5.0 | 34.4% / 15.4% / 26.1W / 56.7°C | 0.00 | `NO` |
| `CV4_313s_k3` | Trước GST (`cv_file`) | 3 | 119.7 / 120.0 | 0.01 | 12.9 / 37.7 | 2.67 | 65.11 (`opencv_mp4v`) | 15.4 | `-` | 65.95 | 83.60 | 80.38 | 89.19 | 748 / 5196 | 8.5 | 22.2% / 29.2% / 23.8W / 56.5°C | 0.03 | `NO` |
| `GST4_313s_k3` | Sau GST (`gst_file`) | 3 | 119.7 / 120.0 | 0.00 | 9.7 / 28.8 | 33.27 | 7.83 (`gst_nvenc`) | 29.4 | `-` | 65.77 | 83.39 | 80.54 | 89.04 | 776 / 5118 | 11.0 | 25.2% / 16.7% / 22.6W / 55.0°C | 0.00 | `NO` |

> **Ghi chú `Out Video FPS`:** Tốc độ khung hình thực tế được ghi vào tệp lưới `2x2` (`frames_presented / steady_s`, trần `30.0 FPS`). `gst_nvenc` duy trì ~`28–30 FPS` (đúng tốc độ thật `1×`), còn `opencv_mp4v` chỉ kịp ~`14–15 FPS` (tua nhanh `~2×`). Tỷ lệ gộp sự kiện từ 4 luồng (`120 Hz` → `30 Hz`) được lưu riêng ở cột `display_coalesced_pct` trong `summary_gram.csv`.

