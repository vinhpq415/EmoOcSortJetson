# Báo cáo & Sơ đồ Kiến trúc Phase 11 Stage 2 — Sau Tích Hợp GStreamer (Jetson Orin AGX)

## 1. Sơ đồ Tách Luồng Song Song GStreamer (5 Swimlanes + Giản đồ Gối đầu Thời gian) vs Trước GStreamer

![Sau tích hợp GStreamer — Kiến trúc 5 Swimlanes tách C-Threads qua appsink / appsrc + GstQueue & Giản đồ gối đầu Frame N+2..N-1](../outputs/phase11_step4_gst/gstreamer_pipeline_stage2.png)

![Trước tích hợp GStreamer — Kiến trúc 5 cột nối tiếp với 2 điểm nghẽn CPU Decode & CPU mp4v](../outputs/phase11_step2/current_pipeline_stage1.png)

- **Bản tổng hợp số liệu gốc:** [summary_step4_gst.md](../outputs/phase11_step4_gst/summary_step4_gst.md) & [summary_step4_gst.csv](../outputs/phase11_step4_gst/summary_step4_gst.csv)

---

## 2. Kết quả Thực nghiệm trên Jetson Orin AGX (`VNTraffic` 510 frames = 17s @ 30 FPS)

### 2.1. GStreamer 1 Luồng (`GST1_k0` .. `GST1_k5`, Mục 4.1 & 4.2)

| Exp | `k` | Tỷ lệ Detect | Batch Hist | FPS | Drop (%) | Mean / p95 Lat (ms) | Bg Display (`gst_nvenc`) | HOTA | MOTA | IDF1 |
| :--- | :-: | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `GST1_k0` | 0 | 100.0% | `{"1":510}` | 29.8 | **0.00%** | 22.1 / 24.6 | **3.97 ms/f** | **74.37** | **86.85** | 83.21 |
| **`GST1_k1`** | **1** | 50.0% | `{"1":255}` | 29.8 | **0.00%** | 13.5 / 25.4 | **3.69 ms/f** | **73.56** | **85.24** | 84.30 |
| `GST1_k2` | 2 | 33.3% | `{"1":170}` | 29.8 | **0.00%** | 10.5 / 25.9 | **3.54 ms/f** | 70.93 | 82.98 | 84.50 |
| **`GST1_k3`** | **3** | 25.1% | `{"1":128}` | 29.8 | **0.00%** | **9.1 / 26.5** | **3.60 ms/f** | **71.80** | 81.93 | **85.65** |
| `GST1_k4` | 4 | 20.0% | `{"1":102}` | 29.8 | **0.00%** | 9.6 / 29.7 | **3.41 ms/f** | 68.37 | 76.73 | 81.84 |
| `GST1_k5` | 5 | 16.7% | `{"1":85}` | 29.8 | **0.00%** | 10.9 / 35.6 | **3.25 ms/f** | 65.80 | 70.76 | 77.95 |

### 2.2. GStreamer 4 Luồng (`offset = 0.3s`, `GST4_k0` .. `GST4_k5`, Mục 4.3 & 4.4)

| Exp | `k` | Batch Hist | GPU Busy | FPS | Drop (%) | Mean / p95 Lat (ms) | Bg Display (`gst_nvenc`) | PTS Check | HOTA | MOTA | IDF1 | ΔHOTA so với 1 luồng |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `GST4_k0` | 0 | `{"1":70,"2":733}` | ~100% | 85.1 | 24.71% | 60.1 / 76.9 | 13.83 ms/f | `4/4 OK` | 56.49 | 64.88 | 71.11 | -17.88 |
| **`GST4_k1`** | **1** | `{"1":896,"2":62}` | 82.6% | **113.1** | **0.00%** | 17.0 / 37.9 | **11.43 ms/f** | - | **73.55** | **85.24** | 84.30 | **-0.01** |
| `GST4_k2` | 2 | `{"1":350,"2":165}` | ~57% | **113.1** | **0.00%** | 14.8 / 39.9 | **11.80 ms/f** | - | 70.93 | 82.98 | 84.50 | **0.00** |
| **`GST4_k3`** | **3** | `{"1":512}` | **45.6%** | **113.1** | **0.00%** | **10.2 / 30.7** | **13.55 ms/f** | - | **71.80** | 81.93 | **85.65** | **0.00** |
| `GST4_k4` | 4 | `{"1":408}` | ~36% | **113.1** | **0.00%** | 11.2 / 38.4 | **12.42 ms/f** | - | 68.37 | 76.73 | 81.84 | **0.00** |
| `GST4_k5` | 5 | `{"1":340}` | ~30% | **113.1** | **0.00%** | 12.0 / 39.0 | **11.99 ms/f** | - | 65.80 | 70.76 | 77.95 | **0.00** |

```mermaid
xychart-beta
    title "Đường cong đánh đổi HOTA vs p95 Latency trên GStreamer 4 Luồng (k = 0..5)"
    x-axis ["k=0 (no skip)", "k=1", "k=2", "k=3", "k=4", "k=5"]
    y-axis "Giá trị (HOTA % / Latency ms)" 20 --> 85
    bar [56.49, 73.55, 70.93, 71.80, 68.37, 65.80]
    line [76.9, 37.9, 39.9, 30.7, 38.4, 39.0]
```

---

## 3. Đối chiếu Trực tiếp Stage 1 (Không GStreamer) vs Stage 2 (GStreamer End-to-End)

| Chỉ số đo trên Orin AGX (4 luồng `offset=0.3s`) | Stage 1: `ASYNC_CV_k3` | Stage 2: `GST4_k3` | Stage 1: `ASYNC_CV_k2` | Stage 2: `GST4_k2` | Stage 2 Mới: `GST4_k1` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Nguồn Decode** | CPU `cv2.VideoCapture` | **HW `nvv4l2decoder` + `nvvidconv` 360p** | CPU `cv2.VideoCapture` | **HW `nvv4l2decoder` + `nvvidconv` 360p** | **HW `nvv4l2decoder` + `nvvidconv` 360p** |
| **GPU Preprocess (`ms/frame`)** | 0.76 ms/f (`1080p` upload) | **0.26 ms/f (`-65.8%`)** | 0.62 ms/f | **0.27 ms/f (`-56.5%`)** | **0.41 ms/f** |
| **Đầu ra Display 2×2 Backend** | CPU `mp4v` (`1080×1920`) | **HW `gst_nvenc` (`720×1280`)** | CPU `mp4v` (`1080×1920`) | **HW `gst_nvenc` (`720×1280`)** | **HW `gst_nvenc` (`720×1280`)** |
| **Thời gian Render+Encode nền (`bg_render_ms`)** | 62.85 ms/f (`p95 70.7 ms`) | **13.55 ms/f (`nhanh hơn 4.6×`)** | 58.39 ms/f | **11.80 ms/f (`nhanh hơn 4.9×`)** | **11.43 ms/f (`nhanh hơn 5.5×`)** |
| **Tốc độ Video Preview 2×2 xuất thực tế** | 283 frames / 18s (**~15.7 FPS**, giật) | **536 frames / 18s (29.7 FPS, mượt 30Hz)** | ~16 FPS (giật, cần `ffmpeg` hậu kỳ) | **29.7 FPS (H.264 trực tiếp)** | **29.7 FPS (H.264 trực tiếp)** |
| **Frame Rơi (`Drop %` / Startup Drops)** | `0.20%` (rớt 4 frame đầu) | **`0.00%` (0/2040 frame rơi)** | `0.20%` (rớt 4 frame đầu) | **`0.00%` (0/2040 frame rơi)** | **`0.00%` (0/2040 frame rơi)** |
| **Độ trễ `p95` (`ms`)** | 34.2 ms | **30.7 ms (`-10.2%`)** | 54.7 ms | **39.9 ms (`-27.1%`)** | **37.9 ms** |
| **HOTA / MOTA / IDF1** | 70.02 / 80.55 / 83.98 | **71.80 (`+1.78`) / 81.93 / 85.65** | 72.67\* / 83.37 / 85.64 | **70.93 / 82.98 / 84.50** | **73.55 / 85.24 / 84.30** |

> [!NOTE]
> **Giải thích 2 chi tiết kỹ thuật quan trọng từ log đo Orin AGX:**
> 1. **Vì sao cột `Decode (ms/f)` của `gst_file` hiển thị `~33.19 ms`?** Vì `GstFileSource` dùng `appsink sync=true`, GStreamer chủ động khóa nhịp nhả frame theo đúng đồng hồ thời gian thực `30 FPS` (`1000 / 30 = 33.33 ms/frame`) ngay bên trong lời gọi `cap.read()`. Toàn bộ giải mã H.264 và hạ độ phân giải `1080p → 360×640` đã chạy trên phần cứng **NVDEC + VIC**, thể hiện qua việc `Preprocess GPU` giảm `66%` (`0.76 → 0.26 ms/f`) và triệt tiêu hoàn toàn `4` frame rơi lúc khởi động (`Drop 0.20% → 0.00%`).
> 2. **Vì sao `GST4_k1..k5` giữ nguyên 100% HOTA của 1 luồng (`ΔHOTA ≤ 0.01`)?** Khác với `predecode` (đồng hồ ảo tuyệt đối khiến `k=2` cộng hưởng cứng thành `b=4`), 4 pipeline `GstFileSource` độc lập có độ lệch pha tự nhiên vài mili-giây khi khởi tạo `qtdemux + nvv4l2decoder`, giúp bộ điều phối `async_gpu=1` chia nhỏ thành các mẻ `b=1, b=2` cực nhanh (`15–22 ms`), kéo `p95` của `k=2` từ `54.7 ms` xuống `39.9 ms` và giữ `Drop = 0.00%` trên mọi `k >= 1`. *(Ở Stage 1 `ASYNC_CV_k2`, việc rớt frame số 1 vô tình làm trượt pha các frame được detect sang `{2, 5, 8...}` tạo HOTA cục bộ `72.67`, trong khi chuẩn `0%` drop tất định ở cả 1 luồng và 4 luồng của `k=2` là `70.93`, còn `k=1` đạt đỉnh **`73.55`**).*

---

## 4. Đánh giá Tổng kết & Khuyến nghị Cấu hình Triển khai

1. **Giải phóng triệt để cả 2 nút thắt CPU:**
   - **Đầu ra Display/Encode 2×2 (`TiledDisplaySink` + `gst_nvenc` + Zero-Resize `360×640`):** Thời gian xử lý luồng nền giảm từ **`58.4–62.9 ms/frame` xuống `11.4–13.6 ms/frame` (nhanh hơn `~5×`)**, xuất video lưới 2×2 H.264 trực tiếp bằng phần cứng NVENC đạt chuẩn **`29.7 FPS` (mượt 30 Hz)** thay vì bị nghẽn ở `~15.7 FPS` như Stage 1.
   - **Đầu vào (`GstFileSource` + `--source_hw 360 640`):** Đạt `PTS Check = 4/4 OK`, `0` tiến trình mồ côi (`orphans = 0`), **`Drop = 0.00%` (`2040/2040` frames)** trên toàn bộ dải `k = 1..5`.
2. **Vai trò bắt buộc của EMO Frame Skipping:**
   - Khi tắt skip (`GST4_k0`, `k=0`), 4 luồng đòi hỏi `120 dets/s` làm bão hòa GPU (`85.1 FPS`, rớt `24.71%` frame, `HOTA` sụt còn `56.49`).
   - Chỉ cần bật **`k = 1` (`GST4_k1`)**, tỷ lệ rơi frame về **`0.00%`** và `HOTA` tăng vọt **`+17.06` điểm (`56.49 → 73.55`)**!
3. **Hai cấu hình Production tối ưu (Pareto Frontier) cho Jetson Orin AGX:**
   - **Cấu hình A — Ưu tiên Độ chính xác tối đa (`k = 1`, `GST4_k1`):** `HOTA = 73.55` (cao nhất lịch sử dự án cho 4 luồng realtime, ngang 1 luồng `73.56`), `MOTA = 85.24`, `IDF1 = 84.30`, `Drop = 0.00%`, `p95 = 37.9 ms` (`< 40 ms`), `GPU busy = 82.6%`.
   - **Cấu hình B — Ưu tiên Độ trễ thấp & Mở rộng 6–8 luồng (`k = 3`, `GST4_k3`):** `HOTA = 71.80`, `IDF1 = 85.65` (giữ ID tốt nhất toàn bảng), `Drop = 0.00%`, `Mean / p95 Latency = 10.2 / 30.7 ms`, `GPU busy = 45.6%` (còn dư >54% tài nguyên GPU).
