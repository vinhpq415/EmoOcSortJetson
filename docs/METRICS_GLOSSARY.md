# Giải thích các Đại lượng Đánh giá & Ghi chú Hỏi–Đáp (Phase 7 – 10)

> Tài liệu tra cứu nhanh phục vụ thuyết trình và trả lời câu hỏi về các chỉ số trong báo cáo `EmoOcSortJetson` trên **Jetson Orin AGX**.

---

## 1. Nhóm chỉ số Độ chính xác Tracking (TrackEval / MOT)

| Đại lượng | Ý nghĩa dễ hiểu | Khi nào là tốt? |
|---|---|---|
| **HOTA** | *Higher Order Tracking Accuracy* — chỉ số tổng hợp chuẩn hiện đại, cân bằng cả phát hiện đúng (**DetA**) lẫn giữ ID đúng (**AssA**): `HOTA = √(DetA × AssA)` (thang 0–100). | **Càng cao càng tốt** (`VNTraffic`: `≥ 70`; `AICC22-Custom`: `≥ 65`). |
| **DetA** | *Detection Accuracy* — đo chất lượng phát hiện khung bao (khớp BBox với Ground Truth, phạt cả bỏ sót `FN` và báo giả `FP`, thang 0–100). | **Càng cao càng tốt** (`VNTraffic` đạt `~71.3`; `AICC22` đạt `57.4` do xe nhỏ ở xa). |
| **AssA** | *Association Accuracy* — đo độ bền và độ nhất quán của ID theo thời gian (xe đi xuyên suốt không bị đổi ID hay đứt quỹ đạo, thang 0–100). | **Càng cao càng tốt** (`> 70` là ổn định; `AICC22` đạt `75.09`). |
| **MOTA** | *Multiple Object Tracking Accuracy* — chỉ số kinh điển: `1 − (FP + FN + IDSW) / tổng GT`. Nhạy mạnh với `FP` và `FN` (có thể âm nếu `FP` quá lớn). | **Càng cao càng tốt**, tối đa `100` (`VNTraffic` đạt `~83.0`; âm như `-35.87` ở `1088×1920` nghĩa là báo giả quá nhiều). |
| **IDF1** | *ID F1-Score* — tỉ lệ điều hoà đo mức độ giữ đúng 1 ID duy nhất cho mỗi xe xuyên suốt cả video (thang 0–100). | **Càng cao càng tốt** (`> 80` là giữ ID rất tốt; `VNTraffic` đạt `84.2–84.5`). |
| **IDSW** | *ID Switches* — tổng số lần một xe đang được theo dõi bị hệ thống đổi sang một ID mới. | **Càng thấp càng tốt**, lý tưởng bằng **`0`** (`AICC22` đạt `0`, `VNTraffic` đạt `21–23`). |
| **FN** | *False Negatives* — tổng số lượt bỏ sót xe thật có trong Ground Truth (cộng dồn trên mọi xe × mọi frame, bao gồm cả độ trễ nhận nhãn xe mới). | **Càng thấp càng tốt**, lý tưởng bằng **`0`** (nhưng cần nhìn theo **tỷ lệ % trên tổng GT**, xem Mục 4). |
| **FP** | *False Positives* — tổng số khung báo giả (vẽ khung ở chỗ không có xe hoặc vẽ trùng 2 khung lên 1 xe). | **Càng thấp càng tốt**, lý tưởng bằng **`0`**. |

---

## 2. Nhóm chỉ số Hiệu năng Thời gian thực & Độ trễ

| Đại lượng | Ý nghĩa dễ hiểu | Khi nào là tốt? |
|---|---|---|
| **frames_dropped / drop%** | Số nguyên (và %) khung hình bị bỏ rơi do hệ thống xử lý không kịp tốc độ camera. | **Bằng `0` (`0.00%`) là chuẩn bắt buộc**; luôn đối chiếu **số nguyên** (`0/2040`, `0/2550`, `0/800`) để tránh làm tròn `%`. |
| **FPS (Throughput)** | Tổng số khung hình/giây hệ thống xử lý được trên tất cả các luồng song song. | **Càng gần tổng nhu cầu đầu vào (`demand_fps`) càng tốt** (4×30 FPS ≈ `115–120 FPS`, 5×30 FPS ≈ `143–150 FPS`). |
| **first_lat** | Độ trễ xử lý của khung hình đầu tiên (phát hiện trễ khởi động / cold-start). | **Càng thấp càng tốt** (`< 45 ms` cho 4 luồng, `< 60 ms` cho 5 luồng; thực đo `20–28 ms`). |
| **p95 / p99 / max (ms)** | Độ trễ tại phân vị 95%, 99% và lớn nhất (đuôi phân phối). Ở 30 FPS, frame chỉ rơi khi `max ≥ 66.67 ms` (2 chu kỳ frame). | **Càng thấp càng tốt**: `p95 < 40 ms` (4 luồng), `max < 66.67 ms` và biên an toàn càng rộng càng tốt (`GST4_src360p`: `p95 = 26.9 ms`, `max = 38.2 ms`). |
| **det / det_pre / infer / post** | Thời gian chạy mô hình phát hiện YOLO (`det` = tiền xử lý `pre` + suy luận TensorRT `infer` + hậu xử lý NMS `post`, đơn vị `ms`). | **Càng thấp càng tốt** (`384×640` batch 1 chỉ `~13.5 ms`; `GST4_src360p` kéo `det_pre` xuống `0.73 ms`). |
| **est / track (ms)** | `est`: thời gian ngoại suy Kalman ở frame bị skip; `track`: thời gian ghép cặp & cập nhật OC-SORT ở frame detect. | **Càng thấp càng tốt** (`est ~1.5 ms`, `track ~2.8–3.0 ms`). |
| **skip%** | Tỷ lệ frame được bỏ qua YOLO để ngoại suy bằng Kalman (`k=2` → `66.7%`; khi `AFD` tắt skip ở 10 FPS → `0%`). | **Cân bằng theo FPS**: `66.7%` ở 30 FPS để gánh 4–5 luồng; tự về `0%` ở 10 FPS để giữ `HOTA`. |
| **pts_check** | Kiểm tra ánh xạ dấu thời gian `PTS` từ GStreamer NVDEC có khớp đúng thứ tự frame gốc hay không. | **Khớp 100% (`4/4` luồng)** là đạt. |

---

## 3. Nhóm chỉ số Tài nguyên phần cứng & Ổn định (Jetson Orin AGX)

| Đại lượng | Ý nghĩa dễ hiểu | Khi nào là tốt? |
|---|---|---|
| **det_busy** | Tỷ lệ thời gian GPU detector đang bận tính toán (thang `0.0` đến `1.0`). | **Thấp hơn `0.7–0.8` là an toàn** (thực đo `0.39–0.52` nghĩa là GPU mới dùng 39–52%, còn dư địa mở rộng). |
| **CPU max_core** | Mức tải trung bình (%) của nhân CPU bận nhất trong suốt phiên chạy (phát hiện nghẽn đơn luồng / Python GIL). | **Càng thấp càng tốt**, tránh chạm `80–100%` (thực đo `11–18%` là rất nhẹ). |
| **PSS / RAM max** | `PSS`: RAM thực tế riêng tiến trình tracking + workers chiếm dụng; `RAM max`: tổng RAM toàn hệ điều hành (MB). | **Càng thấp và ổn định càng tốt** (`1.5–4.6 GB` trên Orin 30 GB là rất nhẹ). |
| **Tổng W (Công suất)** | Tổng điện năng tiêu thụ của 3 đường nguồn (`VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0`, đơn vị Watt). | **Càng thấp càng tiết kiệm điện & mát máy** (thực đo `22–26 W`, thấp hơn nhiều mức tối đa `60 W`). |
| **Tj max / Throttle** | Nhiệt độ tiếp giáp cao nhất trên chip SoC (°C) và cờ cảnh báo giảm xung do quá nhiệt (`throttle_suspected`). | **`Tj max < 80 °C` và `Throttle = 0`** (thực đo `47–50.5 °C`, không giảm xung). |
| **Orphans** | Số tiến trình worker OC-SORT còn sót lại chạy ngầm sau khi chương trình kết thúc. | **Bắt buộc bằng `0`**. |

---

## 4. Q&A: Vì sao `FN` càng thấp càng tốt nhưng `VNTraffic` ở Phase 10 vẫn ở mức ~2,066 (và ~1,426 ở B1)?

`FN` là **tổng số lượt hộp nhãn bị bỏ sót cộng dồn trên toàn bộ các xe × toàn bộ các frame**, không phải số chiếc xe bị mất — vì vậy phải nhìn `FN` theo **tỷ lệ % trên tổng số Ground Truth (GT)**:

| Tập dữ liệu & Chế độ | Tổng lượt GT (xe × frame) | `FN` tuyệt đối | Tỷ lệ `FN / GT` | Tỷ lệ bắt trúng (Recall) |
|---|---:|---:|---:|---:|
| `VNTraffic` — Offline `B1` (không skip, detect 100%) | `~16,000` (510f × ~31 xe/f) | `1,426` | **`8.9%`** | **`~91.1%`** |
| `VNTraffic` — Phase 8 `RT4 B3 k=2` (chưa vá Bug #1 & R4) | `~16,000` | `2,436` | `15.2%` | `~84.8%` |
| **`VNTraffic` — Phase 9–10 `RT4/RT5 B3 k=2` (đã vá + R4)** | **`~16,000`** | **`2,055–2,084`** | **`12.9%`** | **`~87.1%`** |
| `AICC22-Custom` — Phase 9–10 `RT4` (`AFD k=0`) | `~1,185` (200f × ~6 xe/f) | `106` | **`8.95%`** | **`~91.05%`** |

### 3 nguyên nhân kỹ thuật giải thích con số `1,426 → 2,066`:
1. **Mật độ giao thông rất dày (`~16,000` lượt xe–frame):** Với 510 frame và trung bình ~31 xe/frame, chỉ cần trung bình 3–4 xe bị che khuất/hụt trên mỗi frame là tổng cộng dồn đã là `~1,500–2,000` FN. Trên `AICC22-Custom` (tổng GT nhỏ hơn `13.5×`), `FN` chỉ là `106` dù tỷ lệ % (`8.95%`) tương đương `VNTraffic B1` (`8.9%`).
2. **Phần nền `1,426` FN (`8.9%`) đến từ giới hạn của Detector pretrained COCO-640 (`YOLOv5x` ở `384×640`):** Chưa fine-tune riêng cho giao thông Việt Nam (xe máy đi sát nhau, bị che khuất một phần dưới gầm cầu vượt, xe nhỏ ở xa). Đây là mức sàn của detector ngay cả khi detect mọi frame (`B1`).
3. **Phần tăng thêm `~640` FN (`1,426 → 2,066`, tức `+4.0%` tổng GT) là đánh đổi có chủ đích của EMO Skip (`k=2`):**
   - Bỏ qua `66.7%` số lần chạy YOLO giúp hệ thống chạy mượt **4–5 luồng 30 FPS (`0` drop)** thay vì vỡ real-time nếu chạy `B1`.
   - Khi một xe mới đi vào khung đúng nhịp skip, tracker cần chờ kỳ detect kế tiếp và khớp tối thiểu 2 kỳ detect (`R4`) mới cấp nhãn để tránh báo giả `FP` — làm mất vài frame đầu của mỗi xe mới.
   - Nhờ sửa Bug #1 (`det_frame_count`) và thêm `R4` ở Phase 9, `FN` đã giảm mạnh **`-370` (`2,436 → 2,066`)** so với Phase 8. Để giảm sâu hơn nữa phần nền `1,426` FN mà vẫn giữ real-time, hướng đi tiếp theo là **fine-tune `YOLOv8/YOLO11` trực tiếp ở `384×640` trên dữ liệu giao thông Việt Nam (Mục #3)**.
