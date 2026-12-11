# Phase 9 — Phân tích Bug, Khó khăn Thuật toán & Kế hoạch Cải tiến (Sau Nghiệm thu Phase 8)

> **Nguyên tắc quản lý phiên bản:**
> - Nhánh `main` và tag `phase8` được **giữ nguyên bất biến** làm mốc chuẩn Production Phase 8.
> - Toàn bộ phân tích lỗi, cải tiến thuật toán và thử nghiệm mới được thực hiện độc lập trên nhánh **`work/phase9`**. Chỉ sau khi kiểm chứng định lượng (TrackEval + Orin real-time) và định tính (video Side-by-Side) đạt chuẩn mới merge vào `main` và gắn tag `phase9`.

---

## 1. Mốc xuất phát từ kết quả nghiệm thu Phase 8 trên Jetson Orin AGX

Nguồn số liệu: `origin/results/orin-phase8-smoke` (`outputs/final_smoke_20261211_104221`, cấu hình mặc định Production `384×640`, `periodic_est k=2`, `tracker_procs=1`, `skip_oru=False`, `gpu_preprocess=1`, `gpu_postprocess=1`, worker warmup trước `t0`).

| Kịch bản | Startup drops (5f đầu) | Trễ frame đầu max | `drop%` | FPS | `p95` (ms) | HOTA | MOTA | IDF1 | IDSW | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RT4_VNTraffic_B3_k2` (4 luồng, 120 FPS) | `0` | `28.06 ms` | **`0.00%`** (`2040/2040`) | `115.1` | `33.6` | `69.53 ± 0.00` | `80.94` | `83.17` | `22.0` | `592.0` | `2435.5` |
| `RT5_VNTraffic_B3_k2` (5 luồng, 150 FPS) | `0` | `49.79 ms` | **`0.00%`** (`2550/2550`) | `143.5` | `55.6` | `69.59 ± 0.00` | `81.00` | `83.21` | `22.0` | `593.0` | `2424.2` |

Phase 8 đã giải quyết triệt để bài toán hiệu năng hệ thống (`0.00%` rơi frame ở cả 4 và 5 luồng, xoá sạch cold-start spike `~122 ms`, `Tj max < 50°C`, `0` orphan process). Tuy nhiên, qua **đối chiếu trực quan bằng mắt thường trên video ghép đôi Side-by-Side (`GT vs Test`)** kết hợp rà soát mã nguồn, chúng ta xác định được **4 vấn đề cụ thể (gồm 2 bug mã nguồn, 1 hạn chế thuật toán cốt lõi và 1 lệch ngưỡng kiểm tra)** cùng các ràng buộc khó khăn cần giải quyết trong Phase 9.

---

## 2. Danh mục đầy đủ các Bug & Khó khăn Thuật toán

### 2.1. Bug #1 (Adaptation Bug) — Mất sạch nhãn ở Frame `4, 5, 6, 7, 8, 9` đầu video khi bật Skip Frame
- **Hiện tượng quan sát trên video Test (`RT4` & `RT5` `VNTraffic`, và `AICC22-Custom` `k=2`)**:
  - Frame `1, 2, 3`: hiển thị đầy đủ khung bao và ID phương tiện.
  - **Frame `4, 5, 6, 7, 8, 9` (6 frame liên tiếp)**: toàn bộ nhãn biến mất hoàn toàn (`0` bounding box được xuất ra).
  - Frame `10` trở đi (`10..510`): toàn bộ nhãn xuất hiện trở lại và bám ổn định đến hết video.
- **Nguyên nhân gốc trong mã nguồn (`emo_ocsort/ocsort_tracker/ocsort.py`)**:
  - Khi một `KalmanBoxTracker` mới được khởi tạo tại lần detect đầu tiên (`L98`), `self.hit_streak = 0` (chỉ các lần `update()` khớp ở các kỳ detect sau mới tăng `hit_streak += 1` tại `L143`).
  - Điều kiện xuất track tại `OCSort.update()` (`L529`):
    ```python
    if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
    ```
  - Trong OC-SORT gốc (không skip), mọi frame đều gọi `update()`, nên `frame_count` và `hit_streak` cùng đếm theo đơn vị **"số kỳ chạy Detection"**: 3 frame đầu được đặc cách nhờ `frame_count <= 3`, và đúng frame 4 thì `hit_streak` đạt `3` nối tiếp liền mạch.
  - Khi tích hợp EMO Skip (`skip()` tại `L593` và `advance()` tại `L557`), code lại cộng `self.frame_count += 1` trên **cả các frame không chạy Detection**, làm lệch đơn vị đo giữa hai vế:

| Frame | Loại frame (`k=2`) | `frame_count` | `hit_streak` | Đánh giá điều kiện (`min_hits = 3`) | Số box xuất ra (AICC22 / VNTraffic) |
|---:|---|---:|---:|---|---|
| 1 | **DETECT #1** | 1 | 0 | Đạt đặc cách `frame_count (1) <= 3` | Có nhãn (`9` / `28` boxes) |
| 2 | SKIP | 2 | 0 | Nội suy Kalman từ danh sách xuất Frame 1 | Có nhãn (`9` / `28` boxes) |
| 3 | SKIP | 3 | 0 | Nội suy Kalman từ danh sách xuất Frame 1 | Có nhãn (`9` / `28` boxes) |
| **4** | **DETECT #2** | **4** | **1** | **Hết đặc cách (`4 > 3`) VÀ `hit_streak (1) < 3`** | **`0` box (Mất nhãn)** |
| **5** | SKIP | 5 | 1 | `last_output_ids` từ Frame 4 rỗng | **`0` box (Mất nhãn)** |
| **6** | SKIP | 6 | 1 | `last_output_ids` tiếp tục rỗng | **`0` box (Mất nhãn)** |
| **7** | **DETECT #3** | **7** | **2** | **`hit_streak (2) < 3`** | **`0` box (Mất nhãn)** |
| **8** | SKIP | 8 | 2 | `last_output_ids` từ Frame 7 rỗng | **`0` box (Mất nhãn)** |
| **9** | SKIP | 9 | 2 | `last_output_ids` tiếp tục rỗng | **`0` box (Mất nhãn)** |
| 10 | **DETECT #4** | 10 | **3** | Đạt `hit_streak (3) >= 3` | Hiện nhãn trở lại (`8` / `29` boxes) |

- **Hệ quả**: Gây nháy mất nhãn `0.2s` đầu video ở 30 FPS (`0.6s` ở 10 FPS) và cộng thêm hàng trăm False Negatives (FN) giả tạo vào mọi phép đo `periodic_est` / `ncc` có `k >= 1`.

---

### 2.2. Hạn chế Thuật toán #2 — Độ trễ cấp nhãn cho xe mới (`Track Confirmation Latency`) khi Skip Frame & FPS thấp
- **Hiện tượng quan sát trên video**:
  - Trên `AICC22-Custom` (`10 FPS`) — và ở mức nhẹ hơn đối với xe mới đi vào rìa ảnh `VNTraffic` (`30 FPS`) — xe bên Ground Truth đã có nhãn nhưng bên Test phải chạy thêm một quãng (`~0.9 – 1.1 giây` trên `AICC22-Custom`) mới hiện khung tracking.
- **Hai nguyên nhân thuật toán cộng hưởng**:
  1. **Chính sách `periodic_est` bỏ sót cơ chế thích nghi FPS thấp (`AFD` — Adaptive Forced Detection)**:
     - Tại `emo_ocsort/emo_policy.py` (`L31-L34`, `L99`):
       ```python
       self.k = afd_interval(k, fps, afd) if name == "ncc" else k
       ```
     - Theo bài báo EMO gốc, với luồng camera tốc độ khung hình thấp (`FPS < 15`, như `AICC22-Custom` `10 FPS`), khoảng dịch chuyển vật lý của xe giữa 2 frame liên tiếp đã lớn gấp `3×` camera 30 FPS nên không được phép skip dày (`int(k / 4) = 0`).
     - Vì `L99` chỉ bật `AFD` cho `ncc` mà không bật cho `periodic_est`, luồng `10 FPS` vẫn bị skip `k = 2` (chỉ detect `3.33 lần/giây`, hai lần detect cách nhau `0.3 giây`), kéo tụt HOTA của `AICC22-Custom` từ **`65.45`** (`B1`) xuống **`59.43`** (`B3 k=2`), dù 4 luồng × 10 FPS mới tốn tổng cộng `40 FPS` (nhỏ hơn nhiều năng lực `112 FPS` batch 4 của Orin).
  2. **Quy tắc xác nhận `min_hits = 3` cứng nhắc, không xét bước nhảy `k` và độ tin cậy Detection**:
     - Giữa video (khi đã qua giai đoạn khởi động), một xe mới xuất hiện cần `min_hits + 1 = 4` lần khớp YOLO liên tiếp (`hit_streak: 0 → 1 → 2 → 3`) mới được xuất nhãn.
     - Khi `k = 0` (không skip), 4 lần detect chỉ mất **4 frames** (`0.13s` @ 30 FPS).
     - Khi `k = 2`, 4 lần detect bị giãn thành **`10 – 12 frames`** (`0.33 – 0.40s` @ 30 FPS; **`1.0 – 1.2s` @ 10 FPS**). Toàn bộ các frame xe đã được YOLO phát hiện rõ ràng nhưng đang chờ đủ `hit_streak = 3` đều bị tính là **False Negative (FN)** (trên `VNTraffic`, `FN` tăng từ `1426` ở `B1` lên `2435.5` ở `B3 k=2`).

---

### 2.3. Bug #3 (Tooling Off-by-One) — Lệch `+1` chỉ số frame trong `tools/render_tracks_video.py`
- **Hiện tượng**: Trên video MP4 xuất bởi `tools/render_tracks_video.py`, frame đầu tiên của video được in nhãn `f=2` (thay vì `f=1`) và được vẽ bounding box của frame 2, làm hình hộp hơi đi trước/lệch 1 nhịp so với thân xe.
- **Nguyên nhân gốc**: `VideoReader.__iter__()` (`emo_ocsort/video.py` `L27`) đã trả về `fid` theo quy ước **1-based (`1..N`)**, nhưng `tools/render_tracks_video.py` (`L53-L54`) lại cộng thêm 1 lần nữa:
  ```python
  for idx, frame, _ in VideoReader(video_p, max_frames=args.max_frames):
      fid = idx + 1  # BUG: idx vốn đã là 1-based!
  ```

---

### 2.4. Vấn đề #4 — Ngưỡng Verification Gate cứng trong `tools/jetson_final_smoke.sh`
- Trong lần chạy nghiệm thu Phase 8 trên Orin (`final_smoke_20261211_104221`):
  1. `RT5_VNTraffic_B3_k2` có `first_frame_latency_ms_max = 49.79 ms` bị báo vượt ngưỡng `< 45.0 ms`: Do `--offsets 0 0.2 0.4 0.6 0.8` ở 30 FPS cách nhau `6` frames (bội số của `k + 1 = 3`), frame đầu tiên của luồng thứ 5 (`s4` tại `t = 0.8s`) gom chung với 4 luồng trước thành **batch 5**. Riêng thời gian chạy detector batch 5 trên Orin là `44.47 ms` (`+ ~5.3 ms` tracker/IPC = `49.79 ms`), tức đây là thời gian xử lý vật lý bình thường của 1 mẻ batch 5 (0 frame rơi), không phải cold-start spike. Ngưỡng `< 45.0 ms` chỉ đúng cho `RT4` (max batch 2: `22.38 ms`, thực tế `28.06 ms`), còn `RT5` cần ngưỡng riêng `< 60.0 ms`.
  2. `RT4_VNTraffic_B3_k2` đạt `HOTA = 69.53 ± 0.00` tại `0.00%` drop (trước khi sửa Bug #1 `frame 4..9`), thấp hơn ngưỡng `70.00` vốn lấy từ Phase 6 khi `s0` bị rơi 2 frame đầu làm lệch pha lấy mẫu. *(Lưu ý: sau khi sửa Bug #1 ở Phase 9, cần đo lại xem HOTA của `RT4` và `RT5` tăng lên bao nhiêu trước khi chốt ngưỡng cuối).*

---

### 2.5. Các khó khăn & Ràng buộc Kỹ thuật khi sửa đổi Thuật toán ở Phase 9
1. **Ràng buộc Scale-Domain ở vật thể nhỏ phía xa (`384×640`)**:
   - Xe ở rất xa (như khúc cua đầu đường trong `AICC22-Custom` hoặc đám xe máy dưới gầm cầu vượt `VNTraffic`) có kích thước pixel nhỏ trên ảnh `384×640`. Không thể tăng thẳng độ phân giải đầu vào lên `1088×1920` với weights `yolov5x.pt` COCO-640 hiện tại vì Phase 7 Phép thử A đã chứng minh làm FP tăng vọt `2.95× – 6.74×` và tốc độ suy luận chậm đi `~6×`.
2. **Đánh đổi nhạy cảm giữa giảm trễ nhận nhãn (giảm FN) và bùng nổ báo giả (tăng FP / IDSW)**:
   - Nếu giảm mù quáng `min_hits` từ `3` xuống `1` cho mọi detection ngưỡng thấp (`det_thresh = 0.3`), mọi nhiễu thoáng qua 1–2 frame của detector sẽ lập tức trở thành track xuất ra, làm tăng `FP` và `IDSW`, có thể kéo giảm `AssA` / `HOTA`.
   - Do đó, mọi cải tiến xác nhận sớm quỹ đạo mới **bắt buộc phải có điều kiện chặt** (chỉ áp dụng cho detection có độ tin cậy cao `score >= high_score_thresh` hoặc điều chỉnh có kiểm soát theo `k`) và phải vượt qua bài kiểm tra A/B định lượng trên cả 2 tập `VNTraffic` và `AICC22-Custom`.
3. **Bảo toàn tuyệt đối ngân sách Real-time `0.00%` drop trên Orin**:
   - Mọi thay đổi trong `OCSort` và `SkipPolicy` phải là phép toán `O(1)` / `O(N_tracks)` cực nhẹ (`~0.00 ms` overhead), giữ nguyên tương thích 100% với cả chế độ thường lẫn `vectorized=True` và đa tiến trình `tracker_procs=1`.

---

## 3. Kế hoạch Thực thi & Thử nghiệm Phase 9 trên nhánh `work/phase9`

### Gói CV 1 (WP1) — Sửa triệt để 2 Bug xác định (`det_frame_count` & `render_tracks_video.py`)
1. **`emo_ocsort/ocsort_tracker/ocsort.py`**:
   - Bổ sung bộ đếm `self.det_frame_count = 0` trong `OCSort.__init__`, chỉ tăng `self.det_frame_count += 1` trong `update()` và `update_public()` (không tăng trong `skip()` hay `advance()`).
   - Tại điều kiện xuất track (`L529`), thay `self.frame_count <= self.min_hits` bằng `self.det_frame_count <= self.min_hits` (giữ nguyên `self.frame_count` cho mọi logic khác nếu có).
2. **`tools/render_tracks_video.py`**:
   - Sửa vòng lặp đọc video dùng trực tiếp `for fid, frame, _ in VideoReader(...)` (bỏ `+ 1` thừa).
3. **Unit test**:
   - Thêm test xác nhận khi chạy `periodic_est` với `k=2, 3`, chuỗi đối tượng xuất hiện từ Frame 1 được xuất liên tục không đứt quãng ở toàn bộ các frame `1..15` (`0` frame bị rỗng ở `4..9`).

### Gói CV 2 (WP2) — Cải tiến Thuật toán `AFD` & Xác nhận sớm Quỹ đạo (`Fast Track Confirmation`) + Đánh giá A/B
1. **Mở rộng `AFD` sang `periodic_est` và `reuse` (`emo_ocsort/emo_policy.py`)**:
   - Khi `afd=True` (mặc định) và `fps < 15.0`, áp dụng `afd_interval(k, fps, afd)` cho cả `periodic_est` và `reuse` (camera `10 FPS` tự giảm `k=2 → 0`; camera `>= 15 FPS` giữ nguyên `k=2`).
2. **Thử nghiệm A/B cơ chế xác nhận sớm xe mới trên luồng Skip (`k >= 1`)**:
   - Đo đối chiếu định lượng (HOTA, DetA, AssA, MOTA, IDF1, FP, FN, IDSW) trên detections cache chuẩn của Orin cho cả `VNTraffic` (30 FPS) và `AICC22-Custom` (10 FPS) qua các cấu hình:
     - **Baseline Phase 8**: code hiện tại trên `main`.
     - **Mức 1 (`Fix1_DetCount`)**: chỉ sửa `det_frame_count` (xoá khoảng mù Frame `4..9`).
     - **Mức 2 (`Fix1 + AFD_Periodic`)**: sửa `det_frame_count` + bật `AFD` cho `periodic_est`.
     - **Mức 3 (`Fix1 + AFD + HighScoreInit`)**: cho phép xác nhận sớm track mới ở giữa video khi `hit_streak >= 1` (tức khớp 2 kỳ detect liên tiếp thay vì 4 kỳ) **nếu** detection có độ tin cậy cao `score >= init_score_thresh` (quét `τ ∈ {0.55, 0.65, 0.75}`) hoặc thử `min_hits = 2`.
   - **Tiêu chí chọn thuật toán chốt**: Chỉ giữ lại cải tiến Mức 3 nếu nó cải thiện (hoặc giữ tương đương) HOTA & IDF1 trên cả hai tập dữ liệu đồng thời giảm rõ rệt độ trễ lên nhãn xe mới mà không gây tăng đột biến FP/IDSW.

### Gói CV 3 (WP3) — Kiểm tra Trực quan bằng Video Side-by-Side & Nghiệm thu lại trên Jetson Orin AGX
1. Xuất lại bộ video ghép đôi `VNTraffic_GT_vs_Test_SideBySide.mp4` và `AICC22-Custom_GT_vs_Test_SideBySide.mp4` trên nhánh `work/phase9` để kiểm tra bằng mắt thường:
   - Xác nhận Frame `4..9` trên `VNTraffic` đã hết hoàn toàn hiện tượng mất nhãn.
   - Xác nhận `AICC22-Custom` lên nhãn xe mới nhanh tương đương chuẩn `B1` và box bám sát thân xe không lệch nhịp.
2. Hiệu chỉnh hợp lý ngưỡng `RT5` `first_frame_latency` (`< 60.0 ms` cho mẻ batch 5) trong `tools/jetson_final_smoke.sh`.
3. Pull nhánh `work/phase9` lên **Jetson Orin AGX**, chạy `bash tools/jetson_final_smoke.sh` (đã bổ sung bài đo `RT4_AICC22_B3_k2` 4 luồng 10 FPS) xác nhận `0.00%` drop, `pytest` pass 100%, trước khi merge vào `main` và gắn tag `phase9`.

---

## 4. Kết quả Triển khai & Kiểm chứng Định lượng Phase 9 (WP1 + WP2 Phương án A / `R4` + WP3)

### 4.1. Thay đổi đã chốt trên nhánh `work/phase9`
1. **WP1 (Đã hoàn tất)**:
   - Thêm `self.det_frame_count` trong `emo_ocsort/ocsort_tracker/ocsort.py` (chỉ tăng trong `update()` / `update_public()`, không tăng trong `skip()` / `advance()`) để giữ nguyên cửa sổ khởi động `min_hits` theo số kỳ detection, xoá triệt để hiện tượng mất nhãn ở frame `4..9`.
   - Sửa lỗi lệch `+1` chỉ số frame trong `tools/render_tracks_video.py`.
2. **WP2 — Phương án A (`AFD` toàn cục + Skip-Aware Fast Track Confirmation `R4`) (Đã hoàn tất)**:
   - `emo_ocsort/emo_policy.py`: mở rộng `afd_interval(k, fps, afd)` áp dụng cho tất cả các chính sách có skip (`name != "none"`, gồm `periodic_est`, `reuse`, `ncc`). Khi `afd=True` (mặc định): camera 30 FPS giữ `k=2`, camera `< 15 FPS` (`AICC22-Custom` 10 FPS) tự hạ `k=2 → 0`.
   - `emo_ocsort/ocsort_tracker/ocsort.py` & `emo_ocsort/tracker.py`: thêm biến đếm `skip_steps` trên `KalmanBoxTracker` (chỉ cộng trong các hàm `predict_skip*` / `advance*`, không cộng trong `predict*` để bảo toàn tuyệt đối hành vi `k_eff = 0`) và tham số mặc định `skip_confirm_thresh=0.45` (`<= 0.0` để tắt). Với track đã trải qua skip (`skip_steps > 0`, `age >= min_hits`, `hit_streak >= 2`, `last_score >= 0.45`), cho phép xác nhận sớm ngay ở lần khớp thứ 2 thay vì chờ đủ 3 lần.
   - Đã xác nhận `pytest -q tests` (`32 passed, 9 skipped`) và `tools/check_equivalence.py --mode kalman` (`126 scenarios` `vectorized=False` vs `vectorized=True` pass 100%).
3. **WP3 — Video So sánh & Smoke Gate (Đã hoàn tất)**:
   - Xuất lại bộ video H.264 Side-by-Side (`VNTraffic_GT_vs_Test_SideBySide.mp4`, `AICC22-Custom_GT_vs_Test_SideBySide.mp4`) bằng renderer đã vá lệch frame; xác nhận trực quan frame `4..9` có đầy đủ bounding box và ID liên tục.
   - Hiệu chỉnh `tools/jetson_final_smoke.sh`: tách ngưỡng `first_frame_latency_ms_max` riêng cho `RT4` (`< 45 ms`), `RT5` (`< 60 ms`), bổ sung bài đo 4 luồng `RT4_AICC22_B3_k2` (`drop <= 0%`, `first_lat < 50 ms`, `p95 < 60 ms`, `HOTA >= 65.0`), và kiểm tra mặc định `afd=True`, `skip_confirm_thresh=0.45`.

### 4.2. Bảng đối chiếu TrackEval (Detection Cache TensorRT FP16 `384×640` của Orin)

| Chuỗi video | Cấu hình | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `VNTraffic` (30 FPS) | Phase 8 Baseline (`k=2`) | 69.57 | 69.75 | 69.72 | 80.98 | 83.19 | 22 | 588 | 2433 |
| `VNTraffic` (30 FPS) | Sau WP1 (`det_frame_count`, `k=2`) | 70.29 | 70.55 | 70.36 | 82.00 | 83.68 | 22 | 608 | 2249 |
| **`VNTraffic` (30 FPS)** | **WP2 Phương án A (`AFD=1, k_eff=2, R4`)** | **70.98** | **71.32** | **70.96** | **83.05** | **84.20** | **23** | **621** | **2067** |
| `AICC22-Custom` (10 FPS) | Phase 8 Baseline (`k=2`, chưa có AFD cho `periodic_est`) | 59.20 | 51.40 | 68.88 | 41.86 | 72.97 | 0 | 434 | 255 |
| **`AICC22-Custom` (10 FPS)** | **WP2 Phương án A (`AFD=1 → k_eff=0, R4`)** | **65.49** | **57.38** | **75.23** | **48.61** | **77.99** | **0** | **503** | **106** |

*(Kết quả `vectorized=False` và `vectorized=True` khớp giống nhau 100% trên cả hai chuỗi video.)*

### 4.3. Kết quả Nghiệm thu Thực tế trên Jetson Orin AGX (`FINAL SMOKE PASSED`)

Nguồn số liệu thật: `results/orin-phase9-smoke` (`4709a30`, thư mục `outputs/final_smoke_20261211_200310`, commit mã nguồn `3f8ff0d`, `git_dirty=0`, `NV Power Mode: MAXN`, TensorRT FP16 `384×640`, `periodic_est k=2`, `afd=True`, `skip_mode=V1`, `skip_oru=False`, `skip_confirm_thresh=0.45`, `tracker_procs=1`, `gpu_preprocess=1`, `gpu_postprocess=1`, `async_gpu=1`).

| Kịch bản (Orin thật) | Startup drops (5f đầu) | Trễ frame đầu max | `drop%` | `skip%` | FPS | `p95` (ms) | HOTA (P8 → **P9**) | DetA | AssA | MOTA | IDF1 | IDSW | FN | Orphans |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`RT4_VNTraffic_B3_k2`** (4 luồng, 30 FPS) | `0` | `27.92 ms` (`< 45`) | **`0.00%`** | `66.7%` | `115.1` | `33.3` | `69.53` → **`70.94`** (`+1.41`) | `71.29` | `70.93` | `83.05` (`+2.11`) | `84.20` (`+1.03`) | `23` | `2066` (`-370`) | `0` |
| **`RT5_VNTraffic_B3_k2`** (5 luồng, 30 FPS) | `0` | `49.15 ms` (`< 60`) | **`0.00%`** | `66.7%` | `143.5` | `55.6` | `69.59` → **`71.01`** (`+1.42`) | `71.34` | `71.02` | `83.10` (`+2.10`) | `84.24` (`+1.03`) | `23` | `2055` (`-369`) | `0` |
| **`RT4_AICC22_B3_k2`** (4 luồng, 10 FPS, `AFD`) | `0` | `22.59 ms` (`< 50`) | **`0.00%`** | `0.0%` | `38.7` | `25.6` | `59.20*` → **`65.47`** (`+6.27`) | `57.42` | `75.09` | `48.61` | `77.99` | `0` | `106` | `0` |

*\*Mốc `59.20` là kết quả `AICC22-Custom` `k=2` trước Phase 9 khi `periodic_est` chưa có `AFD` (trên detection cache Orin FP16).*

- **Hệ thống & nhiệt độ (`sysmon_summary.md`)**: `throttle_suspected = 0.0` ở cả 3 bài đo; nhiệt độ tối đa `Tj/CPU 47.0–48.3 °C`, `GPU 43.4–45.6 °C`; `GPU util` trung bình `27.4%` (`RT4_AICC22`), `32.6%` (`RT4_VNTraffic`), `46.7%` (`RT5_VNTraffic`); `orphan_tracker_processes_after_close = 0`.
- **Kiểm tra trực quan video Orin thật**: trích xuất các frame `4..9` từ `RT4_VNTraffic_B3_k2_s0.mp4` xác nhận đầy đủ bounding box và ID liên tục (hết hoàn toàn mất nhãn đầu video); video ghép đôi Side-by-Side (`GT vs Orin Phase 9`) cho cả `VNTraffic` và `AICC22-Custom` đạt chuẩn bám sát thân xe và lên nhãn nhanh.
- **Kết luận nghiệm thu**: Toàn bộ chỉ tiêu Phase 9 đều đạt vượt mức (`VNTraffic HOTA >= 70.0`, `AICC22-Custom HOTA >= 65.0`, `0.00%` drop, `0` startup drops, `0` orphans, nhiệt độ mát ổn định) — đủ điều kiện merge `work/phase9` vào `main` và gắn tag `phase9`.
