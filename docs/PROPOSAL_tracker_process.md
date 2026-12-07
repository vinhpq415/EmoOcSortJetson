# Đề xuất tách OC-SORT sang process riêng

## Kết luận

**Cấu hình khuyến nghị cho Phase 6 trên Jetson Orin AGX là `B3 k = 2 + proc1` (`--tracker_procs 1 --policy periodic_est --k 2 --skip_oru False`); trong code vẫn giữ `--tracker_procs 0` làm mặc định cho đến khi hoàn tất kiểm chứng 5 luồng, AICC22 A/B và bài dài 10 phút.**

Ma trận đo đầy đủ 3 lượt xen kẽ `proc0/proc1` trên Orin (`outputs/tracker_process_full_20261201_114654/`, commit `683b3b7`, TensorRT FP16, MAXN, CPU 2201 MHz và GPU 1300 MHz khoá, warm-up detector trước đồng hồ, 4 luồng VNTraffic 1080p 30 FPS):

| Cấu hình (4 luồng, TensorRT) | Frame rơi | p95 (ms) | HOTA |
|---|---:|---:|---:|
| B3 k = 2, proc0 | 8.32 ± 0.92% | 75.7 | 64.47 ± 0.48 |
| **B3 k = 2, proc1** | **0.10%** | **39.8** | **70.00 ± 0.00** |
| B3 k = 3, proc0 | 0.47 ± 0.19% | 51.1 | 68.46 ± 0.20 |
| B3 k = 3, proc1 | 0.10% | 28.4 | 69.39 |
| B3 k = 4, proc1 | 0.10% | 43.7 | 66.54 |
| B3 k = 6, proc1 | 0.10% | 42.1 | 60.33 |
| B1 (không skip), proc0 → proc1 | 76.2% → 41.3% | 191 → 84 | 17.65 → 44.84 |

Offline: `B3 k = 3` tăng từ `146 FPS` (`proc0`) lên `266 FPS` (`proc1`); `B3 k = 6` tăng từ `110 FPS` lên `345 FPS`. Với `proc1`, mọi `k` từ 2 đến 6 chỉ còn rơi 0.10% (2 frame lúc khởi động), đạt mục tiêu `k = 2, HOTA ≈ 70` ở cả 3/3 lượt.

*(Dưới đây là ghi chép lịch sử từ lượt A/B sơ bộ ngày 01/12/2026 trên `6083be3` trước khi chạy ma trận đầy đủ `683b3b7`.)*

A/B realtime B3 k=3 ngày 01/12/2026 chạy ba lần proc0/proc1 trên commit `6083be3`, cùng MAXN và clocks khóa (CPU 2201 MHz, GPU 1300 MHz):

| Chế độ | Drop trung bình | Throughput trung bình | HOTA trung bình | Batch detect |
|---|---:|---:|---:|---|
| proc0 | 0,53% | 114,5 FPS | 68,36 | 492–495 batch-1, 7–8 batch-2 |
| proc1 | 0,1% | 115,0 FPS | 69,39 | 511 batch-1 mỗi lượt |

Sau khi khôi phục phép đổi bbox và hot loop `predict()` cũ, proc0 tăng từ 73–83 FPS và 28–37% drop ở lượt trước lên 114,3–114,6 FPS và 0,4–0,7% drop. Thời gian proc0 track/estimation trở lại khoảng 2,46/2,17 ms mỗi frame, gần run1 (2,50/2,18 ms). Histogram batch cũng gần run1 (494 batch-1, 7 batch-2). Vì clocks được xác nhận khóa ở cả A/B mới, kết quả trước đó thấp không do lỗi quyền của `--show`; bằng chứng trước/sau cho thấy thay đổi hot path OC-SORT mặc định là nguyên nhân chính đã sửa.

Ở bốn luồng, proc1 chỉ tăng khoảng 0,5 FPS so với proc0; lợi ích thấy rõ hơn ở drop và HOTA, phù hợp với độ phủ frame cao hơn. HOTA ở đây chưa chứng minh tracker association tốt hơn. Các lượt chỉ kéo dài khoảng 17,7 giây và cả bốn stream vẫn là bản sao VNTraffic, nên chưa đủ để bật proc1 mặc định hoặc kết luận nhiệt/độ ổn định dài hạn. Cần tiếp tục bài 5 luồng và AICC22-Custom đã có trong script.

Các rerun lịch sử trong commit `53e1e30` vẫn không dùng làm baseline: proc0 mất 29–42% frame (66–81 FPS, p95 118–167 ms), trong khi run1 đạt 0,6% drop, 114,5 FPS và p95 53 ms. Lượt proc0 lịch sử có nhiều batch-2/3 hơn; tắt sysmon không loại bỏ kết quả xấu. Artifact cũ không lưu Git SHA của run1 và lần kiểm tra clocks bằng tiến trình không root báo lỗi, nên không thể hồi tố xác nhận toàn bộ điều kiện của hai lượt đó. Dùng chúng làm dấu hiệu chẩn đoán, không gộp vào baseline.

Một lượt proc1 mới ngày 01/12/2026 đã hoàn tất cho B3 k=3 với bốn bản sao VNTraffic, TensorRT FP16 và MAXN. Đây là một lượt ngắn cho mỗi chế độ, không phải A/B có kiểm soát: realtime 2038/2040 frame, 0,1% drop, 115 FPS, p95 29,9 ms, HOTA 69,386; offline 2040/2040 frame, 262 FPS, HOTA 69,865. IPC khoảng 0,08 ms/frame và worker thoát sạch. Hai frame mất ở realtime là frame 2–3 của stream 0 lúc khoảng 0,12 s; frame đầu có latency 121,8 ms và sau đó không còn drop. HOTA 69,386 bằng trung bình của stream 0 (67,904) và ba bản sao giống nhau (mỗi stream 69,880), nên mức tăng so với lần chạy cũ phản ánh frame coverage ở khởi động, không chứng minh tracker tốt hơn. Các phép đo so sánh nên warm up detector trước khi bắt đầu đồng hồ và báo riêng latency/drop khởi động.

Offline đạt 262 FPS với `det_busy_ratio` 0,97 và detect 3,705 ms/frame, gần trần lý thuyết detector khoảng 270 FPS. Với batch 2, detect tổng là 28,96 ms nhưng inference chiếm 14,37 ms; phần còn lại chủ yếu là tiền/hậu xử lý CPU. Đây là dấu hiệu tracker không còn là nút thắt offline trên lượt này, nên bước profile kế tiếp tập trung vào preprocessing/postprocessing detector. Các kết quả mới vẫn chỉ là quan sát một lượt: thời lượng realtime 17,72 giây, offline 7,79 giây; không đủ để kết luận nhiệt hay hiệu năng dài hạn. Bốn bản sao cùng video cũng không tạo thành bốn mẫu nội dung độc lập cho HOTA.

Số CPU theo process trong sysmon mới vẫn có thể dùng: realtime ghi nhận tổng khoảng 1,2 core, process main khoảng 35%, mỗi tracker worker khoảng 16%, nhân nóng nhất có median 28%. Ở bốn luồng, tải tổng ở mức nhu cầu và số liệu này không chỉ ra giới hạn do GIL. CPU theo thread trong artifact chưa dùng được: `cpu_pct` bị thiếu hệ số 100 nên giá trị hiện ra thấp hơn thực tế 100 lần (ví dụ 0,1–0,3 tương ứng xấp xỉ 10–30%). Đã sửa phép tính cho các lượt sau; cần tạo lại capture để có số thread hợp lệ. Vì vậy Bước 0 — tách tải main và detector theo thread — chưa được xác nhận bởi lượt vừa chạy.

Sau A/B ngày 01/12, đã khôi phục các phép chuyển bbox và hot loop `predict()` của OC-SORT mặc định theo repo cũ. Nhánh Kalman vector hóa vẫn opt-in; `tracker_procs=0` giữ nguyên scheduler async cũ. A/B trên commit `6083be3` xác nhận proc0 trở lại gần baseline lần 1.

## Căn cứ từ lần chạy ngày 20/11/2026

Các số dưới đây được chép từ báo cáo “Nhận xét kết quả chạy trên Jetson Orin AGX — lần 1”, chạy một lần/cấu hình trên Jetson Orin AGX MAXN + `jetson_clocks`, TensorRT FP16, bốn bản sao VNTraffic 1080p 30 FPS. Đây là đường cơ sở có giá trị tham khảo, không phải đo kiểm độ tin cậy thống kê.

| Cấu hình TensorRT, real-time | Rơi frame | Độ trễ TB / p95 | HOTA | CPU tracker, ms/frame đã xử lý |
|---|---:|---:|---:|---:|
| B3 k=2 | 8.0% | 28 / 73 ms | 64.85 | est 1.71 + track 3.03 |
| B3 k=3 | 0.6% | 16 / 53 ms | 68.63 | est 2.18 + track 2.50 |
| B3 k=4 | 5.5% | 23 / 70 ms | 61.03 | est 3.26 + track 2.93 |
| B3 k=6 | 27.7% | 34 / 105 ms | 43.12 | est 4.84 + track 3.45; advance 1.83 |

Ở k=2, 293/334 lượt detect là batch 2, thời gian detect trọn gói khoảng 29 ms/lượt nhưng forward 14.3 ms. Tổng forward khoảng 4.5 giây trên 17.7 giây, tức GPU bận khoảng 26%. Với một ảnh, detect trọn gói là 16–17 ms, trong đó forward khoảng 8.5 ms. Vì letterbox, NMS và rescale vẫn chạy CPU ở tiến trình chính, tách tracker không loại bỏ nút thắt CPU của detect.

Ở B3 k=3, tracking 2.50 ms cộng estimation 2.18 ms trên mỗi frame đã xử lý × khoảng 114 frame/s tương đương khoảng 0.53 CPU-core. Chỉ phần này có thể được chuyển khỏi vòng điều phối; đây không phải dự báo mức tăng thông lượng.

### Kiểm chứng giả thuyết GIL và tăng số track

Kết luận “một nhân bận 96–100%, trung bình 12 nhân 8%, vì vậy GIL là nút thắt” trong báo cáo lần 1 chưa đứng vững. Log tegrastats dài khoảng 58 phút, không phải hai giờ; khoảng 43 phút là build TensorRT. Thống kê gộp cả build không thể đại diện cho lượt real-time. Cắt xấp xỉ theo cửa sổ cấu hình cho tổng tải khoảng 2.5–2.8 core và ở k=3, ba core bận nhất có trung vị 100%. Cửa sổ đó vẫn lẫn predecode và TrackEval, và tegrastats không phân biệt main thread với thread detect.

Giả thuyết k lớn làm tăng số track sống vẫn chưa có số track sống theo k để xác nhận. Báo cáo lần 1 chỉ đo thấy estimation tăng từ 2.6 ms ở k=3 lên 5.6 ms ở k=6. `tools/bench_tracker.py` đã báo cáo số track mean/max; phải lưu kết quả cho mỗi k và đối chiếu với CPU thread/process khi đo lại.

## Kiểm toán thiết kế và thay đổi trong nhánh này

`MultiStreamRunner.run_async()` chạy detect trong một worker thread. Ở chế độ tracker process, mỗi stream có một process và một pipe song công; pipe giữ thứ tự command của chính stream đó. NCC và `async_gpu=0` không được hỗ trợ. `tracker_procs=0` vẫn là mặc định.

Hai điểm gây chờ không cần thiết đã được sửa:

- Worker trước đây hỏi parent cấp ID cho mỗi track mới. Parent phục vụ theo thứ tự stream, khiến worker sau có thể chờ worker trước dù hai stream độc lập. ID giờ bắt đầu cục bộ trong từng worker. Mỗi stream được ghi vào file MOT riêng và TrackEval đánh giá riêng từng stream, nên chỉ cần ID ổn định trong stream. Kiểm tra tương đương chuẩn hóa nhãn ID trước khi so file MOT.
- Vòng lặp trước đây không chọn tick mới cho bất kỳ stream nào khi còn tracker update pending. Giờ chỉ stream đang chờ worker của chính nó bị đánh dấu busy. Những stream khác có thể tiếp tục; từng pipe vẫn giữ thứ tự lệnh và mỗi stream chỉ có một command đang tác động tới policy/tracker.

Spawn worker gọi target trong `emo_ocsort.tracker_proc`; module này không import PyTorch. `tools/run_multi.py` import NumPy và OpenCV ở cấp module nhưng chỉ import Torch trong hàm chạy detector của tiến trình chính. Thời gian startup, PSS/RSS từng process, số thread CPU và thời gian IPC cần được ghi lại; chưa có số đo được chấp nhận cho các chi phí này. `perf_counter()` trên Linux dùng đồng hồ monotonic dùng chung giữa process; bài đo phải xác nhận sai lệch bằng so sánh timestamp gửi/hoàn tất.

`--pin_trackers` hiện ghim tracker vào các CPU khả dụng đầu tiên, không ghim main hoặc detector và có thể chọn core 0. Không bật pinning làm mặc định. Khi đo, so sánh không ghim với phân vùng core được xác nhận trên chính thiết bị; ghi cả core affinity của main, detector và tracker.

## So sánh phương án

| Phương án | Độ phức tạp | Lợi ích có thể có | Rủi ro | RAM / IPC |
|---|---|---|---|---|
| A. Một process, Kalman vector hóa | Thấp–vừa; code opt-in đã có | Tập trung vào chi phí predict/skip tăng theo k; chưa có số Orin hợp lệ được chấp nhận | sai khác số học; có thể không giảm association/NMS | Ít RAM thêm, không IPC |
| B. Một tracker process mỗi stream | Vừa; đã có code, vừa bỏ cấp ID toàn cục và cổng chờ batch | Tận dụng core khác, các worker chạy độc lập; lợi ích real-time chưa được xác nhận bằng lượt đo sạch | thêm startup, lỗi worker, áp lực bộ nhớ và tranh CPU | Một process/stream, pipe cho lệnh/kết quả; IPC phải đo |
| C. Một process tracker chung | Vừa | Tách tracker khỏi GIL của detector/main | tracker vẫn tuần tự trên một core; queue có thể thành nút thắt | Ít RAM hơn B, nhưng vẫn IPC |
| D. B + đưa preprocess/NMS lên GPU | Cao; cần sửa đường detector | Xử lý phần CPU detect vẫn còn sau khi tách tracker | thay đổi detector/độ chính xác; phụ thuộc backend | RAM GPU thêm, IPC tracker như B |
| E. A + B | Vừa–cao | Giảm predict/skip và song song hóa tracker nếu cả hai là phần đáng kể | nhiều biến thể cần cô lập; lợi ích có thể chồng lấn | RAM/process như B, không tăng IPC vì A |

**Khuyến nghị:** đo riêng A và B trước; chỉ chọn E nếu phép đo thread/process cho thấy prediction còn đáng kể sau vector hóa và B cải thiện real-time. Không chọn C vì tracker chung vẫn là hàng đợi tuần tự. Nếu detect CPU vẫn chi phối, thử D sau khi có baseline mới. Trong các lựa chọn này, E hoặc D có đường mở rộng tới luồng thứ năm; nhưng baseline offline k=3 chỉ 144.1 FPS so với nhu cầu 150 FPS, nên chưa có dư địa chứng minh cho 5 luồng.

## Tiêu chí kết luận

- **Tương đương offline:** dùng detection cache, so file MOT mỗi stream sau ánh xạ ID ổn định; đồng thời so HOTA, IDSW, FP và FN. Test cache cục bộ kiểm tra đúng định dạng và thứ tự stream.
- **Real-time trên Orin, 4 luồng:** rơi frame ≤1–2%, p95 ≤100 ms. B3 k=3 là mốc không thoái lui: lần 1 đạt 0.6%, 53 ms, HOTA 68.63.
- **Mục tiêu k=2:** chỉ ghi đạt nếu ba lần chạy trở lên và khoảng tin cậy/độ phân tán hỗ trợ HOTA khoảng 70 trở lên; báo cáo lần 1 cho biết nhiễu HOTA khoảng ±1–2 điểm.
- **Chi phí:** startup, RSS/PSS, CPU main/detector/tracker, IPC trung bình/p99, nhiệt và ổn định queue trong lượt dài.
- Không suy diễn tốc độ Jetson từ máy phát triển. Không dùng detection cache để đo tốc độ real-time.

## Kế hoạch đo lại

Chạy `bash tools/jetson_tracker_process_rerun.sh` trên Orin sau khi cấu hình TensorRT theo `docs/JETSON.md`. Script tạo phase có timestamp mới, không ghi đè output cũ; mặc định chạy ba lượt xen kẽ proc0/proc1 cho B1 và B3 k=2..6, đo sysmon, thử B3 k=2/3 với năm luồng, sau đó chạy ổn định 10 phút cho k=2/3 ở cả hai chế độ. Có thể đổi `PHASE`, `REPEAT`, `LONG_DURATION_S`, `EMO_OUTPUT_ROOT` và `PY` qua biến môi trường.

Nhóm `ab_b3k3` chạy riêng baseline B3 k=3; `--tracker_procs both --repeat 3` đổi thứ tự mỗi lượt thành 0→1, 1→0, 0→1. Script khóa clock bằng sudo, lưu output `sudo jetson_clocks --show` vào phase và nhúng nội dung đó vào mỗi `config.json`; mỗi lượt khởi tạo detector và warm-up các batch size 1..N ba lần trước timer. Cùng cặp A/B được chạy thêm trên AICC22-Custom. Năm luồng B3 k=2/3 hiện là bài stress tải cao; thứ tự proc0/proc1 cũng đổi theo lượt.

Mỗi lượt cần giữ `config.json`, `summary.json`, `metrics.json`, `sysmon.json`, `sysmon.csv`, log tegrastats và output raw. Config ghi Git SHA, trạng thái working tree, trạng thái clocks từ lệnh sudo và các batch size/iteration warm-up. Sysmon ghi CPU từng thread trên Linux `/proc/<pid>/task/*/stat`, process CPU/PSS, core load, GPU, nhiệt và điện năng; các artifact tạo trước khi sửa hệ số 100 không có CPU thread hợp lệ và không dùng để so sánh thread. `summary.json` ghi riêng thời gian detector preprocess, inference và postprocess theo batch size để profile CPU/GPU; preprocessing gồm letterbox, tensor conversion và copy, postprocess gồm NMS, rescale và copy kết quả về CPU. Dùng `tools/summarize_tracker_process.py --phase <phase>` để tạo bảng Markdown mean ± độ lệch chuẩn mẫu giữa các lượt. `tools/bench_tracker.py` cần chạy với cùng cache cho mỗi k để ghi số track sống mean/max.

Sau khi có số liệu sạch:

1. So proc0/proc1 cho bốn luồng B3 k=2,3,4,6 và B1; đối chiếu cả drop, p95, HOTA, CPU process và CPU từng thread từ sysmon đã sửa.
2. Chạy vectorized Kalman độc lập với cùng k/cấu hình; sau đó mới thử kết hợp A+B nếu cả hai đóng góp.
3. Thử pinning theo phân vùng main/detect và tracker, so với không ghim; không mặc định ghim core 0.
4. Kiểm tra process không mồ côi sau Ctrl+C, lỗi worker và dừng giữa lượt.
5. Xác nhận 10 phút k=2/3 không tăng queue, không giảm xung do nhiệt; xác nhận lại kết quả 5 luồng trước khi khuyến nghị mở rộng.

## Việc chưa được kiểm chứng

Chưa có phép đo A/B mới được chấp nhận sau khi loại các output hiện tại khỏi căn cứ. Chưa có phép đo CPU theo thread trong khoảng real-time sạch, startup/RAM worker được chấp nhận, p99 IPC, track count theo k, kiểm chứng đồng hồ giữa process, pinning, ma trận năm luồng hay lượt ổn định 10 phút k=2 và k=3. Vì vậy tài liệu này không khẳng định tách process đã đạt mục tiêu HOTA 70 hoặc đã loại bỏ GIL khỏi nút thắt tổng thể.
