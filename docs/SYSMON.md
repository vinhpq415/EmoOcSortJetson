# Theo dõi hệ thống theo từng thí nghiệm

Tài liệu này hướng dẫn đo tải CPU/GPU, RAM, process tracker, công suất, nhiệt độ và clock cho từng lần chạy. Bộ lấy mẫu chạy trong process Python riêng; mặc định sysmon tắt để không thêm việc lấy mẫu vào lần chạy thông thường.

## Bật cho một thí nghiệm

```bash
python tools/run_multi.py \
  --phase tracker_ab --exp RT_B3_k3_proc0__r1 \
  --mode realtime --policy periodic_est --k 3 --skip_oru False \
  --tracker_procs 0 --sysmon 1
```

Đổi `--tracker_procs 0` thành `1` để chạy một process tracker cho mỗi luồng. Chế độ process yêu cầu `--async_gpu 1` (mặc định), và không hỗ trợ policy `ncc`.

Kết quả xuất hiện dưới `outputs/<phase>/<exp>/` (hoặc `EMO_OUTPUT_ROOT/<phase>/<exp>/`):

- `config.json`: cấu hình runner, trạng thái `nvpmodel`, trạng thái `jetson_clocks`, dòng tegrastats gần nhất trước lần chạy và lựa chọn sysmon.
- `summary.json`: số liệu runner, `t_start_wall`/`t_end_wall`, latency mean/p95/p99/max theo luồng và toàn bộ luồng; khi sysmon bật có đường dẫn và số lượng sự kiện frame.
- `frame_events.jsonl`: chỉ tạo khi sysmon bật ở chế độ realtime; mỗi dòng ghi frame được xử lý hoặc rơi cùng thời điểm đến và độ trễ. Dữ liệu này dùng để tính drop ratio và p95 latency theo cửa sổ dài.
- `sysmon.csv`: chuỗi mẫu hệ thống. JSON trong các cột `tegra_json`, `cpu_cores_json`, `processes_json` được giữ nguyên theo từng mẫu.
- `sysmon.json`: tổng hợp hệ thống trong đúng khoảng `[t_start_wall, t_end_wall]`.
- `sysmon_capture_status.json`: nguồn tegrastats, khoảng lấy mẫu và lỗi nguồn nếu có.
- `sysmon.stderr.log`: lỗi khởi chạy bộ lấy mẫu nếu có.

Thời gian đo bắt đầu ngay trước `runner.run()` và kết thúc ngay sau khi vòng chạy hoàn tất. Giải mã, nạp/warmup model và khởi động tracker workers nằm ngoài khoảng đo. Thời gian khởi động workers, exit code từng worker và số worker còn sống sau cleanup được ghi riêng trong `summary.json`.

## Nguồn tegrastats

Khi biến môi trường `EMO_TEGRASTATS_LOG` trỏ tới file đang được ghi, runner đọc file đó và cắt theo khoảng thí nghiệm. `tools/jetson_run.sh` vẫn giữ tegrastats toàn cục như trước, tự đặt biến này và truyền PID logger để đo CPU của chính tegrastats. Khi chạy thủ công với logger toàn cục, có thể đặt cả `EMO_TEGRASTATS_PID`. Nếu không có file log, `--sysmon 1` thử khởi chạy `tegrastats --interval <ms>` trong process theo dõi; nếu lệnh không tồn tại, các mẫu `/proc` vẫn được thu và lý do được ghi vào `sysmon.json`.

Timestamp trong file log tegrastats là giờ cục bộ, độ phân giải một giây và không kèm múi giờ. Khi chuyển sang epoch, chương trình dùng múi giờ cục bộ của máy đang phân tích log; timestamp được xem là đại diện cho khoảng một giây đó và kẹp vào biên cửa sổ đo. Sai số căn thời gian tối đa xấp xỉ một giây. Hãy giữ timezone của Jetson ổn định trong cả phiên đo và xử lý log trên Jetson để tránh lệch giờ.

`jetson_run.sh` không chạy tegrastats lần thứ hai cho mỗi thí nghiệm. Việc hai process tegrastats cùng chạy trên Jetson chưa được xác nhận; không dùng nguồn `live` song song với logger toàn cục trước khi kiểm tra trên đúng phiên bản JetPack. Kiểm tra bằng cách đọc `tegrastats --help`, chạy hai logger với file riêng trong một phiên ngắn, xác nhận cả hai còn hoạt động và ghi dữ liệu, rồi so sánh với phiên chỉ có một logger. Không có Jetson trong môi trường phát triển này nên kiểm tra đó còn phải thực hiện trên thiết bị.

## Chạy nhiều cấu hình xen kẽ

`tools/run_phase4.py` hỗ trợ lặp và so sánh process tracker. `--tracker_procs both` chạy process 0 rồi process 1 cho mỗi cấu hình, và `--repeat 3` lặp đôi đó ba lần theo thứ tự `0, 1, 0, 1, 0, 1`. Tên thí nghiệm nhận hậu tố `__proc0`/`__proc1` và `__r1`…:

```bash
python tools/run_phase4.py ksweep --phase tracker_ab \
  --tracker_procs both --repeat 3 --sysmon 1 --long_window_s 60
```

Có thể chỉ chạy một chế độ với `--tracker_procs 0` hoặc `1`. Các cấu hình `ncc` và `async_gpu=0` bị bỏ qua ở phía process 1 vì chưa được hỗ trợ. Mỗi lần lặp phải có tên mới; `run_phase4.py` bỏ qua thư mục đã có `metrics.json` trừ khi truyền `--force`.

Để chạy toàn bộ quy trình Jetson với lựa chọn tương tự:

```bash
SYSMON=1 REPEAT=3 TRACKER_PROCS=both LONG_WINDOW_S=60 \
  bash tools/jetson_run.sh
```

Giá trị mặc định giữ quy trình cũ: `SYSMON=0`, `REPEAT=1`, `TRACKER_PROCS=none`, cửa sổ dài 60 giây. Có thể chỉnh chu kỳ lấy mẫu bằng `SYSMON_INTERVAL=0.5`. Script vẫn ghi một log tegrastats toàn cục cho cả phiên.

### Một lệnh chạy toàn bộ đánh giá Orin

README có lệnh cũ `bash tools/jetson_run.sh` để chạy kiểm tra môi trường, build engine, đo đơn luồng và ma trận Phase 4. Lệnh đó giữ mặc định cũ. Để chạy cả đánh giá tách tracker và giám sát phần cứng theo yêu cầu của nhánh này, dùng:

```bash
OUTPUT_DIR=${EMO_OUTPUT_ROOT:-$PWD/outputs/jetson_full}
mkdir -p "$OUTPUT_DIR"
set -o pipefail
bash tools/jetson_orin_evaluation_suite.sh 2>&1 | tee "$OUTPUT_DIR/run.log"
```

`2>&1` gộp stderr vào stdout trước khi pipe; `tee` ghi mọi dòng hiển thị từ lệnh vào `run.log` và vẫn hiện trên terminal. Tạo thư mục trước vì `tee` mở file trước khi script bắt đầu. `tee` ghi đè file log cùng tên; dùng `tee -a` nếu muốn nối thêm. Thư mục log riêng tránh ghi đè `run.log` đang có ở gốc repo.

Script đặt `EMO_OUTPUT_ROOT=outputs/jetson_full`, bật sysmon, chạy ma trận TensorRT/PyTorch với `tracker_procs=0/1` xen kẽ ba lần, chạy B3 k=3 offline 900 frame với sysmon tắt/bật xen kẽ ba lần để đo overhead, rồi chạy B3 k=3 realtime 30 phút với tracker process và cửa sổ hệ thống 60 giây. Bài offline overhead dùng cùng tracker process 1 ở cả hai nhánh để cô lập chi phí sysmon. Lượt 30 phút lặp frame đã giải mã theo FPS nguồn và bỏ TrackEval; các lượt ma trận đầy đủ vẫn tạo metrics TrackEval. Log console và artifacts thí nghiệm là hai đầu ra bổ sung: `run.log` chứa stdout/stderr hiển thị, còn `outputs/jetson_full/` chứa JSON/CSV, prediction, metrics và tegrastats.

Kết quả chính:

- `full_run_summary.md`: chỉ mục các bảng và log tegrastats.
- `jetson_trt/` và `jetson_pt/`: ma trận A/B, `summary.md`/`summary.csv`, `sysmon_summary.md`/`sysmon_summary.csv`, và `tracker_proc_compare.md` đối chiếu riêng B3 k=3.
- `jetson_full_overhead/`: các lần lặp bật/tắt sysmon và `sysmon_compare.md` đối chiếu throughput cùng tải hệ thống.
- `jetson_full_long/ORIN_B3_k3_tracker1_1800s/`: dữ liệu cửa sổ dài, summary runner và chuỗi CSV.

Có thể đổi số lần lặp, số frame offline, thời lượng và thư mục gốc:

```bash
export REPEAT=3 OFFLINE_FRAMES=900 LONG_DURATION_S=1800 EMO_OUTPUT_ROOT=/data/orin_full
OUTPUT_DIR=$EMO_OUTPUT_ROOT
mkdir -p "$OUTPUT_DIR"
set -o pipefail
bash tools/jetson_orin_evaluation_suite.sh 2>&1 | tee "$OUTPUT_DIR/run.log"
```

Lệnh full tốn thời gian vì vẫn chạy cả ma trận đánh giá gốc và TrackEval. Để chỉ chạy ma trận gốc, dùng `jetson_run.sh`; để chỉ chạy một thí nghiệm, dùng `run_multi.py` như phần đầu tài liệu.

## Tổng hợp lần lặp và so sánh A/B

Các lần lặp cùng tên cấu hình được gộp thành mean/min/max. Tên nhóm gồm cả chế độ tracker, ví dụ `RT_B3_k3_fast__proc0` và `RT_B3_k3_fast__proc1`:

```bash
python tools/summarize_sysmon.py --phase tracker_ab
python tools/summarize_sysmon.py --phase tracker_ab \
  --compare RT_B3_k3_fast__proc0 RT_B3_k3_fast__proc1
```

Lệnh ghi `sysmon_summary.csv` và `sysmon_summary.md` trong thư mục phase. Bảng chứa drop ratio, latency mean/p95/p99/max, throughput, từng stage `ms_per_processed_frame`, IPC, detector busy ratio, tải core cao nhất, GPU, RAM/PSS, công suất từng rail và nhiệt độ từng sensor. Các rail được báo riêng vì có thể chồng lấn.

Để kiểm tra từng giới hạn độc lập, tạo JSON ngưỡng, ví dụ:

```json
{
  "ipc_ms_mean_max": 1.5,
  "max_core_mean_pct_max": 85,
  "drop_ratio_max": 0.01
}
```

Rồi chạy:

```bash
python tools/summarize_sysmon.py --phase tracker_ab \
  --accept outputs/tracker_ab/limits.json \
  --config RT_B3_k3_fast__proc0 --config RT_B3_k3_fast__proc1
```

Mỗi tiêu chí in riêng giá trị đo, giới hạn và `PASS`/`FAIL`; chương trình không đưa ra kết luận tổng thể.

## Cửa sổ dài và cách đọc

```bash
python tools/run_multi.py --exp B3_30min --mode realtime \
  --policy periodic_est --k 3 --skip_oru False --tracker_procs 1 \
  --sysmon 1 --long_window_s 60
```

Mỗi phần tử `windows` trong `sysmon.json` có nhiệt độ tối đa từng sensor, công suất trung bình từng rail, xung CPU tối thiểu, RAM trung bình và drop ratio/latency p95 nếu có frame events. `drop_ratio` theo cửa sổ được tính theo thời điểm đến của frame; p95 dùng latency frame hoàn tất trong cửa sổ đó.

Các khoảng trống lớn hơn 1.5 lần chu kỳ lấy mẫu được ghi trong `window.gaps`. `sysmon.json` cũng ghi nguyên nhân trường không đọc được trong `unavailable`. Ví dụ log có sẵn không chứa xung GPU trong `GR3D_FREQ`, nên `gpu_freq_mhz` là null với lý do cụ thể. Nếu kernel từ chối `smaps_rollup`, PSS process tương ứng là null. Không suy luận throttling chỉ từ nhiệt độ: `throttle_suspected` cần thấy xung CPU thấp hơn mức cao nhất quan sát được cùng cảnh báo nhiệt độ, nhưng vẫn chỉ là nghi vấn vì chương trình không có trạng thái throttle phần cứng hoặc clock lock làm chuẩn.

## Ví dụ từ log tegrastats hiện có

Parser đã đọc được 6.829/6.829 dòng (100%) từ `outputs/tegrastats_20261120_163857.log`. Dòng đầu được phân tích thành:

```json
{
  "ram_used_mb": 2444,
  "ram_total_mb": 30697,
  "swap_used_mb": 0,
  "cpu_core_count": 12,
  "cpu_core_10": {"util_pct": 100.0, "freq_mhz": 2201.0},
  "temperatures_c": {"cpu": 41.5, "tj": 41.5},
  "power_mw": {
    "VDD_GPU_SOC": {"instant_mw": 4401.0, "avg_mw": 4401.0},
    "VDD_CPU_CV": {"instant_mw": 3601.0, "avg_mw": 3601.0},
    "VIN_SYS_5V0": {"instant_mw": 3511.0, "avg_mw": 3511.0}
  }
}
```

Một phần `sysmon.json` tổng hợp từ 31 dòng đầu của file log:

```json
{
  "window": {"duration_s": 16.0, "samples": 31, "sample_gap_max_s": 1.0},
  "cpu": {"max_core_mean_pct": 78.65, "cores_over_50_mean": 1},
  "gpu": {"gpu_freq_mhz": {"mean": null, "p50": null, "p95": null, "max": null}},
  "mem": {"ram_used_mb": {"max": 4355.0}, "total_pss_mb_max": null},
  "power": {
    "VDD_GPU_SOC": {"mean_mw": 13370.81, "p95_mw": 28011.0, "max_mw": 30412.0}
  },
  "thermal": {"max_c": {"cpu": 43.968, "tj": 43.968}, "throttle_suspected": false},
  "unavailable": {
    "pss": "no process /proc samples were included in this log-only capture",
    "gpu_frequency": "this tegrastats format did not expose GR3D_FREQ clock data",
    "frame_window_metrics": "runner summary has no timestamped frame events"
  }
}
```

Toàn bộ JSON ví dụ đã sinh từ các dòng đó có tại [`docs/examples/sysmon_from_tegrastats_log.json`](examples/sysmon_from_tegrastats_log.json).

Đây chỉ là ví dụ phân tích log đã lưu; không phải phép đo hiệu năng mới. Các dòng log có độ phân giải thời gian 1 giây nên trong ví dụ có khoảng trống 1 giây so với chu kỳ mặc định 0.5 giây.

## Tiêu chí cần đo trên Jetson

Chạy offline có và không có sysmon ít nhất ba lần xen kẽ để so sánh overhead; kiểm tra chênh lệch throughput và tổng CPU của sysmon/tegrastats. Chạy tracker process 0/1 với cùng weights, cache, sequence và cấu hình; sau đó chạy dài 30 phút với cửa sổ 60 giây. Repo hiện chưa có số liệu mới từ Jetson, vì vậy không có kết luận hiệu năng nào được rút ra ở đây.
