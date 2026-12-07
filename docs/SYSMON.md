Warning: truncated output (original token count: 3080)
Total output lines: 145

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
- `summary.json` cũng ghi `det_pre_ms_per_batch`, `det_infer_ms_per_batch`, `det_post_ms_per_batch` để tách preprocessing, forward inference và NMS/rescale theo cỡ batch.
- `frame_events.jsonl`: chỉ tạo khi sysmon bật ở chế độ realtime; mỗi dòng ghi frame được xử lý hoặc rơi cùng thời điểm đến và độ trễ. Dữ liệu này dùng để tính drop ratio và p95 latency theo cửa sổ dài.
- `sysmon.csv`: chuỗi mẫu hệ thống. JSON trong các cột `tegra_json`, `cpu_cores_json`, `processes_json`, `threads_json` được giữ nguyên theo từng mẫu.
- `sysmon.json`: tổng hợp hệ thống trong đúng khoảng `[t_start_wall, t_end_wall]`; `cpu.threads` báo CPU trung bình theo TID, còn `mem.processes` báo CPU/RSS/PSS theo process. Từ commit sửa lỗi scale trở đi, CPU thread được tính theo phần trăm trên một core; artifact cũ trước sửa lỗi thấp hơn thực tế 100 lần và không dùng để đối chiếu thread.
- `sysmon_capture_status.json`: nguồn tegrastats, khoảng lấy mẫu và lỗi nguồn nếu có.
- `sysmon.stderr.log`: lỗi khởi chạy bộ lấy mẫu nếu có.

Thời gian đo bắt đầu ngay trước `runner.run()` và kết thúc ngay sau khi vòng chạy hoàn tất. Giải mã, nạp/warmup model và khởi động tracker workers nằm ngoài khoảng đo. Thời gian khởi động workers, exit code từng worker và số worker còn sống sau cleanup được ghi riêng trong `summary.json`.

## Nguồn tegrastats

Khi biến môi trường `EMO_TEGRASTATS_LOG` trỏ tới file đang được ghi, runner đọc file đó và cắt theo khoảng thí nghiệm. `tools/jetson_run.sh` vẫn giữ tegrastats toàn cục như trước, tự đặt biến này và truyền PID logger để đo CPU của chính tegrastats. Khi chạy thủ công với logger toàn cục, có thể đặt cả `EMO_TEGRASTATS_PID`. Nếu không có file log, `--sysmon 1` thử khởi chạy `tegrastats --interval <ms>` trong process theo dõi; nếu lệnh không tồn tại, các mẫu `/proc` vẫn được thu và lý do được ghi vào `sysmon.json`.

Timestamp trong file log tegrastats là giờ cục bộ, độ phân giải một giây và không kèm múi giờ. Khi chuyển sang epoch, chương trình dùng múi giờ cục bộ của máy đang phân tích log; timestamp được xem là đại diện cho khoảng một giây đó và kẹp vào biên cửa sổ đo. Sai số căn thời gian tối đa xấp xỉ một giây. Hãy giữ timezone của Jetson ổn định trong cả phiên đo và xử lý log trên Jetson để tránh lệch giờ.

`jetson_run.sh` không chạy tegrastats lần thứ hai c…1080 tokens truncated… k=3.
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

## Tiêu chí cần đo trên Jetson

Chạy offline có và không có sysmon ít nhất ba lần xen kẽ để so sánh overhead; kiểm tra chênh lệch throughput và tổng CPU của sysmon/tegrastats. Chạy tracker process 0/1 với cùng weights, cache, sequence và cấu hình; sau đó chạy dài 10 phút trở lên với cửa sổ 60 giây. Không kết luận hiệu năng chỉ từ log gộp hoặc lượt ngắn. Xem [đề xuất tách tracker](PROPOSAL_tracker_process.md) để biết đường cơ sở từ báo cáo lần 1, phạm vi chưa kiểm chứng và tiêu chí quyết định.
