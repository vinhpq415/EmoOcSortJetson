# Hướng dẫn chạy đề xuất 2 và 3

Các lệnh dưới đây chạy từ thư mục `EmoOcSortJetson`. Nếu repo nằm ở `~/emo/EmoOcSortJetson`:

```bash
cd ~/emo/EmoOcSortJetson
```

Mặc định kết quả được lưu dưới `outputs/phase4/`. Có thể đổi thư mục này bằng `EMO_OUTPUT_ROOT`.

## Đề xuất 2: đo chi phí detect

Branch: `perf/detect-pre-post-breakdown`. Script này đo các bước letterbox, chuẩn bị tensor, upload,
chuẩn hoá, inference, NMS, scale box và copy kết quả về CPU. Mặc định dùng 20 warmup và đo 200 frame
VNTraffic; đầu ra là `outputs/phase4/detect_breakdown.json`.

```bash
git switch perf/detect-pre-post-breakdown
python tools/detect_breakdown.py
```

Script tự dùng weights/engine và dữ liệu theo các biến `EMO_WEIGHTS`, `EMO_DATA_ROOT`, `EMO_YOLOV5_DIR`
đã cấu hình trong môi trường. Có thể đổi số frame đo, tối thiểu 200:

```bash
python tools/detect_breakdown.py --frames 250 --warmup 20
```

Hiện chưa có thay đổi mới cho GPU preprocessing hoặc NMS. Letterbox vẫn chạy trên CPU, chuẩn hoá chạy
trên GPU như trước; YOLOv5 NMS hiện hữu đã chạy trên tensor GPU. Dùng số liệu breakdown trước khi chọn
bước tối ưu tiếp theo.

## Đề xuất 3: tracking trong process riêng

Chuyển sang branch `feat/tracker-process-per-stream`. `--tracker_procs 0` giữ OC-SORT trong process chính;
`--tracker_procs 1` tạo một process `spawn` riêng cho tracker của mỗi stream. Cờ này chỉ hỗ trợ cùng
`--async_gpu 1` và policy `none`, `reuse` hoặc `periodic_est`; `ncc` không hỗ trợ.

### So sánh nhanh đầu ra MOT

Lệnh smoke test dùng 100 frame, cần cache detection phù hợp. Nó ghi `raw/s<i>.txt` và `summary.json`,
nhưng bỏ qua TrackEval vì có `--max_frames`.

```bash
git switch feat/tracker-process-per-stream
python tools/run_multi.py --exp offline_proc0_smoke --mode offline --use_cache --max_frames 100 --tracker_procs 0
python tools/run_multi.py --exp offline_proc1_smoke --mode offline --use_cache --max_frames 100 --tracker_procs 1
```

So sánh các file `outputs/phase4/offline_proc0_smoke/raw/s0.txt` với
`outputs/phase4/offline_proc1_smoke/raw/s0.txt`, và tương tự cho các stream còn lại.

### Đánh giá HOTA, MOTA, IDF1 trên toàn bộ sequence

Bỏ `--max_frames` để chạy đủ sequence và TrackEval. Cần cache detection đầy đủ; cả hai cấu hình phải dùng
cùng sequence, policy, tracker và detection cache.

```bash
python tools/run_multi.py --exp offline_proc0 --mode offline --use_cache --tracker_procs 0
python tools/run_multi.py --exp offline_proc1 --mode offline --use_cache --tracker_procs 1
```

Các metric HOTA, MOTA, IDF1 nằm trong `outputs/phase4/<exp>/metrics.json`. File MOT thô nằm trong
`outputs/phase4/<exp>/raw/s<i>.txt`; thời gian, batch và `det_busy_ratio` nằm trong `summary.json`.

### Đo realtime trên Jetson

Các lệnh sau chạy detection thật, policy B3 (`periodic_est`) với `k=3`, bốn stream mặc định. Không dùng
`--use_cache` khi đo tốc độ detect. Cờ `--pin_trackers 1` ghim worker vào các CPU khả dụng; có thể bỏ cờ
này để dùng scheduler mặc định.

```bash
python tools/run_multi.py --exp RT_B3k3_proc0 --mode realtime --policy periodic_est --k 3 --skip_oru False --tracker_procs 0
python tools/run_multi.py --exp RT_B3k3_proc1 --mode realtime --policy periodic_est --k 3 --skip_oru False --tracker_procs 1 --pin_trackers 1
```

Mỗi lần chạy đầy đủ cũng ghi `metrics.json` và `summary.json` dưới `outputs/phase4/<exp>/`. Để đánh giá
hiệu năng, chạy từng cấu hình xen kẽ và lặp lại theo ma trận k cần đo; không suy ra tốc độ Jetson từ
smoke test hoặc máy phát triển.

## Chạy ma trận RT1, RT, O7 và OFF ở cả hai chế độ tracker

Đoạn Bash sau chạy các cấu hình tương ứng với `tools/run_phase4.py` cho cả `tracker_procs=0` và `1`.
Nó dùng detector thật, không dùng cache và không giới hạn frame. Các kết quả được tách vào
`outputs/phase4/tracker_proc0/` và `outputs/phase4/tracker_proc1/`.

```bash
run_case() {
  local tracker_procs="$1"
  local exp="$2"
  shift 2
  python tools/run_multi.py --phase "tracker_proc${tracker_procs}" --exp "$exp" \
    --tracker_procs "$tracker_procs" "$@"
}

run_pair() {
  local exp="$1"
  shift
  run_case 0 "$exp" "$@"
  run_case 1 "$exp" "$@"
}

# RT1 and RT B1.
run_pair RT1_B1 --mode realtime --streams 1 --offsets 0
run_pair RT_B1 --mode realtime

# Real-time B3 k sweep.
for k in 2 3 4 5 6; do
  run_pair "RT_B3_k${k}_fast" --mode realtime \
    --policy periodic_est --k "$k" --skip_oru False
done

# NCC is unsupported with tracker processes; run only its process-0 baselines.
run_case 0 RT_NCC0.75_k4_fast --mode realtime --policy ncc --k 4 \
  --sim_thresh 0.75 --skip_oru False
run_case 0 RT_NCC0.75_k6_fast --mode realtime --policy ncc --k 6 \
  --sim_thresh 0.75 --skip_oru False

# O7 CUDA-graph / switch-interval variants.
for k in 3 6; do
  run_pair "O7_B3_k${k}_fast_none" --mode realtime \
    --policy periodic_est --k "$k" --skip_oru False --cuda_graph 0 --switch_interval 0
  run_pair "O7_B3_k${k}_fast_graphonly" --mode realtime \
    --policy periodic_est --k "$k" --skip_oru False --switch_interval 0
  run_pair "O7_B3_k${k}_fast_switchonly" --mode realtime \
    --policy periodic_est --k "$k" --skip_oru False --cuda_graph 0
done

# Offline full-frame runs.
run_pair OFF_B1 --mode offline
run_pair OFF_B3_k3_fast --mode offline --policy periodic_est --k 3 --skip_oru False
run_pair OFF_B3_k6_fast --mode offline --policy periodic_est --k 6 --skip_oru False
run_pair OFF_B3_k6_fast_noO7 --mode offline --policy periodic_est \
  --k 6 --skip_oru False --cuda_graph 0 --switch_interval 0

# async_gpu=0 is unsupported with tracker processes; run only its process-0 baseline.
run_case 0 OFF_B3_k6_fast_sync --mode offline --policy periodic_est \
  --k 6 --skip_oru False --async_gpu 0

python tools/summarize_multi.py --phase tracker_proc0
python tools/summarize_multi.py --phase tracker_proc1
```

Mỗi cấu hình khả dụng chạy mode 0 rồi mode 1 liền nhau để hạn chế sai lệch nhiệt. Ma trận giữ NCC và
cấu hình `async_gpu=0` ở mode 0 vì process tracker không hỗ trợ chúng. So sánh các
metric trong `metrics.json`, thời gian/drop/batch trong `summary.json`, và đầu ra MOT trong `raw/`.
Để đo tốc độ realtime, không thêm `--use_cache`: cache làm detector gần như tức thời và thay đổi tải
cũng như hành vi rơi frame. Dùng cache cho các lượt offline chỉ nhằm kiểm tra độ tương đương tracking.
