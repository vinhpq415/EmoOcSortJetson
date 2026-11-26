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
