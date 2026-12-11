# Triển khai trên Jetson Orin AGX (Phase 5–9)

Mục tiêu: chạy ổn định trên Jetson Orin AGX (TensorRT FP16, MAXN, CPU 2201 MHz / GPU 1300 MHz khoá). Cấu hình Production đã chốt từ Phase 6–9 (mặc định trong `tools/run_multi.py`):
- độ phân giải **`384×640`** (`--imgsz 384 640`), GPU pre/postprocess bật (`--gpu_preprocess 1 --gpu_postprocess 1`);
- **B3 `k = 2` + `AFD=1` + `proc1` + ORU nhanh + `R4` (`skip_confirm_thresh=0.45`)** (`--policy periodic_est --k 2 --afd 1 --skip_oru False --skip_confirm_thresh 0.45 --tracker_procs 1`);
- vòng lặp bất đồng bộ (`--async_gpu 1`), dịch chuyển qua frame rơi khép kín (`--closed_form 1`), TensorRT FP16 batch `1..5`, warm-up worker thread trước `t0`.

Kết quả đối chiếu chi tiết Phase 6–7 xem tại **[docs/PHASE7_RESULTS_SUMMARY.md](PHASE7_RESULTS_SUMMARY.md)** và phân tích cải tiến Phase 9 tại **[docs/PHASE9_ISSUES_AND_PLAN.md](PHASE9_ISSUES_AND_PLAN.md)**. Nghiệm thu nhanh 4/5 luồng `VNTraffic` (30 FPS) + 4 luồng `AICC22-Custom` (10 FPS, `AFD`) bằng 1 lệnh: `bash tools/jetson_final_smoke.sh`.

> Lưu ý tương thích: khi không truyền `--tracker_procs`, `tools/run_multi.py` mặc định bật `1` và chỉ tự lùi về `0` nếu chạy chế độ cũ `--policy ncc` hoặc `--async_gpu 0` (truyền tường minh `--tracker_procs 0` nếu muốn ép `proc0`). Nguồn mặc định là `--source predecode`.

## 1. Phần cứng và chế độ năng lượng

- [ ] JetPack 6.x (L4T 36.x): CUDA 12.x, cuDNN, TensorRT và Python 3.10 đi kèm. Kiểm tra bằng `cat /etc/nv_tegra_release` và `dpkg -l | grep -i tensorrt`.
- [ ] `sudo nvpmodel -m 0` (MAXN) và `sudo jetson_clocks` (khoá xung nhịp tối đa).
  - Trên T4, việc GPU tự hạ xung nhịp khi rảnh làm forward chậm thêm 15–23%. Khoá xung nhịp loại bỏ hiện tượng này.
- [ ] Theo dõi nhiệt độ và xung nhịp bằng `tegrastats --interval 500 --logfile ...`. Script `tools/jetson_run.sh` tự ghi file này. Để lưu thêm số liệu theo từng thí nghiệm, xem [docs/SYSMON.md](SYSMON.md); bật bằng `SYSMON=1`.
- [ ] Bộ nhớ: Orin AGX dùng chung 32 hoặc 64 GB giữa CPU và GPU. Giải mã trước VNTraffic tốn khoảng 3.2 GB, các engine khoảng 4 × 170 MB.

## 2. Môi trường Python (không cài torch từ PyPI)

- [ ] **PyTorch:** dùng wheel NVIDIA build cho đúng phiên bản JetPack (aarch64 + CUDA). Torch từ PyPI không có CUDA cho Jetson. torchvision phải khớp với bản torch đó.
- [ ] **TensorRT Python:** có sẵn trong Python hệ thống của JetPack. Nếu dùng venv, tạo với `python3 -m venv --system-site-packages` để thấy được `tensorrt`.
- [ ] **ultralytics:** repo YOLOv5 @ `af08ba15` cần `ultralytics` (bản đã kiểm tra là 8.4.194).
  - Cài bằng `pip install ultralytics==8.4.194 --no-deps`, rồi cài riêng các phụ thuộc còn thiếu.
  - **Không** để pip kéo torch từ PyPI về, vì sẽ đè lên torch của NVIDIA.
- [ ] Các gói khác:
  - `filterpy`, `scipy`, `pyyaml`, `onnx` (phục vụ bước export).
  - `lap` có thể phải build từ mã nguồn trên aarch64. Nếu không cài được, OC-SORT tự dùng `scipy.optimize.linear_sum_assignment`.
- [ ] OpenCV: bản hệ thống của JetPack có GStreamer (giải mã bằng phần cứng qua `nvv4l2decoder`). Bản `opencv-python` từ pip chỉ giải mã bằng CPU. Để đo, project giải mã trước nên bản nào cũng được; với camera thật thì nên dùng GStreamer.
- [ ] Kiểm tra nhanh: `python3 -c "import torch, tensorrt, cv2, ultralytics; print(torch.cuda.is_available(), tensorrt.__version__)"`.

## 3. Chép sang Jetson

```
$HOME/emo/
  EmoOcSortJetson/    # repo này (git clone)
  EmoOcSortJetson/third_party/TrackEval   # git clone + checkout 12c8791
  yolov5/               # git clone ultralytics/yolov5 + checkout af08ba156fd58ed5b0fe7e4e58a22c72c3cdd0ce
  Vehicle_Tracking_MOT/ # dữ liệu đã chuyển đổi (không nằm trong repo)
  yolov5x.pt            # weights COCO v7.0, SHA-256 9f27a794fa0308e2606f90565164571d6f0a0ba18a3ce2e5e5d323b71c157859
```

## 4. Chạy

```
cd $HOME/emo/EmoOcSortJetson
bash tools/jetson_run.sh          # các bước 0-6, xem bảng dưới
```

Để chạy cả đánh giá tracker process 0/1, đo overhead sysmon bật/tắt xen kẽ và bài theo dõi liên tục 30 phút, dùng lệnh đầy đủ:

```bash
OUTPUT_DIR=${EMO_OUTPUT_ROOT:-$PWD/outputs/jetson_full}
mkdir -p "$OUTPUT_DIR"
set -o pipefail
bash tools/jetson_orin_evaluation_suite.sh 2>&1 | tee "$OUTPUT_DIR/run.log"
```

`2>&1` chuyển stderr vào cùng luồng stdout; `tee` ghi luồng đó vào file và vẫn hiện trên terminal. Thư mục log được tạo trước vì `tee` mở file trước khi script chạy. `set -o pipefail` giữ mã lỗi của script qua pipeline. Script lưu artifacts thí nghiệm dưới `outputs/jetson_full/`; bản tổng quan sau khi chạy xong là `outputs/jetson_full/full_run_summary.md`. Có thể chỉnh bằng `REPEAT`, `LONG_DURATION_S`, `OFFLINE_FRAMES` và `EMO_OUTPUT_ROOT`. Bài 30 phút lặp các frame đã giải mã theo FPS của sequence, tắt TrackEval cho lượt dài và vẫn lưu `summary.json`, `sysmon.json`, `sysmon.csv` cùng sự kiện frame.

| Bước | Nội dung | Đạt khi |
|---|---|---|
| 0 | MAXN, `jetson_clocks`, bắt đầu ghi `tegrastats` | `nvpmodel -q` báo MAXN |
| 1 | `env_check` với `yolov5x.pt` (FP16 tự bật vì Orin có compute capability 8.7) | `ENV CHECK PASSED`; frame 1 của VNTraffic cho khoảng 49 detection |
| 2 | `export_engines.py`: 5 engine FP16 với batch 1..5, shape 384×640 | Có `engines/yolov5x_b{1..5}.engine` |
| 3 | `env_check` với `EMO_WEIGHTS=engines/` | `ENV CHECK PASSED`; số detection gần bằng bước 1 |
| 4 | 1 luồng, detector thật, cả hai video, TensorRT và PyTorch | HOTA gần với kết quả trên T4 (VNTraffic khoảng 74.6 với `det_thresh = 0.3`) |
| 5 | 4 luồng: đối chứng 1 luồng, quét k = 2–6, NCC, offline (TensorRT) | Xem tiêu chí ở mục 5 |
| 6 | Như bước 5 nhưng dùng PyTorch FP16 + CUDA Graph | Để so với TensorRT |

## 5. Tiêu chí và cách chọn lại k trên Orin

- Chọn **k nhỏ nhất** sao cho, khi chạy real-time 4 luồng:
  - rơi frame **≤ 1–2%**;
  - độ trễ p95 **≤ khoảng 100 ms**.
- Trên T4 kết quả là k = 3: rơi 0.5%, độ trễ trung bình 17 ms, HOTA 68.18. Nếu Orin detect nhanh hơn thì k nhỏ hơn có thể đủ (accuracy cao hơn); nếu chậm hơn thì cần k lớn hơn.
- Ước lượng nhanh trước khi quét: dùng thông lượng offline. Ví dụ trên T4, B3 k = 3 đạt 141 FPS, dư khoảng 17% so với nhu cầu 120 FPS.

## 6. Những gì có thể khác so với T4

- **CPU ARM (Cortex-A78AE)** có thể chậm hơn CPU x86 của máy T4 ở phần Python (OC-SORT, dự đoán Kalman, vòng điều phối). Trên T4, phần CPU đã là nút thắt sau khi GPU được tối ưu. Nếu cần:
  - mỗi luồng chạy tracking trong một process riêng (tránh hoàn toàn GIL);
  - hoặc tăng tốc bộ lọc Kalman (numba, hoặc vector hoá cho mọi track).
- **TensorRT** không cần CUDA Graph: mỗi lần forward chỉ là một lệnh `execute`, nên không có tranh chấp GIL.
- **NCC** không được khuyến nghị: chi phí CPU khoảng 5 ms/frame trên T4, và trên ARM có thể còn lớn hơn.
- **Giải mã video:** khi dùng camera hoặc RTSP thật, phải tính thêm chi phí giải mã. Nên dùng NVDEC qua GStreamer thay vì CPU.
- **INT8** (TensorRT) có thể nhanh hơn nữa nhưng cần calibration và kiểm tra lại accuracy. Đây là bước sau, ngoài phạm vi hiện tại.

## 7. Chạy nhanh với cấu hình Production & nguồn video thật (Phase 6–8)

### Chế độ mặc định Production (4 & 5 luồng file `predecode`)

`tools/run_multi.py` đã đặt sẵn `--policy periodic_est --k 2 --skip_oru False --tracker_procs 1 --gpu_preprocess 1 --gpu_postprocess 1 --imgsz 384 640`:

```bash
export EMO_WEIGHTS=~/emo/engines
python3 tools/run_multi.py --exp prod_4ch --sysmon 1
python3 tools/run_multi.py --exp prod_5ch --streams 5 --offsets 0 0.2 0.4 0.6 0.8 --sysmon 1
bash tools/jetson_final_smoke.sh   # kiểm tra nhanh toàn bộ test + 4/5 luồng trong ~3–5 phút
```

### Mức 1: Đọc file qua GStreamer + NVDEC (`--source gst_file`)

Dùng OpenCV `CAP_GSTREAMER` của JetPack với `nvv4l2decoder` và `appsink sync=true` (mỗi luồng một thread đọc, chỉ giữ frame mới nhất, đánh số frame theo PTS):

```bash
export EMO_WEIGHTS=~/emo/engines
python3 tools/run_multi.py --exp GST_prod --source gst_file --verify_pts 1 --sysmon 1
```

Kết quả kiểm tra ánh xạ PTS được lưu tại `outputs/phase4/GST_prod/pts_check.json`.

### Mức 2: Nguồn RTSP (`--source rtsp` + MediaMTX)

Terminal 1 (phát 4 luồng RTSP lệch 0.25 s bằng `ffmpeg -re -c copy` qua MediaMTX):

```bash
bash tools/rtsp_publish.sh ~/emo/Vehicle_Tracking_MOT/videos/VNTraffic.mp4 4 0.25 8554
```

Terminal 2 (chạy `RtspSource` với `rtspsrc latency=0`, hỗ trợ `--rtsp_protocol tcp` hoặc `udp`):

```bash
export EMO_WEIGHTS=~/emo/engines
python3 tools/run_multi.py --exp RTSP_prod --source rtsp --rtsp_protocol tcp --rtsp_latency 0 --duration_s 30 --sysmon 1
```

### Mức 3: Chạy thực tế với N camera IP thật (`--source rtsp --rtsp_urls`)

#### 1. Mẫu lệnh tổng quát cho `N` camera IP thật

```bash
export EMO_WEIGHTS=~/emo/engines
python3 tools/run_multi.py \
  --exp rtsp_Ncam_live \
  --source rtsp \
  --streams <N> \
  --rtsp_urls \
    "rtsp://<user>:<pass>@<ip_cam0>:554/<path>" \
    "rtsp://<user>:<pass>@<ip_cam1>:554/<path>" \
    ... \
    "rtsp://<user>:<pass>@<ip_camN-1>:554/<path>" \
  --codec h264 \
  --rtsp_protocol tcp \
  --rtsp_latency 0 \
  --duration_s 60 \
  --skip_eval \
  --sysmon 1
```

> Lưu ý: đổi `--codec h265` nếu camera phát H.265/HEVC; bỏ `--duration_s` để chạy liên tục cho đến khi dừng hoặc ngắt luồng.

#### 2. Ví dụ cụ thể với 3 camera IP thật (`N = 3`)

```bash
export EMO_WEIGHTS=~/emo/engines
python3 tools/run_multi.py \
  --exp rtsp_3cam_live \
  --source rtsp \
  --streams 3 \
  --rtsp_urls \
    "rtsp://admin:123456@192.168.1.101:554/stream1" \
    "rtsp://admin:123456@192.168.1.102:554/stream1" \
    "rtsp://admin:123456@192.168.1.103:554/stream1" \
  --codec h264 \
  --rtsp_protocol tcp \
  --rtsp_latency 0 \
  --duration_s 60 \
  --skip_eval \
  --sysmon 1
```

Output lưu tại `outputs/phase4/rtsp_3cam_live/`:
- `raw/s0.txt`, `raw/s1.txt`, `raw/s2.txt`: toạ độ bounding box + track ID realtime của từng camera (`frame,id,x,y,w,h,...`).
- `summary.json`, `config.json`, `sysmon.json`: thống kê độ trễ, tỷ lệ rơi frame và trạng thái hệ thống.

#### 3. Lưu ý cấu hình theo số lượng camera `N`

- **`N = 1..4`**: dùng ngay bộ engine mặc định `b1..b5`, không cần truyền `--offsets`.
- **`N = 5`**: dùng bộ engine mặc định `b1..b5`, nhưng **bắt buộc truyền thêm `--offsets 0 0 0 0 0`** (đủ 5 giá trị vì `run_multi.py` kiểm tra `len(offsets) >= streams`; khi dùng `--source rtsp`, mọi camera đều chạy ngay tại `offset_s = 0.0`).
- **`N > 5`**: build thêm engine TensorRT tới batch `N`:
  `python3 tools/export_engines.py --out ~/emo/engines --batches 1 2 3 4 5 ... <N>`
  đồng thời truyền đủ `N` số `0` cho `--offsets` và cân nhắc tăng `--k 3` nếu độ trễ `p95` hoặc tỷ lệ rơi frame tăng.
- **`--skip_eval`**: bắt buộc bật khi chạy camera thật vì không có Ground Truth (`gt.txt`).
- **Tham chiếu FPS**: mặc định lấy từ `--seq VNTraffic` (`30 FPS`, warmup `1080×1920`).

### Chính sách lưu output trong Git

`.gitignore` chặn các output thô (`raw/`, `trackers/`, `trackeval/`, `frame_events.jsonl`, `sysmon.csv`, `*.log`). Chỉ commit bảng tổng hợp (`config.json`, `summary.json`, `metrics.json`, `sysmon.json`, `*.md`); các gói output thô nặng nén thành `.zip` và đưa lên GitHub Release nếu cần lưu trữ.
