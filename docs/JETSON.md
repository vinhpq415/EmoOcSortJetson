# Chuyển sang Jetson Orin AGX (Phase 5–6)

Mục tiêu: chạy và kiểm chứng trên Jetson Orin AGX (TensorRT FP16, MAXN, CPU 2201 MHz / GPU 1300 MHz khoá). Cấu hình khuyến nghị hiện tại (Phase 6):
- 4 luồng VNTraffic 1080p 30 FPS (lệch 0 / 0.25 / 0.5 / 0.75 s);
- **B3 k = 2 + `proc1`** (`--policy periodic_est --k 2 --skip_oru False --tracker_procs 1`);
- vòng lặp bất đồng bộ, O3, TensorRT FP16.

Kết quả đo 3 lượt xen kẽ trên Orin (`outputs/tracker_process_full_20261201_114654/`, commit `683b3b7`): `B3 k = 2, proc1` đạt **0.10% rơi**, **p95 39.8 ms**, **HOTA 70.00 ± 0.00** (so với `proc0`: 8.32 ± 0.92% rơi, p95 75.7 ms, HOTA 64.47 ± 0.48).

> Lưu ý: trong code vẫn giữ `--tracker_procs 0` và `--source predecode` làm mặc định để đảm bảo tương thích ngược; bật `proc1` và nguồn live bằng cờ.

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
| 2 | `export_engines.py`: 4 engine FP16 với batch 1, 2, 3, 4, shape 384×640 | Có `engines/yolov5x_b{1..4}.engine` |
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

## 7. Chạy với `proc1` và nguồn video thật (Phase 6)

### Chế độ `proc1` (`--tracker_procs 1`)

Mỗi luồng chạy OC-SORT trong một process riêng để tránh tranh chấp GIL khi số luồng hoặc tần suất tracking cao:

```bash
export EMO_WEIGHTS=~/emo/engines
python3 tools/run_multi.py --exp B3k2_proc1 --mode realtime \
  --policy periodic_est --k 2 --skip_oru False --tracker_procs 1 --sysmon 1
```

### Mức 1: Đọc file qua GStreamer + NVDEC (`--source gst_file`)

Dùng OpenCV `CAP_GSTREAMER` của JetPack với `nvv4l2decoder` và `appsink sync=true` (mỗi luồng một thread đọc, chỉ giữ frame mới nhất, đánh số frame theo PTS):

```bash
export EMO_WEIGHTS=~/emo/engines
python3 tools/run_multi.py --exp GST_B3k2_proc1 --mode realtime \
  --policy periodic_est --k 2 --skip_oru False --tracker_procs 1 \
  --source gst_file --verify_pts 1 --sysmon 1
```

Kết quả kiểm tra ánh xạ PTS được lưu tại `outputs/phase4/GST_B3k2_proc1/pts_check.json`.

### Mức 2: Nguồn RTSP (`--source rtsp` + MediaMTX)

Terminal 1 (phát 4 luồng RTSP lệch 0.25 s bằng `ffmpeg -re -c copy` qua MediaMTX):

```bash
bash tools/rtsp_publish.sh ~/emo/Vehicle_Tracking_MOT/videos/VNTraffic.mp4 4 0.25 8554
```

Terminal 2 (chạy `RtspSource` với `rtspsrc latency=0`, hỗ trợ `--rtsp_protocol tcp` hoặc `udp`):

```bash
export EMO_WEIGHTS=~/emo/engines
python3 tools/run_multi.py --exp RTSP_B3k2_proc1 --mode realtime \
  --policy periodic_est --k 2 --skip_oru False --tracker_procs 1 \
  --source rtsp --rtsp_protocol tcp --rtsp_latency 0 --duration_s 30 --sysmon 1
```

### Chính sách lưu output trong Git

`.gitignore` chặn các output thô (`raw/`, `trackers/`, `trackeval/`, `frame_events.jsonl`, `sysmon.csv`, `*.log`). Chỉ commit bảng tổng hợp (`config.json`, `summary.json`, `metrics.json`, `sysmon.json`, `*.md`); các gói output thô nặng nén thành `.zip` và đưa lên GitHub Release nếu cần lưu trữ.
