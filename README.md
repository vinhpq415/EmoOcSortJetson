# emo-ocsort-jetson

Bỏ qua detection có chủ đích kiểu **EMO** ([Ganesh et al., arXiv:2309.02666](https://arxiv.org/abs/2309.02666))
cho **YOLOv5x (weights COCO gốc) + OC-SORT**, chạy **nhiều luồng video trên một GPU**. Đích triển khai:
**Jetson Orin AGX** (TensorRT FP16).

> **Trạng thái (Phase 6–9 hoàn tất):** đã chốt cấu hình Production trên **Jetson Orin AGX** (TensorRT FP16 `384×640`, MAXN + `jetson_clocks`) và tích hợp vào `main` (tag `phase9`). Với mặc định Production Phase 9 (`--tracker_procs 1 --policy periodic_est --k 2 --afd 1 --skip_oru False --skip_confirm_thresh 0.45 --gpu_preprocess 1 --gpu_postprocess 1`), chạy thật trên Orin đạt **`0.00%` frame rơi** và **`0` startup drops** trên cả 3 bài đo: **4 luồng `VNTraffic`** HOTA **70.94** (`p95 33.3 ms`, `115.1 FPS`), **5 luồng `VNTraffic`** HOTA **71.01** (`p95 55.6 ms`, `143.5 FPS`), và **4 luồng `AICC22-Custom` (10 FPS, `AFD`)** HOTA **65.47** (`p95 25.6 ms`, `38.7 FPS`). Xem chi tiết nghiệm thu Phase 9 tại **[docs/PHASE9_ISSUES_AND_PLAN.md](docs/PHASE9_ISSUES_AND_PLAN.md)**, hướng dẫn Production Phase 8 tại **[docs/PHASE8_GUIDE.md](docs/PHASE8_GUIDE.md)** và tổng hợp thực nghiệm Phase 6–7 tại **[docs/PHASE7_RESULTS_SUMMARY.md](docs/PHASE7_RESULTS_SUMMARY.md)**.

## Kết quả tham chiếu (Jetson Orin AGX, TensorRT FP16, `384×640`)

| Cấu hình | Chuỗi / Số luồng | Frame rơi | p95 (ms) | HOTA |
|---|---|---:|---:|---:|
| B1 (detect mọi frame), proc0 → proc1 | VNTraffic / 4 | 76.5% → 41.6% | 191.9 → 84.5 | 17.44 → 44.62 |
| B3 k = 2, proc0 | VNTraffic / 4 | 8.47 ± 1.15% | 74.0 | 64.33 ± 0.83 |
| B3 k = 3, proc1 | VNTraffic / 4 | 0.10% | 29.2 | 69.39 ± 0.00 |
| **B3 k = 2, proc1 (Production Phase 9)** | **VNTraffic / 4** | **`0.00%`** | **`33.3`** | **`70.94 ± 0.00`** |
| **B3 k = 2, proc1 (Production Phase 9)** | **VNTraffic / 5** | **`0.00%`** | **`55.6`** | **`71.01 ± 0.00`** |
| **B3 k = 2 + AFD, proc1 (Production Phase 9)** | **AICC22-Custom (10 FPS) / 4** | **`0.00%`** | **`25.6`** | **`65.47 ± 0.00`** |

Offline trên Orin (4 luồng): `B3 k = 3` đạt `145.3 FPS` (`proc0`) → `264.8 FPS` (`proc1`); `B3 k = 6` đạt `109.8 FPS` → `343.4 FPS`.

Cấu hình mặc định Production trong `tools/run_multi.py` (Phase 8–9):
- độ phân giải detector **`384×640`** (`--imgsz 384 640`) + tiền xử lý / hậu xử lý GPU bật mặc định (`--gpu_preprocess 1 --gpu_postprocess 1`);
- skip theo chu kỳ **`periodic_est` `k = 2`** (detect 1 trong 3 frame) + dự đoán Kalman + **`AFD` toàn cục (`--afd 1`)** tự hạ `k → int(k/4)` cho luồng `< 15 FPS` (ví dụ `AICC22-Custom` 10 FPS tự chuyển `k = 0`);
- mỗi luồng một tracker process riêng: **`--tracker_procs 1`** (tự fallback về `0` khi dùng `--policy ncc` hoặc `--async_gpu 0`);
- OC-SORT xử lý frame skip kiểu **V1** với **ORU nhanh (`--skip_oru False`)**, đếm đặc cách khởi động theo số kỳ detect (`det_frame_count`) và xác nhận sớm khi skip **`--skip_confirm_thresh 0.45`** (Phương án A / Rule `R4`; đặt `<= 0` để tắt);
- vòng lặp **bất đồng bộ** (`--async_gpu 1`), tiến Kalman n-step khép kín (`--closed_form 1`), warm-up CUDA/TensorRT/NMS ngay trong worker thread trước mốc `t0`;
- forward bằng **TensorRT FP16** batch `1..5` (hoặc **CUDA Graph** khi dùng PyTorch).

> **Cải tiến Phase 9 (đã nghiệm thu Orin thật `FINAL SMOKE PASSED` & merge `main` tag `phase9`):** sửa mất nhãn frame `4..9` đầu luồng (`det_frame_count`), mở rộng `AFD` cho `periodic_est`/`reuse`, và thêm `skip_confirm_thresh=0.45` (`R4`), nâng HOTA trên Jetson Orin AGX thật từ `69.53 → 70.94` (`RT4 VNTraffic`), `69.59 → 71.01` (`RT5 VNTraffic`), và `59.20 → 65.47` (`RT4 AICC22-Custom` 10 FPS với `AFD`) tại `0.00%` frame rơi. Chi tiết tại **[docs/PHASE9_ISSUES_AND_PLAN.md](docs/PHASE9_ISSUES_AND_PLAN.md)**.

Quyết định skip theo độ tương đồng ảnh (NCC) của paper không được khuyến nghị khi chạy real-time: trên T4 nó
tốn khoảng 5 ms CPU mỗi frame và cho HOTA khoảng 33.

## Chuẩn bị

Chi tiết từng bước (JetPack, PyTorch của NVIDIA, TensorRT, chế độ năng lượng) ở **[docs/JETSON.md](docs/JETSON.md)**.
Theo dõi hệ thống theo từng lần chạy, lặp A/B và tổng hợp CSV/Markdown: **[docs/SYSMON.md](docs/SYSMON.md)**.

Cấu trúc thư mục mặc định (`EMO_BASE=~/emo`):

```
~/emo/
  EmoOcSortJetson/                        # repo này
  EmoOcSortJetson/third_party/TrackEval   # git clone https://github.com/JonathonLuiten/TrackEval && git checkout 12c8791
  yolov5/                                 # git clone https://github.com/ultralytics/yolov5 && git checkout af08ba156fd58ed5b0fe7e4e58a22c72c3cdd0ce
  yolov5x.pt                              # https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5x.pt
  Vehicle_Tracking_MOT/                   # dữ liệu (không nằm trong repo)
```

`yolov5x.pt` dùng khi đo có SHA-256 `9f27a794fa0308e2606f90565164571d6f0a0ba18a3ce2e5e5d323b71c157859`.

**Dữ liệu** (`Vehicle_Tracking_MOT/`, không phân phối kèm repo) có cấu trúc:

```
videos/<seq>.mp4
sequences.json                                     # fps, kích thước, seq_length, eval_range của từng video
trackeval/gt/mot_challenge/VEHICLE-test/<seq>/gt/gt.txt   # frame,id,x,y,w,h,1,1,1 (frame đếm từ 1)
trackeval/gt/mot_challenge/VEHICLE-test/<seq>/seqinfo.ini
trackeval/gt/mot_challenge/seqmaps/VEHICLE-test.txt
```

Mọi đường dẫn đều ghi đè được bằng biến môi trường: `EMO_BASE`, `EMO_DATA_ROOT`, `EMO_WEIGHTS`
(file `.pt`, một file `.engine`, hoặc thư mục chứa `yolov5x_b<N>.engine`), `EMO_YOLOV5_DIR`,
`EMO_TRACKEVAL_DIR`, `EMO_OUTPUT_ROOT` (xem `emo_ocsort/paths.py`).

Gói Python (**không** cài torch từ PyPI trên Jetson; dùng wheel của NVIDIA):

```
pip install -r requirements-jetson.txt
pip install ultralytics==8.4.194 --no-deps
```

## Chạy

Toàn bộ quy trình đo trên Jetson: MAXN, `jetson_clocks`, ghi `tegrastats`, kiểm tra môi trường, build engine
TensorRT, chạy 1 luồng, chạy 4 luồng (quét k, offline), so sánh TensorRT với PyTorch:

```
cd ~/emo/EmoOcSortJetson
bash tools/jetson_run.sh
```

`jetson_run.sh` giữ quy trình cũ. Để chạy thêm đầy đủ ma trận tracker process 0/1, đo overhead sysmon bật/tắt và bài Orin 30 phút, chạy từ thư mục repo:

```bash
OUTPUT_DIR=${EMO_OUTPUT_ROOT:-$PWD/outputs/jetson_full}
mkdir -p "$OUTPUT_DIR"
set -o pipefail
bash tools/jetson_orin_evaluation_suite.sh 2>&1 | tee "$OUTPUT_DIR/run.log"
```

Pipe này ghi stdout và stderr hiển thị vào `run.log`, đồng thời vẫn hiện chúng trên terminal. Các kết quả thí nghiệm có cấu trúc được lưu trong cùng thư mục; xem `full_run_summary.md` tại đó. Có thể đổi số lần lặp hoặc thời lượng bằng `REPEAT=`, `LONG_DURATION_S=`, `OFFLINE_FRAMES=` và thư mục bằng `EMO_OUTPUT_ROOT=`.

Các lệnh chạy nhanh (1 dòng dùng mặc định Production mới):

```bash
python3 tools/env_check.py                                  # kiểm tra môi trường (ENV CHECK PASSED)
python3 tools/export_engines.py --out ~/emo/engines         # engine FP16 batch 1..5 (build trên chính Orin)
export EMO_WEIGHTS=~/emo/engines                            # từ đây mọi lệnh dùng TensorRT
bash tools/jetson_final_smoke.sh                            # nghiệm thu nhanh (~3–5 phút) 4 & 5 luồng trên Orin
python3 tools/run_single.py --exp B1 --save_video           # 1 luồng, detect mọi frame, 2 video
python3 tools/run_multi.py --exp prod_4ch                   # 4 luồng real-time (mặc định Production)
python3 tools/run_multi.py --exp prod_5ch --streams 5 --offsets 0 0.2 0.4 0.6 0.8   # 5 luồng real-time
python3 tools/run_multi.py --exp prod_gst --source gst_file --verify_pts 1          # 4 luồng GStreamer NVDEC
bash tools/rtsp_publish.sh ~/emo/Vehicle_Tracking_MOT/videos/VNTraffic.mp4 4 0.25 8554   # phát 4 luồng RTSP (terminal riêng)
python3 tools/run_multi.py --exp prod_rtsp --source rtsp --duration_s 30            # 4 luồng RTSP
python3 tools/run_phase4.py rt1 ksweep off7 --phase jetson  # ma trận thí nghiệm
python3 tools/summarize_multi.py --phase jetson             # bảng tổng hợp -> outputs/jetson/summary.md
python3 tools/run_multi.py --exp prod_mon --sysmon 1        # theo dõi hệ thống theo lần chạy
python3 tools/summarize_sysmon.py --phase jetson            # tổng hợp sysmon -> CSV/Markdown
```

### Chạy thực tế với N camera IP thật (RTSP)

Mẫu lệnh tổng quát khi nối `N` camera IP thật vào Jetson Orin AGX (`--skip_eval` vì không có GT):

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
  --codec h264 --rtsp_protocol tcp --rtsp_latency 0 \
  --duration_s 60 --skip_eval --sysmon 1
```

Ví dụ chạy thực tế với **3 camera IP thật (`--streams 3`)**:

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
  --codec h264 --rtsp_protocol tcp --rtsp_latency 0 \
  --duration_s 60 --skip_eval --sysmon 1
```

- Khi `N >= 5`, truyền thêm `--offsets` đủ `N` phần tử `0` (ví dụ `--offsets 0 0 0 0 0` với 5 camera); khi `N > 5`, build thêm TensorRT engine qua `python3 tools/export_engines.py --out ~/emo/engines --batches 1 2 ... <N>`.
- Xem hướng dẫn chi tiết (đổi `--codec h265`, chạy liên tục không giới hạn `--duration_s`, cấu trúc output `raw/s0..s2.txt`) tại **[docs/JETSON.md](docs/JETSON.md)**.

### Xuất video Tracking & Ghép đôi Side-by-Side (GT vs Test)

1. **Xuất video MP4 từ toạ độ tracking (`raw/s0.txt`) hoặc từ nhãn Ground Truth (`gt.txt`):**
```bash
# Xuất video Test từ kết quả chạy tracker
python3 tools/render_tracks_video.py \
  --tracks outputs/phase4/prod_4ch/raw/s0.txt \
  --seq VNTraffic --fps 30 --width 960 \
  --label "Phase8 RT4 B3 k=2" \
  --out outputs/comparison_vids/VNTraffic_test.mp4

# Xuất video Ground Truth từ Vehicle_Tracking_MOT (nếu chưa có sẵn video GT)
python3 tools/render_tracks_video.py \
  --tracks ~/emo/Vehicle_Tracking_MOT/trackeval/gt/mot_challenge/VEHICLE-test/VNTraffic/gt/gt.txt \
  --seq VNTraffic --fps 30 --width 960 \
  --label "Ground Truth - VNTraffic" \
  --out outputs/comparison_vids/VNTraffic_gt.mp4
```

2. **Ghép cứng 2 video đặt cạnh nhau trên cùng 1 cửa sổ (`GT` bên trái | `Test` bên phải, chuẩn H.264):**
```bash
# Cách 1: Dùng script tiện ích (tự đồng bộ kích thước 960x540 + gắn thanh tiêu đề)
bash tools/make_side_by_side.sh \
  <video_gt.mp4> \
  <video_test.mp4> \
  outputs/comparison_vids/VNTraffic_GT_vs_Test_SideBySide.mp4 \
  "GROUND TRUTH - VNTraffic" \
  "TEST - Phase 8 RT4 B3 k=2"

# Cách 2: Lệnh ffmpeg độc lập (ghép sát 2 khung hình không kèm thanh tiêu đề)
ffmpeg -y -i <video_gt.mp4> -i <video_test.mp4> \
  -filter_complex "[0:v]scale=960:540[l];[1:v]scale=960:540[r];[l][r]hstack=inputs=2[v]" \
  -map "[v]" -c:v libx264 -preset fast -crf 22 -pix_fmt yuv420p \
  outputs/comparison_vids/VNTraffic_GT_vs_Test_SideBySide.mp4
```

**Chọn lại k trên thiết bị:** chọn k nhỏ nhất sao cho 4 luồng real-time rơi ≤ 1–2% frame và độ trễ p95
≤ khoảng 100 ms. Trên T4, đó là k = 3.

## Cấu trúc code

```
emo_ocsort/
  paths.py         đường dẫn (biến môi trường > mặc định dưới EMO_BASE)
  detector.py      YOLOv5x: PyTorch (CUDA Graph) hoặc TensorRT; GPU pre/postprocess mặc định trên CUDA; letterbox 384x640
  tracker.py       OC-SORT wrapper (det_thresh 0.3, skip_mode V1, skip_oru False mặc định; vectorized=True)
  emo_policy.py    chính sách skip: none / reuse / periodic_est / ncc, AFD
  pipeline.py      vòng lặp 1 luồng
  multistream.py   N luồng, real-time / offline, async + worker warmup trước t0, tracker_procs, dịch chuyển qua frame rơi
  tracker_proc.py  tiến trình OC-SORT riêng theo từng luồng (proc1)
  sources.py       nguồn video thật (GstFileSource / NVDEC, RtspSource, CvFileSource) và kiểm tra PTS
  sysmon.py        process lấy mẫu độc lập: tegrastats và /proc
  ocsort_tracker/  OC-SORT (MIT, noahcao/OC_SORT @ 8462e7e); EMO changes are marked with "# EMO:"
                   Per-track Kalman remains the default reference; vectorized=True enables batched predict/skip/advance
  dets_cache.py, video.py, vis.py
tools/
  env_check.py, export_engines.py, jetson_run.sh, jetson_orin_evaluation_suite.sh, jetson_final_smoke.sh, rtsp_publish.sh
  run_single.py, run_multi.py, run_phase4.py, detect_breakdown.py, render_tracks_video.py, make_side_by_side.sh
  summarize_multi.py, summarize_sysmon.py, summarize_tracker_process.py, summarize_resolution.py, summarize_oru_ab.py
  run_trackeval.py, filter_preds.py, bench_tracker.py, check_equivalence.py, run_vectorized_kalman.py, gpu_gap_bench.py
docs/JETSON.md, docs/SYSMON.md, docs/PHASE6_GUIDE.md, docs/PHASE7_EXPERIMENTS_GUIDE.md, docs/PHASE7_RESULTS_SUMMARY.md, docs/PHASE8_GUIDE.md, docs/vectorized_kalman.md
```

## Ghi công

- EMO: S. V. Ganesh, Y. Wu, G. Liu, R. Kompella, L. Liu, *Fast and Resource-Efficient Object Tracking on Edge
  Devices: A Measurement Study*, arXiv:2309.02666; repo [git-disl/EMO](https://github.com/git-disl/EMO).
  Logic quyết định skip được viết lại cho OC-SORT; không dùng code FairMOT.
- OC-SORT: [noahcao/OC_SORT](https://github.com/noahcao/OC_SORT) (MIT), có trong `emo_ocsort/ocsort_tracker/`
  kèm LICENSE gốc.
- YOLOv5: [ultralytics/yolov5](https://github.com/ultralytics/yolov5) (AGPL-3.0), không kèm trong repo, được
  gọi khi chạy.
- TrackEval: [JonathonLuiten/TrackEval](https://github.com/JonathonLuiten/TrackEval) (MIT), không kèm trong repo.

## Giấy phép

Code của repo này phát hành theo **GNU AGPL-3.0** (xem [LICENSE](LICENSE)), cùng giấy phép với YOLOv5 mà nó
chạy cùng. Thư mục `emo_ocsort/ocsort_tracker/` giữ giấy phép MIT gốc của OC-SORT (file LICENSE trong thư mục
đó).
