# emo-ocsort-jetson

Bỏ qua detection có chủ đích kiểu **EMO** ([Ganesh et al., arXiv:2309.02666](https://arxiv.org/abs/2309.02666))
cho **YOLOv5x (weights COCO gốc) + OC-SORT**, chạy **nhiều luồng video trên một GPU**. Đích triển khai:
**Jetson Orin AGX** (TensorRT FP16).

> **Trạng thái:** đã đo trên **Jetson Orin AGX** (TensorRT FP16, MAXN, CPU 2201 MHz / GPU 1300 MHz khoá, 3 lượt xen kẽ) và GPU T4 (PyTorch FP16 + CUDA Graph). Với `proc1` (`--tracker_procs 1`), **B3 k = 2** đạt HOTA **70.00 ± 0.00**, rơi **0.10%**, p95 **39.8 ms**.

## Kết quả tham chiếu (Jetson Orin AGX, TensorRT FP16, 4 luồng VNTraffic 1080p 30 FPS = 120 frame/s)

| Cấu hình | Frame rơi | p95 (ms) | HOTA |
|---|---:|---:|---:|
| B1 (detect mọi frame), proc0 → proc1 | 76.2% → 41.3% | 191 → 84 | 17.65 → 44.84 |
| B3 k = 2, proc0 | 8.32 ± 0.92% | 75.7 | 64.47 ± 0.48 |
| **B3 k = 2, proc1 (khuyến nghị Orin)** | **0.10%** | **39.8** | **70.00 ± 0.00** |
| B3 k = 3, proc0 | 0.47 ± 0.19% | 51.1 | 68.46 ± 0.20 |
| B3 k = 3, proc1 | 0.10% | 28.4 | 69.39 |
| B3 k = 4, proc1 | 0.10% | 43.7 | 66.54 |
| B3 k = 6, proc1 | 0.10% | 42.1 | 60.33 |

Offline trên Orin: `B3 k = 3` đạt `146 FPS` (`proc0`) → `266 FPS` (`proc1`); `B3 k = 6` đạt `110 FPS` → `345 FPS`.

Cấu hình khuyến nghị trên Orin:
- skip theo chu kỳ **k = 2** (detect 1 trong 3 frame) + dự đoán Kalman;
- chạy mỗi luồng một tracker process riêng: `--tracker_procs 1` (`proc1`);
- OC-SORT xử lý frame skip kiểu **V1** với **ORU nhanh** (`--skip_oru False`);
- vòng lặp **bất đồng bộ** (GPU và CPU chạy song song);
- dịch chuyển tracker qua frame rơi **bằng một bước Kalman**;
- forward bằng **TensorRT FP16** (hoặc **CUDA Graph** khi dùng PyTorch).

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

Pipe này ghi stdout và stderr hiển thị vào `run.log`, đồng thời vẫn hiện chúng trên terminal. Dùng `OUTPUT_DIR` ở trên để tránh ghi đè `run.log` cũ ở gốc repo. Các kết quả thí nghiệm có cấu trúc được lưu trong cùng thư mục; xem `full_run_summary.md` tại đó. Có thể đổi số lần lặp hoặc thời lượng bằng `REPEAT=`, `LONG_DURATION_S=`, `OFFLINE_FRAMES=` và thư mục bằng `EMO_OUTPUT_ROOT=`.

Các lệnh riêng lẻ:

```
python tools/env_check.py                                   # kiểm tra môi trường (phải in ENV CHECK PASSED)
python tools/export_engines.py --out ~/emo/engines          # engine FP16 batch 1..4 (build trên chính thiết bị)
export EMO_WEIGHTS=~/emo/engines                            # từ đây mọi lệnh dùng TensorRT
python tools/run_single.py --exp B1 --save_video            # 1 luồng, detect mọi frame, 2 video
python tools/run_multi.py --exp B3k2_proc1 --policy periodic_est --k 2 --skip_oru False --tracker_procs 1   # 4 luồng real-time (proc1)
python tools/run_multi.py --exp GST_B3k2 --policy periodic_est --k 2 --skip_oru False --tracker_procs 1 --source gst_file --verify_pts 1   # GStreamer NVDEC
bash tools/rtsp_publish.sh ~/emo/Vehicle_Tracking_MOT/videos/VNTraffic.mp4 4 0.25 8554   # phát 4 luồng RTSP lệch 0.25s (terminal riêng)
python tools/run_multi.py --exp RTSP_B3k2 --policy periodic_est --k 2 --skip_oru False --tracker_procs 1 --source rtsp --duration_s 30
python tools/run_phase4.py rt1 ksweep off7 --phase jetson   # ma trận thí nghiệm
python tools/summarize_multi.py --phase jetson              # bảng tổng hợp -> outputs/jetson/summary.md
python tools/run_multi.py --exp B3k3_mon --sysmon 1          # theo dõi hệ thống theo lần chạy
python tools/summarize_sysmon.py --phase jetson              # tổng hợp sysmon -> CSV/Markdown
```

**Chọn lại k trên thiết bị:** chọn k nhỏ nhất sao cho 4 luồng real-time rơi ≤ 1–2% frame và độ trễ p95
≤ khoảng 100 ms. Trên T4, đó là k = 3.

## Cấu trúc code

```
emo_ocsort/
  paths.py         đường dẫn (biến môi trường > mặc định dưới EMO_BASE)
  detector.py      YOLOv5x: PyTorch (CUDA Graph theo batch size) hoặc thư mục engine TensorRT; letterbox 384x640
  tracker.py       OC-SORT wrapper (det_thresh 0.3, skip_mode V1, skip_oru; vectorized=True enables batched Kalman prediction)
  emo_policy.py    chính sách skip: none / reuse / periodic_est / ncc, AFD
  pipeline.py      vòng lặp 1 luồng
  multistream.py   N luồng, real-time / offline, đồng bộ / bất đồng bộ, dịch chuyển qua frame rơi
  sources.py       nguồn video thật (GstFileSource / NVDEC, RtspSource, CvFileSource) và kiểm tra PTS
  sysmon.py        process lấy mẫu độc lập: tegrastats và /proc
  ocsort_tracker/  OC-SORT (MIT, noahcao/OC_SORT @ 8462e7e); EMO changes are marked with "# EMO:"
                   Per-track Kalman remains the default reference; vectorized=True enables batched predict/skip/advance
  dets_cache.py, video.py, vis.py
tools/
  env_check.py, export_engines.py, jetson_run.sh, jetson_orin_evaluation_suite.sh, rtsp_publish.sh
  run_single.py, run_multi.py, run_phase4.py, summarize_multi.py, summarize_sysmon.py, gpu_gap_bench.py
  run_trackeval.py, filter_preds.py, bench_tracker.py, check_equivalence.py, run_vectorized_kalman.py
docs/JETSON.md, docs/SYSMON.md, docs/vectorized_kalman.md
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
