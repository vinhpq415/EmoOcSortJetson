<!-- mapped-at: 28c3827 | date: 2026-12-11 -->
# Bản đồ dự án (REPO_MAP) — EmoOcSortJetson

## 1. Cây thư mục (độ sâu <= 3)
```text
.
├── README.md, LICENSE, requirements-jetson.txt, .gitignore
├── docs/
│   ├── JETSON.md, SYSMON.md, vectorized_kalman.md
│   ├── PROPOSAL_tracker_process.md, RUNBOOK_PROPOSAL_2_3.md
│   └── PHASE6_GUIDE.md, PHASE7_EXPERIMENTS_GUIDE.md, PHASE7_RESULTS_SUMMARY.md, PHASE8_GUIDE.md, PHASE9_ISSUES_AND_PLAN.md
├── emo_ocsort/
│   ├── paths.py, video.py, vis.py, dets_cache.py
│   ├── detector.py, emo_policy.py, tracker.py, tracker_proc.py
│   ├── pipeline.py, multistream.py, sources.py, sysmon.py
│   └── ocsort_tracker/ (ocsort.py, kalmanfilter.py, association.py, LICENSE)
├── tests/
│   └── test_detector.py, test_phase9_fixes.py, test_sources.py, test_sysmon.py, test_tracker_proc.py
├── tools/
│   ├── env_check.py, export_engines.py, filter_preds.py, run_trackeval.py
│   ├── run_single.py, run_multi.py, run_phase4.py, render_tracks_video.py, make_side_by_side.sh
│   ├── bench_tracker.py, check_equivalence.py, detect_breakdown.py, gpu_gap_bench.py, run_vectorized_kalman.py
│   ├── summarize_multi.py, summarize_sysmon.py, summarize_tracker_process.py, summarize_resolution.py, summarize_oru_ab.py
│   └── jetson_run.sh, jetson_final_smoke.sh, jetson_orin_evaluation_suite.sh, jetson_tracker_process_rerun.sh, rtsp_publish.sh
└── sample_outputs/ & outputs/ (chỉ lưu bảng tổng hợp; output thô/video/engine nằm trong .gitignore)
```

## 2. Các module chính
- `emo_ocsort/paths.py` - phân giải đường dẫn theo biến môi trường (`EMO_BASE`..`EMO_OUTPUT_ROOT`) | env -> `Path` | `base`, `data_root`, `weights`, `yolov5_dir`, `trackeval_dir`, `output_root`, `sequences_json`, `gt_folder`, `video_path`
- `emo_ocsort/detector.py` - wrapper YOLOv5x (PyTorch/CUDA Graph hoặc TensorRT `b1..bN`, GPU/CPU pre+post) | `list[BGR]` -> `list[(N,6) f32]` | `YoloV5Detector`, `auto_fp16`, `_resolve_gpu_flag`, `preprocess_gpu`, `postprocess_gpu`, `warmup`
- `emo_ocsort/emo_policy.py` - chính sách skip EMO (`none`/`reuse`/`periodic_est`/`ncc`) & AFD toàn cục | `(frame, fid, tracker)` -> `(skip, info)` | `SkipPolicy`, `afd_interval`, `ncc_similarity`, `POLICIES`
- `emo_ocsort/tracker.py` - wrapper OC-SORT & `DEFAULT_OCSORT` (`det_thresh=0.3`, `skip_mode=V1`, `skip_oru=False`, `skip_confirm_thresh=0.45`) | `(dets, hw)` -> `(M,5)` | `OCSortTracker`, `DEFAULT_OCSORT`
- `emo_ocsort/ocsort_tracker/ocsort.py` - OC-SORT tích hợp + `# EMO:` skip/advance/vectorized/`det_frame_count`/`skip_steps`/`R4` | dets/skip -> `(M,5)` | `OCSort`, `KalmanBoxTracker`, `predict_skip`, `predict_skip_n`
- `emo_ocsort/ocsort_tracker/kalmanfilter.py` - bộ lọc Kalman OC-SORT có ORU `freeze`/`unfreeze` và nhánh `_emo_fast_update` tuỳ chọn | `(z, R, H)` -> `(x, P)` | `KalmanFilterNew`, `predict`, `update`, `freeze`, `unfreeze`
- `emo_ocsort/ocsort_tracker/association.py` - ma trận chi phí IoU/GIoU/DIoU/CIoU/hướng vận tốc & ghép cặp Hungarian/`lap` | `(dets, trks, vels)` -> matches | `associate`, `associate_kitti`, `linear_assignment`, `iou_batch`, `speed_direction_batch`
- `emo_ocsort/tracker_proc.py` - tiến trình OC-SORT riêng theo từng luồng (`proc1`) qua `mp.Pipe` | lệnh IPC -> tracks | `TrackerProcessPool`, `RemoteTracker`, `_tracker_worker`, `_warmup_tracker`
- `emo_ocsort/multistream.py` - bộ điều phối N luồng trên 1 GPU (`offline`/`realtime`, async GPU + `proc0`/`proc1`, warmup worker trước `t0`) | frames/sources -> MOT rows + summary | `MultiStreamRunner`, `Stream`, `predecode`
- `emo_ocsort/pipeline.py` - vòng lặp tracking 1 luồng (detector thật hoặc cache + tuỳ chọn xuất video) | `VideoReader` -> `(rows, timing, live)` | `run_sequence`
- `emo_ocsort/sources.py` - nguồn video thật (GStreamer NVDEC, RTSP, OpenCV) & kiểm tra ánh xạ PTS | stream -> `FramePacket` | `GstFileSource`, `RtspSource`, `CvFileSource`, `build_gst_file_pipeline`, `build_rtsp_pipeline`, `verify_pts_frame_mapping`
- `emo_ocsort/sysmon.py` - bộ lấy mẫu `tegrastats` + `/proc` (CPU/RAM/nhiệt) chạy ngoài tiến trình | cửa sổ đo -> `sysmon.csv`/`sysmon.json` | `capture`, `summarize_capture`, `parse_tegrastats_line`
- `emo_ocsort/dets_cache.py` - lưu/đọc detection cache `.npz` theo từng frame | `{fid: dets}` <-> `.npz` | `cache_tag`, `save`, `load`
- `emo_ocsort/video.py` & `emo_ocsort/vis.py` - `VideoReader` 1-based & `VideoSink`/`draw_tracks` xuất MP4 | video/tracks -> frames/MP4 | `VideoReader`, `VideoSink`, `draw_tracks`

## 3. Luồng dữ liệu
1. Frame đi vào qua `predecode()` hoặc `GstFileSource`/`RtspSource` (`sources.py`), đánh số 1-based (`gt_frame = video_index + 1`).
2. `MultiStreamRunner` (`multistream.py`) khởi động trước detector + GPU postprocess + tracker workers trước mốc `t0`, rồi chạy vòng tick cho từng luồng.
3. Mỗi tick: frame bị rơi gọi `advance(n, closed_form=True)`; `SkipPolicy.decide()` quyết định skip hay detect (áp dụng `AFD` toàn cục khi `fps < 15`).
4. Các luồng cần detect được gom thành 1 batch (`1..N`) chạy qua `YoloV5Detector` trên GPU (`preprocess_gpu` -> TensorRT/PyTorch -> `postprocess_gpu`).
5. `OCSortTracker` của từng luồng (`proc0` hoặc `TrackerProcessPool` `proc1`) chạy `update()` hoặc `skip()` và xuất dòng MOT `fid,id,x,y,w,h,1,-1,-1,-1`.
6. `tools/run_multi.py` ghi `raw/s<i>.txt`, lọc theo `eval_range` bằng `filter_preds.py`, chấm điểm bằng `run_trackeval.py` và lưu `summary.json`/`metrics.json`/`sysmon.json`.

## 4. Lệnh thường dùng
- **Kiểm tra môi trường:** `python3 tools/env_check.py`
- **Build TensorRT engine (trên Orin):** `python3 tools/export_engines.py --out ~/emo/engines --batches 1 2 3 4 5`
- **Unit test:** `pytest -q tests` (PC local thiếu `filterpy`: thêm shim vào `PYTHONPATH`)
- **Kiểm tra tương đương Kalman (126 kịch bản):** `python3 tools/check_equivalence.py --mode kalman`
- **Smoke test trên Orin (4/5 luồng VNTraffic + 4 luồng AICC22):** `export EMO_WEIGHTS=~/emo/engines && bash tools/jetson_final_smoke.sh`
- **Chạy Production 4 / 5 luồng:** `python3 tools/run_multi.py --exp prod_4ch --sysmon 1` / `--streams 5 --offsets 0 0.2 0.4 0.6 0.8`
- **Xuất video & ghép Side-by-Side:** `python3 tools/render_tracks_video.py --tracks <raw.txt> --seq VNTraffic --out <out.mp4>` & `bash tools/make_side_by_side.sh <gt.mp4> <test.mp4> <sbs.mp4>`

## 5. Quy ước & Lưu ý quan trọng
- **Chỉ số frame 1-based:** `VideoReader` đã trả `fid` từ 1; tuyệt đối không cộng thêm `+1` (lỗi đã vá ở Phase 9 WP1).
- **Tự sinh cờ CLI:** `tools/run_multi.py` tạo tham số từ `DEFAULT_OCSORT` bằng `type(v)` — không được đặt giá trị `None` trong `DEFAULT_OCSORT`.
- **Giới hạn luồng BLAS/OpenCV:** đặt `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `cv2.setNumThreads(1)` để tránh tranh chấp luồng trong Kalman.
- **Worker không import PyTorch:** `tracker_proc.py` không được import `torch`; `tracker_procs=1` tự lùi về `0` khi dùng `ncc` hoặc `async_gpu=0`.
- **Vệ sinh Git:** không commit output thô trong `outputs/`, `*.log`, `*.mp4`, `*.engine`, `*.pt`, `*.onnx`, `*.npz`. Luôn build `.engine` trên chính máy Orin.

## 6. Tra cứu nhanh
- Chính sách skip / AFD -> `emo_ocsort/emo_policy.py`
- Xác nhận track (`det_frame_count`, `skip_steps`, `R4`) / Kalman skip -> `emo_ocsort/ocsort_tracker/ocsort.py`, `emo_ocsort/tracker.py`
- Điều phối đa luồng / warmup worker -> `emo_ocsort/multistream.py`, `emo_ocsort/tracker_proc.py`
- Detector GPU pre/postprocess & TensorRT batch -> `emo_ocsort/detector.py`, `tools/export_engines.py`
- Nguồn GStreamer/RTSP & kiểm tra PTS -> `emo_ocsort/sources.py`, `tools/rtsp_publish.sh`
- Cổng nghiệm thu Orin & benchmark -> `tools/jetson_final_smoke.sh`, `tools/run_multi.py`, `tools/summarize_multi.py`
- Số liệu & lý do thiết kế Phase 6–9 -> `docs/PHASE7_RESULTS_SUMMARY.md`, `docs/PHASE8_GUIDE.md`, `docs/PHASE9_ISSUES_AND_PLAN.md`
