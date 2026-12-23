<!-- mapped-at: 64e3139 | date: 2026-12-23 -->
# Bản đồ dự án (REPO_MAP) — EmoOcSortJetson

## 1. Cây thư mục (độ sâu <= 3)
```text
.
├── README.md, HANDOFF.md, PHASE10.md, LICENSE, requirements-jetson.txt, .gitignore
├── docs/
│   ├── Bao_cao_day_du_EMO_OCSORT_Phase0_11.md, PHASE7_8_9_10_REPORT.md, PHASE7_8_9_10_COMPARISON.html
│   ├── JETSON.md, SYSMON.md, vectorized_kalman.md, PROPOSAL_tracker_process.md, RUNBOOK_PROPOSAL_2_3.md
│   └── PHASE6_GUIDE.md, PHASE7_EXPERIMENTS_GUIDE.md, PHASE7_RESULTS_SUMMARY.md, PHASE8_GUIDE.md, PHASE9_ISSUES_AND_PLAN.md
├── emo_ocsort/
│   ├── paths.py, video.py, vis.py, dets_cache.py
│   ├── detector.py, emo_policy.py, tracker.py, tracker_proc.py
│   ├── pipeline.py, multistream.py, sources.py, sysmon.py
│   └── ocsort_tracker/ (ocsort.py, kalmanfilter.py, association.py, LICENSE)
├── tests/
│   ├── test_detector.py, test_drop_audit.py, test_phase9_fixes.py, test_sources.py, test_sysmon.py, test_tracker_proc.py
│   └── test_phase11_step2.py, test_phase11_step4_gst.py, test_phase11_step5.py, test_phase11_gram_fixes.py
├── tools/
│   ├── env_check.py, export_engines.py, filter_preds.py, run_trackeval.py
│   ├── run_single.py, run_multi.py, run_phase4.py, render_tracks_video.py, render_gt_video.py, make_side_by_side.sh
│   ├── build_vntraffic_long_suite.py, split_vntraffic_4way.py, import_gram_m30_hd.py
│   ├── bench_tracker.py, check_equivalence.py, detect_breakdown.py, gpu_gap_bench.py, run_vectorized_kalman.py
│   ├── summarize_multi.py, summarize_sysmon.py, summarize_tracker_process.py, summarize_resolution.py, summarize_oru_ab.py
│   ├── summarize_phase11_step2.py, summarize_phase11_step4_gst.py, summarize_phase11_step5.py, summarize_phase11_gram.py, summarize_phase11_stage3_lan_rtsp.py
│   └── jetson_run.sh, jetson_final_smoke.sh, jetson_orin_evaluation_suite.sh, jetson_tracker_process_rerun.sh, rtsp_publish.sh, jetson_phase11_{step2,step4_gst,step5_val,gram_ab,stage3_lan_rtsp}.sh
└── sample_outputs/ & outputs/ (chỉ lưu bảng tổng hợp/JSON nhẹ; output thô/video/engine nằm trong .gitignore)
```

## 2. Các module chính
- `emo_ocsort/paths.py` - phân giải đường dẫn theo biến môi trường (`EMO_BASE`..`EMO_OUTPUT_ROOT`) | env -> `Path` | `base`, `data_root`, `weights`, `yolov5_dir`, `trackeval_dir`, `output_root`, `sequences_json`, `gt_folder`, `video_path`
- `emo_ocsort/detector.py` - wrapper YOLOv5x (PyTorch/CUDA Graph hoặc TensorRT `b1..bN`, GPU/CPU pre+post, tái dùng buffer) | `list[BGR]` -> `list[(N,6) f32]` | `YoloV5Detector`, `auto_fp16`, `_resolve_gpu_flag`, `preprocess_gpu`, `postprocess_gpu`, `warmup`
- `emo_ocsort/emo_policy.py` - chính sách skip EMO (`none`/`reuse`/`periodic_est`/`ncc`), `skip_phase` & AFD toàn cục | `(frame, fid, tracker)` -> `(skip, info)` | `SkipPolicy`, `afd_interval`, `ncc_similarity`, `POLICIES`
- `emo_ocsort/tracker.py` - wrapper OC-SORT & `DEFAULT_OCSORT` (`det_thresh=0.3`, `skip_mode=V1`, `skip_oru=False`, `skip_confirm_thresh=0.45`, `kf_r_scale=1.0`, `kf_q_scale_vel=0.01`) | `(dets, hw)` -> `(M,5)` | `OCSortTracker`, `DEFAULT_OCSORT`
- `emo_ocsort/ocsort_tracker/ocsort.py` - OC-SORT tích hợp + `# EMO:` skip/advance/vectorized/`det_frame_count`/`skip_steps`/`R4`/scale-velocity KF & `_multi_cache` | dets/skip -> `(M,5)` | `OCSort`, `KalmanBoxTracker`, `predict_skip`, `predict_skip_n`
- `emo_ocsort/ocsort_tracker/kalmanfilter.py` - bộ lọc Kalman OC-SORT có ORU `freeze`/`unfreeze` và nhánh `_emo_fast_update` tuỳ chọn | `(z, R, H)` -> `(x, P)` | `KalmanFilterNew`, `predict`, `update`, `freeze`, `unfreeze`
- `emo_ocsort/ocsort_tracker/association.py` - ma trận chi phí IoU/GIoU/DIoU/CIoU/hướng vận tốc & ghép cặp Hungarian/`lap` | `(dets, trks, vels)` -> matches | `associate`, `associate_kitti`, `linear_assignment`, `iou_batch`, `speed_direction_batch`
- `emo_ocsort/tracker_proc.py` - tiến trình OC-SORT riêng theo từng luồng (`proc1`) qua `mp.Pipe` | lệnh IPC -> tracks | `TrackerProcessPool`, `RemoteTracker`, `_tracker_worker`, `_warmup_tracker`
- `emo_ocsort/multistream.py` - bộ điều phối N luồng trên 1 GPU (`offline`/`realtime`, async GPU + `proc0`/`proc1`, warmup worker, `--offset_step_frames`, display async) | frames/sources -> MOT rows + summary | `MultiStreamRunner`, `Stream`, `predecode`
- `emo_ocsort/pipeline.py` - vòng lặp tracking 1 luồng (detector thật hoặc cache + tuỳ chọn xuất video) | `VideoReader` -> `(rows, timing, live)` | `run_sequence`
- `emo_ocsort/sources.py` - nguồn video thật (GStreamer NVDEC + VIC `--source_hw 0 0`, RTSP, OpenCV), kiểm tra ánh xạ PTS & kiểm toán drop | stream -> `FramePacket` | `GstFileSource`, `RtspSource`, `CvFileSource`, `compute_isotropic_source_hw`, `build_gst_file_pipeline`, `build_rtsp_pipeline`, `verify_pts_frame_mapping`, `load_pts_reference_frames`, `assess_denominator`
- `emo_ocsort/sysmon.py` - bộ lấy mẫu `tegrastats` + `/proc` (CPU/RAM/nhiệt/công suất 3-rail Orin) chạy ngoài tiến trình | cửa sổ đo -> `sysmon.csv`/`sysmon.json` | `capture`, `summarize_capture`, `parse_tegrastats_line`
- `emo_ocsort/dets_cache.py` - lưu/đọc detection cache `.npz` theo từng frame | `{fid: dets}` <-> `.npz` | `cache_tag`, `save`, `load`
- `emo_ocsort/video.py` & `emo_ocsort/vis.py` - `VideoReader` 1-based, vẽ track & ghi/hiển thị lưới 2×2 bất đồng bộ qua GStreamer NVENC/x264/sink hoặc OpenCV | video/tracks -> frames/MP4/display | `VideoReader`, `VideoSink`, `TiledDisplaySink`, `draw_tracks`, `build_gst_writer_pipeline`, `build_gst_display_pipeline`

## 3. Luồng dữ liệu
1. Frame đi vào qua `GstFileSource`/`RtspSource` (`NVDEC` + `nvvidconv` VIC, `--source_hw 0 0` đẳng hướng) hoặc `CvFileSource`/`predecode()`, đánh số 1-based (`gt_frame = video_index + 1`), lệch pha giữa các luồng bằng `--offset_step_frames 7`.
2. `MultiStreamRunner` (`multistream.py`) khởi động trước detector + GPU postprocess + tracker workers trước mốc `t0`, rồi chạy vòng tick cho từng luồng.
3. Mỗi tick: frame bị rơi gọi `advance(n, closed_form=True)`; `SkipPolicy.decide()` quyết định skip hay detect (hỗ trợ `--skip_phase` và `AFD` toàn cục khi `fps < 15`).
4. Các luồng cần detect được gom thành 1 batch (`1..N`, thực tế `100% b=1` với bước lệch `7`) chạy qua `YoloV5Detector` trên GPU (`preprocess_gpu` -> TensorRT/PyTorch -> `postprocess_gpu`).
5. `OCSortTracker` của từng luồng (`proc0` hoặc `TrackerProcessPool` `proc1`) chạy `update()` hoặc `skip()` (với `kf_r_scale=1.0, kf_q_scale_vel=0.01`) và xuất dòng MOT `fid,id,x,y,w,h,1,-1,-1,-1`.
6. Nếu bật hiển thị/ghi video: `TiledDisplaySink` ghép lưới 2×2 bất đồng bộ trên luồng nền (`--tile_hw 0 0` zero-resize) và mã hóa phần cứng qua `gst_nvenc`.
7. `tools/run_multi.py` ghi `raw/s<i>.txt`, lọc theo `eval_range` và ROI mask (`filter_preds.py`), chấm điểm bằng `run_trackeval.py` và lưu `summary.json`/`metrics.json`/`pts_check.json`/`sysmon.json`.

## 4. Lệnh thường dùng
- **Kiểm tra môi trường:** `python3 tools/env_check.py`
- **Build TensorRT engine (trên Orin):** `python3 tools/export_engines.py --out ~/emo/engines --batches 1 2 3 4 5`
- **Unit test:** `pytest -q tests` (PC local thiếu `filterpy`: thêm shim vào `PYTHONPATH`)
- **Kiểm tra tương đương Kalman (126 kịch bản):** `python3 tools/check_equivalence.py --mode kalman`
- **Chạy Production 4 luồng GStreamer (đầu-cuối):**
  `python3 tools/run_multi.py --exp prod_4ch_gst --mode realtime --source gst_file --source_hw 0 0 --display_backend auto --tile_hw 0 0 --async_gpu 1 --tracker_procs 1 --streams 4 --offset_step_frames 7 --policy periodic_est --k 2 --sysmon 1`
- **Smoke test / Bộ benchmark Phase 11 trên Orin:** `bash tools/jetson_final_smoke.sh`, `bash tools/jetson_phase11_step5_val.sh`, `bash tools/jetson_phase11_gram_ab.sh`, `RTSP_HOST=192.168.55.100 bash tools/jetson_phase11_stage3_lan_rtsp.sh` (máy phát: `bash tools/rtsp_publish.sh --suite lan 0.233 8554`)
- **Chuẩn bị dataset dài / cao tốc GRAM:** `python3 tools/build_vntraffic_long_suite.py`, `python3 tools/import_gram_m30_hd.py`
- **Xuất video & ghép Side-by-Side:** `python3 tools/render_tracks_video.py --tracks <raw.txt> --seq VNTraffic --out <out.mp4>`, `python3 tools/render_gt_video.py`, `bash tools/make_side_by_side.sh <gt.mp4> <test.mp4> <sbs.mp4>`

## 5. Quy ước & Lưu ý quan trọng
- **Chỉ số frame 1-based:** `VideoReader` đã trả `fid` từ 1; tuyệt đối không cộng thêm `+1` (lỗi đã vá ở Phase 9 WP1).
- **Tự sinh cờ CLI:** `tools/run_multi.py` tạo tham số từ `DEFAULT_OCSORT` bằng `type(v)` — không được đặt giá trị `None` trong `DEFAULT_OCSORT`.
- **Công thức Production chung (Phase 11):** luôn dùng `--source_hw 0 0 --tile_hw 0 0 --offset_step_frames 7` để tránh méo tỷ lệ (lệch >3% sẽ cảnh báo) và tránh cộng hưởng batch khi `k = 2`.
- **Kalman scale-velocity:** mặc định `kf_r_scale=1.0, kf_q_scale_vel=0.01` (khắc phục co rút hộp khi skip trên cao tốc); `_multi_cache` khóa theo `(n, Q[4,4], Q[6,6])`.
- **Giới hạn luồng BLAS/OpenCV & worker:** đặt `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `cv2.setNumThreads(1)`; `tracker_proc.py` không import `torch`; `tracker_procs=1` tự lùi về `0` khi dùng `ncc` hoặc `async_gpu=0`.
- **Đo công suất Orin AGX:** giữ `VIN_SYS_5V0` ngoài `POWER_TOTAL_RAILS` để cộng đủ 3 nhánh (`VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0`).
- **RTSP live (`RtspSource`):** mặc định `use_pts=False` để tránh vứt oan frame do jitter `CAP_PROP_POS_MSEC` (`duplicate_pts_idx_dropped`); nguồn live nên dùng `0 B-frames` và `rtsp_latency=150 ms`.
- **Vệ sinh Git:** không commit output thô trong `outputs/`, `*.log`, `*.mp4`, `*.engine`, `*.pt`, `*.onnx`, `*.npz`. Luôn build `.engine` trên chính máy Orin.

## 6. Tra cứu nhanh
- Báo cáo tổng hợp Phase 0–11 & từ điển chỉ số -> `docs/Bao_cao_day_du_EMO_OCSORT_Phase0_11.md`
- Chính sách skip / `skip_phase` / AFD -> `emo_ocsort/emo_policy.py`
- Xác nhận track (`det_frame_count`, `skip_steps`, `R4`) / Kalman skip (`kf_r_scale`, `kf_q_scale_vel`) -> `emo_ocsort/ocsort_tracker/ocsort.py`, `emo_ocsort/tracker.py`
- Điều phối đa luồng / warmup worker / `--offset_step_frames` -> `emo_ocsort/multistream.py`, `emo_ocsort/tracker_proc.py`
- Detector GPU pre/postprocess & TensorRT batch -> `emo_ocsort/detector.py`, `tools/export_engines.py`
- Nguồn GStreamer/RTSP, `--source_hw 0 0`, kiểm tra PTS & drop audit -> `emo_ocsort/sources.py`, `tools/rtsp_publish.sh`
- RTSP qua cáp Ethernet/USB: mã vạch đánh số frame, kết nối lại, giả lập mạng xấu, độ trễ đầu-cuối -> `docs/RTSP_LAN_GUIDE.md`, `emo_ocsort/frame_tag.py`, `tools/make_tagged_video.py`, `tools/rtsp_publish.ps1`, `tools/netem_ingress.sh`, `tools/rtsp_e2e_latency.py`, `tools/jetson_rtsp_accuracy.sh`
- Hiển thị / ghi video lưới 2×2 NVENC (`--tile_hw 0 0`) -> `emo_ocsort/vis.py`
- Lọc ROI mask GRAM & import dataset dài -> `tools/filter_preds.py`, `tools/import_gram_m30_hd.py`, `tools/build_vntraffic_long_suite.py`
- Benchmark & tổng hợp Phase 11 -> `tools/jetson_phase11_*.sh`, `tools/summarize_phase11_*.py`
