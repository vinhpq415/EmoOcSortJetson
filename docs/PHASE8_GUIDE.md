# Hướng dẫn sử dụng Phase 8 — Cấu hình Production, Nghiệm thu Orin & Đồng bộ Git (`main` / tag `phase8`)

Tài liệu này tổng hợp toàn bộ công việc đã hoàn thành trong **Phase 8**, bộ tham số mặc định **Production** trên nhánh **`main`** (tag **`phase8`**), hướng dẫn chạy nghiệm thu & vận hành trên **Jetson Orin AGX**, và đầy đủ các lệnh **Push / Pull** giữa **Máy Local ↔ GitHub ↔ Jetson Orin AGX**.

---

## 1. Công việc đã hoàn thành trong Phase 8 (WP1 – WP4)

| Gói | Nội dung triển khai | Kết quả chính |
|---|---|---|
| **WP1** — Khử Startup Spike `~122 ms` | Đưa `import torchvision.ops` lên đầu `emo_ocsort/detector.py`; thêm `_warmup_postprocess()` dùng synthetic boxes vượt `conf_thres` trong `warmup()` để khởi tạo trước kernel `batched_nms` & box rescale. Tạo sẵn `ThreadPoolExecutor(max_workers=1)` + `mp.Pipe(duplex=False)` bền vững và chạy `MultiStreamRunner.warmup_runtime()` ngay bên trong worker thread **trước** `self.t0` (`emo_ocsort/multistream.py`). | Triệt tiêu độ trễ cold-start ở frame đầu của `s0` (`122–128 ms → < 45 ms`), mục tiêu đưa tỷ lệ rơi frame ở 4 luồng về `0.00%`. |
| **WP2** — Chốt mặc định Production & Vá tool | Chốt `DEFAULT_OCSORT["skip_oru"] = False` (`emo_ocsort/tracker.py`); cập nhật mặc định `tools/run_multi.py` (`periodic_est k=2`, `tracker_procs=1` tự fallback `0` cho `ncc`/`async_gpu 0`, `gpu_preprocess=1`, `gpu_postprocess=1`, `imgsz=384 640`, thêm `--weights`). Cập nhật `tools/run_phase4.py` (`--policy none` cho `B1`), `tools/run_single.py` (GPU pre/post mặc định trên CUDA), tích hợp `tools/summarize_resolution.py` & `tools/summarize_oru_ab.py`, vá `tools/summarize_multi.py` (lọc đủ `metrics.json` + `summary.json`), cập nhật `tools/jetson_run.sh` sang `b5` & `k=2`, và vá 2 lỗi trên nhánh `vectorized` của `emo_ocsort/ocsort_tracker/ocsort.py` (`frames_since_obs` trong `_predict_all_vectorized` và `index[id(t)]`). | Chạy 4–5 luồng Production chỉ với 1 câu lệnh ngắn, giữ tương thích ngược cho `run_phase4.py` và các bài kiểm chứng. |
| **WP3** — Tài liệu & Smoke Test Orin | Tạo báo cáo nghiệm thu `docs/PHASE7_RESULTS_SUMMARY.md`, cập nhật `README.md`, `docs/JETSON.md`, `docs/PHASE6_GUIDE.md`, viết `docs/PHASE8_GUIDE.md` và script nghiệm thu tự động `tools/jetson_final_smoke.sh` (~3–5 phút trên Orin). | Đóng gói đầy đủ số liệu Phase 6–7 và kịch bản kiểm chứng 1 lệnh trên Orin. |
| **WP4** — Verification Gate, Merge & Tag | Bổ sung unit tests cho worker-thread warmup, mặc định Production, `summarize_multi.py`, `_resolve_gpu_flag`, `_warmup_postprocess`; thêm `*.log` vào `.gitignore` và xoá `run.log`; chạy pass 100% unit tests + 126 kịch bản `check_equivalence.py --mode kalman`; merge `--no-ff` `work/phase6-integration` vào **`main`** và gắn tag **`phase8`**. | Lịch sử `main` sạch tuyệt đối (0 file output thô), giữ nguyên toàn bộ nhánh Phase 6/7 cũ và `results/*`. |

### Bộ tham số mặc định Production (`tools/run_multi.py`)

| Tham số | Giá trị mặc định | Ghi chú |
|---|---:|---|
| `--imgsz` | `384 640` | Độ phân giải chuẩn cho weights `yolov5x.pt` COCO-640 |
| `--policy` / `--k` | `periodic_est` / `2` | Detect 1 trong 3 frame + Kalman estimation |
| `--tracker_procs` | `1` *(auto `0` nếu `ncc` / `async_gpu 0`)* | Mỗi luồng một OC-SORT process riêng (`proc1`) |
| `--skip_mode` / `--skip_oru` | `V1` / `False` | ORU nhanh (`fast`), ổn định 10–30 FPS |
| `--gpu_preprocess` / `--gpu_postprocess` | `1` / `1` | Letterbox/resize/pad/norm & batched NMS trên GPU |
| `--async_gpu` / `--closed_form` | `1` / `1` | Chồng lấp GPU/CPU & tiến Kalman n-step khép kín |

---

## 2. Chạy nghiệm thu & vận hành trên Jetson Orin AGX

### 2.1 Chuẩn bị môi trường trên Orin (làm 1 lần hoặc kiểm tra lại)
```bash
cd ~/emo/EmoOcSortJetson
sudo nvpmodel -m 0
sudo jetson_clocks
export EMO_WEIGHTS=~/emo/engines

# Nếu chưa có engine batch 5 (yolov5x_b5.engine) trên chính Orin:
python3 tools/export_engines.py --weights ~/emo/yolov5x.pt --out ~/emo/engines --batches 1 2 3 4 5
```

### 2.2 Chạy Smoke Test nghiệm thu cuối (~3–5 phút)
```bash
cd ~/emo/EmoOcSortJetson
export EMO_WEIGHTS=~/emo/engines
bash tools/jetson_final_smoke.sh
```
Script tự động chạy `pytest`/`unittest`, `check_equivalence.py --mode kalman`, chạy `RT4_VNTraffic_B3_k2` và `RT5_VNTraffic_B3_k2` **bằng mặc định Production mới** (kèm `--sysmon 1`), rồi chấm Verification Gate tại `outputs/$PHASE/final_smoke_report.md`:

| Luồng | Startup drops (5 frame đầu) | Trễ frame đầu max | `drop%` | `p95` | HOTA | Orphan process |
|---|---:|---:|---:|---:|---:|---:|
| `RT4_VNTraffic_B3_k2` (4 luồng) | `= 0` | `< 45.0 ms` | `0.00%` | `< 40.0 ms` | `≥ 70.00` | `0` |
| `RT5_VNTraffic_B3_k2` (5 luồng) | `= 0` | `< 45.0 ms` | `≤ 2.00%` | `< 100.0 ms` | `≥ 69.50` | `0` |

#### Xuất video MP4 minh hoạ từ kết quả Smoke Test (tuỳ chọn)
Mỗi kịch bản (`RT4_VNTraffic_B3_k2` 4 luồng, `RT5_VNTraffic_B3_k2` 5 luồng) ghi kết quả tracking thô tại `raw/s0.txt ...`; vì các luồng dùng cùng video lệch pha nên chỉ cần xuất 2 video đại diện `s0` (hoặc đổi `s0` → `s<i>` nếu muốn xuất từng luồng):
```bash
cd ~/emo/EmoOcSortJetson
PHASE_DIR=$(ls -dt outputs/final_smoke_* | head -n 1)

python3 tools/render_tracks_video.py \
  --tracks "$PHASE_DIR/RT4_VNTraffic_B3_k2/raw/s0.txt" \
  --seq VNTraffic --width 960 --label "Phase8 RT4 B3 k=2" \
  --out "$PHASE_DIR/RT4_VNTraffic_B3_k2_s0.mp4"

python3 tools/render_tracks_video.py \
  --tracks "$PHASE_DIR/RT5_VNTraffic_B3_k2/raw/s0.txt" \
  --seq VNTraffic --width 960 --label "Phase8 RT5 B3 k=2" \
  --out "$PHASE_DIR/RT5_VNTraffic_B3_k2_s0.mp4"
```

#### Ghép cứng 2 video đặt cạnh nhau (Ground Truth vs Test — Side-by-Side MP4)
Để xuất 1 file `.mp4` (H.264) phát đồng thời 2 khung hình **Ground Truth** (trái) và **Test** (phải) đặt cạnh nhau (tự chuẩn hoá về cùng kích thước `960×540`):
```bash
# Cách 1: Dùng script tiện ích có thanh tiêu đề cho từng khung
bash tools/make_side_by_side.sh \
  outputs/gt_videos/VNTraffic_GroundTruth-video.mp4 \
  "$PHASE_DIR/RT4_VNTraffic_B3_k2_s0.mp4" \
  outputs/comparison_vids/VNTraffic_GT_vs_Test_SideBySide.mp4 \
  "GROUND TRUTH - VNTraffic" \
  "TEST - Phase 8 RT4 B3 k=2"

# Cách 2: Lệnh ffmpeg độc lập (không kèm thanh tiêu đề)
ffmpeg -y -i <video_gt.mp4> -i <video_test.mp4> \
  -filter_complex "[0:v]scale=960:540[l];[1:v]scale=960:540[r];[l][r]hstack=inputs=2[v]" \
  -map "[v]" -c:v libx264 -preset fast -crf 22 -pix_fmt yuv420p \
  outputs/comparison_vids/ten_file_ghep_doi.mp4
```

### 2.3 Các lệnh chạy nhanh Production (1 dòng)
```bash
export EMO_WEIGHTS=~/emo/engines

# 1) 4 luồng predecode (mặc định Production)
python3 tools/run_multi.py --exp prod_4ch --sysmon 1

# 2) 5 luồng predecode
python3 tools/run_multi.py --exp prod_5ch --streams 5 --offsets 0 0.2 0.4 0.6 0.8 --sysmon 1

# 3) 4 luồng đọc file qua GStreamer NVDEC + kiểm tra PTS
python3 tools/run_multi.py --exp prod_gst --source gst_file --verify_pts 1 --sysmon 1

# 4) 4 luồng RTSP (Terminal 1 phát luồng qua MediaMTX, Terminal 2 chạy tracker)
bash tools/rtsp_publish.sh ~/emo/Vehicle_Tracking_MOT/videos/VNTraffic.mp4 4 0.25 8554
python3 tools/run_multi.py --exp prod_rtsp --source rtsp --rtsp_protocol tcp --rtsp_latency 0 --duration_s 30 --sysmon 1

# 5) Xuất video MP4 minh hoạ từ kết quả tracking
python3 tools/render_tracks_video.py --tracks outputs/phase4/prod_4ch/raw/s0.txt --seq VNTraffic --out outputs/phase4/prod_4ch/s0.mp4
```

---

## 3. Các lệnh Git Push / Pull (Máy Local ↔ GitHub ↔ Jetson Orin AGX)

> **Quy tắc chung:** Tuyệt đối **không** commit file output thô (`raw/`, `trackers/`, `trackeval/`, `frame_events.jsonl`, `sysmon.csv`, `*.log`, `*.engine`, `*.pt`, `*.onnx`). Chỉ commit file cấu hình/tổng hợp (`*.md`, `*.csv`, `*.json`, `*.txt`).

### 3.1 Pull code & tag `phase8` từ GitHub → Jetson Orin AGX
**Trường hợp trên Orin đã clone repo sẵn:**
```bash
cd ~/emo/EmoOcSortJetson
git fetch origin --tags
git checkout main
git pull --ff-only origin main
git checkout phase8   # (tuỳ chọn) nếu muốn kiểm tra chính xác snapshot tại tag phase8
```
*(Nếu chạy lại `git checkout main` sau khi xem tag `phase8`, nhánh `main` và tag `phase8` cùng trỏ về bản Phase 8 hoàn chỉnh.)*

**Trường hợp clone mới trên Orin:**
```bash
cd ~/emo
git clone https://github.com/vinhpq415/EmoOcSortJetson.git
cd EmoOcSortJetson
git fetch origin --tags
git checkout main
```

### 3.2 Push kết quả nghiệm thu từ Jetson Orin AGX → GitHub
Sau khi chạy xong `bash tools/jetson_final_smoke.sh` trên Orin (ví dụ thư mục kết quả là `outputs/final_smoke_20261209_220000`), đẩy **chỉ các file tổng hợp** lên một nhánh kết quả riêng (không push trực tiếp output vào `main`):
```bash
cd ~/emo/EmoOcSortJetson
PHASE_DIR=$(ls -dt outputs/final_smoke_* | head -n 1)
PHASE_NAME=$(basename "$PHASE_DIR")

# Kiểm tra đang đứng ở nhánh sạch và tách nhánh lưu kết quả
git checkout -b results/orin-phase8-smoke

# Chỉ add file tổng hợp (dùng -f vì outputs/ nằm trong .gitignore)
git add -f "$PHASE_DIR"/*.md "$PHASE_DIR"/*.csv "$PHASE_DIR"/*.json "$PHASE_DIR"/*.txt 2>/dev/null || true
git add -f "$PHASE_DIR"/*/{config.json,summary.json,metrics.json,sysmon.json,pts_check.json} 2>/dev/null || true
# (Tuỳ chọn) kèm theo video MP4 minh hoạ nếu đã xuất ở mục 2.2 (chỉ đẩy vào nhánh results/*, không đưa vào main)
git add -f "$PHASE_DIR"/*.mp4 2>/dev/null || true

# Kiểm tra lại staged files trước khi commit (đảm bảo 0 file raw/trackeval/csv/log)
git status --short
git diff --cached --name-only | grep -E '(^|/)raw/|(^|/)trackers/|(^|/)trackeval/|frame_events\.jsonl|sysmon\.csv|\.log$|\.engine$' || echo "CLEAN"

git commit -m "results(phase8): Orin final smoke verification ($PHASE_NAME)"
git push -u origin results/orin-phase8-smoke
```
Sau khi push xong kết quả, chuyển Orin về lại `main` để giữ workspace sạch:
```bash
git checkout main
```

### 3.3 Pull code, tag `phase8` & kết quả Orin từ GitHub → Máy Local
```bash
cd /home/tuan/emo/EmoOcSortJetson
git fetch origin --tags

# Cập nhật nhánh main tại máy local
git checkout main
git pull --ff-only origin main

# Lấy nhánh kết quả Orin về máy local để xem đối chiếu
git checkout -b results/orin-phase8-smoke origin/results/orin-phase8-smoke
# Hoặc nếu nhánh đã có sẵn ở local:
# git checkout results/orin-phase8-smoke && git pull --ff-only origin results/orin-phase8-smoke
```

### 3.4 Push code & tag từ Máy Local → GitHub (khi chỉnh sửa thêm ở local)
```bash
cd /home/tuan/emo/EmoOcSortJetson

# 1. Kiểm tra trạng thái & chắc chắn không dính file thô
git status
git diff --cached --name-only | grep -E '(^|/)raw/|(^|/)trackers/|(^|/)trackeval/|frame_events\.jsonl|sysmon\.csv|\.log$|\.engine$|\.pt$|\.onnx$' || echo "CLEAN"

# 2. Commit & push nhánh chính
git add <các_file_cần_sửa>
git commit -m "<thông_điệp_commit>"
git push origin main

# 3. Push tag (nếu tạo tag mới hoặc cập nhật tag)
git tag -a <tên_tag> -m "<mô_tả_tag>"
git push origin <tên_tag>
```

---

## 4. Danh sách file kết quả Smoke Test & Xử lý lỗi nhanh

### File kết quả sinh ra trong `outputs/$PHASE/`
- `final_smoke_report.md` — Bảng tổng hợp các chỉ tiêu Verification Gate (`ĐẠT` / `FAIL`).
- `summary.md` & `summary.csv` — Bảng thông số tốc độ, drop%, latency, HOTA/DetA/AssA/MOTA/IDF1/IDSW/FN.
- `sysmon_summary.md` & `sysmon_summary.csv` — Thống kê CPU, GPU, RAM, công suất và nhiệt độ `Tj`.
- `env_info.txt` & `jetson_clocks_status.txt` — Git SHA, nhánh, trạng thái xung nhịp Orin.
- `RT4_VNTraffic_B3_k2/{config,summary,metrics,sysmon}.json` & `RT5_VNTraffic_B3_k2/{config,summary,metrics,sysmon}.json`.

### Xử lý sự cố thường gặp
- **Lỗi `no TensorRT engine for batch 5`**: Chạy lại `python3 tools/export_engines.py --weights ~/emo/yolov5x.pt --out ~/emo/engines --batches 1 2 3 4 5` trên chính Orin.
- **Lỗi `p95` cao bất thường hoặc rớt frame**: Kiểm tra lại đã chạy `sudo nvpmodel -m 0 && sudo jetson_clocks` sau khi khởi động lại máy chưa.
- **Lỗi thiếu biến môi trường hoặc thư mục dữ liệu**: Đảm bảo `export EMO_WEIGHTS=~/emo/engines`, `~/emo/Vehicle_Tracking_MOT`, `~/emo/yolov5`, và `third_party/TrackEval` có mặt đúng vị trí mặc định.
