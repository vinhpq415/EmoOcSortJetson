# Hướng dẫn chạy Phase 6 — EMO + OC-SORT trên Jetson Orin AGX

> **Cập nhật Phase 8:** Phase 6 và Phase 7 đã hoàn tất, cấu hình Production (`384×640`, `periodic_est k=2`, `tracker_procs=1`, `skip_oru=False`, `gpu_preprocess=1`, `gpu_postprocess=1`) và bản vá startup spike `~122 ms` đã được chốt làm mặc định và gộp vào `main`. Xem báo cáo nghiệm thu tại **[PHASE7_RESULTS_SUMMARY.md](PHASE7_RESULTS_SUMMARY.md)** và chạy kiểm tra nhanh trên Orin bằng `bash tools/jetson_final_smoke.sh`.

Tài liệu này hướng dẫn quy trình chạy, kiểm chứng, thu thập kết quả và đồng bộ Git/GitHub cho **Phase 6** (phân công 3 account song song trên nền nhánh gốc `work/tracker-process-audit`).

---

## 1. Phase 6 làm gì?

Phase 6 nhằm đưa hệ thống **YOLOv5x (TensorRT FP16, 384×640) + OC-SORT** trên **Jetson Orin AGX** từ mức thử nghiệm sang cấu hình sẵn sàng triển khai thực tế, với 4 mục tiêu chính:

1. **Chốt cấu hình `proc1 + B3 k = 2`** (`--tracker_procs 1 --policy periodic_est --k 2 --skip_oru False`) làm cấu hình triển khai với đầy đủ bằng chứng:
   - Sửa lỗi rơi 2 frame đầu khi khởi động worker.
   - Kiểm chứng tương đương `proc0` vs `proc1` trên detection cache.
   - Chạy ma trận đầy đủ trên Orin (4 luồng, 5 luồng, `AICC22-Custom`, bài ổn định 10 phút).
2. **Mở rộng lên 5 luồng real-time** (tổng nhu cầu 150 FPS, build đầy đủ TensorRT engine batch `1..5`).
3. **Giảm tải CPU cho detector** (`letterbox`, `NMS`, `rescale`) bằng tiền xử lý & hậu xử lý trên GPU (bật qua cờ, giữ đường CPU cũ làm mặc định).
4. **Chuẩn bị nguồn video thật** qua GStreamer/NVDEC (`GstFileSource`) và RTSP (`RtspSource` + MediaMTX), đồng thời dọn output thô khỏi Git và cập nhật tài liệu.

### Môi trường & Quy tắc chung
- **Phần cứng & OS:** Jetson Orin AGX, JetPack 6.x, Python 3.10, PyTorch 2.8, TensorRT 10.3, OpenCV 4.8 (có `CAP_GSTREAMER`), NumPy 1.26.
- **Chế độ nguồn khi đo:** luôn bật `MAXN` và khoá xung nhịp trước khi build engine hoặc chạy đo:
  ```bash
  sudo nvpmodel -m 0
  sudo jetson_clocks
  ```
  *(Lưu ý: `jetson_clocks` bị reset khi tắt/khởi động lại máy. Nếu chạy liền 3 account trong một phiên bật máy thì chỉ cần chạy 1 lần từ đầu; nếu tắt/reboot máy giữa các account thì cần chạy lại 2 lệnh trên trước mỗi account tiếp theo.)*
- **Bước 0 — Build lại TensorRT engine (`b1..b5`) trên chính Orin (làm 1 lần từ đầu, sau khi khoá xung):**
  ```bash
  cd ~/emo/EmoOcSortJetson
  python3 tools/export_engines.py --out ~/emo/engines --batches 1 2 3 4 5
  ```
  *(Bắt buộc build trên chính máy Orin để hết cảnh báo khác thiết bị và có đủ engine `yolov5x_b1..b5.engine` cho bài 5 luồng ở Account 1 & 2.)*
- **Nhánh gốc cho cả 3 account:** `work/tracker-process-audit` (remote `origin` hoặc `vinhpq`).
- **Quy tắc Git:** không commit output thô (`raw/`, `trackers/`, `trackeval/`, `frame_events.jsonl`, `sysmon.csv`, `*.log`); chỉ commit các file tổng hợp (`*.md`, `*.json`, `*.csv` tóm tắt, `env_info.txt`, `jetson_clocks_status.txt`).
- **Thứ tự chạy tuần tự khuyến nghị trên Orin:** Bước 0 (khoá xung + build engine `b1..b5`) → **Account 1** (push kết quả, check đạt) → **Account 2** (push kết quả, check đạt) → **Account 3** (push kết quả, check đạt).
- **Thứ tự gộp nhánh (merge/rebase):** `Account 1` → `Account 2` → `Account 3` (A3 rebase sau cùng vì cùng sửa `tools/run_multi.py` và `emo_ocsort/multistream.py`).

---

## 2. Account 1 — Kiểm chứng `proc1` và ma trận đo trên Orin

### Nhánh Git / GitHub
- **Nhánh phát triển:** `work/proc1-validation` (tách từ `work/tracker-process-audit`)
- **Nhánh lưu kết quả Orin (khuyến nghị):** `results/orin-phase6-acc1`
- **Phạm vi file sửa:** `emo_ocsort/tracker_proc.py`, `tools/run_multi.py` (warm-up/ping worker), `tools/jetson_tracker_process_rerun.sh`, `tools/check_equivalence.py`, `tools/summarize_tracker_process.py`, `tools/summarize_sysmon.py`, `tools/bench_tracker.py`, `tests/test_tracker_proc.py`.

### Lệnh Pull code từ GitHub về Orin
```bash
cd ~/emo/EmoOcSortJetson
git fetch origin
# Lần đầu lấy nhánh về Orin:
git checkout -b work/proc1-validation origin/work/proc1-validation
# Nếu nhánh đã có trên Orin:
git checkout work/proc1-validation && git pull origin work/proc1-validation
```

### Các lệnh chạy

**1) Chạy unit test trên PC (không cần GPU):**
```bash
cd ~/emo/EmoOcSortJetson
git checkout work/proc1-validation
pytest -q tests/test_tracker_proc.py
```

**2) Chạy toàn bộ ma trận đo trên Jetson Orin AGX:**
```bash
cd ~/emo/EmoOcSortJetson
git checkout work/proc1-validation
export EMO_WEIGHTS=~/emo/engines
export PHASE=phase6_acc1_$(date +%Y%m%d_%H%M%S)

bash tools/jetson_tracker_process_rerun.sh
```
> Script tự động chạy `sudo nvpmodel -m 0`, `sudo jetson_clocks`, chạy 4 luồng B1/B3 (`k=1..6`), 5 luồng B3 (`k=2,3`), `AICC22-Custom`, bài dài 10 phút (`--long_window_s 60`), kiểm tra tương đương `proc0/proc1` trên cache, `bench_tracker.py` quét `k=2..6`, và xuất bảng tổng hợp.  
> Nếu muốn chạy thêm Kalman vector hoá (mục 1.6), thêm `RUN_VECTORIZED_KALMAN=1` trước lệnh trên.

### Danh sách file kết quả
Tất cả nằm trong `outputs/$PHASE/` và `outputs/${PHASE}_equivalence/`:
- `outputs/$PHASE/tracker_process_ab.md` — Bảng tổng hợp A/B `proc0` vs `proc1` và bảng đánh giá tiêu chí ĐẠT/KHÔNG ĐẠT.
- `outputs/$PHASE/multi_summary.md` & `outputs/$PHASE/multi_summary.csv` — Bảng thông số tất cả các lượt chạy.
- `outputs/$PHASE/sysmon_summary.md` & `outputs/$PHASE/sysmon_summary.json` — Tóm tắt CPU/GPU/RAM/nhiệt độ.
- `outputs/$PHASE/bench_tracker_ksweep.json` — Số track sống (mean/max) và thời gian skip theo `k = 2..6`.
- `outputs/$PHASE/env_info.txt` & `outputs/$PHASE/jetson_clocks_status.txt` — Git SHA, nhánh, trạng thái xung nhịp Orin.
- `outputs/$PHASE/<exp>/{config.json,summary.json,metrics.json,sysmon.json}` — Tóm tắt từng thí nghiệm (`RT_B3_k1_fast__proc1__r*`, `RT5_B3_k*`, `AICC22-Custom_*`, `LONG_B3_k*`).
- `outputs/${PHASE}_equivalence/proc_equivalence.md` & `outputs/${PHASE}_equivalence/proc_equivalence.json` — Kết quả kiểm tra tương đương `proc0`/`proc1` tại `k = 2, 3, 6`.

### Lệnh Push kết quả lên GitHub (chạy trên Jetson Orin)
```bash
cd ~/emo/EmoOcSortJetson
git checkout -b results/orin-phase6-acc1

# Chỉ add các file tổng hợp (dùng -f vì outputs/ nằm trong .gitignore; tránh raw/, trackers/, trackeval/, sysmon.csv, *.log)
git add -f "outputs/$PHASE"/*.md "outputs/$PHASE"/*.csv "outputs/$PHASE"/*.json "outputs/$PHASE"/*.txt
git add -f "outputs/$PHASE"/*/{config.json,summary.json,metrics.json,sysmon.json} 2>/dev/null || true
git add -f "outputs/${PHASE}_equivalence"/*.md "outputs/${PHASE}_equivalence"/*.json 2>/dev/null || true

git commit -m "results(phase6-acc1): Orin proc1 validation matrix ($PHASE)"
git push -u origin results/orin-phase6-acc1
```

### Lệnh Pull kết quả về (chạy trên máy local / máy tổng hợp)
```bash
cd ~/emo/EmoOcSortJetson
git fetch origin
git checkout -b results/orin-phase6-acc1 origin/results/orin-phase6-acc1
# Nếu nhánh đã tồn tại ở local:
git checkout results/orin-phase6-acc1 && git pull origin results/orin-phase6-acc1
```

---

## 3. Account 2 — Giảm phần CPU của detector (GPU pre/post & engine batch 5)

### Nhánh Git / GitHub
- **Nhánh phát triển:** `perf/detector-gpu-prepost` (tách từ `work/tracker-process-audit`)
- **Nhánh lưu kết quả Orin (khuyến nghị):** `results/orin-phase6-acc2`
- **Phạm vi file sửa:** `emo_ocsort/detector.py`, `tools/detect_breakdown.py`, `tools/export_engines.py`, `tests/test_detector.py`.

### Lệnh Pull code từ GitHub về Orin
```bash
cd ~/emo/EmoOcSortJetson
git fetch origin
# Lần đầu lấy nhánh về Orin:
git checkout -b perf/detector-gpu-prepost origin/perf/detector-gpu-prepost
# Nếu nhánh đã có trên Orin:
git checkout perf/detector-gpu-prepost && git pull origin perf/detector-gpu-prepost
```

### Các lệnh chạy

**1) Chạy unit test trên PC (test GPU tự bỏ qua nếu không có CUDA):**
```bash
cd ~/emo/EmoOcSortJetson
git checkout perf/detector-gpu-prepost
pytest -q tests/test_detector.py
```

**2) Build lại TensorRT engine batch `1..5` trên Jetson Orin AGX (bỏ qua nếu đã chạy ở Bước 0):**
*(Bắt buộc chạy sau khi đã khoá xung trên chính Orin để hết cảnh báo khác thiết bị và hỗ trợ chạy 5 luồng)*
```bash
cd ~/emo/EmoOcSortJetson
git checkout perf/detector-gpu-prepost
sudo nvpmodel -m 0
sudo jetson_clocks
python3 tools/export_engines.py --out ~/emo/engines --batches 1 2 3 4 5
```

**3) Đo chi tiết từng bước & so sánh CPU vs GPU trên Jetson Orin AGX:**
```bash
cd ~/emo/EmoOcSortJetson
sudo nvpmodel -m 0
sudo jetson_clocks
export EMO_WEIGHTS=~/emo/engines
mkdir -p outputs/phase6_acc2

python3 tools/detect_breakdown.py \
  --mode both \
  --batches 1 2 3 4 5 \
  --warmup 20 \
  --frames 200 \
  --video VNTraffic \
  --compare_accuracy 1 \
  --output outputs/phase6_acc2/detect_breakdown.json
```

### Danh sách file kết quả
- `outputs/phase6_acc2/detect_breakdown.json` — Thời gian (mean/p50/p95 ms) từng bước của đường CPU và GPU cho batch `1..5`, bảng so sánh FPS end-to-end, và kết quả `accuracy_comparison` (IoU, độ lệch số box).
- `~/emo/engines/yolov5x_b{1..5}.engine` — Các file TensorRT engine build trên Orin (**giữ ở máy Orin, không commit vào Git**).

### Lệnh Push kết quả lên GitHub (chạy trên Jetson Orin)
```bash
cd ~/emo/EmoOcSortJetson
git checkout -b results/orin-phase6-acc2
git add -f outputs/phase6_acc2/detect_breakdown.json
git commit -m "results(phase6-acc2): Orin detector CPU vs GPU breakdown (batch 1..5)"
git push -u origin results/orin-phase6-acc2
```

### Lệnh Pull kết quả về (chạy trên máy local / máy tổng hợp)
```bash
cd ~/emo/EmoOcSortJetson
git fetch origin
git checkout -b results/orin-phase6-acc2 origin/results/orin-phase6-acc2
# Nếu nhánh đã tồn tại ở local:
git checkout results/orin-phase6-acc2 && git pull origin results/orin-phase6-acc2
```

---

## 4. Account 3 — Nguồn video thật (GStreamer/NVDEC, RTSP), dọn repo và tài liệu

### Nhánh Git / GitHub
- **Nhánh phát triển:** `feat/live-sources` (tách từ `work/tracker-process-audit`)
- **Nhánh lưu kết quả Orin (khuyến nghị):** `results/orin-phase6-acc3`
- **Phạm vi file sửa:** `emo_ocsort/sources.py`, `emo_ocsort/multistream.py`, `tools/run_multi.py`, `tools/rtsp_publish.sh`, `tests/test_sources.py`, `.gitignore`, `README.md`, `docs/`.

### Lệnh Pull code từ GitHub về Orin
```bash
cd ~/emo/EmoOcSortJetson
git fetch origin
# Lần đầu lấy nhánh về Orin:
git checkout -b feat/live-sources origin/feat/live-sources
# Nếu nhánh đã có trên Orin:
git checkout feat/live-sources && git pull origin feat/live-sources
```

### Các lệnh chạy

**1) Chạy unit test trên PC (giả lập nguồn bằng file, không cần GPU):**
```bash
cd ~/emo/EmoOcSortJetson
git checkout feat/live-sources
pytest -q tests/test_sources.py
```

**2) Mức 1 — Chạy `GstFileSource` (GStreamer + NVDEC `nvv4l2decoder`, kiểm tra ánh xạ PTS) trên Orin:**
```bash
cd ~/emo/EmoOcSortJetson
git checkout feat/live-sources
sudo nvpmodel -m 0
sudo jetson_clocks
export EMO_WEIGHTS=~/emo/engines

python3 tools/run_multi.py --phase phase6_acc3 --exp GST_B3k2_proc1 \
  --mode realtime --policy periodic_est --k 2 --skip_oru False --tracker_procs 1 \
  --source gst_file --verify_pts 1 --sysmon 1
```

**3) Mức 2 — Chạy `RtspSource` (MediaMTX + 4 luồng `ffmpeg` lệch 0.25 s) trên Orin:**
- *Terminal 1 (phát 4 luồng RTSP):*
  ```bash
  cd ~/emo/EmoOcSortJetson
  bash tools/rtsp_publish.sh ~/emo/Vehicle_Tracking_MOT/videos/VNTraffic.mp4 4 0.25 8554
  ```
- *Terminal 2 (nhận & xử lý 4 luồng RTSP):*
  ```bash
  cd ~/emo/EmoOcSortJetson
  export EMO_WEIGHTS=~/emo/engines
  python3 tools/run_multi.py --phase phase6_acc3 --exp RTSP_B3k2_proc1 \
    --mode realtime --policy periodic_est --k 2 --skip_oru False --tracker_procs 1 \
    --source rtsp --rtsp_protocol tcp --rtsp_latency 0 --duration_s 30 --sysmon 1
  ```

**4) Tổng hợp kết quả Phase 6 Account 3:**
```bash
python3 tools/summarize_multi.py --phase phase6_acc3
python3 tools/summarize_sysmon.py --phase phase6_acc3
```

### Danh sách file kết quả
- `outputs/phase6_acc3/GST_B3k2_proc1/pts_check.json` — Kết quả tự kiểm tra ánh xạ số frame theo PTS (`GstFileSource`).
- `outputs/phase6_acc3/GST_B3k2_proc1/{config.json,summary.json,metrics.json,sysmon.json}` — Kết quả chạy & chấm điểm HOTA qua NVDEC.
- `outputs/phase6_acc3/RTSP_B3k2_proc1/{config.json,summary.json,sysmon.json}` — Kết quả chạy 4 luồng RTSP.
- `outputs/phase6_acc3/multi_summary.md` & `outputs/phase6_acc3/multi_summary.csv` — Bảng tổng hợp các lượt live-source.
- `outputs/phase6_acc3/sysmon_summary.md` & `outputs/phase6_acc3/sysmon_summary.json` — Thống kê tài nguyên khi giải mã NVDEC / RTSP.

### Lệnh Push kết quả lên GitHub (chạy trên Jetson Orin)
```bash
cd ~/emo/EmoOcSortJetson
git checkout -b results/orin-phase6-acc3

git add -f outputs/phase6_acc3/*.md outputs/phase6_acc3/*.csv outputs/phase6_acc3/*.json
git add -f outputs/phase6_acc3/*/{config.json,summary.json,metrics.json,sysmon.json,pts_check.json} 2>/dev/null || true

git commit -m "results(phase6-acc3): Orin GstFileSource and RTSP live-source runs"
git push -u origin results/orin-phase6-acc3
```

### Lệnh Pull kết quả về (chạy trên máy local / máy tổng hợp)
```bash
cd ~/emo/EmoOcSortJetson
git fetch origin
git checkout -b results/orin-phase6-acc3 origin/results/orin-phase6-acc3
# Nếu nhánh đã tồn tại ở local:
git checkout results/orin-phase6-acc3 && git pull origin results/orin-phase6-acc3
```
