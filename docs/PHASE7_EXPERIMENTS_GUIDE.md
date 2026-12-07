# Hướng dẫn chạy các phép thử hậu Phase 6 (Phase 7) trên Jetson Orin AGX

Tài liệu này nằm trên nhánh tích hợp chung **`work/phase6-integration`** (đã gộp đầy đủ A1 → A2 → A3 cùng 4 bản vá nhỏ của Phase 6) và hướng dẫn quy trình chạy, thu thập kết quả và đồng bộ Git cho **2 phép thử độc lập**, mỗi phép thử nằm trên một nhánh riêng tách từ `work/phase6-integration`:

| Phép thử | Nhánh code | Nhánh lưu kết quả Orin | Mục tiêu chính |
|---|---|---|---|
| **Phép thử A** — Độ phân giải | `exp/res-1920x1088` | `results/orin-exp-res-1920x1088` | So sánh `384×640` vs `1088×1920` (1 luồng): đánh đổi **HOTA / DetA / FN** vs **latency / FPS / VRAM** |
| **Phép thử B** — A/B ORU | `exp/oru-ab` | `results/orin-exp-oru-ab` | So sánh `--skip_oru False` (ORU nhanh) vs `--skip_oru True` (ORU gốc/exact) về **HOTA / AssA / IDSW** và **tốc độ**, đánh giá có cần tối ưu thêm ORU không |

---

## 0. Chuẩn bị chung trên Jetson Orin AGX

Trước khi chạy bất kỳ phép thử nào:

```bash
cd ~/emo/EmoOcSortJetson
git fetch origin

# Khoá chế độ nguồn MAXN và xung nhịp tối đa
sudo nvpmodel -m 0
sudo jetson_clocks

# Kiểm tra nhanh bộ test sau khi tích hợp Phase 6
git checkout work/phase6-integration
git pull origin work/phase6-integration
pytest -q tests/test_tracker_proc.py tests/test_detector.py tests/test_sources.py tests/test_sysmon.py
```

**Quy tắc lưu kết quả Git:** Không commit output thô (`raw/`, `trackers/`, `trackeval/`, `frame_events.jsonl`, `sysmon.csv`, `*.log`, `*.engine`); chỉ commit các file tổng hợp (`*.md`, `*.csv`, `*.json`, `env_info.txt`, `jetson_clocks_status.txt`).

---

## 1. Phép thử A — Độ phân giải `384×640` vs `1088×1920` (1 luồng)

> **Lưu ý kỹ thuật:** YOLOv5 yêu cầu kích thước đầu vào là bội số của stride `32`, nên ảnh `1080×1920` được đệm tối thiểu 8 pixel thành **`1088×1920`** (`--imgsz 1088 1920`). Engine độ phân giải cao được xuất riêng vào `~/emo/engines_1088x1920/` để không ghi đè `~/emo/engines/` (`384×640`).

### 1.1 Pull nhánh trên Orin
```bash
cd ~/emo/EmoOcSortJetson
git fetch origin
git checkout -b exp/res-1920x1088 origin/exp/res-1920x1088
# Nếu nhánh đã có ở Orin:
# git checkout exp/res-1920x1088 && git pull origin exp/res-1920x1088
```

### 1.2 Chạy toàn bộ Phép thử A bằng 1 lệnh
```bash
cd ~/emo/EmoOcSortJetson
export EMO_PT_WEIGHTS=~/emo/yolov5x.pt          # file .pt gốc để export engine 1088x1920
export EMO_WEIGHTS_384=~/emo/engines            # thư mục engine 384x640 đã build sẵn trên Orin
export EMO_WEIGHTS_1088=~/emo/engines_1088x1920 # thư mục engine 1088x1920 (tự build nếu chưa có)
export PHASE=exp_res_$(date +%Y%m%d_%H%M%S)

bash tools/exp_resolution_orin.sh
```

> **Tuỳ chọn mở rộng:**
> - Thêm `RUN_MID_RES=1` trước lệnh trên để chạy thêm điểm trung gian `640×1280` (dựng đường cong Pareto HOTA–latency).
> - Thêm `SKIP_EXPORT=1` nếu đã build sẵn `~/emo/engines_1088x1920/yolov5x_b1.engine`.

### 1.3 Nội dung script thực hiện
1. Export `yolov5x_b1.engine` kích thước `1088×1920` (FP16, batch 1) trên chính Orin.
2. Chạy `tools/detect_breakdown.py --mode both --batches 1 --warmup 20 --frames 200` cho cả `384×640` và `1088×1920` (so CPU vs GPU pre/post; ở `1088×1920`, lượng anchor tăng ~8.5× nên `gpu_postprocess` đặc biệt quan trọng).
3. Chạy `tools/run_multi.py --streams 1 --tracker_procs 1 --sysmon 1` trên **`VNTraffic`** và **`AICC22-Custom`** cho cả 2 độ phân giải:
   - `OFF_B1` (trần độ chính xác offline, không skip)
   - `RT1_B1` (real-time 30 FPS, không skip, cả CPU pre/post và `--gpu_preprocess 1 --gpu_postprocess 1`)
   - `RT1_B3_k1` và `RT1_B3_k2` (real-time 30 FPS, có skip)
4. Tổng hợp bảng so sánh cuối cùng tại `outputs/$PHASE/resolution_compare.md`.

### 1.4 Push kết quả Phép thử A về GitHub
```bash
cd ~/emo/EmoOcSortJetson
git checkout -b results/orin-exp-res-1920x1088

git add "outputs/$PHASE"/*.md "outputs/$PHASE"/*.csv "outputs/$PHASE"/*.json "outputs/$PHASE"/*.txt
git add "outputs/$PHASE"/*/{config.json,summary.json,metrics.json,sysmon.json} 2>/dev/null || true

git commit -m "results(exp-res): Orin 384x640 vs 1088x1920 1-stream comparison ($PHASE)"
git push -u origin results/orin-exp-res-1920x1088
```

---

## 2. Phép thử B — Kiểm chứng A/B `--skip_oru False` (ORU nhanh) vs `--skip_oru True` (ORU gốc)

> **Nhắc lại ngữ nghĩa cờ trong `emo_ocsort/ocsort_tracker/ocsort.py`:**
> - `--skip_oru False`: **ORU nhanh (`fast`)** — đang dùng ở Phase 4–6, bỏ qua replay ORU cho track đã được observe trước khi skip.
> - `--skip_oru True`: **ORU gốc (`exact`)** — chạy đầy đủ `predict_skip(True)` với ORU chuẩn của OC-SORT.

### 2.1 Pull nhánh trên Orin
```bash
cd ~/emo/EmoOcSortJetson
git fetch origin
git checkout -b exp/oru-ab origin/exp/oru-ab
# Nếu nhánh đã có ở Orin:
# git checkout exp/oru-ab && git pull origin exp/oru-ab
```

### 2.2 Chạy toàn bộ Phép thử B bằng 1 lệnh
```bash
cd ~/emo/EmoOcSortJetson
export EMO_WEIGHTS=~/emo/engines
export PHASE=exp_oru_ab_$(date +%Y%m%d_%H%M%S)

bash tools/exp_oru_ab_orin.sh
```

> **Tuỳ chọn:** Đặt `REPEATS=1` để chạy thử nhanh, mặc định `REPEATS=3` cho ma trận real-time trên Orin.

### 2.3 Nội dung script thực hiện
1. **Giai đoạn 1 — Offline trên cùng detection cache (loại bỏ hoàn toàn nhiễu detector):**
   - Chạy cặp `skip_oru False` vs `skip_oru True` trên `VNTraffic` và `AICC22-Custom` với `k ∈ {1, 2, 3, 4, 6}` (4 luồng offline, `--use_cache`).
2. **Giai đoạn 2 — Real-time trên Orin (`--tracker_procs 1`, 3 lượt lặp):**
   - 4 luồng `VNTraffic`: `B3 k = 2, 3` (`False` vs `True`).
   - 5 luồng `VNTraffic`: `B3 k = 2` (`False` vs `True`).
   - 4 luồng `AICC22-Custom`: `B3 k = 2, 3` (`False` vs `True`).
3. **Giai đoạn 3 — Micro-benchmark thuần tracker (`bench_tracker.py`):**
   - Đo riêng `skip_ms` và `update_ms` (mean / p95) của `skip_oru False` vs `True` cho `k = 1..6` trên cache.
4. Xuất bảng đối chiếu cặp tại `outputs/$PHASE/oru_ab_summary.md` với chênh lệch `ΔHOTA`, `ΔAssA`, `ΔIDF1`, `ΔIDSW`, `Δest_ms`, `Δtrack_ms`, `Δp95_ms`, `Δdrop%`.

### 2.4 Push kết quả Phép thử B về GitHub
```bash
cd ~/emo/EmoOcSortJetson
git checkout -b results/orin-exp-oru-ab

git add "outputs/$PHASE"/*.md "outputs/$PHASE"/*.csv "outputs/$PHASE"/*.json "outputs/$PHASE"/*.txt
git add "outputs/$PHASE"/*/{config.json,summary.json,metrics.json,sysmon.json} 2>/dev/null || true

git commit -m "results(exp-oru-ab): Orin skip_oru False vs True A/B ($PHASE)"
git push -u origin results/orin-exp-oru-ab
```

---

## 3. Tiêu chí ra quyết định sau khi có kết quả

- **Phép thử A (`384×640` vs `1088×1920`):**
  - Xác định mức tăng thực tế của `HOTA` / `DetA` / giảm `FN` ở `1088×1920` so với `384×640`.
  - Kiểm tra liệu 1 luồng `1088×1920` có giữ được `drop ≤ 1%`, `p95 ≤ 100 ms` ở `B1` hay cần `B3 k=1/2` + `--gpu_preprocess 1 --gpu_postprocess 1`.
- **Phép thử B (`--skip_oru False` vs `True`):**
  - Nếu `ΔHOTA < +0.2` (hoặc `ΔAssA < +0.3`) và `skip_oru True` làm tăng `est/track ms` đáng kể → **giữ mặc định `--skip_oru False`**.
  - Nếu `skip_oru True` cải thiện rõ `HOTA / AssA / IDSW` nhưng làm tăng độ trễ → triển khai tối ưu ORU (closed-form / analytic ORU, vector hoá batch Kalman+ORU, hoặc selective ORU).
