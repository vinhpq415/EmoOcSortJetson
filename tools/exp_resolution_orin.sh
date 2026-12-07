#!/usr/bin/env bash
# Phép thử A (Phase 7): So sánh độ phân giải 384x640 vs 1088x1920 (1 luồng) trên Jetson Orin AGX.
# Tuỳ chọn:
#   RUN_MID_RES=1        chạy thêm điểm trung gian 640x1280
#   SKIP_EXPORT=1        bỏ qua bước export engine nếu đã build sẵn
#   EMO_PT_WEIGHTS=...   đường dẫn yolov5x.pt gốc (mặc định ~/emo/yolov5x.pt)
#   EMO_WEIGHTS_384=...  thư mục engine 384x640 (mặc định ~/emo/engines)
#   EMO_WEIGHTS_1088=... thư mục engine 1088x1920 (mặc định ~/emo/engines_1088x1920)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PHASE="${PHASE:-exp_res_$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="outputs/$PHASE"
mkdir -p "$OUT_DIR"

PT_WEIGHTS="${EMO_PT_WEIGHTS:-$HOME/emo/yolov5x.pt}"
W_384="${EMO_WEIGHTS_384:-${EMO_WEIGHTS:-$HOME/emo/engines}}"
W_1088="${EMO_WEIGHTS_1088:-$HOME/emo/engines_1088x1920}"
W_640="${EMO_WEIGHTS_640:-$HOME/emo/engines_640x1280}"
RUN_MID_RES="${RUN_MID_RES:-0}"
SKIP_EXPORT="${SKIP_EXPORT:-0}"

echo "=== [Phép thử A] Phase: $PHASE ==="
sudo nvpmodel -m 0
sudo jetson_clocks

{
  echo "timestamp=$(date -Iseconds)"
  echo "git_sha=$(git rev-parse HEAD)"
  echo "git_branch=$(git rev-parse --abbrev-ref HEAD)"
  echo "git_dirty=$(git status --porcelain | wc -l)"
  nvpmodel -q || true
} > "$OUT_DIR/env_info.txt"
sudo jetson_clocks --show > "$OUT_DIR/jetson_clocks_status.txt"
export EMO_JETSON_CLOCKS_STATUS_FILE="$ROOT/$OUT_DIR/jetson_clocks_status.txt"

# 1. Export TensorRT FP16 batch-1 engine cho 1088x1920 (và 640x1280 nếu bật)
if [ "$SKIP_EXPORT" != "1" ]; then
  if [ ! -f "$W_1088/yolov5x_b1.engine" ]; then
    echo ">>> Exporting TensorRT FP16 batch-1 engine 1088x1920 -> $W_1088"
    python3 tools/export_engines.py \
      --weights "$PT_WEIGHTS" --out "$W_1088" --batches 1 --imgsz 1088 1920 --workspace 6
  fi
  if [ "$RUN_MID_RES" = "1" ] && [ ! -f "$W_640/yolov5x_b1.engine" ]; then
    echo ">>> Exporting TensorRT FP16 batch-1 engine 640x1280 -> $W_640"
    python3 tools/export_engines.py \
      --weights "$PT_WEIGHTS" --out "$W_640" --batches 1 --imgsz 640 1280 --workspace 4
  fi
fi

# 2. Detect breakdown (CPU vs GPU pre/post, batch 1)
echo ">>> detect_breakdown 384x640"
python3 tools/detect_breakdown.py \
  --mode both --batches 1 --warmup 20 --frames 200 --video VNTraffic \
  --weights "$W_384" --imgsz 384 640 --compare_accuracy 1 \
  --output "$OUT_DIR/detect_breakdown_384x640.json"

echo ">>> detect_breakdown 1088x1920"
python3 tools/detect_breakdown.py \
  --mode both --batches 1 --warmup 20 --frames 200 --video VNTraffic \
  --weights "$W_1088" --imgsz 1088 1920 --compare_accuracy 1 \
  --output "$OUT_DIR/detect_breakdown_1088x1920.json"

if [ "$RUN_MID_RES" = "1" ]; then
  echo ">>> detect_breakdown 640x1280"
  python3 tools/detect_breakdown.py \
    --mode both --batches 1 --warmup 20 --frames 200 --video VNTraffic \
    --weights "$W_640" --imgsz 640 1280 --compare_accuracy 1 \
    --output "$OUT_DIR/detect_breakdown_640x1280.json"
fi

run_res_suite() {
  local tag="$1"
  local h="$2"
  local w="$3"
  local weights_dir="$4"
  local seq="$5"

  echo "=== Suite $seq @ ${h}x${w} ($tag) ==="
  # Offline B1 (trần độ chính xác, không rơi frame)
  python3 tools/run_multi.py --phase "$PHASE" --exp "${seq}_${tag}_OFF_B1" \
    --seq "$seq" --streams 1 --offsets 0.0 --mode offline --policy none \
    --tracker_procs 1 --imgsz "$h" "$w" --weights "$weights_dir" --sysmon 1

  # Real-time 1 luồng B1 (CPU pre/post)
  python3 tools/run_multi.py --phase "$PHASE" --exp "${seq}_${tag}_RT1_B1_cpu" \
    --seq "$seq" --streams 1 --offsets 0.0 --mode realtime --policy none \
    --tracker_procs 1 --imgsz "$h" "$w" --weights "$weights_dir" \
    --gpu_preprocess 0 --gpu_postprocess 0 --sysmon 1

  # Real-time 1 luồng B1 (GPU pre/post)
  python3 tools/run_multi.py --phase "$PHASE" --exp "${seq}_${tag}_RT1_B1_gpu" \
    --seq "$seq" --streams 1 --offsets 0.0 --mode realtime --policy none \
    --tracker_procs 1 --imgsz "$h" "$w" --weights "$weights_dir" \
    --gpu_preprocess 1 --gpu_postprocess 1 --sysmon 1

  # Real-time 1 luồng B3 k=1 & k=2 (GPU pre/post, ORU nhanh)
  for k in 1 2; do
    python3 tools/run_multi.py --phase "$PHASE" --exp "${seq}_${tag}_RT1_B3_k${k}_gpu" \
      --seq "$seq" --streams 1 --offsets 0.0 --mode realtime --policy periodic_est --k "$k" \
      --skip_oru False --tracker_procs 1 --imgsz "$h" "$w" --weights "$weights_dir" \
      --gpu_preprocess 1 --gpu_postprocess 1 --sysmon 1
  done
}

# 3. Chạy ma trận 1 luồng trên VNTraffic và AICC22-Custom
for seq in VNTraffic AICC22-Custom; do
  run_res_suite "384x640" 384 640 "$W_384" "$seq"
  run_res_suite "1088x1920" 1088 1920 "$W_1088" "$seq"
  if [ "$RUN_MID_RES" = "1" ]; then
    run_res_suite "640x1280" 640 1280 "$W_640" "$seq"
  fi
done

# 4. Tổng hợp kết quả
python3 tools/summarize_multi.py --phase "$PHASE"
python3 tools/summarize_sysmon.py --phase "$PHASE"
python3 tools/summarize_resolution.py --phase "$PHASE"

echo "=== HOÀN TẤT Phép thử A: $OUT_DIR/resolution_compare.md ==="
