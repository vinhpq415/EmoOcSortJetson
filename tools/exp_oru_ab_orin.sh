#!/usr/bin/env bash
# Phép thử B (Phase 7): Kiểm chứng A/B --skip_oru False (ORU nhanh) vs --skip_oru True (ORU gốc/exact)
# trên Jetson Orin AGX (MAXN + jetson_clocks).
# Tuỳ chọn:
#   REPEATS=3       số lần lặp cho bài real-time (mặc định 3; đặt 1 để test nhanh)
#   SKIP_CACHE=1    bỏ qua giai đoạn 1 (offline trên detection cache)
#   SKIP_RT=1       bỏ qua giai đoạn 2 (real-time trên Orin)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PHASE="${PHASE:-exp_oru_ab_$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="outputs/$PHASE"
mkdir -p "$OUT_DIR"

REPEATS="${REPEATS:-3}"
SKIP_CACHE="${SKIP_CACHE:-0}"
SKIP_RT="${SKIP_RT:-0}"
export EMO_WEIGHTS="${EMO_WEIGHTS:-$HOME/emo/engines}"

echo "=== [Phép thử B — A/B ORU] Phase: $PHASE (REPEATS=$REPEATS) ==="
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

# Giai đoạn 1: Offline trên cùng detection cache (loại nhiễu detector)
if [ "$SKIP_CACHE" != "1" ]; then
  CACHE_DIR="outputs/dets_cache/yolov5x_384x640_fp16_conf0.1_iou0.45_agn_c2-3-5-7"
  if [ ! -f "$CACHE_DIR/VNTraffic.npz" ] || [ ! -f "$CACHE_DIR/AICC22-Custom.npz" ]; then
    echo ">>> Tạo detection cache (VNTraffic, AICC22-Custom) qua run_single.py"
    python3 tools/run_single.py --phase "$PHASE" --exp CACHE_BUILD --seqs VNTraffic AICC22-Custom
  fi
  echo ">>> Giai đoạn 1: Offline A/B trên cùng detection cache (k=1,2,3,4,6)"
  for seq in VNTraffic AICC22-Custom; do
    for k in 1 2 3 4 6; do
      for oru_pair in "False:fast" "True:exact"; do
        oru_flag="${oru_pair%%:*}"
        oru_tag="${oru_pair##*:}"
        python3 tools/run_multi.py --phase "$PHASE" \
          --exp "OFF_CACHE_${seq}_B3_k${k}__oru_${oru_tag}" \
          --seq "$seq" --streams 1 --offsets 0.0 --mode offline --use_cache \
          --policy periodic_est --k "$k" --skip_oru "$oru_flag" --tracker_procs 0
      done
    done
  done
fi

# Giai đoạn 2: Real-time trên Jetson Orin AGX (proc1, xen kẽ fast/exact)
if [ "$SKIP_RT" != "1" ]; then
  echo ">>> Giai đoạn 2: Real-time A/B trên Orin (proc1, $REPEATS lượt lặp)"
  for r in $(seq 1 "$REPEATS"); do
    # 4 luồng VNTraffic: k=2, 3
    for k in 2 3; do
      for oru_pair in "False:fast" "True:exact"; do
        oru_flag="${oru_pair%%:*}"
        oru_tag="${oru_pair##*:}"
        python3 tools/run_multi.py --phase "$PHASE" \
          --exp "RT4_VNTraffic_B3_k${k}__oru_${oru_tag}__r${r}" \
          --seq VNTraffic --streams 4 --offsets 0.0 0.25 0.5 0.75 \
          --mode realtime --policy periodic_est --k "$k" \
          --skip_oru "$oru_flag" --tracker_procs 1 --sysmon 1
      done
    done

    # 5 luồng VNTraffic: k=2
    for oru_pair in "False:fast" "True:exact"; do
      oru_flag="${oru_pair%%:*}"
      oru_tag="${oru_pair##*:}"
      python3 tools/run_multi.py --phase "$PHASE" \
        --exp "RT5_VNTraffic_B3_k2__oru_${oru_tag}__r${r}" \
        --seq VNTraffic --streams 5 --offsets 0.0 0.2 0.4 0.6 0.8 \
        --mode realtime --policy periodic_est --k 2 \
        --skip_oru "$oru_flag" --tracker_procs 1 --sysmon 1
    done

    # 4 luồng AICC22-Custom: k=2, 3
    for k in 2 3; do
      for oru_pair in "False:fast" "True:exact"; do
        oru_flag="${oru_pair%%:*}"
        oru_tag="${oru_pair##*:}"
        python3 tools/run_multi.py --phase "$PHASE" \
          --exp "RT4_AICC22-Custom_B3_k${k}__oru_${oru_tag}__r${r}" \
          --seq AICC22-Custom --streams 4 --offsets 0.0 0.25 0.5 0.75 \
          --mode realtime --policy periodic_est --k "$k" \
          --skip_oru "$oru_flag" --tracker_procs 1 --sysmon 1
      done
    done
  done
fi

# Giai đoạn 3: Micro-benchmark thuần tracker (skip_oru False vs True, k=1..6)
echo ">>> Giai đoạn 3: Micro-benchmark bench_tracker.py (skip_oru False vs True)"
python3 tools/bench_tracker.py --ks 1 2 3 4 5 6 --skip_oru False --repeat 3 \
  --output "$OUT_DIR/bench_tracker_oru_fast.json"
python3 tools/bench_tracker.py --ks 1 2 3 4 5 6 --skip_oru True --repeat 3 \
  --output "$OUT_DIR/bench_tracker_oru_exact.json"

# Tổng hợp kết quả
python3 tools/summarize_multi.py --phase "$PHASE"
python3 tools/summarize_sysmon.py --phase "$PHASE" || true
python3 tools/summarize_oru_ab.py --phase "$PHASE"

echo "=== HOÀN TẤT Phép thử B: $OUT_DIR/oru_ab_summary.md ==="
