#!/usr/bin/env bash
# Phase 11 — Step 5 Validation & Long/Disjoint GStreamer Suite on Jetson Orin AGX.
# - Full GStreamer HW pipeline: NVDEC 360x640 + NVENC 2x2 (--tile_hw 360 640 --display_backend auto)
# - Architecture:               --async_gpu 1 --tracker_procs 1 --streams 4 --offsets 0.0 0.3 0.6 0.9 --sysmon 1
# - Part A (9 runs):  Skip-phase sweep P17_k{1..3}_p{0..k} on VNTraffic (17s)
# - Part B (3 runs):  4 disjoint clips CLIP4_83s_k{1..3} on VNTraffic_c1..c4 (83.3s each)
# - Part C (3 runs):  4-stream seamless long video LONG4_350s_k{1..3} on VNTraffic_x21 (350s, 60s sysmon windows)
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
cd "$ROOT"

export EMO_BASE=${EMO_BASE:-$HOME/emo}
export EMO_DATA_ROOT=${EMO_DATA_ROOT:-$EMO_BASE/Vehicle_Tracking_MOT}
export EMO_YOLOV5_DIR=${EMO_YOLOV5_DIR:-$EMO_BASE/yolov5}
export EMO_TRACKEVAL_DIR=${EMO_TRACKEVAL_DIR:-$ROOT/third_party/TrackEval}
export EMO_OUTPUT_ROOT=${EMO_OUTPUT_ROOT:-$ROOT/outputs}
export EMO_WEIGHTS=${EMO_WEIGHTS:-$EMO_BASE/engines}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

PY=${PY:-python3}
PHASE=${PHASE:-phase11_step5_val}
EMO_DISPLAY=${EMO_DISPLAY:-0}
DISPLAY_BACKEND=${DISPLAY_BACKEND:-auto}
SKIP_CLOCKS=${SKIP_CLOCKS:-0}
PHASE_DIR="$EMO_OUTPUT_ROOT/$PHASE"
mkdir -p "$PHASE_DIR"

if [[ "$SKIP_CLOCKS" != "1" ]] && command -v nvpmodel >/dev/null 2>&1; then
  echo "=== [0/5] MAXN + jetson_clocks ==="
  sudo nvpmodel -m 0
  sudo jetson_clocks
  CLOCK_FILE="$PHASE_DIR/jetson_clocks_status.txt"
  sudo jetson_clocks --show >"$CLOCK_FILE" 2>&1 || true
  export EMO_JETSON_CLOCKS_STATUS_FILE="$CLOCK_FILE"
fi

echo "=== [1/5] Build & verify VNTraffic_x21 (350s) + VNTraffic_c1..c4 (4 x 83.3s) ==="
"$PY" tools/build_vntraffic_long_suite.py --skip_existing --verify

COMMON_ARGS=(
  --phase "$PHASE"
  --mode realtime
  --source gst_file
  --source_hw 360 640
  --tile_hw 360 640
  --async_gpu 1
  --tracker_procs 1
  --display "$EMO_DISPLAY"
  --display_backend "$DISPLAY_BACKEND"
  --streams 4
  --offsets 0.0 0.3 0.6 0.9
  --sysmon 1
)

echo "=== [2/5] Part A — Skip-Phase Sweep on VNTraffic 17s (9 runs: k=1..3, p=0..k) ==="
for k in 1 2 3; do
  for p in $(seq 0 "$k"); do
    exp="P17_k${k}_p${p}"
    extra=()
    if [[ "$p" == "0" ]]; then
      extra=(--verify_pts 1)
    fi
    echo "--- Running $exp ---"
    "$PY" tools/run_multi.py \
      --exp "$exp" \
      "${COMMON_ARGS[@]}" \
      --seq VNTraffic \
      --policy periodic_est \
      --k "$k" \
      --skip_phase "$p" \
      --save_tiled_video "$PHASE_DIR/$exp/tiled_2x2.mp4" \
      "${extra[@]}"
  done
done

echo "=== [3/5] Part B — 4 Disjoint Clips 83.3s (3 runs: CLIP4_83s_k1..k3) ==="
for k in 1 2 3; do
  exp="CLIP4_83s_k${k}"
  extra=()
  if [[ "$k" == "1" ]]; then
    extra=(--verify_pts 1)
  fi
  echo "--- Running $exp ---"
  "$PY" tools/run_multi.py \
    --exp "$exp" \
    "${COMMON_ARGS[@]}" \
    --seqs VNTraffic_c1 VNTraffic_c2 VNTraffic_c3 VNTraffic_c4 \
    --policy periodic_est \
    --k "$k" \
    --save_tiled_video "$PHASE_DIR/$exp/tiled_2x2.mp4" \
    "${extra[@]}"
done

echo "=== [4/5] Part C — 4-Stream Seamless Long Video 350s (3 runs: LONG4_350s_k1..k3) ==="
for k in 1 2 3; do
  exp="LONG4_350s_k${k}"
  extra=()
  if [[ "$k" == "1" ]]; then
    extra=(--verify_pts 1)
  fi
  echo "--- Running $exp ---"
  "$PY" tools/run_multi.py \
    --exp "$exp" \
    "${COMMON_ARGS[@]}" \
    --seq VNTraffic_x21 \
    --policy periodic_est \
    --k "$k" \
    --long_window_s 60 \
    --save_tiled_video "$PHASE_DIR/$exp/tiled_2x2.mp4" \
    "${extra[@]}"
done

echo "=== [5/5] Summarize Step 5 Validation Results ==="
"$PY" tools/summarize_phase11_step5.py --dir "$PHASE_DIR"
echo "DONE: $PHASE_DIR/summary_step5.md"
