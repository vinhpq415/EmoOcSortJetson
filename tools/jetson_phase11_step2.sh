#!/usr/bin/env bash
# Phase 11 — Stage 1 (Step 2 & 3): 4 distinct videos (VNTraffic_p1..p4), manual offset 0.3s,
# NO GStreamer (predecode realtime + cv_file realtime), with 2x2 TiledDisplaySink.
#
# Runs 10 short experiments (~5.5s each):
#   SEQ  (--async_gpu 0 --tracker_procs 0): predecode & cv_file x (k=3, k=2, k=0)
#   ASYNC (--async_gpu 1 --tracker_procs 1): predecode & cv_file x (k=3, k=2)
# Then summarizes results + generates sequential 5-stage pipeline diagrams.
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
PHASE=${PHASE:-phase11_step2}
EMO_DISPLAY=${EMO_DISPLAY:-0}
SKIP_CLOCKS=${SKIP_CLOCKS:-0}
PHASE_DIR="$EMO_OUTPUT_ROOT/$PHASE"
mkdir -p "$PHASE_DIR"

if [[ "$SKIP_CLOCKS" != "1" ]] && command -v nvpmodel >/dev/null 2>&1; then
  echo "=== [0/4] MAXN + jetson_clocks ==="
  sudo nvpmodel -m 0
  sudo jetson_clocks
  CLOCK_FILE="$PHASE_DIR/jetson_clocks_status.txt"
  sudo jetson_clocks --show >"$CLOCK_FILE" 2>&1 || true
  export EMO_JETSON_CLOCKS_STATUS_FILE="$CLOCK_FILE"
fi

echo "=== [1/4] Ensure 4-way VNTraffic split & GT selfcheck ==="
"$PY" tools/split_vntraffic_4way.py --skip_existing --verify --require_trackeval

COMMON_ARGS=(
  --phase "$PHASE"
  --seqs VNTraffic_p1 VNTraffic_p2 VNTraffic_p3 VNTraffic_p4
  --streams 4
  --offsets 0.0 0.3 0.6 0.9
  --mode realtime
  --display "$EMO_DISPLAY"
)

run_case() {
  local exp="$1"; shift
  local out_mp4="$PHASE_DIR/$exp/tiled_2x2.mp4"
  echo "--- Running $exp ---"
  "$PY" tools/run_multi.py \
    --exp "$exp" \
    "${COMMON_ARGS[@]}" \
    --save_tiled_video "$out_mp4" \
    "$@"
}

echo "=== [2/4] Group SEQ: Strictly sequential baseline (--async_gpu 0 --tracker_procs 0) ==="
run_case SEQ_PRE_k3 --source predecode --async_gpu 0 --tracker_procs 0 --policy periodic_est --k 3
run_case SEQ_PRE_k2 --source predecode --async_gpu 0 --tracker_procs 0 --policy periodic_est --k 2
run_case SEQ_PRE_k0 --source predecode --async_gpu 0 --tracker_procs 0 --policy none

run_case SEQ_CV_k3  --source cv_file   --async_gpu 0 --tracker_procs 0 --policy periodic_est --k 3
run_case SEQ_CV_k2  --source cv_file   --async_gpu 0 --tracker_procs 0 --policy periodic_est --k 2
run_case SEQ_CV_k0  --source cv_file   --async_gpu 0 --tracker_procs 0 --policy none

echo "=== [3/4] Group ASYNC: Current repo default (--async_gpu 1 --tracker_procs 1) ==="
run_case ASYNC_PRE_k3 --source predecode --async_gpu 1 --tracker_procs 1 --policy periodic_est --k 3
run_case ASYNC_PRE_k2 --source predecode --async_gpu 1 --tracker_procs 1 --policy periodic_est --k 2

run_case ASYNC_CV_k3  --source cv_file   --async_gpu 1 --tracker_procs 1 --policy periodic_est --k 3
run_case ASYNC_CV_k2  --source cv_file   --async_gpu 1 --tracker_procs 1 --policy periodic_est --k 2

echo "=== [4/4] Summarize Step 2 results & sequential pipeline diagrams ==="
"$PY" tools/summarize_phase11_step2.py --dir "$PHASE_DIR"
echo "DONE: $PHASE_DIR/summary_step2.md"
