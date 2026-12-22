#!/usr/bin/env bash
# Phase 11 — GRAM-RTM M-30-HD Before vs After GStreamer A/B Suite on Jetson Orin AGX.
# Compares:
#   - Before GStreamer (CV4_*):  --source cv_file + --display_backend opencv --tile_hw 540 960
#   - After  GStreamer (GST4_*): --source gst_file --source_hw 360 640 + --display_backend auto --tile_hw 360 640
# On two real-footage workloads (no loop cuts):
#   - Part 1 (75s, 4 disjoint clips): GRAM_M30_HD_c1..c4 (2,250 frames/stream @ 30 FPS)
#   - Part 2 (313s, seamless 5:13):   GRAM_M30_HD (9,390 frames/stream @ 30 FPS, 60s sysmon windows)
#
# Optional env overrides:
#   KS="1 3" RUN_75S=1 RUN_313S=1 SKIP_CLOCKS=0 bash tools/jetson_phase11_gram_ab.sh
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
PHASE=${PHASE:-phase11_gram_m30_hd}
EMO_DISPLAY=${EMO_DISPLAY:-0}
SKIP_CLOCKS=${SKIP_CLOCKS:-0}
RUN_75S=${RUN_75S:-1}
RUN_313S=${RUN_313S:-1}
KS=${KS:-"1 2 3"}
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

echo "=== [1/4] Verify GRAM_M30_HD dataset + TrackEval GT_SELF ==="
"$PY" -c "import sys; sys.path.insert(0, 'tools'); import import_gram_m30_hd as g; g.verify_gram(require_trackeval=True)"

BASE_ARGS=(
  --phase "$PHASE"
  --mode realtime
  --async_gpu 1
  --tracker_procs 1
  --display "$EMO_DISPLAY"
  --streams 4
  --offsets 0.0 0.3 0.6 0.9
  --policy periodic_est
  --sysmon 1
)

BEFORE_GST_ARGS=(
  --source cv_file
  --display_backend opencv
  --tile_hw 540 960
)

AFTER_GST_ARGS=(
  --source gst_file
  --source_hw 360 640
  --display_backend auto
  --tile_hw 360 640
)

if [[ "$RUN_75S" == "1" ]]; then
  echo "=== [2/4] Part 1 — 4 Disjoint Real Clips 75s (GRAM_M30_HD_c1..c4): Before (CV4) vs After (GST4) ==="
  for k in $KS; do
    extra=()
    [[ "$k" == "1" ]] && extra=(--verify_pts 1)

    exp_cv="CV4_75s_k${k}"
    echo "--- Running $exp_cv (Before GStreamer) ---"
    "$PY" tools/run_multi.py \
      --exp "$exp_cv" \
      "${BASE_ARGS[@]}" \
      "${BEFORE_GST_ARGS[@]}" \
      --seqs GRAM_M30_HD_c1 GRAM_M30_HD_c2 GRAM_M30_HD_c3 GRAM_M30_HD_c4 \
      --k "$k" \
      --save_tiled_video "$PHASE_DIR/$exp_cv/tiled_2x2.mp4" \
      "${extra[@]}"

    exp_gst="GST4_75s_k${k}"
    echo "--- Running $exp_gst (After GStreamer) ---"
    "$PY" tools/run_multi.py \
      --exp "$exp_gst" \
      "${BASE_ARGS[@]}" \
      "${AFTER_GST_ARGS[@]}" \
      --seqs GRAM_M30_HD_c1 GRAM_M30_HD_c2 GRAM_M30_HD_c3 GRAM_M30_HD_c4 \
      --k "$k" \
      --save_tiled_video "$PHASE_DIR/$exp_gst/tiled_2x2.mp4" \
      "${extra[@]}"
  done
fi

if [[ "$RUN_313S" == "1" ]]; then
  echo "=== [3/4] Part 2 — Seamless Real Video 313s (GRAM_M30_HD): Before (CV4) vs After (GST4) ==="
  for k in $KS; do
    extra=()
    [[ "$k" == "1" ]] && extra=(--verify_pts 1)

    exp_cv="CV4_313s_k${k}"
    echo "--- Running $exp_cv (Before GStreamer) ---"
    "$PY" tools/run_multi.py \
      --exp "$exp_cv" \
      "${BASE_ARGS[@]}" \
      "${BEFORE_GST_ARGS[@]}" \
      --seq GRAM_M30_HD \
      --k "$k" \
      --long_window_s 60 \
      --save_tiled_video "$PHASE_DIR/$exp_cv/tiled_2x2.mp4" \
      "${extra[@]}"

    exp_gst="GST4_313s_k${k}"
    echo "--- Running $exp_gst (After GStreamer) ---"
    "$PY" tools/run_multi.py \
      --exp "$exp_gst" \
      "${BASE_ARGS[@]}" \
      "${AFTER_GST_ARGS[@]}" \
      --seq GRAM_M30_HD \
      --k "$k" \
      --long_window_s 60 \
      --save_tiled_video "$PHASE_DIR/$exp_gst/tiled_2x2.mp4" \
      "${extra[@]}"
  done
fi

echo "=== [4/4] Summarize GRAM-RTM M-30-HD Before vs After GStreamer ==="
"$PY" tools/summarize_phase11_gram.py --dir "$PHASE_DIR"
echo "DONE: $PHASE_DIR/summary_gram.md"
