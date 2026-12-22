#!/usr/bin/env bash
# Phase 11 — Stage 2 (Sec 4.1–4.4): End-to-End GStreamer Hardware Pipeline on Jetson Orin AGX.
# - Hardware decode + resize: --source gst_file --source_hw 360 640 (nvv4l2decoder ! nvvidconv, orig_hw=1080x1920)
# - Hardware display/encode:  --tile_hw 360 640 --display_backend auto (nvv4l2h264enc / nv3dsink / nveglglessink, OpenCV fallback)
# - Architecture:             --async_gpu 1 --tracker_procs 1
# - Sequence:                 VNTraffic (full 510 frames, 17s @ 30 FPS)
#
# Runs 12 experiments:
#   Sec 4.1 & 4.2 (1 stream, offset=0.0):               GST1_k0 (none) + GST1_k1..GST1_k5 (periodic_est)
#   Sec 4.3 & 4.4 (4 streams, offsets=0.0 0.3 0.6 0.9): GST4_k0 (none) + GST4_k1..GST4_k5 (periodic_est)
# Then conditionally transcodes any opencv_mp4v fallback video and summarizes vs Stage 1.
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
PHASE=${PHASE:-phase11_step4_gst}
EMO_DISPLAY=${EMO_DISPLAY:-0}
DISPLAY_BACKEND=${DISPLAY_BACKEND:-auto}
SKIP_CLOCKS=${SKIP_CLOCKS:-0}
STAGE1_DIR=${STAGE1_DIR:-$EMO_OUTPUT_ROOT/phase11_step2}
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

COMMON_ARGS=(
  --phase "$PHASE"
  --seq VNTraffic
  --mode realtime
  --source gst_file
  --source_hw 360 640
  --tile_hw 360 640
  --async_gpu 1
  --tracker_procs 1
  --display "$EMO_DISPLAY"
  --display_backend "$DISPLAY_BACKEND"
)

run_1ch() {
  local exp="$1"; shift
  local out_mp4="$PHASE_DIR/$exp/tiled.mp4"
  echo "--- Running $exp (1-stream GStreamer) ---"
  "$PY" tools/run_multi.py \
    --exp "$exp" \
    "${COMMON_ARGS[@]}" \
    --streams 1 \
    --offsets 0.0 \
    --save_tiled_video "$out_mp4" \
    "$@"
}

run_4ch() {
  local exp="$1"; shift
  local out_mp4="$PHASE_DIR/$exp/tiled_2x2.mp4"
  echo "--- Running $exp (4-stream GStreamer, offset=0.3s) ---"
  "$PY" tools/run_multi.py \
    --exp "$exp" \
    "${COMMON_ARGS[@]}" \
    --streams 4 \
    --offsets 0.0 0.3 0.6 0.9 \
    --save_tiled_video "$out_mp4" \
    "$@"
}

echo "=== [1/4] Sec 4.1 & 4.2: GStreamer 1-stream (k=0, 1..5) ==="
run_1ch GST1_k0 --policy none --verify_pts 1
for k in 1 2 3 4 5; do
  run_1ch "GST1_k${k}" --policy periodic_est --k "$k"
done

echo "=== [2/4] Sec 4.3 & 4.4: GStreamer 4-stream offset=0.3s (k=0, 1..5) ==="
run_4ch GST4_k0 --policy none --verify_pts 1
for k in 1 2 3 4 5; do
  run_4ch "GST4_k${k}" --policy periodic_est --k "$k"
done

echo "=== [3/4] Conditional H.264 transcode (only for opencv_mp4v fallback) ==="
if command -v ffmpeg >/dev/null 2>&1; then
  for exp_dir in "$PHASE_DIR"/GST*; do
    [[ -d "$exp_dir" ]] || continue
    summ_json="$exp_dir/summary.json"
    [[ -f "$summ_json" ]] || continue
    wb=$("$PY" -c "import json, sys; d = json.load(open(sys.argv[1])); print((d.get('display_stats') or {}).get('writer_backend') or '')" "$summ_json")
    if [[ "$wb" == "opencv_mp4v" ]]; then
      for mp4 in "$exp_dir/tiled.mp4" "$exp_dir/tiled_2x2.mp4"; do
        if [[ -f "$mp4" ]]; then
          h264_mp4="${mp4%.mp4}_h264.mp4"
          echo "Transcoding fallback $mp4 -> $h264_mp4"
          ffmpeg -y -loglevel error -i "$mp4" \
            -c:v libx264 -crf 23 -pix_fmt yuv420p -movflags +faststart \
            "$h264_mp4"
        fi
      done
    fi
  done
fi

echo "=== [4/4] Summarize Stage 2 GStreamer results vs Stage 1 ==="
"$PY" tools/summarize_phase11_step4_gst.py --dir "$PHASE_DIR" --stage1_dir "$STAGE1_DIR"
echo "DONE: $PHASE_DIR/summary_step4_gst.md"
