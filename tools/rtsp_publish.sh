#!/usr/bin/env bash
# Publish N staggered RTSP streams from a local MP4 file using MediaMTX + ffmpeg (-re -c copy).
# Usage:
#   bash tools/rtsp_publish.sh [VIDEO_PATH] [N_STREAMS] [STAGGER_S] [RTSP_PORT]
# Example:
#   bash tools/rtsp_publish.sh ~/emo/Vehicle_Tracking_MOT/videos/VNTraffic.mp4 4 0.25 8554

set -euo pipefail

VIDEO="${1:-${EMO_DATA_ROOT:-$HOME/emo/Vehicle_Tracking_MOT}/videos/VNTraffic.mp4}"
N_STREAMS="${2:-4}"
STAGGER_S="${3:-0.25}"
RTSP_PORT="${4:-8554}"
MEDIAMTX_BIN="${MEDIAMTX_BIN:-mediamtx}"
TRANSPORT="${RTSP_TRANSPORT:-tcp}"
LOOP_FLAG="${RTSP_LOOP:--1}"

if [[ ! -f "$VIDEO" ]]; then
  echo "ERROR: video not found: $VIDEO" >&2
  exit 1
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ERROR: ffmpeg not found in PATH" >&2
  exit 1
fi
if ! command -v "$MEDIAMTX_BIN" >/dev/null 2>&1; then
  echo "ERROR: mediamtx not found ($MEDIAMTX_BIN). Install MediaMTX or set MEDIAMTX_BIN." >&2
  exit 1
fi

PIDS=()
MEDIAMTX_CFG="$(mktemp /tmp/mediamtx_emo_XXXX.yml)"
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  rm -f "$MEDIAMTX_CFG"
}
trap cleanup EXIT INT TERM

cat > "$MEDIAMTX_CFG" <<EOF
logLevel: warn
rtspAddress: :${RTSP_PORT}
protocols: [tcp, udp]
paths:
  all_others:
EOF

"$MEDIAMTX_BIN" "$MEDIAMTX_CFG" >/dev/null 2>&1 &
PIDS+=("$!")
sleep 1

echo "[rtsp_publish] MediaMTX started on rtsp://127.0.0.1:${RTSP_PORT} (pid ${PIDS[0]})"

for ((i = 0; i < N_STREAMS; i++)); do
  URL="rtsp://127.0.0.1:${RTSP_PORT}/stream${i}"
  ffmpeg -nostdin -loglevel warning -re -stream_loop "$LOOP_FLAG" \
    -i "$VIDEO" -c copy -an -f rtsp -rtsp_transport "$TRANSPORT" "$URL" &
  PIDS+=("$!")
  echo "[rtsp_publish] stream${i} -> ${URL} (pid ${PIDS[-1]})"
  if [[ "$i" -lt $((N_STREAMS - 1)) ]]; then
    sleep "$STAGGER_S"
  fi
done

echo "[rtsp_publish] All ${N_STREAMS} streams active. Press Ctrl+C to stop."
wait
