#!/usr/bin/env bash
# Publish staggered RTSP streams from local MP4 files using MediaMTX + ffmpeg (-re -c copy).
#
# Modes:
#   1) Single-video mode (backward compatible):
#        bash tools/rtsp_publish.sh [VIDEO_PATH] [N_STREAMS] [STAGGER_S] [RTSP_PORT]
#      Example:
#        bash tools/rtsp_publish.sh ~/emo/Vehicle_Tracking_MOT/videos/VNTraffic.mp4 4 0.233 8554
#
#   2) Phase 11 Stage 3 LAN suite mode (publishes BOTH VNTraffic + GRAM_M30_HD on one MediaMTX):
#        bash tools/rtsp_publish.sh --suite lan [STAGGER_S] [RTSP_PORT]
#      Streams published:
#        rtsp://<LAN_IP>:<PORT>/vn0..vn3     (4x VNTraffic.mp4, 1920x1080 @ 30 FPS)
#        rtsp://<LAN_IP>:<PORT>/gram0..gram3 (4x GRAM_M30_HD_c1..c4.mp4, 1200x720 @ 30 FPS)

set -euo pipefail

DATA_ROOT="${EMO_DATA_ROOT:-$HOME/emo/Vehicle_Tracking_MOT}"
VIDEOS_DIR="${DATA_ROOT}/videos"
TRANSPORT="${RTSP_TRANSPORT:-tcp}"
LOOP_FLAG="${RTSP_LOOP:--1}"

if [[ -n "${MEDIAMTX_BIN:-}" ]]; then
  MTX="$MEDIAMTX_BIN"
elif command -v mediamtx >/dev/null 2>&1; then
  MTX="mediamtx"
elif [[ -x "$HOME/.local/bin/mediamtx" ]]; then
  MTX="$HOME/.local/bin/mediamtx"
else
  echo "ERROR: mediamtx not found in PATH or ~/.local/bin/mediamtx. Set MEDIAMTX_BIN." >&2
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ERROR: ffmpeg not found in PATH" >&2
  exit 1
fi

MODE="single"
if [[ "${1:-}" == "--suite" ]]; then
  MODE="${2:-lan}"
  STAGGER_S="${3:-0.233}"
  RTSP_PORT="${4:-8554}"
else
  VIDEO="${1:-${VIDEOS_DIR}/VNTraffic.mp4}"
  N_STREAMS="${2:-4}"
  STAGGER_S="${3:-0.233}"
  RTSP_PORT="${4:-8554}"
fi

LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
LAN_IP="${LAN_IP:-127.0.0.1}"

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
rtspTransports: [tcp, udp]
paths:
  all_others:
EOF

"$MTX" "$MEDIAMTX_CFG" >/dev/null 2>&1 &
PIDS+=("$!")
sleep 1

if ! kill -0 "${PIDS[0]}" 2>/dev/null; then
  echo "ERROR: MediaMTX failed to start on port ${RTSP_PORT}" >&2
  exit 1
fi

echo "[rtsp_publish] MediaMTX started on rtsp://${LAN_IP}:${RTSP_PORT} (pid ${PIDS[0]})"

publish_stream() {
  local name="$1"
  local file="$2"
  if [[ ! -f "$file" ]]; then
    echo "ERROR: video not found: $file" >&2
    exit 1
  fi
  local local_url="rtsp://127.0.0.1:${RTSP_PORT}/${name}"
  local lan_url="rtsp://${LAN_IP}:${RTSP_PORT}/${name}"
  ffmpeg -nostdin -loglevel warning -re -stream_loop "$LOOP_FLAG" \
    -i "$file" -c copy -an -f rtsp -rtsp_transport "$TRANSPORT" "$local_url" &
  PIDS+=("$!")
  echo "[rtsp_publish] ${name} -> ${lan_url}  ($(basename "$file"), pid ${PIDS[-1]})"
}

if [[ "$MODE" == "lan" ]]; then
  VN_VIDEO="${VIDEOS_DIR}/VNTraffic.mp4"
  echo "[rtsp_publish] Publishing VNTraffic (4 streams, stagger=${STAGGER_S}s)..."
  for i in 0 1 2 3; do
    publish_stream "vn${i}" "$VN_VIDEO"
    [[ "$i" -lt 3 ]] && sleep "$STAGGER_S"
  done

  echo "[rtsp_publish] Publishing GRAM_M30_HD (4 streams, stagger=${STAGGER_S}s)..."
  for i in 0 1 2 3; do
    idx=$((i + 1))
    clip="${VIDEOS_DIR}/GRAM_M30_HD_c${idx}.mp4"
    [[ -f "$clip" ]] || clip="${VIDEOS_DIR}/GRAM_M30_HD.mp4"
    publish_stream "gram${i}" "$clip"
    [[ "$i" -lt 3 ]] && sleep "$STAGGER_S"
  done

  echo ""
  echo "[rtsp_publish] All 8 LAN RTSP streams active (MediaMTX only sends LAN packets to subscribed streams)."
  echo "  VNTraffic   : rtsp://${LAN_IP}:${RTSP_PORT}/vn0..vn3"
  echo "  GRAM_M30_HD : rtsp://${LAN_IP}:${RTSP_PORT}/gram0..gram3"
  echo "Press Ctrl+C to stop."
else
  for ((i = 0; i < N_STREAMS; i++)); do
    publish_stream "stream${i}" "$VIDEO"
    if [[ "$i" -lt $((N_STREAMS - 1)) ]]; then
      sleep "$STAGGER_S"
    fi
  done
  echo "[rtsp_publish] All ${N_STREAMS} streams active on rtsp://${LAN_IP}:${RTSP_PORT}/stream0..$((N_STREAMS - 1)). Press Ctrl+C to stop."
fi

wait
