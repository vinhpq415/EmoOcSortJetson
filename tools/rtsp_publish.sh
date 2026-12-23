#!/usr/bin/env bash
# Publish staggered RTSP streams from local MP4 files using MediaMTX + ffmpeg (-re -c copy).
# Works on Linux and on Windows Git Bash (native mediamtx.exe / ffmpeg.exe; paths are converted).
#
# Modes:
#   1) Single-video mode (backward compatible):
#        bash tools/rtsp_publish.sh [VIDEO_PATH] [N_STREAMS] [STAGGER_S] [RTSP_PORT]
#      Example:
#        bash tools/rtsp_publish.sh ~/emo/Vehicle_Tracking_MOT/videos/VNTraffic.mp4 4 0.233 8554
#
#   2) Phase 11 Stage 3 LAN suite (VNTraffic + GRAM_M30_HD on one MediaMTX):
#        bash tools/rtsp_publish.sh --suite lan [STAGGER_S] [RTSP_PORT]
#        rtsp://<LAN_IP>:<PORT>/vn0..vn3     (4x VNTraffic.mp4, 1920x1080 @ 30 FPS)
#        rtsp://<LAN_IP>:<PORT>/gram0..gram3 (4x GRAM_M30_HD_c1..c4.mp4, 1200x720 @ 30 FPS)
#
#   3) Tagged suite (frame-index barcode, see tools/make_tagged_video.py):
#        bash tools/rtsp_publish.sh --suite lan_tag [STAGGER_S] [RTSP_PORT]
#        rtsp://<LAN_IP>:<PORT>/vntag0..vntag3     (VNTraffic_tag.mp4)
#        rtsp://<LAN_IP>:<PORT>/gramtag0..gramtag3 (GRAM_M30_HD_c1..c4_tag.mp4, if present)
#
# Environment:
#   EMO_DATA_ROOT     dataset root (videos/ inside)            default ~/emo/Vehicle_Tracking_MOT
#   RTSP_TRANSPORT    tcp|udp for the ffmpeg -> MediaMTX leg   default tcp
#   RTSP_LOOP         ffmpeg -stream_loop (-1 forever, 0 once) default -1
#   RTSP_MANIFEST     where to write the start-time manifest   default ./publish_manifest.json
#   RTSP_ADVERTISE_IP IP printed in the URLs (auto-detected)
#   MEDIAMTX_BIN      path to mediamtx / mediamtx.exe
#   FFMPEG_BIN, FFPROBE_BIN  paths to ffmpeg / ffprobe
#
# The manifest records, for each stream, the wall-clock time (epoch s) when its ffmpeg was
# started, plus fps and frame count; tools/rtsp_e2e_latency.py uses it for end-to-end latency.

set -euo pipefail

DATA_ROOT="${EMO_DATA_ROOT:-$HOME/emo/Vehicle_Tracking_MOT}"
VIDEOS_DIR="${DATA_ROOT}/videos"
TRANSPORT="${RTSP_TRANSPORT:-tcp}"
LOOP_FLAG="${RTSP_LOOP:--1}"
MANIFEST="${RTSP_MANIFEST:-$PWD/publish_manifest.json}"
FFMPEG="${FFMPEG_BIN:-ffmpeg}"
FFPROBE="${FFPROBE_BIN:-ffprobe}"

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

if ! command -v "$FFMPEG" >/dev/null 2>&1; then
  echo "ERROR: ffmpeg not found (set FFMPEG_BIN)" >&2
  exit 1
fi

# Windows (Git Bash / MSYS): native executables need Windows paths.
native_path() {
  if command -v cygpath >/dev/null 2>&1; then cygpath -w "$1"; else echo "$1"; fi
}

now_epoch() {
  # epoch seconds with sub-second precision (GNU date; Git Bash ships GNU date)
  date +%s.%N 2>/dev/null | sed 's/N$/0/' || date +%s
}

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

if [[ -n "${RTSP_ADVERTISE_IP:-}" ]]; then
  LAN_IP="$RTSP_ADVERTISE_IP"
elif hostname -I >/dev/null 2>&1; then
  LAN_IP="$(hostname -I | awk '{print $1}')"
else
  LAN_IP="<PC_IP>"
fi

PIDS=()
MANIFEST_ENTRIES=()
MEDIAMTX_CFG="$(mktemp "${TMPDIR:-/tmp}/mediamtx_emo_XXXX.yml")"
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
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

"$MTX" "$(native_path "$MEDIAMTX_CFG")" >/dev/null 2>&1 &
PIDS+=("$!")
sleep 1

if ! kill -0 "${PIDS[0]}" 2>/dev/null; then
  echo "ERROR: MediaMTX failed to start on port ${RTSP_PORT}" >&2
  exit 1
fi

echo "[rtsp_publish] MediaMTX started on rtsp://${LAN_IP}:${RTSP_PORT} (pid ${PIDS[0]})"

probe_video() {
  # prints "<fps> <frames>" (best effort; "30 0" when ffprobe is missing)
  local file="$1"
  if command -v "$FFPROBE" >/dev/null 2>&1; then
    local out
    out="$("$FFPROBE" -v error -select_streams v:0 -count_packets \
      -show_entries stream=r_frame_rate,nb_read_packets -of csv=p=0 "$(native_path "$file")" 2>/dev/null | head -1)"
    local rate="${out%%,*}" frames="${out##*,}"
    local num="${rate%%/*}" den="${rate##*/}"
    [[ -z "$den" || "$den" == "$rate" ]] && den=1
    awk -v n="$num" -v d="$den" -v f="$frames" 'BEGIN{ if (d==0) d=1; printf "%.6g %d\n", n/d, f+0 }'
  else
    echo "30 0"
  fi
}

publish_stream() {
  local name="$1"
  local file="$2"
  if [[ ! -f "$file" ]]; then
    echo "ERROR: video not found: $file" >&2
    exit 1
  fi
  local info fps frames
  info="$(probe_video "$file")"
  fps="${info%% *}"
  frames="${info##* }"
  local local_url="rtsp://127.0.0.1:${RTSP_PORT}/${name}"
  local lan_url="rtsp://${LAN_IP}:${RTSP_PORT}/${name}"
  local t_start
  t_start="$(now_epoch)"
  "$FFMPEG" -nostdin -loglevel warning -re -stream_loop "$LOOP_FLAG" \
    -i "$(native_path "$file")" -c copy -an -f rtsp -rtsp_transport "$TRANSPORT" "$local_url" &
  PIDS+=("$!")
  MANIFEST_ENTRIES+=("\"${name}\": {\"start_epoch_s\": ${t_start}, \"file\": \"$(basename "$file")\", \"fps\": ${fps}, \"frames\": ${frames}, \"loop\": ${LOOP_FLAG}}")
  echo "[rtsp_publish] ${name} -> ${lan_url}  ($(basename "$file"), ${frames} frames @ ${fps} fps, pid ${PIDS[-1]})"
}

write_manifest() {
  local IFS=","
  printf '{"publisher_host": "%s", "rtsp_port": %s, "transport": "%s", "written_epoch_s": %s, "streams": {%s}}\n' \
    "$LAN_IP" "$RTSP_PORT" "$TRANSPORT" "$(now_epoch)" "${MANIFEST_ENTRIES[*]}" > "$MANIFEST"
  echo "[rtsp_publish] manifest -> $MANIFEST"
}

publish_set() {
  # publish_set <prefix> <file_for_0> <file_for_1> <file_for_2> <file_for_3>
  local prefix="$1"; shift
  local i=0
  for f in "$@"; do
    publish_stream "${prefix}${i}" "$f"
    i=$((i + 1))
    if [[ "$i" -lt "$#" ]]; then
      sleep "$STAGGER_S"
    fi
  done
  return 0
}

gram_clip() {
  # gram_clip <1..4> <suffix>  -> GRAM_M30_HD_c<i><suffix>.mp4, falling back to the full video
  local f="${VIDEOS_DIR}/GRAM_M30_HD_c${1}${2}.mp4"
  [[ -f "$f" ]] || f="${VIDEOS_DIR}/GRAM_M30_HD${2}.mp4"
  echo "$f"
}

case "$MODE" in
  lan)
    VN="${VIDEOS_DIR}/VNTraffic.mp4"
    echo "[rtsp_publish] Publishing VNTraffic (4 streams, stagger=${STAGGER_S}s)..."
    publish_set vn "$VN" "$VN" "$VN" "$VN"
    echo "[rtsp_publish] Publishing GRAM_M30_HD (4 streams, stagger=${STAGGER_S}s)..."
    publish_set gram "$(gram_clip 1 "")" "$(gram_clip 2 "")" "$(gram_clip 3 "")" "$(gram_clip 4 "")"
    ;;
  lan_tag)
    VN="${VIDEOS_DIR}/VNTraffic_tag.mp4"
    echo "[rtsp_publish] Publishing tagged VNTraffic (4 streams, stagger=${STAGGER_S}s, loop=${LOOP_FLAG})..."
    publish_set vntag "$VN" "$VN" "$VN" "$VN"
    if [[ -f "$(gram_clip 1 _tag)" ]]; then
      echo "[rtsp_publish] Publishing tagged GRAM_M30_HD (4 streams)..."
      publish_set gramtag "$(gram_clip 1 _tag)" "$(gram_clip 2 _tag)" "$(gram_clip 3 _tag)" "$(gram_clip 4 _tag)"
    fi
    ;;
  single)
    for ((i = 0; i < N_STREAMS; i++)); do
      publish_stream "stream${i}" "$VIDEO"
      if [[ "$i" -lt $((N_STREAMS - 1)) ]]; then
        sleep "$STAGGER_S"
      fi
    done
    ;;
  *)
    echo "ERROR: unknown suite '$MODE' (use lan or lan_tag)" >&2
    exit 1
    ;;
esac

write_manifest
echo ""
echo "[rtsp_publish] All streams active on rtsp://${LAN_IP}:${RTSP_PORT}/ (MediaMTX only sends to subscribed paths)."
echo "Press Ctrl+C to stop."
wait
