#!/usr/bin/env bash
# Phase 11 Stage 3 — Real LAN RTSP Validation Suite on Jetson Orin AGX (VNTraffic 1080p + GRAM_M30_HD 1200x720).
#
# Prerequisite (on local PC sender, e.g. 192.168.1.104):
#   bash tools/rtsp_publish.sh --suite lan 0.233 8554
#
# Usage on Jetson Orin AGX:
#   RTSP_HOST=192.168.1.104 bash tools/jetson_phase11_stage3_lan_rtsp.sh
#
# Optional env overrides:
#   RTSP_HOST=192.168.1.104 RTSP_PORT=8554 RTSP_PROTOCOL=tcp RTSP_LATENCY=50 \
#   KS="1 2 3" DURATION_S=60 LONG_DURATION_S=300 RUN_VN=1 RUN_GRAM=1 RUN_LONG=1 \
#   NET_PROFILE=clean SKIP_CLOCKS=0 bash tools/jetson_phase11_stage3_lan_rtsp.sh
#
# LAN validation extras (docs/RTSP_LAN_GUIDE.md), all off by default:
#   LINK=onboard|usb        label added to experiment names and config.json (EMO_LINK_LABEL)
#   NET_IFACE=eth0          with NET_PROFILE != clean: apply tools/netem_ingress.sh on this
#                           interface before the runs and clear it afterwards (needs sudo)
#   RTSP_TIMEOUT_MS=2000    rtspsrc tcp-timeout/timeout
#   RTSP_RECONNECT=1        retry/reconnect lost streams (RtspSource ReconnectPolicy)
#   FRAME_TAG=1             use the tagged streams vntag*/gramtag* (publisher: --suite lan_tag)
#                           and the tagged sequences (VNTraffic_tag, ...): counts network-lost
#                           frames and writes rtsp_arrivals_s<i>.csv
#   PUBLISH_MANIFEST=path   publish_manifest.json copied from the publisher -> e2e latency per run
#   CLOCK_OFFSET_MS=0       receiver clock minus publisher clock (see chronyc tracking)
#   RUN_SYSMON=1            sysmon on (also needed for result e2e latency)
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
RTSP_HOST=${RTSP_HOST:-192.168.1.104}
RTSP_PORT=${RTSP_PORT:-8554}
RTSP_PROTOCOL=${RTSP_PROTOCOL:-tcp}
RTSP_LATENCY=${RTSP_LATENCY:-150}
NET_PROFILE=${NET_PROFILE:-clean}
PHASE=${PHASE:-phase11_stage3_lan_rtsp}
EMO_DISPLAY=${EMO_DISPLAY:-0}
SKIP_CLOCKS=${SKIP_CLOCKS:-0}
RUN_VN=${RUN_VN:-1}
RUN_GRAM=${RUN_GRAM:-1}
RUN_LONG=${RUN_LONG:-1}
DURATION_S=${DURATION_S:-60}
LONG_DURATION_S=${LONG_DURATION_S:-300}
KS=${KS:-"1 2 3"}
LONG_K=${LONG_K:-2}
LINK=${LINK:-}
NET_IFACE=${NET_IFACE:-}
RTSP_TIMEOUT_MS=${RTSP_TIMEOUT_MS:-0}
RTSP_RECONNECT=${RTSP_RECONNECT:-0}
FRAME_TAG=${FRAME_TAG:-0}
PUBLISH_MANIFEST=${PUBLISH_MANIFEST:-}
CLOCK_OFFSET_MS=${CLOCK_OFFSET_MS:-0}
RUN_SYSMON=${RUN_SYSMON:-1}
export EMO_LINK_LABEL="${LINK}"
export EMO_NET_PROFILE="${NET_PROFILE}"

if [[ "$FRAME_TAG" == "1" ]]; then
  VN_PREFIX=vntag;   VN_SEQ=VNTraffic_tag
  GRAM_PREFIX=gramtag; GRAM_SEQ="GRAM_M30_HD_c1_tag GRAM_M30_HD_c2_tag GRAM_M30_HD_c3_tag GRAM_M30_HD_c4_tag"
else
  VN_PREFIX=vn;      VN_SEQ=VNTraffic
  GRAM_PREFIX=gram;  GRAM_SEQ=GRAM_M30_HD
fi

PHASE_DIR="$EMO_OUTPUT_ROOT/$PHASE"
mkdir -p "$PHASE_DIR"

NETEM_APPLIED=0
if [[ "$NET_PROFILE" != "clean" && -n "$NET_IFACE" ]]; then
  echo "=== netem: profile ${NET_PROFILE} on ${NET_IFACE} (ingress) ==="
  sudo bash "$SCRIPT_DIR/netem_ingress.sh" "$NET_IFACE" "$NET_PROFILE" | tee "$PHASE_DIR/netem_${NET_PROFILE}.txt"
  NETEM_APPLIED=1
fi
cleanup_netem() {
  if [[ "$NETEM_APPLIED" == "1" ]]; then
    sudo bash "$SCRIPT_DIR/netem_ingress.sh" "$NET_IFACE" clear >/dev/null || true
    echo "=== netem cleared on ${NET_IFACE} ==="
  fi
}
trap cleanup_netem EXIT

if [[ "$SKIP_CLOCKS" != "1" ]] && command -v nvpmodel >/dev/null 2>&1; then
  echo "=== [0/4] MAXN + jetson_clocks ==="
  sudo nvpmodel -m 0
  sudo jetson_clocks
  CLOCK_FILE="$PHASE_DIR/jetson_clocks_status.txt"
  sudo jetson_clocks --show >"$CLOCK_FILE" 2>&1 || true
  export EMO_JETSON_CLOCKS_STATUS_FILE="$CLOCK_FILE"
fi

echo "=== [1/4] Probe LAN RTSP streams on ${RTSP_HOST}:${RTSP_PORT} (profile=${NET_PROFILE}) ==="
probe_stream() {
  local name="$1"
  local url="rtsp://${RTSP_HOST}:${RTSP_PORT}/${name}"
  echo -n "  Checking ${url} ... "
  if command -v ffprobe >/dev/null 2>&1; then
    ffprobe -v error -rtsp_transport "$RTSP_PROTOCOL" \
      -show_entries stream=codec_name,width,height,r_frame_rate \
      -of default=nw=1 "$url" | tr '\n' ' '
    echo "OK"
  else
    echo "(ffprobe not installed, skipping probe)"
  fi
}
if [[ "$RUN_VN" == "1" ]]; then probe_stream "${VN_PREFIX}0"; fi
if [[ "$RUN_GRAM" == "1" ]]; then probe_stream "${GRAM_PREFIX}0"; fi

BASE_ARGS=(
  --phase "$PHASE"
  --mode realtime
  --source rtsp
  --rtsp_protocol "$RTSP_PROTOCOL"
  --rtsp_latency "$RTSP_LATENCY"
  --source_hw 0 0
  --display "$EMO_DISPLAY"
  --display_backend auto
  --tile_hw 0 0
  --async_gpu 1
  --tracker_procs 1
  --streams 4
  --policy periodic_est
  --skip_eval
  --sysmon "$RUN_SYSMON"
  --rtsp_timeout_ms "$RTSP_TIMEOUT_MS"
  --rtsp_reconnect "$RTSP_RECONNECT"
  --frame_tag "$FRAME_TAG"
)

run_rtsp_exp() {
  local exp="$1"
  local seq="$2"
  local prefix="$3"
  local k="$4"
  local dur="$5"
  local exp_dir="$PHASE_DIR/$exp"
  mkdir -p "$exp_dir"
  local seq_list
  read -r -a seq_list <<<"$seq"
  local seq_args=(--seq "${seq_list[0]}")
  if [[ "${#seq_list[@]}" -gt 1 ]]; then seq_args=(--seqs "${seq_list[@]}"); fi
  echo "--- Running ${exp} (seq=${seq}, rtsp=${prefix}0..3, k=${k}, dur=${dur}s, lat=${RTSP_LATENCY}ms, proto=${RTSP_PROTOCOL}) ---"
  "$PY" tools/run_multi.py "${BASE_ARGS[@]}" \
    --exp "$exp" \
    "${seq_args[@]}" \
    --rtsp_base "rtsp://${RTSP_HOST}:${RTSP_PORT}/${prefix}" \
    --k "$k" \
    --duration_s "$dur" \
    --save_tiled_video "$exp_dir/tiled_2x2.mp4"
  if [[ -n "$PUBLISH_MANIFEST" && "$FRAME_TAG" == "1" ]]; then
    "$PY" tools/rtsp_e2e_latency.py --exp_dir "$exp_dir" --manifest "$PUBLISH_MANIFEST" \
      --clock_offset_ms "$CLOCK_OFFSET_MS" || echo "[WARN] e2e latency failed for ${exp}"
  fi
}

SUFFIX=""
if [[ -n "$LINK" ]]; then SUFFIX="${SUFFIX}_${LINK}"; fi
if [[ "$NET_PROFILE" != "clean" ]]; then SUFFIX="${SUFFIX}_${NET_PROFILE}"; fi
if [[ "$RTSP_PROTOCOL" != "tcp" || "$RTSP_LATENCY" != "150" ]]; then SUFFIX="${SUFFIX}_${RTSP_PROTOCOL}${RTSP_LATENCY}"; fi
if [[ "$FRAME_TAG" == "1" ]]; then SUFFIX="${SUFFIX}_tag"; fi

if [[ "$RUN_VN" == "1" ]]; then
  echo "=== [2/4] Part 1 — VNTraffic (1920x1080 -> 360x640, 4x LAN RTSP, ${DURATION_S}s) ==="
  for k in $KS; do
    run_rtsp_exp "RTSP4_VN_${DURATION_S}s_k${k}${SUFFIX}" "$VN_SEQ" "$VN_PREFIX" "$k" "$DURATION_S"
  done
fi

if [[ "$RUN_GRAM" == "1" ]]; then
  echo "=== [3/4] Part 2 — GRAM_M30_HD (1200x720 -> 384x640, 4x disjoint LAN RTSP, ${DURATION_S}s) ==="
  for k in $KS; do
    run_rtsp_exp "RTSP4_GRAM_${DURATION_S}s_k${k}${SUFFIX}" "$GRAM_SEQ" "$GRAM_PREFIX" "$k" "$DURATION_S"
  done
fi

if [[ "$RUN_LONG" == "1" ]]; then
  echo "=== [4/4] Part 3 — Stability Soak (${LONG_DURATION_S}s @ k=${LONG_K}) ==="
  if [[ "$RUN_VN" == "1" ]]; then
    run_rtsp_exp "RTSP4_VN_${LONG_DURATION_S}s_k${LONG_K}${SUFFIX}" "$VN_SEQ" "$VN_PREFIX" "$LONG_K" "$LONG_DURATION_S"
  fi
  if [[ "$RUN_GRAM" == "1" ]]; then
    run_rtsp_exp "RTSP4_GRAM_${LONG_DURATION_S}s_k${LONG_K}${SUFFIX}" "$GRAM_SEQ" "$GRAM_PREFIX" "$LONG_K" "$LONG_DURATION_S"
  fi
fi

echo "=== Summarizing Phase 11 Stage 3 LAN RTSP results -> ${PHASE_DIR}/summary_lan_rtsp.md ==="
"$PY" tools/summarize_phase11_stage3_lan_rtsp.py --dir "$PHASE_DIR"
