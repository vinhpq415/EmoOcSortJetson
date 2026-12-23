#!/usr/bin/env bash
# R7 — HOTA over a real RTSP link vs the same tagged video read locally (gst_file), on Jetson Orin AGX.
#
# Prerequisites (docs/RTSP_LAN_GUIDE.md, section 5):
#   * tagged sequence registered on the Jetson:  python3 tools/make_tagged_video.py --seq VNTraffic --register
#   * the same VNTraffic_tag.mp4 on the publisher PC
#
# For every k the script runs
#   1) REF  : gst_file (NVDEC) on VNTraffic_tag, 4 streams, full evaluation
#   2) RTSP : 4 RTSP streams vntag0..3, frame index read from the barcode (absolute), full evaluation
# and writes accuracy_compare.md. The RTSP receiver starts FIRST and waits (reconnect) for the
# publisher; when it prints "waiting for publisher", start on the PC (plays the file ONCE):
#   Linux/Git Bash : RTSP_LOOP=0 bash tools/rtsp_publish.sh --suite lan_tag 0.233 8554
#   PowerShell     : tools\rtsp_publish.ps1 -Suite lan_tag -Loop 0
# Stop the publisher (Ctrl+C) after each RTSP run and start it again for the next k.
#
#   RTSP_HOST=192.168.50.1 KS="1 2" bash tools/jetson_rtsp_accuracy.sh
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
RTSP_HOST=${RTSP_HOST:-192.168.50.1}
RTSP_PORT=${RTSP_PORT:-8554}
RTSP_PROTOCOL=${RTSP_PROTOCOL:-tcp}
RTSP_LATENCY=${RTSP_LATENCY:-150}
SEQ=${SEQ:-VNTraffic_tag}
PREFIX=${PREFIX:-vntag}
KS=${KS:-"1 2"}
STREAMS=${STREAMS:-4}
OFFSETS=${OFFSETS:-"0 0.233 0.466 0.699"}
LINK=${LINK:-}
PHASE=${PHASE:-rtsp_accuracy}
SKIP_REF=${SKIP_REF:-0}
SKIP_CLOCKS=${SKIP_CLOCKS:-0}
export EMO_LINK_LABEL="$LINK"

PHASE_DIR="$EMO_OUTPUT_ROOT/$PHASE"
mkdir -p "$PHASE_DIR"

if [[ "$SKIP_CLOCKS" != "1" ]] && command -v nvpmodel >/dev/null 2>&1; then
  sudo nvpmodel -m 0
  sudo jetson_clocks
  sudo jetson_clocks --show >"$PHASE_DIR/jetson_clocks_status.txt" 2>&1 || true
  export EMO_JETSON_CLOCKS_STATUS_FILE="$PHASE_DIR/jetson_clocks_status.txt"
fi

COMMON=(--phase "$PHASE" --mode realtime --seq "$SEQ" --streams "$STREAMS"
        --policy periodic_est --async_gpu 1 --tracker_procs 1 --source_hw 0 0 --sysmon 1)
read -r -a OFFS <<<"$OFFSETS"

for k in $KS; do
  if [[ "$SKIP_REF" != "1" ]]; then
    echo "=== REF gst_file ${SEQ} k=${k} ==="
    "$PY" tools/run_multi.py "${COMMON[@]}" --exp "REF_GST${STREAMS}_k${k}" --k "$k" \
      --source gst_file --offsets "${OFFS[@]:0:$STREAMS}"
  fi
  echo "=== RTSP ${PREFIX}0..$((STREAMS - 1)) k=${k}: waiting for publisher (start it now with RTSP_LOOP=0 / -Loop 0) ==="
  "$PY" tools/run_multi.py "${COMMON[@]}" --exp "RTSP${STREAMS}_k${k}${LINK:+_$LINK}" --k "$k" \
    --source rtsp --rtsp_base "rtsp://${RTSP_HOST}:${RTSP_PORT}/${PREFIX}" \
    --rtsp_protocol "$RTSP_PROTOCOL" --rtsp_latency "$RTSP_LATENCY" --rtsp_timeout_ms 2000 \
    --rtsp_reconnect 1 --rtsp_connect_timeout_s 180 --rtsp_reconnect_timeout_s 5 \
    --frame_tag 1 --frame_tag_mode absolute
  echo "=== RTSP k=${k} done: stop the publisher (Ctrl+C) and restart it for the next run ==="
done

"$PY" - "$PHASE_DIR" <<'EOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
rows = []
for exp in sorted(p for p in d.iterdir() if (p / "metrics.json").is_file()):
    m = json.loads((exp / "metrics.json").read_text())["mean_std"]
    s = json.loads((exp / "summary.json").read_text())
    rows.append((exp.name, m["HOTA"]["mean"], m["HOTA"]["std"], m["IDF1"]["mean"], s.get("drop_ratio", 0) * 100,
                 s.get("frames_network_missing"), s.get("frame_tag_failures"), s.get("latency_ms_p95")))
lines = ["# R7 — HOTA qua RTSP so với gst_file (cùng video có mã vạch)", "",
         "| Exp | HOTA | IDF1 | Rơi (%) | Mất trên mạng | Tag lỗi | p95 (ms) |",
         "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"]
for n, h, hs, idf, dr, nm, tf, p95 in rows:
    lines.append(f"| `{n}` | {h:.2f} ± {hs:.2f} | {idf:.2f} | {dr:.2f} | {'-' if nm is None else nm} | "
                 f"{'-' if tf is None else tf} | {p95} |")
(d / "accuracy_compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
EOF
