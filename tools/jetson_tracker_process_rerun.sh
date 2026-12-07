#!/usr/bin/env bash
# Fresh, interleaved Orin A/B rerun; artifacts go to a new phase directory.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
cd "$ROOT"

export EMO_OUTPUT_ROOT=${EMO_OUTPUT_ROOT:-$ROOT/outputs}
PHASE=${PHASE:-tracker_process_rerun_$(date +%Y%m%d_%H%M%S)}
REPEAT=${REPEAT:-3}
LONG_DURATION_S=${LONG_DURATION_S:-600}
PY=${PY:-python3}
EMO_BASE=${EMO_BASE:-$HOME/emo}
export EMO_BASE
export EMO_WEIGHTS=${EMO_WEIGHTS:-$EMO_BASE/engines}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

sudo nvpmodel -m 0
sudo jetson_clocks
sudo nvpmodel -q

CLOCK_STATUS_FILE="$EMO_OUTPUT_ROOT/$PHASE/jetson_clocks_status.txt"
mkdir -p "$(dirname -- "$CLOCK_STATUS_FILE")"
sudo jetson_clocks --show >"$CLOCK_STATUS_FILE" 2>&1
cat "$CLOCK_STATUS_FILE"
export EMO_JETSON_CLOCKS_STATUS_FILE=$CLOCK_STATUS_FILE

echo "Results phase: $PHASE"
echo "Jetson Orin AGX MAXN A/B matrix; see docs/JETSON.md for the required TensorRT setup."

# Four-stream B1/B3 k=2..6 and offline controls, proc0/proc1 alternating per repeat.
"$PY" "$SCRIPT_DIR/run_phase4.py" rt1 ksweep off7 --phase "$PHASE" --repeat "$REPEAT" \
  --tracker_procs both --sysmon 1 --sysmon_interval 0.5 --long_window_s 60

# Five streams tests the 150 FPS demand boundary for B3 k=2 and k=3.
for repeat in $(seq 1 "$REPEAT"); do
  for k in 2 3; do
    if (( repeat % 2 == 1 )); then
      modes=(0 1)
    else
      modes=(1 0)
    fi
    for mode in "${modes[@]}"; do
      exp="RT5_B3_k${k}__proc${mode}__r${repeat}"
      "$PY" "$SCRIPT_DIR/run_multi.py" --phase "$PHASE" --exp "$exp" --mode realtime \
        --streams 5 --offsets 0 0.2 0.4 0.6 0.8 --policy periodic_est --k "$k" \
        --skip_oru False --tracker_procs "$mode" --sysmon 1 --sysmon_interval 0.5
    done
  done
done

# Independent-content check: pair proc0/proc1 on AICC22-Custom at the same decision point.
"$PY" "$SCRIPT_DIR/run_phase4.py" ab_b3k3 --phase "$PHASE" --seq AICC22-Custom \
  --repeat "$REPEAT" --tracker_procs both --sysmon 1 --sysmon_interval 0.5

# Ten-minute stability A/B at the decision points from the run-1 report.
for k in 2 3; do
  for mode in 0 1; do
    exp="LONG_B3_k${k}__proc${mode}"
    "$PY" "$SCRIPT_DIR/run_multi.py" --phase "$PHASE" --exp "$exp" --mode realtime \
      --policy periodic_est --k "$k" --skip_oru False --tracker_procs "$mode" \
      --sysmon 1 --sysmon_interval 0.5 --long_window_s 60 --duration_s "$LONG_DURATION_S" \
      --skip_eval
  done
done

"$PY" "$SCRIPT_DIR/summarize_multi.py" --phase "$PHASE"
"$PY" "$SCRIPT_DIR/summarize_sysmon.py" --phase "$PHASE"
"$PY" "$SCRIPT_DIR/summarize_tracker_process.py" --phase "$PHASE"
echo "Finished. Review $EMO_OUTPUT_ROOT/$PHASE/tracker_process_ab.md"
