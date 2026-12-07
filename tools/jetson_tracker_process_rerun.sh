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
LONG_MODES=${LONG_MODES:-"0 1"}
RUN_VECTORIZED_KALMAN=${RUN_VECTORIZED_KALMAN:-0}
PY=${PY:-python3}
EMO_BASE=${EMO_BASE:-$HOME/emo}
export EMO_BASE
export EMO_WEIGHTS=${EMO_WEIGHTS:-$EMO_BASE/engines}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

sudo nvpmodel -m 0
sudo jetson_clocks
sudo nvpmodel -q

PHASE_DIR="$EMO_OUTPUT_ROOT/$PHASE"
CLOCK_STATUS_FILE="$PHASE_DIR/jetson_clocks_status.txt"
ENV_INFO_FILE="$PHASE_DIR/env_info.txt"
mkdir -p "$PHASE_DIR"
sudo jetson_clocks --show >"$CLOCK_STATUS_FILE" 2>&1
cat "$CLOCK_STATUS_FILE"
export EMO_JETSON_CLOCKS_STATUS_FILE=$CLOCK_STATUS_FILE

{
  echo "timestamp=$(date -Is)"
  echo "git_sha=$(git rev-parse HEAD)"
  echo "git_branch=$(git rev-parse --abbrev-ref HEAD)"
  echo "git_dirty=$(git status --porcelain | wc -l)"
  sudo nvpmodel -q
} >"$ENV_INFO_FILE" 2>&1

echo "Results phase: $PHASE"
echo "Jetson Orin AGX MAXN A/B matrix; see docs/JETSON.md for the required TensorRT setup."

# Four-stream B1/B3 k=2..6 and offline controls, proc0/proc1 alternating per repeat.
"$PY" "$SCRIPT_DIR/run_phase4.py" rt1 ksweep off7 --phase "$PHASE" --repeat "$REPEAT" \
  --tracker_procs both --sysmon 1 --sysmon_interval 0.5 --long_window_s 60

# Four-stream B3 k=1 with proc1 (baseline skip=1 comparison).
for repeat in $(seq 1 "$REPEAT"); do
  exp="RT_B3_k1_fast__proc1__r${repeat}"
  if [[ ! -f "$PHASE_DIR/$exp/metrics.json" ]]; then
    "$PY" "$SCRIPT_DIR/run_multi.py" --phase "$PHASE" --exp "$exp" --mode realtime \
      --policy periodic_est --k 1 --skip_oru False --tracker_procs 1 \
      --sysmon 1 --sysmon_interval 0.5 --long_window_s 60
  fi
done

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
      if [[ ! -f "$PHASE_DIR/$exp/metrics.json" ]]; then
        "$PY" "$SCRIPT_DIR/run_multi.py" --phase "$PHASE" --exp "$exp" --mode realtime \
          --streams 5 --offsets 0 0.2 0.4 0.6 0.8 --policy periodic_est --k "$k" \
          --skip_oru False --tracker_procs "$mode" --sysmon 1 --sysmon_interval 0.5 --long_window_s 60
      fi
    done
  done
done

# Independent-content check: pair proc0/proc1 on AICC22-Custom at k=2 and k=3.
for repeat in $(seq 1 "$REPEAT"); do
  if (( repeat % 2 == 1 )); then
    modes=(0 1)
  else
    modes=(1 0)
  fi
  for mode in "${modes[@]}"; do
    exp="AICC22-Custom_RT_B3_k2_fast__proc${mode}__r${repeat}"
    if [[ ! -f "$PHASE_DIR/$exp/metrics.json" ]]; then
      "$PY" "$SCRIPT_DIR/run_multi.py" --phase "$PHASE" --seq AICC22-Custom --exp "$exp" --mode realtime \
        --policy periodic_est --k 2 --skip_oru False --tracker_procs "$mode" \
        --sysmon 1 --sysmon_interval 0.5 --long_window_s 60
    fi
  done
done

"$PY" "$SCRIPT_DIR/run_phase4.py" ab_b3k3 --phase "$PHASE" --seq AICC22-Custom \
  --repeat "$REPEAT" --tracker_procs both --sysmon 1 --sysmon_interval 0.5 --long_window_s 60

# Ten-minute stability A/B at the decision points from the run-1 report.
for k in 2 3; do
  for mode in $LONG_MODES; do
    exp="LONG_B3_k${k}__proc${mode}"
    if [[ ! -f "$PHASE_DIR/$exp/summary.json" ]]; then
      "$PY" "$SCRIPT_DIR/run_multi.py" --phase "$PHASE" --exp "$exp" --mode realtime \
        --policy periodic_est --k "$k" --skip_oru False --tracker_procs "$mode" \
        --sysmon 1 --sysmon_interval 0.5 --long_window_s 60 --duration_s "$LONG_DURATION_S" \
        --skip_eval
    fi
  done
done

# Detection-cache offline equivalence check (proc0 vs proc1, k=2,3,6) if cache exists.
CACHE_NPZ=$(find "$ROOT/outputs" "$EMO_BASE" -maxdepth 4 -name "VNTraffic.npz" 2>/dev/null | head -n 1 || true)
if [[ -n "$CACHE_NPZ" ]]; then
  "$PY" "$SCRIPT_DIR/check_equivalence.py" --mode proc --seq VNTraffic --ks 2 3 6 \
    --phase "${PHASE}_equivalence" || echo "WARNING: proc0/proc1 equivalence check reported differences"
  "$PY" "$SCRIPT_DIR/bench_tracker.py" --ks 2 3 4 5 6 --replay "$CACHE_NPZ" \
    --output "$PHASE_DIR/bench_tracker_ksweep.json"
else
  echo "INFO: VNTraffic.npz cache not found; running synthetic bench_tracker sweep k=2..6"
  "$PY" "$SCRIPT_DIR/bench_tracker.py" --ks 2 3 4 5 6 \
    --output "$PHASE_DIR/bench_tracker_ksweep.json"
fi

if [[ "$RUN_VECTORIZED_KALMAN" == "1" ]]; then
  "$PY" "$SCRIPT_DIR/run_vectorized_kalman.py" --orin --phase "${PHASE}_vec"
fi

"$PY" "$SCRIPT_DIR/summarize_multi.py" --phase "$PHASE"
"$PY" "$SCRIPT_DIR/summarize_sysmon.py" --phase "$PHASE"
"$PY" "$SCRIPT_DIR/summarize_tracker_process.py" --phase "$PHASE"
echo "Finished. Review $PHASE_DIR/tracker_process_ab.md"
