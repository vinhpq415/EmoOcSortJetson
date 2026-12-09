#!/usr/bin/env bash
# Phase 5 - full measurement sequence on a Jetson Orin AGX (see docs/JETSON.md first).
# Run from the repository folder:  bash tools/jetson_run.sh
# Override any path with an environment variable, e.g.  PT=/data/yolov5x.pt bash tools/jetson_run.sh
set -euo pipefail

BASE=${BASE:-$HOME/emo}
export EMO_DATA_ROOT=${EMO_DATA_ROOT:-$BASE/Vehicle_Tracking_MOT}
export EMO_YOLOV5_DIR=${EMO_YOLOV5_DIR:-$BASE/yolov5}            # ultralytics/yolov5 @ af08ba15
export EMO_TRACKEVAL_DIR=${EMO_TRACKEVAL_DIR:-$PWD/third_party/TrackEval}   # @ 12c8791
export EMO_OUTPUT_ROOT=${EMO_OUTPUT_ROOT:-$PWD/outputs}
PT=${PT:-$BASE/yolov5x.pt}
ENG=${ENG:-$BASE/engines}
PY=${PY:-python3}
SYSMON=${SYSMON:-0}
REPEAT=${REPEAT:-1}
TRACKER_PROCS=${TRACKER_PROCS:-none}  # set to both for alternating process-0/process-1 A/B runs
SYSMON_INTERVAL=${SYSMON_INTERVAL:-0.5}
LONG_WINDOW_S=${LONG_WINDOW_S:-60}
FULL_RUN=${FULL_RUN:-0}
OFFLINE_FRAMES=${OFFLINE_FRAMES:-900}
LONG_DURATION_S=${LONG_DURATION_S:-1800}
mkdir -p "$EMO_OUTPUT_ROOT"

echo "== 0. power mode MAXN + fixed clocks (needs sudo), tegrastats log"
sudo nvpmodel -m 0 || echo "nvpmodel failed (already MAXN?)"
sudo jetson_clocks || echo "jetson_clocks failed"
sudo nvpmodel -q || true
TSLOG="$EMO_OUTPUT_ROOT/tegrastats_$(date +%Y%m%d_%H%M%S).log"
export EMO_TEGRASTATS_LOG="$TSLOG"
tegrastats --interval 500 --logfile "$TSLOG" &
TPID=$!
export EMO_TEGRASTATS_PID="$TPID"
trap 'kill $TPID 2>/dev/null || true' EXIT

echo "== 1. environment check with the PyTorch weights (FP16 is automatic on Orin)"
EMO_WEIGHTS=$PT $PY tools/env_check.py --precision both

echo "== 2. TensorRT FP16 engines, batch 1..5 (built on THIS device; ~minutes each)"
if [ ! -f "$ENG/yolov5x_b5.engine" ]; then
  $PY tools/export_engines.py --weights "$PT" --out "$ENG"
fi

echo "== 3. environment check with TensorRT"
EMO_WEIGHTS=$ENG $PY tools/env_check.py

echo "== 4. single stream, live detector, both videos (accuracy + per-stage timing)"
EMO_WEIGHTS=$ENG $PY tools/run_single.py --phase jetson --exp B1_live_trt
EMO_WEIGHTS=$PT  $PY tools/run_single.py --phase jetson --exp B1_live_pt

echo "== 5. 4 streams: 1-stream reference, k sweep, offline throughput (TensorRT)"
RUN_ARGS=(--repeat "$REPEAT" --sysmon "$SYSMON" --sysmon_interval "$SYSMON_INTERVAL"
          --long_window_s "$LONG_WINDOW_S")
if [ "$TRACKER_PROCS" != "none" ]; then
  RUN_ARGS+=(--tracker_procs "$TRACKER_PROCS")
fi
EMO_WEIGHTS=$ENG $PY tools/run_phase4.py rt1 ksweep off7 --phase jetson_trt "${RUN_ARGS[@]}"
$PY tools/summarize_multi.py --phase jetson_trt

echo "== 6. same with PyTorch FP16 + CUDA graph (comparison)"
EMO_WEIGHTS=$PT $PY tools/run_phase4.py rt1 ksweep --phase jetson_pt "${RUN_ARGS[@]}"
$PY tools/summarize_multi.py --phase jetson_pt

if [ "$FULL_RUN" = "1" ]; then
  echo "== 7. full-run system summaries"
  $PY tools/summarize_sysmon.py --phase jetson_trt
  $PY tools/summarize_sysmon.py --phase jetson_pt
  $PY tools/summarize_sysmon.py --phase jetson_trt \
    --compare RT_B3_k2_fast__proc0 RT_B3_k2_fast__proc1 \
    > "$EMO_OUTPUT_ROOT/jetson_trt/tracker_proc_compare.md"
  $PY tools/summarize_sysmon.py --phase jetson_pt \
    --compare RT_B3_k2_fast__proc0 RT_B3_k2_fast__proc1 \
    > "$EMO_OUTPUT_ROOT/jetson_pt/tracker_proc_compare.md"

  echo "== 8. offline sysmon-overhead A/B (tracker process, alternating 0/1 monitor)"
  for ((r=1; r<=REPEAT; r++)); do
    for mon in 0 1; do
      exp="OFF_B3_k2_tracker1_sysmon${mon}__r${r}"
      EMO_WEIGHTS=$ENG $PY tools/run_multi.py --phase jetson_full_overhead --exp "$exp" \
        --mode offline --max_frames "$OFFLINE_FRAMES" --skip_eval \
        --policy periodic_est --k 2 --skip_oru False --tracker_procs 1 \
        --gpu_preprocess 1 --gpu_postprocess 1 \
        --sysmon "$mon" --sysmon_interval "$SYSMON_INTERVAL" \
        --long_window_s "$LONG_WINDOW_S"
    done
  done
  $PY tools/summarize_sysmon.py --phase jetson_full_overhead \
    --compare OFF_B3_k2_tracker1_sysmon0__proc1 OFF_B3_k2_tracker1_sysmon1__proc1 \
    > "$EMO_OUTPUT_ROOT/jetson_full_overhead/sysmon_compare.md"

  echo "== 9. continuous 30-minute B3 k=2 run with per-minute system windows"
  exp="ORIN_B3_k2_tracker1_${LONG_DURATION_S}s"
  EMO_WEIGHTS=$ENG $PY tools/run_multi.py --phase jetson_full_long --exp "$exp" \
    --mode realtime --policy periodic_est --k 2 --skip_oru False --tracker_procs 1 \
    --gpu_preprocess 1 --gpu_postprocess 1 \
    --sysmon 1 --sysmon_interval "$SYSMON_INTERVAL" --long_window_s "$LONG_WINDOW_S" \
    --duration_s "$LONG_DURATION_S" --skip_eval
  $PY tools/summarize_sysmon.py --phase jetson_full_long
  cat > "$EMO_OUTPUT_ROOT/full_run_summary.md" <<EOF
# Jetson full run

- TensorRT tracker A/B matrix: [jetson_trt/summary.md](jetson_trt/summary.md), [jetson_trt/sysmon_summary.md](jetson_trt/sysmon_summary.md), [direct comparison](jetson_trt/tracker_proc_compare.md)
- PyTorch tracker A/B matrix: [jetson_pt/summary.md](jetson_pt/summary.md), [jetson_pt/sysmon_summary.md](jetson_pt/sysmon_summary.md), [direct comparison](jetson_pt/tracker_proc_compare.md)
- Offline sysmon overhead A/B: [jetson_full_overhead/sysmon_summary.md](jetson_full_overhead/sysmon_summary.md) and [direct comparison](jetson_full_overhead/sysmon_compare.md)
- Continuous ${LONG_DURATION_S}s system run: [jetson_full_long/${exp}/sysmon.json](jetson_full_long/${exp}/sysmon.json)
- tegrastats session log: ${TSLOG}

Repeats: ${REPEAT}; tracker modes in the matrix: ${TRACKER_PROCS}; system sample interval: ${SYSMON_INTERVAL}s; long-window size: ${LONG_WINDOW_S}s.
EOF
fi

if [ "$FULL_RUN" = "1" ]; then
  echo "done: full run summary in $EMO_OUTPUT_ROOT/full_run_summary.md"
else
  echo "done: results in $EMO_OUTPUT_ROOT/{jetson,jetson_trt,jetson_pt}"
fi
