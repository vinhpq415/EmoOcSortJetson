#!/usr/bin/env bash
# Phase 8 final acceptance smoke test on Jetson Orin AGX (~3-5 min).
# Verifies unit tests, Kalman equivalence, and 4-/5-stream production defaults
# (384x640, periodic_est k=2, tracker_procs=1, skip_oru=False, GPU pre/post, worker warmup).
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
PHASE=${PHASE:-final_smoke_$(date +%Y%m%d_%H%M%S)}
SKIP_CLOCKS=${SKIP_CLOCKS:-0}
PHASE_DIR="$EMO_OUTPUT_ROOT/$PHASE"
mkdir -p "$PHASE_DIR"

if [[ "$SKIP_CLOCKS" != "1" ]]; then
  echo "=== [1/5] MAXN + jetson_clocks ==="
  sudo nvpmodel -m 0
  sudo jetson_clocks
  CLOCK_FILE="$PHASE_DIR/jetson_clocks_status.txt"
  sudo jetson_clocks --show >"$CLOCK_FILE" 2>&1 || true
  export EMO_JETSON_CLOCKS_STATUS_FILE="$CLOCK_FILE"
fi

{
  echo "timestamp=$(date -Is)"
  echo "git_sha=$(git rev-parse HEAD)"
  echo "git_branch=$(git rev-parse --abbrev-ref HEAD)"
  echo "git_dirty=$(git status --porcelain | wc -l)"
  nvpmodel -q 2>&1 || true
} >"$PHASE_DIR/env_info.txt"

echo "=== [2/5] Unit tests & Kalman equivalence ==="
if "$PY" -m pytest --version >/dev/null 2>&1; then
  "$PY" -m pytest -q tests
else
  "$PY" -m unittest discover -s tests -v
fi
"$PY" tools/check_equivalence.py --mode kalman

echo "=== [3/5] 4-stream VNTraffic with production defaults (RT4_VNTraffic_B3_k2) ==="
"$PY" tools/run_multi.py --phase "$PHASE" --exp RT4_VNTraffic_B3_k2 --seq VNTraffic --sysmon 1

echo "=== [4/5] 5-stream VNTraffic with production defaults (RT5_VNTraffic_B3_k2) ==="
"$PY" tools/run_multi.py --phase "$PHASE" --exp RT5_VNTraffic_B3_k2 --seq VNTraffic \
  --streams 5 --offsets 0 0.2 0.4 0.6 0.8 --sysmon 1

echo "=== [5/5] Summarize & Verification Gate ==="
"$PY" tools/summarize_multi.py --phase "$PHASE"
"$PY" tools/summarize_sysmon.py --phase "$PHASE"

"$PY" - "$PHASE_DIR" <<'PY'
import json
import sys
from pathlib import Path

phase_dir = Path(sys.argv[1])
failures = []
rows = []

checks = [
    ("RT4_VNTraffic_B3_k2", 0.0, 40.0, 70.0),
    ("RT5_VNTraffic_B3_k2", 2.0, 100.0, 69.5),
]

for exp, max_drop_pct, max_p95_ms, min_hota in checks:
    exp_dir = phase_dir / exp
    cfg = json.loads((exp_dir / "config.json").read_text(encoding="utf-8"))
    summ = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))
    met = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8"))["mean_std"]
    startup = summ.get("startup_metrics") or {}
    hota = met["HOTA"]["mean"]
    drop_pct = 100.0 * summ["drop_ratio"]
    p95_ms = summ["latency_ms_p95"]
    first_lat = startup.get("first_frame_latency_ms_max")
    startup_drops = startup.get("startup_dropped_first_5_total")
    orphans = summ.get("orphan_tracker_processes_after_close", 0)

    # Verify production defaults applied without explicit CLI overrides
    if (cfg.get("policy") or {}).get("name") != "periodic_est" or (cfg.get("policy") or {}).get("k") != 2:
        failures.append(f"{exp}: expected policy periodic_est k=2, got {cfg.get('policy')}")
    if not cfg.get("tracker_procs") or (cfg.get("tracker") or {}).get("skip_oru") is not False:
        failures.append(f"{exp}: expected tracker_procs=True and skip_oru=False")
    if not cfg.get("gpu_preprocess") or not cfg.get("gpu_postprocess") or cfg.get("input_hw") != [384, 640]:
        failures.append(f"{exp}: expected gpu_pre/post=True and input_hw=[384, 640]")

    if startup_drops != 0:
        failures.append(f"{exp}: startup_dropped_first_5_total={startup_drops} (expected 0)")
    if first_lat is None or first_lat >= 45.0:
        failures.append(f"{exp}: first_frame_latency_ms_max={first_lat} (expected < 45.0 ms)")
    if drop_pct > max_drop_pct:
        failures.append(f"{exp}: drop%={drop_pct:.2f}% > {max_drop_pct:.2f}%")
    if p95_ms is None or p95_ms >= max_p95_ms:
        failures.append(f"{exp}: p95={p95_ms} ms >= {max_p95_ms} ms")
    if hota < min_hota:
        failures.append(f"{exp}: HOTA={hota:.2f} < {min_hota:.2f}")
    if orphans != 0:
        failures.append(f"{exp}: orphan_tracker_processes_after_close={orphans}")

    rows.append(
        f"| {exp} | {startup_drops} | {first_lat} | {drop_pct:.2f}% | "
        f"{summ['throughput_fps']} | {p95_ms} | {hota:.2f} | {orphans} |"
    )

report = "\n".join([
    "# Final Smoke Verification Report",
    "",
    "| Exp | Startup drops (first 5) | First-frame lat max (ms) | Drop% | FPS | p95 (ms) | HOTA | Orphans |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
    *rows,
    "",
])
(phase_dir / "final_smoke_report.md").write_text(report, encoding="utf-8", newline="\n")
print(report)
if failures:
    print("FAILURES:\n- " + "\n- ".join(failures), file=sys.stderr)
    raise SystemExit(1)
print("FINAL SMOKE PASSED")
PY
