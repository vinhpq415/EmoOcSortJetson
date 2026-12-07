#!/usr/bin/env bash
# Full Orin evaluation: legacy matrix + tracker-process A/B + sysmon overhead + 30-minute run.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
cd "$REPO_ROOT"

export EMO_OUTPUT_ROOT=${EMO_OUTPUT_ROOT:-$REPO_ROOT/outputs/jetson_full}
export FULL_RUN=1
export SYSMON=1
export REPEAT=${REPEAT:-3}
export TRACKER_PROCS=both
export SYSMON_INTERVAL=${SYSMON_INTERVAL:-0.5}
export LONG_WINDOW_S=${LONG_WINDOW_S:-60}
export OFFLINE_FRAMES=${OFFLINE_FRAMES:-900}
export LONG_DURATION_S=${LONG_DURATION_S:-1800}

exec "$SCRIPT_DIR/jetson_run.sh"
