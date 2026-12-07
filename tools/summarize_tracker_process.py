#!/usr/bin/env python3
"""Summarize repeated tracker process A/B runs as mean ± sample std."""
import argparse
import csv
import json
import os
import math
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

METRICS = (
    ("drop%", "drop%"),
    ("throughput_fps", "FPS"),
    ("latency_p95_ms", "p95 ms"),
    ("ms_est", "est ms/frame"),
    ("ms_track", "track ms/frame"),
    ("ms_det", "detect ms/frame"),
    ("HOTA", "HOTA"),
)


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def mean_std(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return "—"
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{mean:.2f} ± {std:.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", default="jetson_trt", help="phase under EMO_OUTPUT_ROOT")
    ap.add_argument("--output", help="output Markdown (default: <phase>/tracker_process_ab.md)")
    ap.add_argument("--output-root", default=None, help="override EMO_OUTPUT_ROOT")
    args = ap.parse_args()
    output_root = Path(args.output_root or os.environ.get("EMO_OUTPUT_ROOT", ROOT / "outputs"))
    phase = output_root / args.phase
    source = phase / "summary.csv"
    if not source.is_file():
        raise SystemExit(f"missing {source}; run tools/summarize_multi.py --phase {args.phase} first")

    with source.open(newline="", encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    grouped = {}
    for row in runs:
        match = re.match(r"^(.*)__proc([01])(?:__r\d+)?$", row.get("exp", ""))
        if not match:
            continue
        config, proc = match.groups()
        grouped.setdefault((config, proc), []).append(row)

    sysmon = {}
    for run_dir in phase.iterdir():
        match = re.match(r"^(.*)__proc([01])(?:__r\d+)?$", run_dir.name)
        file = run_dir / "sysmon.json"
        if not match or not file.is_file():
            continue
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
            runner = data.get("runner_summary", {})
            values = {
                "ipc_ms": number(runner.get("ms_per_processed_frame", {}).get("ipc")),
                "total_pss_mb_max": number(data.get("mem", {}).get("total_pss_mb_max")),
                "max_core_mean_pct": number(data.get("cpu", {}).get("max_core_mean_pct")),
            }
            threads = data.get("cpu", {}).get("threads", [])
            values["main_thread_pct"] = next((number(t.get("cpu_pct_mean")) for t in threads
                                               if t.get("label") == "main" and t.get("tid") == t.get("pid")), None)
            values["other_main_threads_pct"] = sum(number(t.get("cpu_pct_mean")) or 0 for t in threads
                                                    if t.get("label") == "main" and t.get("tid") != t.get("pid"))
            values["tracker_processes_pct"] = sum(number(t.get("cpu_pct_mean")) or 0 for t in threads
                                                  if str(t.get("label", "")).startswith("tracker_"))
            sysmon.setdefault(match.groups(), []).append(values)
        except (OSError, ValueError, TypeError):
            continue

    columns = ["Cấu hình", "tracker_procs", "n"] + [label for _, label in METRICS] + [
        "IPC ms/frame", "PSS tổng (MB)", "CPU core bận nhất (%)",
        "CPU main thread (%)", "CPU thread khác trong main process (%)", "CPU tracker process (%)"
    ]
    lines = [
        f"# A/B tracker process, {args.phase}",
        "",
        "Mỗi hàng gộp các lần lặp của cùng cấu hình. Giá trị là trung bình ± độ lệch chuẩn mẫu giữa các lần chạy; HOTA đầu vào là HOTA trung bình giữa các luồng của từng lần chạy.",
        "",
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
    ]
    for (config, proc), rows in sorted(grouped.items()):
        values = []
        for key, _ in METRICS:
            parsed = []
            for row in rows:
                raw = row.get(key, "")
                if key == "HOTA":
                    raw = raw.split("±", 1)[0]
                parsed.append(number(raw))
            values.append(mean_std(parsed))
        mon_runs = sysmon.get((config, proc), [])
        sys_values = []
        for key in ("ipc_ms", "total_pss_mb_max", "max_core_mean_pct", "main_thread_pct",
                    "other_main_threads_pct", "tracker_processes_pct"):
            sys_values.append(mean_std([run.get(key) for run in mon_runs]))
        cells = [config, proc, str(len(rows)), *values, *sys_values]
        lines.append("| " + " | ".join(cells) + " |")

    content = "\n".join(lines) + "\n"
    destination = Path(args.output) if args.output else phase / "tracker_process_ab.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8", newline="\n")
    print(destination)


if __name__ == "__main__":
    main()
