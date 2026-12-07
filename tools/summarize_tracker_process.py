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
    run_meta = {}
    for run_dir in phase.iterdir():
        if not run_dir.is_dir():
            continue
        match = re.match(r"^(.*)__proc([01])(?:__r\d+)?$", run_dir.name)
        if not match:
            continue
        key = match.groups()
        summary_file = run_dir / "summary.json"
        config_file = run_dir / "config.json"
        file = run_dir / "sysmon.json"
        meta_entry = {}
        try:
            if summary_file.is_file():
                sdata = json.loads(summary_file.read_text(encoding="utf-8"))
                startup = sdata.get("startup_metrics") or {}
                meta_entry["first_frame_latency_ms_max"] = number(startup.get("first_frame_latency_ms_max"))
                meta_entry["startup_dropped_first_5_total"] = number(startup.get("startup_dropped_first_5_total"))
                meta_entry["tracker_process_startup_s"] = number(sdata.get("tracker_process_startup_s"))
                meta_entry["tracker_worker_warmup_s"] = number(sdata.get("tracker_worker_warmup_s"))
                meta_entry["drop_ratio"] = number(sdata.get("drop_ratio"))
                meta_entry["latency_ms_p95"] = number(sdata.get("latency_ms_p95"))
            if config_file.is_file():
                cdata = json.loads(config_file.read_text(encoding="utf-8"))
                git_sha = (cdata.get("git_commit") or {}).get("stdout")
                nvp = (cdata.get("nvpmodel_status") or {}).get("stdout")
                jc = (cdata.get("jetson_clocks_status") or {}).get("stdout")
                meta_entry["has_git_sha"] = bool(git_sha)
                meta_entry["has_clock"] = bool(nvp or jc)
        except (OSError, ValueError, TypeError):
            pass
        if file.is_file():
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
                sysmon.setdefault(key, []).append(values)
                windows = data.get("windows") or []
                w_drops = [number(w.get("drop_ratio")) for w in windows if w.get("drop_ratio") is not None]
                w_p95 = [number(w.get("latency_ms_p95")) for w in windows if w.get("latency_ms_p95") is not None]
                meta_entry["long_window_drop_max_pct"] = max(w_drops) * 100.0 if w_drops else None
                meta_entry["long_window_p95_first_ms"] = w_p95[0] if w_p95 else None
                meta_entry["long_window_p95_last_ms"] = w_p95[-1] if w_p95 else None
                meta_entry["throttle_suspected"] = data.get("thermal", {}).get("throttle_suspected")
            except (OSError, ValueError, TypeError):
                pass
        if meta_entry:
            run_meta.setdefault(key, []).append(meta_entry)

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

    if run_meta:
        lines.extend([
            "",
            "## Số đo khởi động và siêu dữ liệu môi trường",
            "",
            "| Cấu hình | tracker_procs | n | Spawn/Ready (s) | Warm-up worker (s) | Trễ frame đầu max (ms) | Rơi trong 5 frame đầu | Git SHA đủ | Clock đủ |",
            "|---|---:|---:|---:|---:|---:|---:|:---:|:---:|",
        ])
        for (config, proc), metas in sorted(run_meta.items()):
            startup_s = mean_std([m.get("tracker_process_startup_s") for m in metas])
            warmup_s = mean_std([m.get("tracker_worker_warmup_s") for m in metas])
            first_lat = mean_std([m.get("first_frame_latency_ms_max") for m in metas])
            drops5 = mean_std([m.get("startup_dropped_first_5_total") for m in metas])
            git_ok = "Có" if all(m.get("has_git_sha") for m in metas) else "Thiếu"
            clk_ok = "Có" if all(m.get("has_clock") for m in metas) else "Thiếu"
            lines.append(
                f"| {config} | {proc} | {len(metas)} | {startup_s} | {warmup_s} | "
                f"{first_lat} | {drops5} | {git_ok} | {clk_ok} |"
            )

        # Kiểm tra tiêu chí chấp nhận Phase 6 cho B3 k=2 + proc1
        lines.extend([
            "",
            "## Tiêu chí chấp nhận Phase 6 (B3 k = 2 + proc1)",
            "",
            "| Hạng mục | Ngưỡng | Kết quả đo | Trạng thái |",
            "|---|---|---|---|",
        ])
        rt4 = grouped.get(("RT_B3_k2_fast", "1"), [])
        if rt4:
            drops = [number(r.get("drop%")) for r in rt4]
            p95s = [number(r.get("latency_p95_ms") or r.get("latency_ms_p95")) for r in rt4]
            hotas = [number(str(r.get("HOTA", "")).split("±", 1)[0]) for r in rt4]
            ok4 = (
                len(rt4) >= 3
                and all(d is not None and d <= 1.0 for d in drops)
                and all(p is not None and p <= 100.0 for p in p95s)
                and all(h is not None and h >= 69.5 for h in hotas)
            )
            lines.append(
                f"| 4 luồng (3/3 lượt) | rơi ≤ 1%, p95 ≤ 100 ms, HOTA ≥ 69.5 | "
                f"n={len(rt4)}, rơi={mean_std(drops)}%, p95={mean_std(p95s)} ms, HOTA={mean_std(hotas)} | "
                f"{'ĐẠT' if ok4 else 'KHÔNG ĐẠT'} |"
            )
        rt5 = grouped.get(("RT5_B3_k2", "1"), [])
        if rt5:
            drops5 = [number(r.get("drop%")) for r in rt5]
            p95s5 = [number(r.get("latency_p95_ms") or r.get("latency_ms_p95")) for r in rt5]
            ok5 = all(d is not None and d <= 2.0 for d in drops5) and all(p is not None and p <= 100.0 for p in p95s5)
            lines.append(
                f"| 5 luồng | rơi ≤ 2%, p95 ≤ 100 ms | "
                f"n={len(rt5)}, rơi={mean_std(drops5)}%, p95={mean_std(p95s5)} ms | "
                f"{'ĐẠT' if ok5 else 'KHÔNG ĐẠT'} |"
            )
        long_meta = run_meta.get(("LONG_B3_k2", "1"), [])
        if long_meta:
            m = long_meta[-1]
            w_drop_max = m.get("long_window_drop_max_pct")
            throttle = m.get("throttle_suspected")
            p95_a, p95_b = m.get("long_window_p95_first_ms"), m.get("long_window_p95_last_ms")
            ok_long = (
                w_drop_max is not None and w_drop_max <= 1.0
                and throttle is False
            )
            p95_txt = f"{p95_a:.1f}→{p95_b:.1f} ms" if p95_a is not None and p95_b is not None else "—"
            w_txt = f"{w_drop_max:.2f}%" if w_drop_max is not None else "—"
            lines.append(
                f"| 10 phút liên tục | cửa sổ 60s rơi ≤ 1%, không throttle, p95 ổn định | "
                f"max drop cửa sổ={w_txt}, throttle={throttle}, p95 đầu→cuối={p95_txt} | "
                f"{'ĐẠT' if ok_long else 'KHÔNG ĐẠT'} |"
            )

    content = "\n".join(lines) + "\n"
    destination = Path(args.output) if args.output else phase / "tracker_process_ab.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8", newline="\n")
    print(destination)


if __name__ == "__main__":
    main()
