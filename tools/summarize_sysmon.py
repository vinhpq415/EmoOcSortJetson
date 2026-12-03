"""Aggregate sysmon and runner summaries, repetitions, comparisons, and limits."""
import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from emo_ocsort import paths  # noqa: E402


def _scalar_metrics(summary, sysmon):
    per = {
        "drop_ratio": summary.get("drop_ratio"),
        "latency_ms_mean": summary.get("latency_ms_mean"),
        "latency_ms_p95": summary.get("latency_ms_p95"),
        "latency_ms_p99": summary.get("latency_ms_p99"),
        "latency_ms_max": summary.get("latency_ms_max"),
        "throughput_fps": summary.get("throughput_fps"),
        "ipc_ms": summary.get("ms_per_processed_frame", {}).get("ipc"),
        "det_busy_ratio": summary.get("det_busy_ratio"),
        "max_core_mean_pct": sysmon.get("cpu", {}).get("max_core_mean_pct"),
        "gpu_util_pct_mean": sysmon.get("gpu", {}).get("gpu_util_pct", {}).get("mean"),
        "ram_used_mb_max": sysmon.get("mem", {}).get("ram_used_mb", {}).get("max"),
        "total_pss_mb_max": sysmon.get("mem", {}).get("total_pss_mb_max"),
    }
    for stage, value in summary.get("ms_per_processed_frame", {}).items():
        per[f"ms_per_processed_frame_{stage}"] = value
    for name, rail in sysmon.get("power", {}).items():
        per[f"power_{name}_mean_mw"] = rail.get("mean_mw")
    for name, temp in sysmon.get("thermal", {}).get("max_c", {}).items():
        per[f"temperature_{name}_max_c"] = temp
    windows = sysmon.get("windows") or []
    window_drops = [w["drop_ratio"] for w in windows if w.get("drop_ratio") is not None]
    window_p95 = [w["latency_ms_p95"] for w in windows if w.get("latency_ms_p95") is not None]
    per["long_window_drop_ratio_max"] = max(window_drops) if window_drops else None
    per["long_window_latency_p95_max"] = max(window_p95) if window_p95 else None
    throttle = sysmon.get("thermal", {}).get("throttle_suspected")
    per["throttle_suspected"] = float(bool(throttle)) if throttle is not None else None
    startup = summary.get("startup_metrics") or {}
    per["first_frame_latency_ms_max"] = startup.get("first_frame_latency_ms_max")
    per["startup_dropped_first_5_total"] = startup.get("startup_dropped_first_5_total")
    per["tracker_worker_warmup_s"] = summary.get("tracker_worker_warmup_s")
    per["tracker_process_startup_s"] = summary.get("tracker_process_startup_s")
    return per


def _group_key(exp, cfg):
    name = re.sub(r"__r\d+$", "", exp)
    mode_match = re.search(r"__proc([01])$", name)
    proc = mode_match.group(1) if mode_match else str(int(bool(cfg.get("tracker_procs", False))))
    if mode_match:
        name = name[:mode_match.start()]
    return f"{name}__proc{proc}"


def load_groups(phase_dir):
    grouped = {}
    for exp_dir in sorted(p for p in phase_dir.iterdir() if p.is_dir()):
        s_path, m_path, c_path = exp_dir / "summary.json", exp_dir / "sysmon.json", exp_dir / "config.json"
        if not (s_path.exists() and c_path.exists()):
            continue
        summary, config = (json.loads(p.read_text()) for p in (s_path, c_path))
        monitor = json.loads(m_path.read_text()) if m_path.exists() else {}
        key = _group_key(exp_dir.name, config)
        grouped.setdefault(key, []).append(_scalar_metrics(summary, monitor))
    result = {}
    for key, runs in grouped.items():
        names = sorted({metric for run in runs for metric in run})
        result[key] = {}
        for metric in names:
            vals = [float(run[metric]) for run in runs if run.get(metric) is not None]
            result[key][metric] = {"mean": float(statistics.mean(vals)) if vals else None,
                                   "min": min(vals) if vals else None,
                                   "max": max(vals) if vals else None}
    return result


def _write_reports(phase_dir, groups):
    rows = []
    for name, metrics in groups.items():
        row = {"configuration": name}
        for metric, stats in metrics.items():
            for stat, value in stats.items():
                row[f"{metric}_{stat}"] = value
        rows.append(row)
    cols = sorted({key for row in rows for key in row}, key=lambda x: (x != "configuration", x))
    with open(phase_dir / "sysmon_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md.extend("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |" for row in rows)
    (phase_dir / "sysmon_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def _compare(groups, a, b):
    if a not in groups or b not in groups:
        raise SystemExit(f"comparison needs exact group names; available: {', '.join(groups)}")
    metrics = sorted(set(groups[a]) & set(groups[b]))
    rows = []
    for metric in metrics:
        av, bv = groups[a][metric]["mean"], groups[b][metric]["mean"]
        delta = bv - av if av is not None and bv is not None else None
        pct = delta / abs(av) * 100 if delta is not None and av != 0 else None
        rows.append((metric, av, bv, delta, pct))
    print(f"| metric | {a} mean | {b} mean | delta (B-A) | delta % |\n|---|---:|---:|---:|---:|")
    for row in rows:
        print("| " + " | ".join("" if x is None else str(x) for x in row) + " |")


def _accept(groups, names, path):
    limits = json.loads(Path(path).read_text())
    for name in names or list(groups):
        if name not in groups:
            raise SystemExit(f"unknown configuration {name!r}; available: {', '.join(groups)}")
        print(f"[{name}]")
        for criterion, threshold in limits.items():
            match = re.fullmatch(r"(.+?)_(mean|max|min)_max", criterion)
            if match:
                metric, stat = match.groups()
            else:
                metric, stat = criterion, "mean"
            observed = groups[name].get(metric, {}).get(stat)
            ok = observed is not None and observed <= threshold
            print(f"{criterion}: measured={observed} threshold={threshold} result={'PASS' if ok else 'FAIL'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="phase4")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--accept", help="JSON file of independent upper-bound criteria")
    ap.add_argument("--config", action="append", help="limit acceptance checks to these group names")
    args = ap.parse_args()
    phase_dir = paths.output_root() / args.phase
    if not phase_dir.is_dir():
        raise SystemExit(f"phase directory not found: {phase_dir}")
    groups = load_groups(phase_dir)
    if not groups:
        raise SystemExit(f"no completed sysmon runs under {phase_dir}")
    _write_reports(phase_dir, groups)
    print((phase_dir / "sysmon_summary.md").read_text(), end="")
    if args.compare:
        _compare(groups, *args.compare)
    if args.accept:
        _accept(groups, args.config, args.accept)


if __name__ == "__main__":
    main()
