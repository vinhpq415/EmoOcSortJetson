"""Out-of-process Jetson and /proc sampling for individual experiments.

The capture command intentionally runs as a separate interpreter process so the
sampler cannot contend for the runner's Python GIL.
"""
import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

_stop = False


def _mean(values):
    return statistics.mean(values) if values else None


def _percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))


def _stop_capture(_signum, _frame):
    global _stop
    _stop = True


def parse_tegrastats_line(line):
    """Parse common Jetson tegrastats variants; absent values are None."""
    result = {"ram_used_mb": None, "ram_total_mb": None, "swap_used_mb": None,
              "cpu_cores": [], "gpu_util_pct": None, "gpu_freq_mhz": None,
              "temperatures_c": {}, "power_mw": {}, "timestamp": None}
    stamp = re.match(r"^\s*(\d{2}-\d{2}-\d{4}\s+\d{2}:\d{2}:\d{2})", line)
    if stamp:
        result["timestamp"] = stamp.group(1)
    ram = re.search(r"\bRAM\s+(\d+)\s*/\s*(\d+)\s*MB", line, re.I)
    if ram:
        result["ram_used_mb"], result["ram_total_mb"] = map(int, ram.groups())
    swap = re.search(r"\bSWAP\s+(\d+)\s*/\s*(\d+)\s*MB", line, re.I)
    if swap:
        result["swap_used_mb"] = int(swap.group(1))
    cpu = re.search(r"\bCPU\s*\[([^\]]*)\]", line, re.I)
    if cpu:
        for item in cpu.group(1).split(","):
            item = item.strip()
            if not item or re.search(r"\boff\b", item, re.I):
                result["cpu_cores"].append({"util_pct": None, "freq_mhz": None})
                continue
            match = re.search(r"(\d+(?:\.\d+)?)\s*%\s*@\s*(\d+(?:\.\d+)?)", item)
            if match:
                util, freq = match.groups()
                result["cpu_cores"].append({"util_pct": float(util), "freq_mhz": float(freq)})
            else:
                result["cpu_cores"].append({"util_pct": None, "freq_mhz": None})
    gpu = re.search(r"\bGR3D_FREQ\s+(\d+(?:\.\d+)?)\s*%(?:\s*@\s*(\d+(?:\.\d+)?))?", line, re.I)
    if gpu:
        result["gpu_util_pct"] = float(gpu.group(1))
        if gpu.group(2):
            result["gpu_freq_mhz"] = float(gpu.group(2))
    # Temperature names are emitted as NAME@<number>C. Accept new sensor names.
    for name, value in re.findall(r"\b([A-Za-z][A-Za-z0-9_]*)@(-?\d+(?:\.\d+)?)\s*C", line):
        result["temperatures_c"][name.lower()] = float(value)
    # Preserve arbitrary rail names and tolerate rails with only one value.
    for name, instant, average in re.findall(
            r"\b([A-Za-z][A-Za-z0-9_]*)\s+(-?\d+(?:\.\d+)?)mW(?:\s*/\s*(-?\d+(?:\.\d+)?)mW)?", line):
        result["power_mw"][name] = {"instant_mw": float(instant),
                                     "avg_mw": float(average) if average else None}
    return result


def _proc_stat():
    out = {}
    for line in Path('/proc/stat').read_text().splitlines():
        m = re.match(r"^(cpu\d+)\s+(.*)$", line)
        if m:
            vals = [int(x) for x in m.group(2).split()]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            out[m.group(1)] = (sum(vals), idle)
    return out


def _process_table():
    table = {}
    ticks = os.sysconf('SC_CLK_TCK')
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            pid = int(entry.name)
            stat = (entry / 'stat').read_text()
            close = stat.rfind(')')
            fields = stat[close + 2:].split()
            ppid, utime, stime = int(fields[1]), int(fields[11]), int(fields[12])
            status = (entry / 'status').read_text()
            rss_kb = int(re.search(r"^VmRSS:\s+(\d+)", status, re.M).group(1))
            pss_kb = None
            try:
                smaps = (entry / 'smaps_rollup').read_text()
                pss = re.search(r"^Pss:\s+(\d+)", smaps, re.M)
                pss_kb = int(pss.group(1)) if pss else None
            except (OSError, PermissionError):
                pass
            comm = (entry / 'comm').read_text().strip()
            cmdline = (entry / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace').strip()
            table[pid] = {"pid": pid, "ppid": ppid, "rss_mb": rss_kb / 1024,
                          "pss_mb": pss_kb / 1024 if pss_kb is not None else None,
                          "cpu_ticks": utime + stime, "cpu_seconds": (utime + stime) / ticks,
                          "comm": comm, "cmdline": cmdline}
        except (OSError, ValueError, AttributeError, IndexError, PermissionError):
            continue
    return table


def _thread_table(processes, previous, previous_wall, wall):
    """Sample Linux thread CPU time so main and detector thread load are distinct."""
    ticks = os.sysconf('SC_CLK_TCK')
    result = []
    for process in processes:
        task_root = Path('/proc') / str(process['pid']) / 'task'
        try:
            tasks = list(task_root.iterdir())
        except OSError:
            continue
        for task in tasks:
            try:
                stat = (task / 'stat').read_text()
                fields = stat[stat.rfind(')') + 2:].split()
                seconds = (int(fields[11]) + int(fields[12])) / ticks
                tid = int(task.name)
                key = (process['pid'], tid)
                prior = previous.get(key)
                pct = ((seconds - prior) / max(wall - previous_wall, 1e-6) * 100
                       if prior is not None and previous_wall is not None else None)
                result.append({'pid': process['pid'], 'tid': tid, 'label': process['label'],
                               'name': (task / 'comm').read_text().strip(),
                               'cpu_seconds': seconds,
                               'cpu_pct': max(0, pct) if pct is not None else None})
            except (OSError, ValueError, IndexError, PermissionError):
                continue
    return result


def _descendants(table, root_pid):
    pids = {root_pid}
    changed = True
    while changed:
        changed = False
        for pid, item in table.items():
            if item['ppid'] in pids and pid not in pids:
                pids.add(pid)
                changed = True
    return [table[p] for p in sorted(pids) if p in table]


def _label_processes(items, main_pid, tracker_pids=()):
    result = []
    tracker_i = 0
    for p in items:
        item = dict(p)
        if p['pid'] == main_pid:
            label = 'main'
        elif p['pid'] in tracker_pids:
            label = f'tracker_{list(sorted(tracker_pids)).index(p["pid"])}'
        elif 'tegrastats' in (p['comm'] + ' ' + p['cmdline']).lower():
            label = 'tegrastats'
        elif p['comm'].startswith('ocsort-tracker') or 'tracker' in p['comm'].lower():
            label, tracker_i = f'tracker_{tracker_i}', tracker_i + 1
        elif 'sysmon' in p['cmdline']:
            label = 'sysmon'
        else:
            label = f'child_{p["pid"]}'
        item['label'] = label
        result.append(item)
    return result


def _read_csv(path):
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            try:
                rows.append({"wall_time": float(row['wall_time']), "source": row['source'],
                             "tegra": json.loads(row['tegra_json']) if row['tegra_json'] else None,
                             "cpu_cores": json.loads(row['cpu_cores_json']) if row['cpu_cores_json'] else None,
                             "processes": json.loads(row['processes_json']) if row['processes_json'] else None,
                             "threads": json.loads(row['threads_json']) if row.get('threads_json') else None,
                             "raw": row['raw']})
            except (ValueError, KeyError, json.JSONDecodeError):
                continue
    return rows


def _stats(values):
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"mean": None, "p50": None, "p95": None, "max": None}
    return {"mean": float(_mean(vals)), "p50": _percentile(vals, 50),
            "p95": _percentile(vals, 95), "max": max(vals)}


def _epoch_from_log(stamp):
    # tegrastats timestamps have no zone; interpret them in the host's local timezone.
    return dt.datetime.strptime(stamp, '%m-%d-%Y %H:%M:%S').timestamp()


def _valid_tegrastats(parsed):
    return any((parsed.get('ram_used_mb') is not None, parsed.get('cpu_cores'),
                parsed.get('gpu_util_pct') is not None, parsed.get('temperatures_c'), parsed.get('power_mw')))


def _merge_log(out, log_path, start, end):
    if not log_path:
        return 0
    bad = 0
    with open(log_path, encoding='utf-8', errors='replace') as f:
        for line in f:
            parsed = parse_tegrastats_line(line)
            if not _valid_tegrastats(parsed):
                bad += 1
                continue
            try:
                ts = _epoch_from_log(parsed['timestamp'])
            except (TypeError, ValueError):
                bad += 1
                continue
            # Log time is second-resolution; the real sample may fall anywhere in [ts, ts+1s).
            if ts <= end and ts + 1 >= start:
                estimated_wall = min(end, max(start, ts + 0.5))
                out.append({"wall_time": estimated_wall, "source": "log", "tegra": parsed,
                            "cpu_cores": None, "processes": None, "raw": line.rstrip()})
    return bad


def _window_summary(rows, start, end, interval, temp_threshold, process_cpu):
    rows = sorted((r for r in rows if start <= r['wall_time'] <= end), key=lambda r: r['wall_time'])
    gaps = []
    source_times = {source: [r['wall_time'] for r in rows if r['source'] == source]
                    for source in {r['source'] for r in rows}}
    for source, times in source_times.items():
        for a, b in zip(times, times[1:]):
            if b - a > interval * 1.5:
                gaps.append({"source": source, "start": a, "end": b, "duration_s": b - a})
    primary_source = 'proc' if 'proc' in source_times else ('live' if 'live' in source_times else
                                                             ('log' if 'log' in source_times else None))
    primary_times = source_times.get(primary_source, []) if primary_source else []
    tegra = [r['tegra'] for r in rows if r['tegra']]
    proc_rows = [r for r in rows if r.get('cpu_cores')]
    proc_names = sorted({name for r in proc_rows for name in (r['cpu_cores'] or {})},
                        key=lambda name: int(name[3:]) if name.startswith('cpu') and name[3:].isdigit() else 999)
    core_n = max((len(t.get('cpu_cores') or []) for t in tegra), default=0)
    if proc_names:
        core_values = [[(r['cpu_cores'] or {}).get(name) for r in proc_rows] for name in proc_names]
    else:
        core_values = [[(t.get('cpu_cores') or [{}] * core_n)[i].get('util_pct')
                        if i < len(t.get('cpu_cores') or []) else None for t in tegra] for i in range(core_n)]
    core_means = [float(_mean([v for v in col if v is not None])) if any(v is not None for v in col) else None
                  for col in core_values]
    core_means_nonnull = [x for x in core_means if x is not None]
    peaks = [max([v for v in vals if v is not None], default=None) for vals in zip(*core_values)] if core_values else []
    peak_nonnull = [x for x in peaks if x is not None]
    freqs = [[(t.get('cpu_cores') or [{}] * core_n)[i].get('freq_mhz')
              if i < len(t.get('cpu_cores') or []) else None for t in tegra] for i in range(core_n)]
    max_freq = max((v for col in freqs for v in col if v is not None), default=None)
    temps, rails = {}, {}
    for t in tegra:
        for name, val in (t.get('temperatures_c') or {}).items():
            temps.setdefault(name, []).append(val)
        for name, values in (t.get('power_mw') or {}).items():
            rails.setdefault(name, []).append(values)
    cpu_load = [v for col in core_values for v in col if v is not None]
    gpu_vals = [t.get('gpu_util_pct') for t in tegra]
    gpu_freqs = [t.get('gpu_freq_mhz') for t in tegra]
    process_by_pid = {}
    for r in rows:
        for p in r.get('processes') or []:
            process_by_pid.setdefault(p['pid'], []).append((r['wall_time'], p))
    process_summary = []
    for pid, samples in process_by_pid.items():
        latest = samples[-1][1]
        cpu_pcts = []
        for (ta, pa), (tb, pb) in zip(samples, samples[1:]):
            if tb > ta:
                cpu_pcts.append(max(0, pb['cpu_seconds'] - pa['cpu_seconds']) / (tb - ta) * 100)
        process_summary.append({"label": latest['label'], "pid": pid,
                                "rss_mb_max": max((x[1]['rss_mb'] for x in samples), default=None),
                                "pss_mb_max": max((x[1]['pss_mb'] for x in samples if x[1]['pss_mb'] is not None), default=None),
                "cpu_pct_mean": float(_mean(cpu_pcts)) if cpu_pcts else None,
                                "cpu_pct_reason": None if cpu_pcts else "fewer than two process samples in window",
                                "pss_reason": None if any(x[1]['pss_mb'] is not None for x in samples) else
                                             "smaps_rollup unavailable or permission denied",
                                "cpu_seconds": max(0, latest['cpu_seconds'] - samples[0][1]['cpu_seconds'])})
    for p in process_summary:
        if p['label'] in ('sysmon', 'tegrastats'):
            process_cpu[p['label']] = {"cpu_seconds": p['cpu_seconds'],
                                       "cpu_pct_mean": p['cpu_pct_mean']}
    thread_samples = {}
    for r in rows:
        for thread in r.get('threads') or []:
            key = (thread['label'], thread['pid'], thread['tid'], thread['name'])
            thread_samples.setdefault(key, []).append(thread.get('cpu_pct'))
    thread_summary = [
        {'label': label, 'pid': pid, 'tid': tid, 'name': name,
         'cpu_pct_mean': float(_mean([v for v in values if v is not None]))
         if any(v is not None for v in values) else None}
        for (label, pid, tid, name), values in sorted(thread_samples.items())
    ]
    windows = []
    return {
        "window": {"t_start": start, "t_end": end, "duration_s": max(0, end - start),
                   "samples": len(primary_times), "sample_source": primary_source,
                   "sample_gap_max_s": max((item['duration_s'] for item in gaps), default=None),
                   "sample_gap_reason": None if any(len(v) > 1 for v in source_times.values()) else
                                        "fewer than two samples in every source",
                   "gaps": gaps},
        "cpu": {"total_load_pct": _stats([float(_mean([v for v in vals if v is not None]))
                                             for vals in zip(*core_values) if any(v is not None for v in vals)])
                if core_values else _stats(cpu_load), "core_mean_pct": core_means,
                "max_core_mean_pct": max(core_means_nonnull, default=None),
                "cores_over_50_mean": sum(x > 50 for x in core_means_nonnull) if core_means_nonnull else None,
                "hottest_core_util_pct_p50": _stats(peak_nonnull)['p50'],
                "threads": thread_summary,
                "core_freq_mhz_min": min((v for col in freqs for v in col if v is not None), default=None),
                "core_freq_below_max_ratio": (sum(v < max_freq for col in freqs for v in col if v is not None) /
                                               sum(v is not None for col in freqs for v in col))
                if max_freq is not None and any(v is not None for col in freqs for v in col) else None},
        "gpu": {"gpu_util_pct": _stats(gpu_vals), "gpu_freq_mhz": _stats(gpu_freqs)},
        "mem": {"ram_used_mb": _stats([t.get('ram_used_mb') for t in tegra]),
                "swap_used_mb_max": max((t.get('swap_used_mb') for t in tegra if t.get('swap_used_mb') is not None), default=None),
                "processes": process_summary,
                "total_pss_mb_max": max((sum(p['pss_mb'] or 0 for p in (r.get('processes') or []))
                                          for r in rows if r.get('processes')), default=None)},
        "power": {name: {"mean_mw": _stats([v.get('instant_mw') for v in values])['mean'],
                         "p95_mw": _stats([v.get('instant_mw') for v in values])['p95'],
                         "max_mw": _stats([v.get('instant_mw') for v in values])['max']}
                  for name, values in rails.items()},
        "thermal": {"max_c": {name: max(vals) for name, vals in temps.items()},
                    "throttle_suspected": False,
                    "throttle_evidence": {"reason": "locked clock baseline was not supplied to capture"},
                    "warning_threshold_c": temp_threshold},
        "monitor_overhead": {"processes": process_cpu,
                             "unavailable": {name: "process was not present in the captured PID tree"
                                             for name in ('sysmon', 'tegrastats') if name not in process_cpu}},
        "windows": windows,
    }


def _long_windows(rows, start, end, size, runner_summary=None):
    events = (runner_summary or {}).get('frame_events', [])
    result = []
    index = 0
    while start + index * size < end:
        a, b = start + index * size, min(start + (index + 1) * size, end)
        subset = [r for r in rows if a <= r['wall_time'] < b and r['tegra']]
        tegras = [r['tegra'] for r in subset]
        temps, rails, freqs = {}, {}, []
        for t in tegras:
            for k, v in t['temperatures_c'].items(): temps.setdefault(k, []).append(v)
            for k, v in t['power_mw'].items(): rails.setdefault(k, []).append(v.get('instant_mw'))
            freqs.extend(c.get('freq_mhz') for c in t['cpu_cores'] if c.get('freq_mhz') is not None)
        relative_a, relative_b = a - start, b - start
        frame_events = [e for e in events if e.get('arrival_s') is not None and
                        relative_a <= e['arrival_s'] < relative_b]
        processed = [e for e in frame_events if e.get('type') == 'processed' and e.get('latency_ms') is not None]
        result.append({"t_start": a, "t_end": b, "samples": len(subset),
                       "temperature_max_c": {k: max(v) for k, v in temps.items()},
                       "power_mean_mw": {k: float(_mean(v)) for k, v in rails.items() if v},
                       "cpu_freq_min_mhz": min(freqs, default=None),
                       "ram_used_mb_mean": float(_mean([t['ram_used_mb'] for t in tegras if t['ram_used_mb'] is not None]))
                       if any(t['ram_used_mb'] is not None for t in tegras) else None,
                       "drop_ratio": (sum(e.get('type') == 'dropped' for e in frame_events) / len(frame_events))
                       if frame_events else None,
                       "latency_ms_p95": _percentile([e['latency_ms'] for e in processed], 95) if processed else None,
                       "drop_ratio_reason": None if frame_events else "no timestamped frame events fell in this window",
                       "latency_reason": None if processed else "no completed-frame latency samples fell in this window",
                       "system_window_reason": None if tegras else "no tegrastats samples fell in this window",
                       "cpu_freq_reason": None if freqs else "no CPU frequency samples fell in this window"})
        index += 1
    return result


def summarize_capture(out_dir, t_start, t_end, interval=0.5, long_window_s=60, temp_threshold_c=80,
                      log_path=None, runner_summary=None, config=None, frame_events=None):
    out_dir = Path(out_dir)
    rows = _read_csv(out_dir / 'sysmon.csv')
    bad_lines = 0
    log_read_error = None
    if log_path and not any(r.get('tegra') and r['source'] == 'log' for r in rows):
        try:
            bad_lines = _merge_log(rows, log_path, t_start, t_end)
            _write_normalized_csv(out_dir / 'sysmon.csv', rows)
        except OSError as exc:
            log_read_error = f"tegrastats log could not be read: {exc}"
    runner_metrics = {key: value for key, value in (runner_summary or {}).items() if key != 'frame_events'}
    meta = {"runner_summary": runner_metrics, "config": config or {}}
    stats = _window_summary(rows, t_start, t_end, interval, temp_threshold_c, {})
    stats['window']['long_window_s'] = long_window_s
    summary_for_windows = dict(runner_summary or {})
    if frame_events is not None:
        summary_for_windows['frame_events'] = frame_events
    stats['windows'] = _long_windows(rows, t_start, t_end, long_window_s, summary_for_windows)
    cpu_freqs = [c.get('freq_mhz') for t in (r['tegra'] for r in rows if r['tegra'])
                 for c in t.get('cpu_cores', []) if c.get('freq_mhz') is not None]
    locked_proxy = max(cpu_freqs, default=None)
    throttled_freqs = [f for f in cpu_freqs if locked_proxy is not None and f < locked_proxy]
    temp_max = stats['thermal']['max_c']
    stats['thermal']['throttle_suspected'] = bool(throttled_freqs) and any(
        v >= temp_threshold_c for v in temp_max.values())
    stats['thermal']['throttle_evidence'] = {
        "cpu_peak_observed_mhz": locked_proxy,
        "cpu_samples_below_peak": len(throttled_freqs),
        "gpu_samples_below_peak": None,
        "temperature_warning_exceeded": any(v >= temp_threshold_c for v in temp_max.values()),
        "note": "below-peak frequency plus an exceeded temperature warning is a suspicion only; locked-clock and hardware throttle status are unavailable"
    }
    stats['unavailable'] = {
        "pss": ("no process /proc samples were included in this log-only capture" if not stats['mem']['processes'] else
                ("smaps_rollup unavailable or permission denied for affected processes" if any(
                    p['pss_mb_max'] is None for p in stats['mem']['processes']) else None)),
        "frame_window_metrics": None if summary_for_windows.get('frame_events') else
                                "runner summary has no timestamped frame events",
        "throttle_reference": "locked CPU/GPU clocks were not supplied; frequency reduction cannot be attributed to throttling",
        "log_timezone": "tegrastats log timestamps have no timezone and are interpreted using host local timezone" if log_path else None,
        "gpu_frequency": "this tegrastats format did not expose GR3D_FREQ clock data" if
                         stats['gpu']['gpu_freq_mhz']['max'] is None else None,
        "gpu_utilization": "no tegrastats GPU utilization samples were available" if
                           stats['gpu']['gpu_util_pct']['max'] is None else None,
        "power": "no power rail readings were parsed from tegrastats" if not stats['power'] else None,
        "temperature": "no temperature readings were parsed from tegrastats" if not stats['thermal']['max_c'] else None,
        "cpu_frequency": "no CPU frequencies were parsed from tegrastats" if
                         stats['cpu']['core_freq_mhz_min'] is None else None,
        "cpu_utilization": "no CPU utilization samples were available from /proc or tegrastats" if
                           stats['cpu']['total_load_pct']['mean'] is None else None,
        "ram_swap": "no RAM/SWAP samples were parsed from tegrastats" if
                    stats['mem']['ram_used_mb']['max'] is None else None,
        "process_metrics": "no process samples were captured from /proc" if
                           not stats['mem']['processes'] else None,
        "system_samples": "no samples fell inside the experiment window" if
                          stats['window']['samples'] == 0 else None,
        "log_source": log_read_error,
    }
    status_path = out_dir / 'sysmon_capture_status.json'
    if status_path.exists():
        status = json.loads(status_path.read_text())
        meta['capture'] = status
        bad_lines = max(bad_lines, status.get('bad_tegrastats_lines', 0))
        if status.get('source_unavailable_reason') and stats['gpu']['gpu_util_pct']['max'] is None:
            stats['unavailable']['tegrastats_source'] = status['source_unavailable_reason']
    elif stats['gpu']['gpu_util_pct']['max'] is None:
        stats['unavailable']['tegrastats_source'] = "no tegrastats capture status was recorded"
    stats['bad_tegrastats_lines'] = bad_lines
    (out_dir / 'sysmon.json').write_text(json.dumps({**stats, **meta}, indent=2), encoding='utf-8')
    return stats


def _write_row(writer, wall, source, tegra=None, cores=None, processes=None, raw='', threads=None):
    writer.writerow({"wall_time": wall, "source": source,
                     "tegra_json": json.dumps(tegra, separators=(',', ':')) if tegra is not None else '',
                     "cpu_cores_json": json.dumps(cores, separators=(',', ':')) if cores is not None else '',
                     "processes_json": json.dumps(processes, separators=(',', ':')) if processes is not None else '',
                     "threads_json": json.dumps(threads, separators=(',', ':')) if threads is not None else '',
                     "raw": raw.rstrip()})


def _write_normalized_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['wall_time', 'source', 'tegra_json', 'cpu_cores_json',
                                               'processes_json', 'threads_json', 'raw'])
        writer.writeheader()
        for row in sorted(rows, key=lambda item: item['wall_time']):
            _write_row(writer, row['wall_time'], row['source'], row.get('tegra'), row.get('cpu_cores'),
                       row.get('processes'), row.get('raw', ''), row.get('threads'))


def capture(args):
    global _stop
    signal.signal(signal.SIGTERM, _stop_capture)
    signal.signal(signal.SIGINT, _stop_capture)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / 'sysmon.csv'
    capture_start = time.time()
    tegra_proc = None
    if args.source == 'live':
        try:
            tegra_proc = subprocess.Popen(['tegrastats', '--interval', str(max(1, int(args.interval * 1000)))],
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
            source_error = None
        except OSError as exc:
            source_error = f"tegrastats could not start: {exc}"
    else:
        source_error = (None if args.log and Path(args.log).is_file() else
                        ("log source selected without --log path" if not args.log else
                         f"tegrastats log is not readable: {args.log}"))
    prev_cpu, prev_procs, prev_threads, prev_thread_wall = None, {}, {}, None
    bad_lines = 0
    last_tick = time.monotonic()
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['wall_time', 'source', 'tegra_json', 'cpu_cores_json',
                                               'processes_json', 'threads_json', 'raw'])
        writer.writeheader()
        ready = out / 'sysmon.ready'
        ready.write_text(str(os.getpid()), encoding='ascii')
        while not _stop:
            wall = time.time()
            cpu_now, table = _proc_stat(), _process_table()
            process_items = _descendants(table, args.pid)
            if args.tegrastats_pid and args.tegrastats_pid in table and all(
                    p['pid'] != args.tegrastats_pid for p in process_items):
                process_items.append(table[args.tegrastats_pid])
            desc = _label_processes(process_items, args.pid, args.tracker_pids)
            thread_rows = _thread_table(desc, prev_threads, prev_thread_wall, wall)
            core_load = {}
            if prev_cpu:
                for name, (total, idle) in cpu_now.items():
                    if name in prev_cpu:
                        dticks, didle = total-prev_cpu[name][0], idle-prev_cpu[name][1]
                        core_load[name] = 100 * max(0, dticks-didle) / dticks if dticks > 0 else None
            proc_rows = []
            for p in desc:
                prior = prev_procs.get(p['pid'])
                pct = ((p['cpu_seconds'] - prior[0]) / max(wall - prior[1], 1e-6) * 100) if prior else None
                proc_rows.append({**p, 'cpu_pct': max(0, pct) if pct is not None else None})
            tegra, raw = None, ''
            if tegra_proc:
                raw = tegra_proc.stdout.readline()
                if raw:
                    tegra = parse_tegrastats_line(raw)
                    if not _valid_tegrastats(tegra):
                        bad_lines += 1
                        tegra = None
                elif tegra_proc.poll() is not None:
                    raise RuntimeError(f"tegrastats exited ({tegra_proc.returncode}): {tegra_proc.stderr.read()}")
            _write_row(writer, wall, 'live' if tegra_proc else 'proc', tegra, core_load or None,
                       proc_rows, raw, thread_rows)
            f.flush()
            prev_cpu = cpu_now
            prev_procs = {p['pid']: (p['cpu_seconds'], wall) for p in desc}
            prev_threads = {(t['pid'], t['tid']): t['cpu_seconds'] for t in thread_rows}
            prev_thread_wall = wall
            wait = args.interval - (time.monotonic() - last_tick)
            if wait > 0 and not tegra_proc:
                time.sleep(wait)
            last_tick = time.monotonic()
    if tegra_proc:
        tegra_proc.terminate()
        try: tegra_proc.wait(timeout=2)
        except subprocess.TimeoutExpired: tegra_proc.kill()
    ready.unlink(missing_ok=True)
    capture_end = time.time()
    rows = _read_csv(csv_path)
    if args.source == 'log' and args.log and not source_error:
        try:
            bad_lines += _merge_log(rows, args.log, capture_start, capture_end)
            _write_normalized_csv(csv_path, rows)
        except OSError as exc:
            source_error = f"tegrastats log could not be read: {exc}"
    (out / 'sysmon_capture_status.json').write_text(json.dumps({
        "source": args.source, "log_path": args.log, "source_unavailable_reason": source_error,
        "tegrastats_pid": args.tegrastats_pid,
        "bad_tegrastats_lines": bad_lines,
        "capture_t_start": capture_start, "capture_t_end": capture_end}, indent=2), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='command', required=True)
    cap = sub.add_parser('capture')
    cap.add_argument('--out', required=True)
    cap.add_argument('--pid', required=True, type=int)
    cap.add_argument('--interval', type=float, default=0.5)
    cap.add_argument('--source', choices=['live', 'log'], default='live')
    cap.add_argument('--log', default=None)
    cap.add_argument('--tracker-pids', nargs='*', type=int, default=[])
    cap.add_argument('--tegrastats-pid', type=int, default=None)
    args = ap.parse_args()
    if args.interval <= 0:
        ap.error('--interval must be positive')
    capture(args)


if __name__ == '__main__':
    main()
