"""Summarize Phase 11 Stage 3 real-LAN RTSP experiments (VNTraffic + GRAM_M30_HD).

Reads <dir>/<exp>/{config.json, summary.json, sysmon.json}
and writes:
    <dir>/summary_lan_rtsp.csv
    <dir>/summary_lan_rtsp.md
"""
import argparse
import csv
import json
import re
from pathlib import Path

EXP_RE = re.compile(r"^RTSP(\d+)_(VN|GRAM)_(\d+)s_k(\d+)(?:_([A-Za-z0-9_-]+))?$")
POWER_TOTAL_RAILS = ("VDD_IN", "POM_5V_IN", "VDD_TOTAL")


def _fmt(val, digits=2):
    if val is None:
        return "-"
    return f"{float(val):.{digits}f}"


def _extract_power_w(sysmon):
    power = (sysmon or {}).get("power") or {}
    if not isinstance(power, dict) or not power:
        return None
    for rail in POWER_TOTAL_RAILS:
        for k, v in power.items():
            if k.upper() == rail and isinstance(v, dict) and v.get("mean_mw") is not None:
                return round(float(v["mean_mw"]) / 1000.0, 2)
    vals = [float(v["mean_mw"]) for v in power.values() if isinstance(v, dict) and v.get("mean_mw") is not None]
    return round(sum(vals) / 1000.0, 2) if vals else None


def _extract_tj_max_c(sysmon):
    max_c = ((sysmon or {}).get("thermal") or {}).get("max_c") or {}
    if not isinstance(max_c, dict) or not max_c:
        return None
    for k, v in max_c.items():
        if k.lower() in ("tj", "tjunction") and v is not None:
            return round(float(v), 1)
    vals = [float(v) for v in max_c.values() if v is not None]
    return round(max(vals), 1) if vals else None


def _load_exp(exp_dir):
    cfg_p = exp_dir / "config.json"
    sum_p = exp_dir / "summary.json"
    if not (cfg_p.is_file() and sum_p.is_file()):
        return None
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    summ = json.loads(sum_p.read_text(encoding="utf-8"))
    sys_p = exp_dir / "sysmon.json"
    sysmon = json.loads(sys_p.read_text(encoding="utf-8")) if sys_p.is_file() else {}

    m = EXP_RE.match(exp_dir.name)
    dataset = m.group(2) if m else (cfg.get("seqs") or [cfg.get("seq", "-")])[0]
    dur_s = int(m.group(3)) if m else int(cfg.get("duration_s") or 0)
    k_val = int(m.group(4)) if m else int(cfg.get("policy", {}).get("k", 0))
    net_profile = cfg.get("net_profile") or (m.group(5) if (m and m.group(5)) else "clean")
    rtsp = cfg.get("rtsp") or {}
    e2e_p = exp_dir / "e2e_latency.json"
    e2e = json.loads(e2e_p.read_text(encoding="utf-8")).get("all", {}) if e2e_p.is_file() else {}
    e2e_arr = e2e.get("arrival_e2e_ms") or {}
    e2e_res = e2e.get("result_e2e_ms") or {}

    wall_s = summ.get("wall_s")
    frames_processed = summ.get("frames_processed")
    steady_s = max(float(wall_s), 1e-6) if wall_s is not None else None
    steady_fps = round(float(frames_processed) / steady_s, 2) if (steady_s is not None and frames_processed is not None) else None

    disp = summ.get("display_stats") or {}
    presented = int(disp.get("frames_presented", 0) or 0)
    out_video_fps = round(float(presented) / steady_s, 1) if (steady_s is not None and presented > 0) else None

    windows = sysmon.get("windows") or []
    win_drops = [100.0 * float(w["drop_ratio"]) for w in windows if isinstance(w, dict) and w.get("drop_ratio") is not None]
    throttle = (sysmon.get("thermal") or {}).get("throttle_suspected")

    return {
        "exp": exp_dir.name,
        "dataset": dataset,
        "dur_s": dur_s,
        "k": k_val,
        "net": net_profile,
        "rtsp_proto": cfg.get("rtsp_protocol", "-"),
        "rtsp_lat_ms": cfg.get("rtsp_latency", "-"),
        "frames_processed": frames_processed,
        "frames_dropped": summ.get("frames_dropped", 0),
        "throughput_fps": summ.get("throughput_fps"),
        "steady_fps": steady_fps,
        "drop_pct": round(100.0 * float(summ.get("drop_ratio", 0.0)), 2),
        "lat_mean_ms": summ.get("latency_ms_mean"),
        "lat_p95_ms": summ.get("latency_ms_p95"),
        "lat_p99_ms": summ.get("latency_ms_p99"),
        "lat_max_ms": summ.get("latency_ms_max"),
        "det_ms": summ.get("det_ms_per_frame"),
        "est_ms": summ.get("est_ms_per_frame"),
        "track_ms": summ.get("track_ms_per_frame"),
        "ipc_ms": summ.get("ipc_ms_per_frame"),
        "display_bg_ms": disp.get("bg_render_ms_mean"),
        "writer_backend": disp.get("writer_backend") or cfg.get("display_backend") or "-",
        "out_video_fps": out_video_fps,
        "gpu_util_pct": ((sysmon.get("gpu") or {}).get("gpu_util_pct") or {}).get("mean"),
        "cpu_max_core_pct": (sysmon.get("cpu") or {}).get("max_core_mean_pct"),
        "power_w": _extract_power_w(sysmon),
        "tj_max_c": _extract_tj_max_c(sysmon),
        "win_max_drop_pct": round(max(win_drops), 2) if win_drops else None,
        "throttle_suspected": throttle,
        "link": cfg.get("link_label") or "-",
        "rtsp_timeout_ms": rtsp.get("timeout_ms"),
        "reconnect": rtsp.get("reconnect"),
        "frame_tag": rtsp.get("frame_tag"),
        "net_missing_frames": summ.get("frames_network_missing"),
        "tag_failures": summ.get("frame_tag_failures"),
        "reconnects": summ.get("rtsp_reconnects"),
        "outage_max_s": summ.get("rtsp_outage_max_s"),
        "e2e_arrival_p95_ms": e2e_arr.get("p95"),
        "e2e_result_mean_ms": e2e_res.get("mean"),
        "e2e_result_p95_ms": e2e_res.get("p95"),
    }


def _render_network_table(rows):
    rows = [r for r in rows if r["frame_tag"] or r["reconnect"] or r["link"] != "-"]
    if not rows:
        return []
    lines = [
        "## Bảng mạng: kết nối, frame mất trên đường truyền, kết nối lại, độ trễ đầu-cuối",
        "",
        "| Exp | Link | Net | Proto / Jitter buf (ms) | Mất trên mạng (frame) | Tag lỗi | Kết nối lại / outage max (s) | e2e đến Jetson p95 (ms) | e2e có kết quả mean / p95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        rec = "-" if r["reconnects"] is None else f"{r['reconnects']} / {_fmt(r['outage_max_s'], 2)}"
        lines.append(
            f"| `{r['exp']}` | {r['link']} | {r['net']} | {r['rtsp_proto']} / {r['rtsp_lat_ms']} | "
            f"{'-' if r['net_missing_frames'] is None else r['net_missing_frames']} | "
            f"{'-' if r['tag_failures'] is None else r['tag_failures']} | {rec} | "
            f"{_fmt(r['e2e_arrival_p95_ms'], 1)} | {_fmt(r['e2e_result_mean_ms'], 1)} / {_fmt(r['e2e_result_p95_ms'], 1)} |"
        )
    return [*lines, ""]


def _render_table(rows):
    if not rows:
        return ["_Chưa có dữ liệu._"]
    lines = [
        "| Exp | Dataset | Net | k | FPS (Wall/Steady) | Drop (%) | Mean / p95 / p99 / max Lat (ms) | Display Bg (ms/f, backend) | Out Video FPS | GPU% / CPU max% / Pwr W / Tj°C | 60s Max Drop (%) | Throttle |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        fps_str = f"{_fmt(r['throughput_fps'], 1)} / {_fmt(r['steady_fps'], 1)}"
        lat_str = f"{_fmt(r['lat_mean_ms'], 1)} / {_fmt(r['lat_p95_ms'], 1)} / {_fmt(r['lat_p99_ms'], 1)} / {_fmt(r['lat_max_ms'], 1)}"
        disp_str = f"{_fmt(r['display_bg_ms'], 2)} (`{r['writer_backend']}`)" if r["display_bg_ms"] is not None else "-"
        hw_str = f"{_fmt(r['gpu_util_pct'], 1)}% / {_fmt(r['cpu_max_core_pct'], 1)}% / {_fmt(r['power_w'], 1)}W / {_fmt(r['tj_max_c'], 1)}°C"
        thr = "-" if r["throttle_suspected"] is None else ("YES" if r["throttle_suspected"] else "NO")
        lines.append(
            f"| `{r['exp']}` | {r['dataset']} | {r['net']} | {r['k']} | {fps_str} | {_fmt(r['drop_pct'], 2)} | "
            f"{lat_str} | {disp_str} | {_fmt(r['out_video_fps'], 1)} | {hw_str} | {_fmt(r['win_max_drop_pct'], 2)} | `{thr}` |"
        )
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="Phase 11 Stage 3 LAN RTSP output directory")
    args = ap.parse_args()
    out_dir = Path(args.dir)

    rows = []
    for p in sorted(out_dir.iterdir()):
        if p.is_dir():
            row = _load_exp(p)
            if row is not None:
                rows.append(row)

    rows.sort(key=lambda r: (r["net"], r["dur_s"], r["dataset"], r["k"], r["exp"]))

    csv_path = out_dir / "summary_lan_rtsp.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    md_lines = [
        "# Phase 11 Stage 3 — Real LAN RTSP Validation Summary (VNTraffic + GRAM_M30_HD)",
        "",
        "## Bảng Tổng hợp Hiệu năng & Tài nguyên qua RTSP LAN Thật",
        "",
        *_render_table(rows),
        "",
        *_render_network_table(rows),
    ]
    md_path = out_dir / "summary_lan_rtsp.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote {csv_path} and {md_path} ({len(rows)} experiments)")


if __name__ == "__main__":
    main()
