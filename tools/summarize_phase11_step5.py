"""Summarize Phase 11 Step 5 Validation & Long/Disjoint GStreamer Suite.

Reads <dir>/<exp>/{config.json, summary.json, metrics.json, sysmon.json, pts_check.json}
and writes:
    <dir>/summary_step5.csv
    <dir>/summary_step5.md
"""
import argparse
import csv
import json
import re
import statistics
from pathlib import Path

P17_RE = re.compile(r"^P17_k(\d+)_p(\d+)$")
CLIP4_RE = re.compile(r"^CLIP4_83s_k(\d+)$")
LONG4_RE = re.compile(r"^LONG4_350s_k(\d+)$")

POWER_TOTAL_RAILS = ("VDD_IN", "POM_5V_IN", "VDD_TOTAL")


def _fmt(val, digits=2):
    if val is None:
        return "-"
    return f"{float(val):.{digits}f}"


def _fmt_pm(mean_val, std_val, digits=2):
    if mean_val is None:
        return "-"
    if std_val is None:
        return _fmt(mean_val, digits)
    return f"{float(mean_val):.{digits}f} ± {float(std_val):.{digits}f}"


def _extract_power_w(sysmon):
    power = (sysmon or {}).get("power") or {}
    if not isinstance(power, dict) or not power:
        return None
    for rail in POWER_TOTAL_RAILS:
        for k, v in power.items():
            if k.upper() == rail and isinstance(v, dict) and v.get("mean_mw") is not None:
                return round(float(v["mean_mw"]) / 1000.0, 2)
    vals = [float(v["mean_mw"]) for v in power.values() if isinstance(v, dict) and v.get("mean_mw") is not None]
    if not vals:
        return None
    return round(sum(vals) / 1000.0, 2)


def _extract_tj_max_c(sysmon):
    max_c = ((sysmon or {}).get("thermal") or {}).get("max_c") or {}
    if not isinstance(max_c, dict) or not max_c:
        return None
    for k, v in max_c.items():
        if k.lower() in ("tj", "tjunction") and v is not None:
            return round(float(v), 1)
    vals = [float(v) for v in max_c.values() if v is not None]
    return round(max(vals), 1) if vals else None


def _format_pts(pts_chk):
    if not isinstance(pts_chk, dict):
        return "-"
    matched = int(pts_chk.get("matched", 0))
    checked = int(pts_chk.get("checked", 0))
    ok = bool(pts_chk.get("all_matched"))
    per = pts_chk.get("per_stream")
    if isinstance(per, list) and per:
        ok_streams = sum(1 for p in per if p.get("all_matched"))
        status = "OK" if ok else "WARN"
        return f"{matched}/{checked} ({ok_streams}/{len(per)} ch {status})"
    return f"{matched}/{checked} {'OK' if ok else 'WARN'}"


def _load_exp(exp_dir):
    cfg_p = exp_dir / "config.json"
    sum_p = exp_dir / "summary.json"
    if not (cfg_p.is_file() and sum_p.is_file()):
        return None
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    summ = json.loads(sum_p.read_text(encoding="utf-8"))
    met_p = exp_dir / "metrics.json"
    met = json.loads(met_p.read_text(encoding="utf-8")) if met_p.is_file() else None
    sys_p = exp_dir / "sysmon.json"
    sysmon = json.loads(sys_p.read_text(encoding="utf-8")) if sys_p.is_file() else {}
    pts_p = exp_dir / "pts_check.json"
    pts_chk = summ.get("pts_check")
    if pts_p.is_file():
        pts_chk = json.loads(pts_p.read_text(encoding="utf-8"))

    pol = cfg.get("policy", {})
    pol_name = pol.get("name", "none")
    k_val = 0 if pol_name == "none" else int(pol.get("k", 0))
    skip_phase = int(pol.get("skip_phase", 0))

    wall_s = summ.get("wall_s")
    frames_processed = summ.get("frames_processed")
    offsets_s = cfg.get("offsets_s") or [0.0]
    steady_fps = None
    if wall_s is not None and frames_processed is not None:
        max_off = max(float(x) for x in offsets_s) if offsets_s else 0.0
        steady_fps = round(float(frames_processed) / max(float(wall_s) - max_off, 1e-6), 2)

    disp_st = summ.get("display_stats") or {}
    mean_std = (met or {}).get("mean_std", {})
    per_stream_met = (met or {}).get("per_stream", {})

    clip_hota = {}
    for s_key, s_val in per_stream_met.items():
        if isinstance(s_val, dict):
            seq_name = s_val.get("seq", s_key)
            clip_hota[seq_name] = s_val.get("HOTA")

    windows = sysmon.get("windows") or []
    win_drops = [100.0 * float(w["drop_ratio"]) for w in windows if isinstance(w, dict) and w.get("drop_ratio") is not None]
    win_max_drop_pct = round(max(win_drops), 2) if win_drops else None
    throttle = (sysmon.get("thermal") or {}).get("throttle_suspected")

    return {
        "exp": exp_dir.name,
        "streams": int(cfg.get("streams", 1)),
        "seqs": cfg.get("seqs") or [cfg.get("seq", "-")],
        "k": k_val,
        "skip_phase": skip_phase,
        "throughput_fps": summ.get("throughput_fps"),
        "steady_fps": steady_fps,
        "drop_pct": round(100.0 * float(summ.get("drop_ratio", 0.0)), 2),
        "lat_mean_ms": summ.get("latency_ms_mean"),
        "lat_p95_ms": summ.get("latency_ms_p95"),
        "display_bg_ms": disp_st.get("bg_render_ms_mean"),
        "writer_backend": disp_st.get("writer_backend") or cfg.get("display_backend") or "-",
        "pts_check": _format_pts(pts_chk),
        "HOTA": mean_std.get("HOTA", {}).get("mean"),
        "HOTA_std": mean_std.get("HOTA", {}).get("std"),
        "MOTA": mean_std.get("MOTA", {}).get("mean"),
        "MOTA_std": mean_std.get("MOTA", {}).get("std"),
        "IDF1": mean_std.get("IDF1", {}).get("mean"),
        "IDF1_std": mean_std.get("IDF1", {}).get("std"),
        "IDSW": mean_std.get("IDSW", {}).get("mean"),
        "clip_hota": clip_hota,
        "gpu_util_pct": ((sysmon.get("gpu") or {}).get("gpu_util_pct") or {}).get("mean"),
        "cpu_max_core_pct": (sysmon.get("cpu") or {}).get("max_core_mean_pct"),
        "power_w": _extract_power_w(sysmon),
        "tj_max_c": _extract_tj_max_c(sysmon),
        "win_count": len(windows),
        "win_max_drop_pct": win_max_drop_pct,
        "throttle_suspected": throttle,
    }


def _fps_cell(row):
    wall_str = _fmt(row.get("throughput_fps"), 1)
    st = row.get("steady_fps")
    return f"{wall_str} / {_fmt(st, 1)}" if st is not None else wall_str


def _disp_bg_cell(row):
    return f"{_fmt(row.get('display_bg_ms'))} (`{row.get('writer_backend') or '-'}`)"


def _mean_std(vals):
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return None, None
    mean_v = statistics.mean(clean)
    std_v = statistics.pstdev(clean) if len(clean) > 1 else 0.0
    return mean_v, std_v


def summarize_dir(phase_dir):
    phase_dir = Path(phase_dir)
    rows = []
    if phase_dir.is_dir():
        for child in sorted(phase_dir.iterdir()):
            if child.is_dir():
                row = _load_exp(child)
                if row is not None:
                    rows.append(row)

    p17_rows = []
    clip4_rows = []
    long4_rows = []
    other_rows = []
    for r in rows:
        if P17_RE.match(r["exp"]):
            p17_rows.append(r)
        elif CLIP4_RE.match(r["exp"]):
            clip4_rows.append(r)
        elif LONG4_RE.match(r["exp"]):
            long4_rows.append(r)
        else:
            other_rows.append(r)

    p17_rows.sort(key=lambda r: (r["k"], r["skip_phase"]))
    clip4_rows.sort(key=lambda r: r["k"])
    long4_rows.sort(key=lambda r: r["k"])
    ordered = p17_rows + clip4_rows + long4_rows + other_rows

    csv_path = phase_dir / "summary_step5.csv"
    md_path = phase_dir / "summary_step5.md"

    fieldnames = [
        "exp", "streams", "k", "skip_phase", "throughput_fps", "steady_fps", "drop_pct",
        "lat_mean_ms", "lat_p95_ms", "display_bg_ms", "writer_backend", "pts_check",
        "HOTA", "HOTA_std", "MOTA", "MOTA_std", "IDF1", "IDF1_std", "IDSW",
        "gpu_util_pct", "cpu_max_core_pct", "power_w", "tj_max_c",
        "win_count", "win_max_drop_pct", "throttle_suspected",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in ordered:
            w.writerow(r)

    lines = [
        "# Phase 11 — Step 5 Validation & Long/Disjoint GStreamer Suite Summary",
        "",
        "## 1. Bảng 1 — Quét Pha Skip trên `VNTraffic` (17s, 4 luồng, `offset = 0.3s`)",
        "",
    ]
    if p17_rows:
        lines.extend([
            "### 1a. Kết quả từng pha (`P17_k*_p*`)",
            "",
            "| Exp | k | p | Wall / Steady FPS | Drop (%) | p95 Lat (ms) | HOTA | MOTA | IDF1 | GPU (%) | Power (W) | Tj max (°C) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in p17_rows:
            lines.append(
                f"| `{r['exp']}` | {r['k']} | {r['skip_phase']} | {_fps_cell(r)} | {_fmt(r['drop_pct'])} | "
                f"{_fmt(r['lat_p95_ms'], 1)} | {_fmt(r['HOTA'])} | {_fmt(r['MOTA'])} | {_fmt(r['IDF1'])} | "
                f"{_fmt(r['gpu_util_pct'], 1)} | {_fmt(r['power_w'], 1)} | {_fmt(r['tj_max_c'], 1)} |"
            )

        lines.extend([
            "",
            "### 1b. Tổng hợp theo `k` (trung bình ± độ lệch chuẩn qua đủ `k+1` pha)",
            "",
            "| k | Số pha | HOTA (mean ± std) | MOTA (mean ± std) | IDF1 (mean ± std) | p95 Lat (ms) | GPU busy (%) | Power (W) | Tj max (°C) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        by_k = {}
        for r in p17_rows:
            by_k.setdefault(r["k"], []).append(r)
        for k_val in sorted(by_k):
            grp = by_k[k_val]
            h_m, h_s = _mean_std([r["HOTA"] for r in grp])
            m_m, m_s = _mean_std([r["MOTA"] for r in grp])
            i_m, i_s = _mean_std([r["IDF1"] for r in grp])
            p95_m, _ = _mean_std([r["lat_p95_ms"] for r in grp])
            gpu_m, _ = _mean_std([r["gpu_util_pct"] for r in grp])
            pwr_m, _ = _mean_std([r["power_w"] for r in grp])
            tj_vals = [r["tj_max_c"] for r in grp if r["tj_max_c"] is not None]
            tj_max = max(tj_vals) if tj_vals else None
            lines.append(
                f"| `{k_val}` | {len(grp)}/{k_val + 1} | {_fmt_pm(h_m, h_s)} | {_fmt_pm(m_m, m_s)} | "
                f"{_fmt_pm(i_m, i_s)} | {_fmt(p95_m, 1)} | {_fmt(gpu_m, 1)} | {_fmt(pwr_m, 1)} | {_fmt(tj_max, 1)} |"
            )
    else:
        lines.append("_Chưa có dữ liệu Part A (`P17_k*_p*`)._")

    lines.extend([
        "",
        "## 2. Bảng 2 — 4 Luồng × 4 Clip Rời Nhau (`83.3s`, `VNTraffic_c1..c4`)",
        "",
    ])
    if clip4_rows:
        lines.extend([
            "| Exp | k | Wall / Steady FPS | Drop (%) | Mean / p95 Lat (ms) | Display Bg (ms/f, backend) | PTS Check (4 luồng) | HOTA (`c1 / c2 / c3 / c4`) | HOTA (mean ± std) | MOTA | IDF1 | Sysmon (`GPU% / CPU max% / Pwr W / Tj°C`) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in clip4_rows:
            ch = r["clip_hota"]
            c_str = " / ".join(_fmt(ch.get(f"VNTraffic_c{i}")) for i in range(1, 5))
            sys_str = (
                f"{_fmt(r['gpu_util_pct'], 1)}% / {_fmt(r['cpu_max_core_pct'], 1)}% / "
                f"{_fmt(r['power_w'], 1)}W / {_fmt(r['tj_max_c'], 1)}°C"
            )
            lines.append(
                f"| `{r['exp']}` | {r['k']} | {_fps_cell(r)} | {_fmt(r['drop_pct'])} | "
                f"{_fmt(r['lat_mean_ms'], 1)} / {_fmt(r['lat_p95_ms'], 1)} | {_disp_bg_cell(r)} | "
                f"`{r['pts_check']}` | {c_str} | {_fmt_pm(r['HOTA'], r['HOTA_std'])} | "
                f"{_fmt(r['MOTA'])} | {_fmt(r['IDF1'])} | {sys_str} |"
            )
    else:
        lines.append("_Chưa có dữ liệu Part B (`CLIP4_83s_k*`)._")

    lines.extend([
        "",
        "## 3. Bảng 3 — 4 Luồng × Video Liền Mạch `350s` (`VNTraffic_x21`, `42,000` frames)",
        "",
    ])
    if long4_rows:
        lines.extend([
            "| Exp | k | Wall / Steady FPS | Drop (%) | p95 Lat (ms) | Display Bg (ms/f, backend) | PTS Check (4 luồng) | HOTA | MOTA | IDF1 | IDSW | Power (W) | Tj max (°C) | 60s-Win Max Drop (%) | Throttle |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in long4_rows:
            th = "-" if r["throttle_suspected"] is None else ("YES" if r["throttle_suspected"] else "NO")
            lines.append(
                f"| `{r['exp']}` | {r['k']} | {_fps_cell(r)} | {_fmt(r['drop_pct'])} | "
                f"{_fmt(r['lat_p95_ms'], 1)} | {_disp_bg_cell(r)} | `{r['pts_check']}` | "
                f"{_fmt(r['HOTA'])} | {_fmt(r['MOTA'])} | {_fmt(r['IDF1'])} | {_fmt(r['IDSW'], 1)} | "
                f"{_fmt(r['power_w'], 1)} | {_fmt(r['tj_max_c'], 1)} | "
                f"{_fmt(r['win_max_drop_pct'])} | `{th}` |"
            )
    else:
        lines.append("_Chưa có dữ liệu Part C (`LONG4_350s_k*`)._")

    md_path.write_text("\n".join(lines) + "\n", newline="\n", encoding="utf-8")
    return csv_path, md_path


def main():
    ap = argparse.ArgumentParser(description="Summarize Phase 11 Step 5 validation & long/disjoint GStreamer suite.")
    ap.add_argument("--dir", required=True, help="Step 5 output directory (e.g. outputs/phase11_step5_val)")
    a = ap.parse_args()
    csv_path, md_path = summarize_dir(a.dir)
    print(f"Wrote {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
