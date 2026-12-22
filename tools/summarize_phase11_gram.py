"""Summarize GRAM-RTM M-30-HD Before (CV4) vs After (GST4) GStreamer A/B experiments.

Reads <dir>/<exp>/{config.json, summary.json, metrics.json, sysmon.json, pts_check.json}
and writes:
    <dir>/summary_gram.csv
    <dir>/summary_gram.md
"""
import argparse
import csv
import json
import re
from pathlib import Path

EXP_RE = re.compile(r"^(CV4|GST4)_(75s|313s)_k(\d+)(?:_([A-Za-z0-9]+))?$")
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


def _format_pts(pts_chk):
    if not isinstance(pts_chk, dict):
        return "-"
    matched = int(pts_chk.get("matched", 0))
    checked = int(pts_chk.get("checked", 0))
    ok = bool(pts_chk.get("all_matched"))
    per = pts_chk.get("per_stream")
    if isinstance(per, list) and per:
        ok_streams = sum(1 for p in per if p.get("all_matched"))
        return f"{matched}/{checked} ({ok_streams}/{len(per)} ch {'OK' if ok else 'WARN'})"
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
    pts_chk = json.loads(pts_p.read_text(encoding="utf-8")) if pts_p.is_file() else summ.get("pts_check")

    m = EXP_RE.match(exp_dir.name)
    stage = m.group(1) if m else ("GST4" if cfg.get("source") == "gst_file" else "CV4")
    suite = m.group(2) if m else "other"
    k_val = int(m.group(3)) if m else int(cfg.get("policy", {}).get("k", 0))
    variant = m.group(4) if m and m.group(4) else ""

    wall_s = summ.get("wall_s")
    frames_processed = summ.get("frames_processed")
    offsets_s = cfg.get("offsets_s") or [0.0]
    max_off = max(float(x) for x in offsets_s) if offsets_s else 0.0
    steady_s = max(float(wall_s) - max_off, 1e-6) if wall_s is not None else None
    steady_fps = round(float(frames_processed) / steady_s, 2) if (steady_s is not None and frames_processed is not None) else None

    disp = summ.get("display_stats") or {}
    enq = int(disp.get("frames_enqueued", 0) or 0)
    presented = int(disp.get("frames_presented", 0) or 0)
    disp_drop = int(disp.get("frames_display_dropped", 0) or 0)
    display_coalesced_pct = round(100.0 * disp_drop / enq, 2) if enq > 0 else 0.0
    out_video_fps = round(float(presented) / steady_s, 1) if (steady_s is not None and presented > 0) else None

    mean_std = (met or {}).get("mean_std", {})
    windows = sysmon.get("windows") or []
    win_drops = [100.0 * float(w["drop_ratio"]) for w in windows if isinstance(w, dict) and w.get("drop_ratio") is not None]
    throttle = (sysmon.get("thermal") or {}).get("throttle_suspected")

    return {
        "exp": exp_dir.name,
        "stage": stage,
        "suite": suite,
        "k": k_val,
        "variant": variant,
        "source": cfg.get("source", "-"),
        "throughput_fps": summ.get("throughput_fps"),
        "steady_fps": steady_fps,
        "drop_pct": round(100.0 * float(summ.get("drop_ratio", 0.0)), 2),
        "lat_mean_ms": summ.get("latency_ms_mean"),
        "lat_p95_ms": summ.get("latency_ms_p95"),
        "decode_ms": summ.get("decode_ms_per_frame"),
        "display_bg_ms": disp.get("bg_render_ms_mean"),
        "out_video_fps": out_video_fps,
        "display_coalesced_pct": display_coalesced_pct,
        "writer_backend": disp.get("writer_backend") or cfg.get("display_backend") or "-",
        "pts_check": _format_pts(pts_chk),
        "HOTA": mean_std.get("HOTA", {}).get("mean"),
        "LocA": mean_std.get("LocA", {}).get("mean"),
        "MOTA": mean_std.get("MOTA", {}).get("mean"),
        "IDF1": mean_std.get("IDF1", {}).get("mean"),
        "IDSW": mean_std.get("IDSW", {}).get("mean"),
        "FP": mean_std.get("FP", {}).get("mean"),
        "FN": mean_std.get("FN", {}).get("mean"),
        "gpu_util_pct": ((sysmon.get("gpu") or {}).get("gpu_util_pct") or {}).get("mean"),
        "cpu_max_core_pct": (sysmon.get("cpu") or {}).get("max_core_mean_pct"),
        "power_w": _extract_power_w(sysmon),
        "tj_max_c": _extract_tj_max_c(sysmon),
        "win_max_drop_pct": round(max(win_drops), 2) if win_drops else None,
        "throttle_suspected": throttle,
    }


def _stage_label(r):
    base = "Trước GST (`cv_file`)" if r["stage"] == "CV4" else "Sau GST (`gst_file`)"
    if r.get("variant"):
        return f"{base} [{r['variant']}]"
    return base


def _render_table(rows, include_long_cols=False):
    if not rows:
        return ["_Chưa có dữ liệu._"]
    header = (
        "| Exp | Giai đoạn | k | Wall / Steady FPS | Drop (%) | Mean / p95 Lat (ms) | "
        "Source Read (ms/f) | Display Bg (ms/f, backend) | Out Video FPS | PTS Check | "
        "HOTA | LocA | MOTA | IDF1 | FP / FN | IDSW | GPU% / CPU max% / Pwr W / Tj°C |"
    )
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    if include_long_cols:
        header += " 60s Max Drop (%) | Throttle |"
        sep += " :---: | :---: |"
    out = [header, sep]
    for r in rows:
        fps_str = f"{_fmt(r['throughput_fps'], 1)} / {_fmt(r['steady_fps'], 1)}" if r["steady_fps"] is not None else _fmt(r["throughput_fps"], 1)
        out_fps_str = f"{_fmt(r['out_video_fps'], 1)}" if r["out_video_fps"] is not None else "-"
        fp_fn_str = f"{_fmt(r['FP'], 0)} / {_fmt(r['FN'], 0)}" if (r["FP"] is not None and r["FN"] is not None) else "-"
        sys_str = (
            f"{_fmt(r['gpu_util_pct'], 1)}% / {_fmt(r['cpu_max_core_pct'], 1)}% / "
            f"{_fmt(r['power_w'], 1)}W / {_fmt(r['tj_max_c'], 1)}°C"
        )
        line = (
            f"| `{r['exp']}` | {_stage_label(r)} | {r['k']} | {fps_str} | {_fmt(r['drop_pct'])} | "
            f"{_fmt(r['lat_mean_ms'], 1)} / {_fmt(r['lat_p95_ms'], 1)} | {_fmt(r['decode_ms'])} | "
            f"{_fmt(r['display_bg_ms'])} (`{r['writer_backend']}`) | {out_fps_str} | "
            f"`{r['pts_check']}` | {_fmt(r['HOTA'])} | {_fmt(r['LocA'])} | {_fmt(r['MOTA'])} | {_fmt(r['IDF1'])} | "
            f"{fp_fn_str} | {_fmt(r['IDSW'], 1)} | {sys_str} |"
        )
        if include_long_cols:
            th = "-" if r["throttle_suspected"] is None else ("YES" if r["throttle_suspected"] else "NO")
            line += f" {_fmt(r['win_max_drop_pct'])} | `{th}` |"
        out.append(line)
    return out


def summarize_dir(phase_dir):
    phase_dir = Path(phase_dir)
    rows = []
    if phase_dir.is_dir():
        for child in sorted(phase_dir.iterdir()):
            if child.is_dir():
                r = _load_exp(child)
                if r is not None:
                    rows.append(r)

    def _sort_key(r):
        return (r["k"], 0 if r["stage"] == "CV4" else 1, 0 if not r["variant"] else 1, r["exp"])

    rows_75 = sorted([r for r in rows if r["suite"] == "75s"], key=_sort_key)
    rows_313 = sorted([r for r in rows if r["suite"] == "313s"], key=_sort_key)
    ordered = rows_75 + rows_313 + [r for r in rows if r["suite"] not in ("75s", "313s")]

    csv_path = phase_dir / "summary_gram.csv"
    md_path = phase_dir / "summary_gram.md"
    fieldnames = [
        "exp", "stage", "suite", "k", "variant", "source", "throughput_fps", "steady_fps", "drop_pct",
        "lat_mean_ms", "lat_p95_ms", "decode_ms", "display_bg_ms", "out_video_fps", "display_coalesced_pct",
        "writer_backend", "pts_check", "HOTA", "LocA", "MOTA", "IDF1", "FP", "FN", "IDSW",
        "gpu_util_pct", "cpu_max_core_pct", "power_w", "tj_max_c",
        "win_max_drop_pct", "throttle_suspected",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in ordered:
            w.writerow(r)

    lines = [
        "# Phase 11 — GRAM-RTM `M-30-HD` Before vs After GStreamer Summary",
        "",
        "> _So sánh trực tiếp **Trước GStreamer** (`cv_file` + `opencv_mp4v` 540×960) vs **Sau GStreamer** (`gst_file` NVDEC `--source_hw 0 0` đẳng hướng + `gst_nvenc` `--tile_hw 0 0`) trên dữ liệu giao thông cao tốc thật 100% không cắt ghép (`1200×720 @ 30 FPS`, lọc đánh giá theo ROI chính thức `M-30-HD-map.jpg`)._",
        "",
        "## 1. Bảng 1 — 4 Luồng × 4 Clip Rời Nhau `75s` (`GRAM_M30_HD_c1..c4`)",
        "",
        *_render_table(rows_75, include_long_cols=False),
        "",
        "## 2. Bảng 2 — 4 Luồng × Video Liền Mạch Thật `313s` (`GRAM_M30_HD`, `5:13`, `37,560` frames)",
        "",
        *_render_table(rows_313, include_long_cols=True),
        "",
        "> **Ghi chú `Out Video FPS`:** Tốc độ khung hình thực tế được ghi vào tệp lưới `2x2` (`frames_presented / steady_s`, trần `30.0 FPS`). `gst_nvenc` duy trì ~`28–30 FPS` (đúng tốc độ thật `1×`), còn `opencv_mp4v` chỉ kịp ~`14–15 FPS` (tua nhanh `~2×`). Tỷ lệ gộp sự kiện từ 4 luồng (`120 Hz` → `30 Hz`) được lưu riêng ở cột `display_coalesced_pct` trong `summary_gram.csv`.",
        "",
    ]
    md_path.write_text("\n".join(lines) + "\n", newline="\n", encoding="utf-8")
    return csv_path, md_path


def main():
    ap = argparse.ArgumentParser(description="Summarize GRAM-RTM M-30-HD Before vs After GStreamer suite.")
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    csv_path, md_path = summarize_dir(a.dir)
    print(f"Wrote {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
