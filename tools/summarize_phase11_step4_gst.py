"""Summarize Phase 11 Stage 2 (GStreamer end-to-end 1-stream & 4-stream k=0..5) and compare vs Stage 1.

Reads <dir>/<exp>/{config.json, summary.json, metrics.json} and optional --stage1_dir
(e.g. outputs/phase11_step2) and writes:
    <dir>/summary_step4_gst.csv
    <dir>/summary_step4_gst.md
"""
import argparse
import csv
import json
from pathlib import Path

GST1_ORDER = [f"GST1_k{k}" for k in range(6)]
GST4_ORDER = [f"GST4_k{k}" for k in range(6)]
PREFERRED_ORDER = GST1_ORDER + GST4_ORDER
COMPARE_PAIRS = [
    ("ASYNC_PRE_k2", "GST4_k2"),
    ("ASYNC_PRE_k3", "GST4_k3"),
    ("ASYNC_CV_k2", "GST4_k2"),
    ("ASYNC_CV_k3", "GST4_k3"),
]


def _fmt(val, digits=2):
    if val is None:
        return "-"
    return f"{float(val):.{digits}f}"


def _fmt_delta(old_val, new_val, digits=2, unit=""):
    if old_val is None or new_val is None:
        return "-"
    diff = float(new_val) - float(old_val)
    sign = "+" if diff > 0 else ""
    return f"{sign}{diff:.{digits}f}{unit}"


def _load_exp(exp_dir):
    cfg_p = exp_dir / "config.json"
    sum_p = exp_dir / "summary.json"
    if not (cfg_p.is_file() and sum_p.is_file()):
        return None
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    summ = json.loads(sum_p.read_text(encoding="utf-8"))
    met_p = exp_dir / "metrics.json"
    met = json.loads(met_p.read_text(encoding="utf-8")) if met_p.is_file() else None
    pol = cfg.get("policy", {})
    pol_name = pol.get("name", "none")
    k_val = 0 if pol_name == "none" else int(pol.get("k", 0))
    ms_pf = summ.get("ms_per_processed_frame", {})
    sb = summ.get("stage_breakdown_ms", {})
    sb_pf = sb.get("per_processed_frame", {})
    sb_pb = sb.get("per_detect_batch", {})
    disp_st = summ.get("display_stats") or {}
    pts_chk = summ.get("pts_check")
    if isinstance(pts_chk, dict):
        pts_str = f"{pts_chk.get('matched', 0)}/{pts_chk.get('checked', 0)}"
        if pts_chk.get("all_matched"):
            pts_str += " OK"
        else:
            pts_str += " WARN"
    else:
        pts_str = "-"
    mean_std = (met or {}).get("mean_std", {})
    batch_hist_raw = summ.get("batch_hist", {}) or {}
    wall_s = summ.get("wall_s")
    frames_processed = summ.get("frames_processed")
    offsets_s = cfg.get("offsets_s") or [0.0]
    steady_fps = None
    if wall_s is not None and frames_processed is not None:
        max_off = max(float(x) for x in offsets_s) if offsets_s else 0.0
        steady_fps = round(float(frames_processed) / max(float(wall_s) - max_off, 1e-6), 2)
    return {
        "exp": exp_dir.name,
        "streams": int(cfg.get("streams", 1)),
        "source": cfg.get("source", "-"),
        "source_hw": cfg.get("source_hw"),
        "tile_hw": cfg.get("tile_hw") or disp_st.get("tile_hw"),
        "k": k_val,
        "policy": pol_name,
        "batch_hist_dict": {str(b): int(c) for b, c in batch_hist_raw.items()},
        "batch_hist": json.dumps(batch_hist_raw, separators=(",", ":")),
        "throughput_fps": summ.get("throughput_fps"),
        "steady_fps": steady_fps,
        "drop_pct": round(100.0 * float(summ.get("drop_ratio", 0.0)), 2),
        "lat_mean_ms": summ.get("latency_ms_mean"),
        "lat_p95_ms": summ.get("latency_ms_p95"),
        "decode_ms": summ.get("decode_ms_per_frame"),
        "pts_check": pts_str,
        "HOTA": mean_std.get("HOTA", {}).get("mean"),
        "MOTA": mean_std.get("MOTA", {}).get("mean"),
        "IDF1": mean_std.get("IDF1", {}).get("mean"),
        "pre_pf_ms": sb_pf.get("preprocess_ms", 0.0),
        "infer_pf_ms": sb_pf.get("inference_ms", 0.0),
        "post_pf_ms": sb_pf.get("postprocess_ms", 0.0),
        "ocsort_pf_ms": sb_pf.get(
            "ocsort_ms",
            round(
                ms_pf.get("decision", 0.0)
                + ms_pf.get("advance", 0.0)
                + ms_pf.get("est", 0.0)
                + ms_pf.get("track", 0.0),
                3,
            ),
        ),
        "display_pf_ms": sb_pf.get("display_ms", ms_pf.get("display", 0.0)),
        "total_pf_ms": sb_pf.get("total_sequential_ms", 0.0),
        "pre_pb_ms": sb_pb.get("preprocess_ms", 0.0),
        "infer_pb_ms": sb_pb.get("inference_ms", 0.0),
        "post_pb_ms": sb_pb.get("postprocess_ms", 0.0),
        "ocsort_pb_ms": sb_pb.get("ocsort_ms", 0.0),
        "display_pb_ms": sb_pb.get("display_ms", 0.0),
        "total_pb_ms": sb_pb.get("total_sequential_ms", 0.0),
        "display_bg_ms": disp_st.get("bg_render_ms_mean"),
        "display_bg_p95_ms": disp_st.get("bg_render_ms_p95"),
        "writer_backend": disp_st.get("writer_backend") or cfg.get("display_backend") or "-",
        "gui_backend": disp_st.get("gui_backend") or "-",
    }


def _disp_bg_cell(row):
    bg = _fmt(row.get("display_bg_ms"))
    wb = row.get("writer_backend") or "-"
    return f"{bg} (`{wb}`)"


def _recommend_k_1ch(rows_1ch):
    if not rows_1ch:
        return "Chưa có dữ liệu 1 luồng."
    candidates = [r for r in rows_1ch if r["k"] >= 1 and r["drop_pct"] <= 1.0]
    if not candidates:
        candidates = [r for r in rows_1ch if r["k"] >= 1] or rows_1ch
    with_hota = [r for r in candidates if r["HOTA"] is not None]
    if with_hota:
        best = max(with_hota, key=lambda r: (float(r["HOTA"]), -float(r["lat_p95_ms"] or 1e9)))
        return (
            f"Gợi ý `k` tối ưu cho 1 luồng: **`k={best['k']}` (`{best['exp']}`)** — "
            f"HOTA `{_fmt(best['HOTA'])}`, Drop `{_fmt(best['drop_pct'])}%`, "
            f"Throughput `{_fmt(best['throughput_fps'], 1)} FPS`, p95 `{_fmt(best['lat_p95_ms'], 1)} ms`."
        )
    best = min(candidates, key=lambda r: (float(r["drop_pct"]), float(r["lat_p95_ms"] or 1e9)))
    return (
        f"Gợi ý `k` tối ưu cho 1 luồng (chưa có TrackEval): **`k={best['k']}` (`{best['exp']}`)** — "
        f"Drop `{_fmt(best['drop_pct'])}%`, p95 `{_fmt(best['lat_p95_ms'], 1)} ms`."
    )


def _describe_batch_regimes(rows_4ch):
    if not rows_4ch:
        return []
    notes = [
        "**Phân tích chế độ gom batch thực tế (4 luồng, `offset = 0.3s` = 9 frame @ 30 FPS):**",
    ]
    for r in rows_4ch:
        det_hist = {int(b): c for b, c in r["batch_hist_dict"].items() if int(b) > 0}
        if not det_hist:
            notes.append(f"- `{r['exp']}` (`k={r['k']}`): chưa có dữ liệu detect batch.")
            continue
        total_b = sum(det_hist.values())
        dom_b, dom_c = max(det_hist.items(), key=lambda kv: kv[1])
        pct = 100.0 * dom_c / max(total_b, 1)
        notes.append(
            f"- `{r['exp']}` (`k={r['k']}`, chu kỳ detect `k+1={r['k'] + 1}`): "
            f"ưu thế **`b={dom_b}`** ({pct:.1f}% trong {total_b} detect ticks, `hist={r['batch_hist']}`)."
        )
    return notes


def _mermaid_stage_comparison(stage1_row, stage2_row):
    lines = ["```mermaid", "flowchart LR"]
    if stage1_row is not None:
        lines.extend([
            f'    subgraph S1["Stage 1: {stage1_row["exp"]} (cv_file + CPU mp4v)"]',
            f'        S1_DEC["Decode CPU\\n{_fmt(stage1_row["decode_ms"])} ms/f"]'
            f' --> S1_GPU["Pre+Inf+Post\\n{_fmt(stage1_row["pre_pf_ms"] + stage1_row["infer_pf_ms"] + stage1_row["post_pf_ms"])} ms/f"]'
            f' --> S1_TRK["OC-SORT\\n{_fmt(stage1_row["ocsort_pf_ms"])} ms/f"]'
            f' --> S1_DISP["Display Bg ({stage1_row["writer_backend"]})\\n{_fmt(stage1_row["display_bg_ms"])} ms/f"]',
            "    end",
        ])
    if stage2_row is not None:
        lines.extend([
            f'    subgraph S2["Stage 2: {stage2_row["exp"]} (gst_file NVDEC + {stage2_row["writer_backend"]})"]',
            f'        S2_DEC["Source Read/Pacing (NVDEC)\\n{_fmt(stage2_row["decode_ms"])} ms/f"]'
            f' --> S2_GPU["Pre+Inf+Post\\n{_fmt(stage2_row["pre_pf_ms"] + stage2_row["infer_pf_ms"] + stage2_row["post_pf_ms"])} ms/f"]'
            f' --> S2_TRK["OC-SORT\\n{_fmt(stage2_row["ocsort_pf_ms"])} ms/f"]'
            f' --> S2_DISP["Display Bg ({stage2_row["writer_backend"]})\\n{_fmt(stage2_row["display_bg_ms"])} ms/f"]',
            "    end",
        ])
    lines.append("```")
    return "\n".join(lines)


def _scan_dir(root_dir):
    out = {}
    if root_dir is None:
        return out
    p = Path(root_dir)
    if not p.is_dir():
        return out
    for child in sorted(p.iterdir()):
        if child.is_dir():
            row = _load_exp(child)
            if row is not None:
                out[row["exp"]] = row
    return out


def summarize_dir(phase_dir, stage1_dir=None):
    phase_dir = Path(phase_dir)
    rows_by_name = _scan_dir(phase_dir)
    stage1_by_name = _scan_dir(stage1_dir)

    ordered = [rows_by_name[n] for n in PREFERRED_ORDER if n in rows_by_name]
    for name, row in rows_by_name.items():
        if name not in PREFERRED_ORDER:
            ordered.append(row)

    rows_1ch = [r for r in ordered if r["exp"].startswith("GST1_") or (not r["exp"].startswith("GST4_") and r["streams"] == 1)]
    rows_4ch = [r for r in ordered if r["exp"].startswith("GST4_") or (not r["exp"].startswith("GST1_") and r["streams"] > 1)]

    csv_path = phase_dir / "summary_step4_gst.csv"
    md_path = phase_dir / "summary_step4_gst.md"

    fieldnames = [
        "exp", "streams", "source", "k", "batch_hist", "throughput_fps", "steady_fps", "drop_pct",
        "lat_mean_ms", "lat_p95_ms", "decode_ms", "display_bg_ms", "writer_backend",
        "pts_check", "HOTA", "MOTA", "IDF1",
        "pre_pb_ms", "infer_pb_ms", "post_pb_ms", "ocsort_pb_ms", "display_pb_ms", "total_pb_ms",
        "pre_pf_ms", "infer_pf_ms", "post_pf_ms", "ocsort_pf_ms", "display_pf_ms", "total_pf_ms",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in ordered:
            w.writerow(r)

    def _fps_cell(row):
        wall_str = _fmt(row.get("throughput_fps"), 1)
        st = row.get("steady_fps")
        return f"{wall_str} / {_fmt(st, 1)}" if st is not None else wall_str

    lines = [
        "# Phase 11 — Stage 2 Summary (GStreamer End-to-End Pipeline, `offset = 0.3s`, `k = 0..5`)",
        "",
        "## 1. Bảng 1 — GStreamer 1 Luồng (`GST1_k0` .. `GST1_k5`)",
        "",
        "| Exp | k | Batch Hist | Wall / Steady FPS | Drop (%) | Mean / p95 Lat (ms) | Source Read/Pacing (ms/f) | Display Bg (ms/f, backend) | HOTA | MOTA | IDF1 |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows_1ch:
        lines.append(
            f"| `{r['exp']}` | {r['k']} | `{r['batch_hist']}` | "
            f"{_fps_cell(r)} | {_fmt(r['drop_pct'])} | "
            f"{_fmt(r['lat_mean_ms'], 1)} / {_fmt(r['lat_p95_ms'], 1)} | "
            f"{_fmt(r['decode_ms'])} | {_disp_bg_cell(r)} | "
            f"{_fmt(r['HOTA'])} | {_fmt(r['MOTA'])} | {_fmt(r['IDF1'])} |"
        )
    lines.extend([
        "",
        "> _Ghi chú: Với `--source gst_file` (`appsink sync=true`), cột `Source Read/Pacing` (~33.2 ms/f) là thời gian chờ khóa nhịp `30 FPS` giữa các frame, không phải chi phí CPU decode._",
        "",
        _recommend_k_1ch(rows_1ch),
        "",
    ])

    lines.extend([
        "## 2. Bảng 2 — GStreamer 4 Luồng (`offset = 0.3s`, `GST4_k0` .. `GST4_k5`)",
        "",
        "| Exp | k | Batch Hist | Wall / Steady FPS | Drop (%) | Mean / p95 Lat (ms) | Source Read/Pacing (ms/f) | Display Bg (ms/f, backend) | PTS Check | HOTA | MOTA | IDF1 |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in rows_4ch:
        lines.append(
            f"| `{r['exp']}` | {r['k']} | `{r['batch_hist']}` | "
            f"{_fps_cell(r)} | {_fmt(r['drop_pct'])} | "
            f"{_fmt(r['lat_mean_ms'], 1)} / {_fmt(r['lat_p95_ms'], 1)} | "
            f"{_fmt(r['decode_ms'])} | {_disp_bg_cell(r)} | `{r['pts_check']}` | "
            f"{_fmt(r['HOTA'])} | {_fmt(r['MOTA'])} | {_fmt(r['IDF1'])} |"
        )
    lines.extend([
        "",
        "> _Ghi chú: `Steady FPS = frames_processed / (wall_s - max(offsets_s))` loại trừ độ trễ khởi động `0.9s` của luồng cuối; `Source Read/Pacing` (~33.2 ms/f) là thời gian chờ khóa nhịp `30 FPS` của `appsink sync=true`, không phải tải CPU decode._",
        "",
    ])
    lines.extend(_describe_batch_regimes(rows_4ch))
    lines.append("")

    lines.extend([
        "## 3. Bảng 3 — Phân rã 5 Khâu (`ms/batch` / `ms/frame` + `Bg Display ms/f`)",
        "",
        "| Exp | Preprocess (batch / f) | Inference (batch / f) | Postprocess (batch / f) | OC-SORT (batch / f) | Display Main (batch / f) | Bg Display (ms/f) | Tổng Main (batch / f) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in ordered:
        lines.append(
            f"| `{r['exp']}` | "
            f"{_fmt(r['pre_pb_ms'])} / {_fmt(r['pre_pf_ms'])} | "
            f"{_fmt(r['infer_pb_ms'])} / {_fmt(r['infer_pf_ms'])} | "
            f"{_fmt(r['post_pb_ms'])} / {_fmt(r['post_pf_ms'])} | "
            f"{_fmt(r['ocsort_pb_ms'])} / {_fmt(r['ocsort_pf_ms'])} | "
            f"{_fmt(r['display_pb_ms'])} / {_fmt(r['display_pf_ms'])} | "
            f"{_fmt(r['display_bg_ms'])} | "
            f"**{_fmt(r['total_pb_ms'])}** / {_fmt(r['total_pf_ms'])} |"
        )

    lines.extend([
        "",
        "## 4. Bảng 4 & Sơ đồ Mermaid — Đối chiếu Stage 1 (`ASYNC_PRE` / `ASYNC_CV`) vs Stage 2 (`GST4`)",
        "",
    ])
    matched_pairs = [
        (stage1_by_name[s1], rows_by_name[s2])
        for s1, s2 in COMPARE_PAIRS
        if s1 in stage1_by_name and s2 in rows_by_name
    ]
    if matched_pairs:
        lines.extend([
            "| Cấu hình (Stage 1 -> Stage 2) | Source Read/Pacing (ms/f) | Display Bg (ms/f) | p95 Lat (ms) | Drop (%) | HOTA |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])
        for s1, s2 in matched_pairs:
            lines.append(
                f"| `{s1['exp']}` -> `{s2['exp']}` | "
                f"{_fmt(s1['decode_ms'])} -> **{_fmt(s2['decode_ms'])}** ({_fmt_delta(s1['decode_ms'], s2['decode_ms'])}) | "
                f"{_fmt(s1['display_bg_ms'])} -> **{_fmt(s2['display_bg_ms'])}** ({_fmt_delta(s1['display_bg_ms'], s2['display_bg_ms'])}) | "
                f"{_fmt(s1['lat_p95_ms'], 1)} -> **{_fmt(s2['lat_p95_ms'], 1)}** ({_fmt_delta(s1['lat_p95_ms'], s2['lat_p95_ms'], 1)}) | "
                f"{_fmt(s1['drop_pct'])} -> {_fmt(s2['drop_pct'])} | "
                f"{_fmt(s1['HOTA'])} -> **{_fmt(s2['HOTA'])}** ({_fmt_delta(s1['HOTA'], s2['HOTA'])}) |"
            )
        lines.extend([
            "",
            "> _Lưu ý về HOTA: Chênh lệch ±1.7 HOTA ở `ASYNC_CV` xuất phát từ việc rơi 1 frame `fid=2` lúc khởi động làm dịch pha lưới skip; khi không rơi frame (`0%` drop, so sánh `ASYNC_PRE` vs `GST4`), HOTA khớp trong phạm vi `< 0.1` điểm._",
            "",
        ])
        s1_diag, s2_diag = matched_pairs[-1]
        lines.append(_mermaid_stage_comparison(s1_diag, s2_diag))
    else:
        lines.append(
            "_Chưa tìm thấy cặp đối chiếu Stage 1 (`ASYNC_CV_k2`, `ASYNC_CV_k3`) trong `--stage1_dir`; "
            "hiển thị sơ đồ Stage 2 tiêu biểu._"
        )
        lines.append("")
        s2_diag = rows_by_name.get("GST4_k3") or rows_by_name.get("GST4_k2") or (rows_4ch[0] if rows_4ch else (ordered[0] if ordered else None))
        if s2_diag is not None:
            lines.append(_mermaid_stage_comparison(None, s2_diag))

    md_path.write_text("\n".join(lines) + "\n", newline="\n", encoding="utf-8")
    return csv_path, md_path


def main():
    ap = argparse.ArgumentParser(description="Summarize Phase 11 Stage 2 GStreamer experiments.")
    ap.add_argument("--dir", required=True, help="Stage 2 output directory (e.g. outputs/phase11_step4_gst)")
    ap.add_argument("--stage1_dir", default=None, help="optional Stage 1 directory (e.g. outputs/phase11_step2) for comparison")
    a = ap.parse_args()
    csv_path, md_path = summarize_dir(a.dir, stage1_dir=a.stage1_dir)
    print(f"Wrote {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
