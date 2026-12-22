"""Summarize Phase 11 Step 2 (non-GStreamer 4-video offset=0.3s) runs and render 5-stage diagrams.

Reads <dir>/<exp>/{config.json, summary.json, metrics.json} and writes:
    <dir>/summary_step2.csv
    <dir>/summary_step2.md
"""
import argparse
import csv
import json
from pathlib import Path

PREFERRED_ORDER = [
    "SEQ_PRE_k3", "SEQ_PRE_k2", "SEQ_PRE_k0",
    "SEQ_CV_k3", "SEQ_CV_k2", "SEQ_CV_k0",
    "ASYNC_PRE_k3", "ASYNC_PRE_k2",
    "ASYNC_CV_k3", "ASYNC_CV_k2",
]


def _fmt(val, digits=2):
    if val is None:
        return "-"
    return f"{float(val):.{digits}f}"


def _load_exp(exp_dir):
    cfg_p = exp_dir / "config.json"
    sum_p = exp_dir / "summary.json"
    if not (cfg_p.is_file() and sum_p.is_file()):
        return None
    cfg = json.loads(cfg_p.read_text())
    summ = json.loads(sum_p.read_text())
    met_p = exp_dir / "metrics.json"
    met = json.loads(met_p.read_text()) if met_p.is_file() else None
    pol = cfg.get("policy", {})
    pol_name = pol.get("name", "none")
    k_val = 0 if pol_name == "none" else int(pol.get("k", 0))
    arch = "ASYNC" if cfg.get("async_gpu") else "SEQ"
    ms_pf = summ.get("ms_per_processed_frame", {})
    sb = summ.get("stage_breakdown_ms", {})
    sb_pf = sb.get("per_processed_frame", {})
    sb_pb = sb.get("per_detect_batch", {})
    disp_st = summ.get("display_stats") or {}
    # Compute p50 if available in per_stream or fallback to latency_ms_mean
    lat_mean = summ.get("latency_ms_mean")
    lat_p95 = summ.get("latency_ms_p95")
    mean_std = (met or {}).get("mean_std", {})
    per_stream_met = (met or {}).get("per_stream", {})
    per_stream_hota = []
    for i in range(int(cfg.get("streams", 4))):
        key = f"{exp_dir.name}_s{i}"
        if key in per_stream_met:
            seq_i = per_stream_met[key].get("seq", f"s{i}")
            per_stream_hota.append(f"{seq_i}:{per_stream_met[key]['HOTA']:.2f}")
    return {
        "exp": exp_dir.name,
        "seqs": cfg.get("seqs") or [cfg.get("seq", "-")],
        "source": cfg.get("source", "-"),
        "arch": arch,
        "k": k_val,
        "policy": pol_name,
        "batch_hist": json.dumps(summ.get("batch_hist", {}), separators=(",", ":")),
        "throughput_fps": summ.get("throughput_fps"),
        "drop_pct": round(100.0 * float(summ.get("drop_ratio", 0.0)), 2),
        "lat_mean_ms": lat_mean,
        "lat_p95_ms": lat_p95,
        "decode_ms": summ.get("decode_ms_per_frame"),
        "HOTA": mean_std.get("HOTA", {}).get("mean"),
        "MOTA": mean_std.get("MOTA", {}).get("mean"),
        "IDF1": mean_std.get("IDF1", {}).get("mean"),
        "per_stream_hota": ", ".join(per_stream_hota) if per_stream_hota else "-",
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
        "display_async": disp_st.get("async_display"),
    }


def _mermaid_block(row):
    src_note = (
        f"Source: {row['source']} (decode {_fmt(row['decode_ms'])} ms/f)"
        if row["source"] == "cv_file"
        else f"Source: {row['source']} (RAM)"
    )
    disp_note = (
        f"Display thread (async 30Hz): **{_fmt(row['display_bg_ms'])} ms/frame**"
        if row.get("display_async") and row.get("display_bg_ms") is not None
        else ""
    )
    tail = (
        f"Tổng chuỗi chính (detect tick): **{_fmt(row['total_pb_ms'])} ms** "
        f"| Trung bình trên mỗi frame xử lý: **{_fmt(row['total_pf_ms'])} ms/frame** "
        f"| `e2e p95`: **{_fmt(row['lat_p95_ms'], 1)} ms** | `batch_hist`: `{row['batch_hist']}`."
    )
    if disp_note:
        tail += f" ({disp_note})"
    return "\n".join([
        f"### Pipeline Nối tiếp — `{row['exp']}` ({src_note}, per-detect-tick / per-processed-frame)",
        "",
        "```mermaid",
        "flowchart LR",
        f'    PRE["1. Preprocess\\n{_fmt(row["pre_pb_ms"])} ms/batch\\n({_fmt(row["pre_pf_ms"])} ms/f)"]'
        f' --> INF["2. Inference\\n{_fmt(row["infer_pb_ms"])} ms/batch\\n({_fmt(row["infer_pf_ms"])} ms/f)"]'
        f' --> POST["3. Postprocess\\n{_fmt(row["post_pb_ms"])} ms/batch\\n({_fmt(row["post_pf_ms"])} ms/f)"]'
        f' --> OCS["4. OC-SORT\\n{_fmt(row["ocsort_pb_ms"])} ms/batch\\n({_fmt(row["ocsort_pf_ms"])} ms/f)"]'
        f' --> DISP["5. Display 2x2\\n{_fmt(row["display_pb_ms"])} ms/batch\\n({_fmt(row["display_pf_ms"])} ms/f)"]',
        "```",
        "",
        tail,
        "",
    ])


def summarize_dir(phase_dir):
    phase_dir = Path(phase_dir)
    rows_by_name = {}
    for child in sorted(phase_dir.iterdir()):
        if child.is_dir():
            row = _load_exp(child)
            if row is not None:
                rows_by_name[row["exp"]] = row
    ordered = [rows_by_name[n] for n in PREFERRED_ORDER if n in rows_by_name]
    for name, row in rows_by_name.items():
        if name not in PREFERRED_ORDER:
            ordered.append(row)

    csv_path = phase_dir / "summary_step2.csv"
    md_path = phase_dir / "summary_step2.md"

    fieldnames = [
        "exp", "source", "arch", "k", "batch_hist", "throughput_fps", "drop_pct",
        "lat_mean_ms", "lat_p95_ms", "HOTA", "MOTA", "IDF1", "per_stream_hota",
        "decode_ms", "pre_pb_ms", "infer_pb_ms", "post_pb_ms", "ocsort_pb_ms", "display_pb_ms", "total_pb_ms",
        "pre_pf_ms", "infer_pf_ms", "post_pf_ms", "ocsort_pf_ms", "display_pf_ms", "total_pf_ms",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in ordered:
            w.writerow(r)

    seq_title = "4 luồng"
    if ordered:
        seqs0 = ordered[0].get("seqs") or []
        if seqs0 and len(set(seqs0)) == 1:
            seq_title = f"{len(seqs0)} luồng `{seqs0[0]}`"
        elif seqs0:
            seq_title = f"{len(seqs0)} video (`{', '.join(seqs0)}`)"

    lines = [
        f"# Phase 11 — Bước 2 Summary ({seq_title}, Offset `0.3s`, Không GStreamer)",
        "",
        "## 1. Bảng Tổng hợp Độ chính xác & Hiệu năng",
        "",
        "| Exp | Source | Mode | k | Batch Hist | Throughput (FPS) | Drop (%) | Mean / p95 Lat (ms) | HOTA | MOTA | IDF1 | HOTA từng luồng |",
        "| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in ordered:
        lines.append(
            f"| `{r['exp']}` | `{r['source']}` | `{r['arch']}` | {r['k']} | `{r['batch_hist']}` | "
            f"{_fmt(r['throughput_fps'], 1)} | {_fmt(r['drop_pct'])} | "
            f"{_fmt(r['lat_mean_ms'], 1)} / {_fmt(r['lat_p95_ms'], 1)} | "
            f"{_fmt(r['HOTA'])} | {_fmt(r['MOTA'])} | {_fmt(r['IDF1'])} | {r['per_stream_hota']} |"
        )

    lines.extend([
        "",
        "## 2. Phân rã 5 Khâu Nối tiếp (ms/detect-tick và ms/processed-frame)",
        "",
        "| Exp | Decode (ms/f) | Preprocess (batch / f) | Inference (batch / f) | Postprocess (batch / f) | OC-SORT (batch / f) | Display 2x2 (batch / f) | Tổng nối tiếp (batch / f) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in ordered:
        lines.append(
            f"| `{r['exp']}` | {_fmt(r['decode_ms'])} | "
            f"{_fmt(r['pre_pb_ms'])} / {_fmt(r['pre_pf_ms'])} | "
            f"{_fmt(r['infer_pb_ms'])} / {_fmt(r['infer_pf_ms'])} | "
            f"{_fmt(r['post_pb_ms'])} / {_fmt(r['post_pf_ms'])} | "
            f"{_fmt(r['ocsort_pb_ms'])} / {_fmt(r['ocsort_pf_ms'])} | "
            f"{_fmt(r['display_pb_ms'])} / {_fmt(r['display_pf_ms'])} | "
            f"**{_fmt(r['total_pb_ms'])}** / {_fmt(r['total_pf_ms'])} |"
        )

    lines.extend(["", "## 3. Biểu đồ Pipeline Nối tiếp cho Phân tích Bước 4", ""])
    diagram_targets = [n for n in ("SEQ_PRE_k3", "SEQ_CV_k3") if n in rows_by_name]
    if not diagram_targets and ordered:
        diagram_targets = [ordered[0]["exp"]]
    for name in diagram_targets:
        lines.append(_mermaid_block(rows_by_name[name]))

    md_path.write_text("\n".join(lines) + "\n", newline="\n", encoding="utf-8")
    return csv_path, md_path


def main():
    ap = argparse.ArgumentParser(description="Summarize Phase 11 Step 2 experiments.")
    ap.add_argument("--dir", required=True, help="phase output directory (e.g. outputs/phase11_step2)")
    a = ap.parse_args()
    csv_path, md_path = summarize_dir(a.dir)
    print(f"Wrote {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
