"""Tổng hợp kết quả Phép thử A: so sánh độ phân giải (384x640 vs 1088x1920, tuỳ chọn 640x1280)."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from emo_ocsort import paths  # noqa: E402


def _fmt(v, nd=2):
    if v is None:
        return "—"
    return f"{float(v):.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", required=True)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    out_root = Path(args.output_root) if args.output_root else paths.output_root()
    phase_dir = out_root / args.phase
    if not phase_dir.is_dir():
        raise SystemExit(f"Không tìm thấy thư mục phase: {phase_dir}")

    lines = [
        f"# So sánh độ phân giải 1 luồng — {args.phase}",
        "",
        "## 1. Detector breakdown (batch 1, VNTraffic)",
        "",
        "| Độ phân giải | Mode | Pre (ms) | Infer (ms) | Post (ms) | Tổng (ms) | FPS | IoU mean (CPU vs GPU) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for bd_file in sorted(phase_dir.glob("detect_breakdown_*.json")):
        bd = json.loads(bd_file.read_text(encoding="utf-8"))
        hw = bd.get("input_hw", [])
        res_label = f"{hw[0]}x{hw[1]}" if len(hw) == 2 else bd_file.stem.replace("detect_breakdown_", "")
        iou = (bd.get("accuracy_comparison") or {}).get("iou_mean")
        for mode in ("cpu", "gpu"):
            b1 = (bd.get("modes", {}).get(mode) or {}).get("1")
            if not b1:
                continue
            st = b1["stages"]
            lines.append(
                f"| {res_label} | {mode.upper()} | {_fmt(st['pre_total']['mean_ms'])} | "
                f"{_fmt(st['infer']['mean_ms'])} | {_fmt(st['post_total']['mean_ms'])} | "
                f"{_fmt(st['total']['mean_ms'])} | {_fmt(b1.get('fps'), 1)} | "
                f"{_fmt(iou, 4) if mode == 'gpu' else '—'} |"
            )

    lines.extend([
        "",
        "## 2. Kết quả tracking 1 luồng (HOTA vs Latency)",
        "",
        "| Thí nghiệm | Seq | Input HW | Mode | Policy | GPU pre/post | drop% | FPS | det b1 (ms) | p95 (ms) | HOTA | DetA | AssA | FN | IDSW | PSS max (MB) |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for exp_dir in sorted(p for p in phase_dir.iterdir() if p.is_dir()):
        summ_p = exp_dir / "summary.json"
        cfg_p = exp_dir / "config.json"
        if not summ_p.exists() or not cfg_p.exists():
            continue
        s = json.loads(summ_p.read_text(encoding="utf-8"))
        c = json.loads(cfg_p.read_text(encoding="utf-8"))
        m = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8")) if (exp_dir / "metrics.json").exists() else {}
        sm = json.loads((exp_dir / "sysmon.json").read_text(encoding="utf-8")) if (exp_dir / "sysmon.json").exists() else {}
        ms = m.get("mean_std", {})
        hw = c.get("input_hw", [384, 640])
        pol = c.get("policy", {})
        pol_str = "B1" if pol.get("name") == "none" else f"{pol.get('name')} k={pol.get('k')}"
        gpu_pp = f"{int(bool(c.get('gpu_preprocess')))}/{int(bool(c.get('gpu_postprocess')))}"
        det_b1 = (s.get("det_ms_per_batch") or {}).get("1")
        pss = (sm.get("mem") or {}).get("total_pss_mb_max")
        if pss is None:
            pss = ((sm.get("memory") or {}).get("total_pss_mb") or {}).get("max")
        lines.append(
            f"| {exp_dir.name} | {c.get('seq', '—')} | {hw[0]}x{hw[1]} | {c.get('mode', '—')} | {pol_str} | {gpu_pp} | "
            f"{_fmt(100.0 * s.get('drop_ratio', 0.0), 2)} | {_fmt(s.get('throughput_fps'), 1)} | "
            f"{_fmt(det_b1, 2)} | {_fmt(s.get('latency_ms_p95'), 1)} | "
            f"{_fmt((ms.get('HOTA') or {}).get('mean'), 2)} | {_fmt((ms.get('DetA') or {}).get('mean'), 2)} | "
            f"{_fmt((ms.get('AssA') or {}).get('mean'), 2)} | {_fmt((ms.get('FN') or {}).get('mean'), 0)} | "
            f"{_fmt((ms.get('IDSW') or {}).get('mean'), 1)} | {_fmt(pss, 1)} |"
        )

    dst = Path(args.output) if args.output else phase_dir / "resolution_compare.md"
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(dst)


if __name__ == "__main__":
    main()
