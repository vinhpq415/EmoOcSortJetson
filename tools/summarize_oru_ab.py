"""Tổng hợp đối chiếu A/B --skip_oru False (fast) vs --skip_oru True (exact)."""
import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from emo_ocsort import paths  # noqa: E402

EXP_RE = re.compile(r"^(?P<base>.+?)__oru_(?P<oru>fast|exact)(?:__r(?P<rep>\d+))?$")


def _mean(vals):
    clean = [float(v) for v in vals if v is not None]
    return statistics.mean(clean) if clean else None


def _fmt(v, nd=2, signed=False):
    if v is None:
        return "—"
    return f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"


def _diff(a, b):
    if a is None or b is None:
        return None
    return a - b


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

    grouped = defaultdict(lambda: {"fast": [], "exact": []})
    for exp_dir in sorted(p for p in phase_dir.iterdir() if p.is_dir()):
        m = EXP_RE.match(exp_dir.name)
        if not m or not (exp_dir / "summary.json").exists():
            continue
        s = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))
        mt = json.loads((exp_dir / "metrics.json").read_text(encoding="utf-8")) if (exp_dir / "metrics.json").exists() else {}
        ms = mt.get("mean_std", {})
        msp = s.get("ms_per_processed_frame", {})
        grouped[m.group("base")][m.group("oru")].append({
            "drop_pct": 100.0 * s.get("drop_ratio", 0.0),
            "fps": s.get("throughput_fps"),
            "p95": s.get("latency_ms_p95"),
            "est_ms": msp.get("est"),
            "track_ms": msp.get("track"),
            "HOTA": (ms.get("HOTA") or {}).get("mean"),
            "AssA": (ms.get("AssA") or {}).get("mean"),
            "IDF1": (ms.get("IDF1") or {}).get("mean"),
            "IDSW": (ms.get("IDSW") or {}).get("mean"),
        })

    lines = [
        f"# So sánh A/B ORU (`--skip_oru False` fast vs `--skip_oru True` exact) — {args.phase}",
        "",
        "> Cột `Δ (exact - fast)`: dương ở HOTA/AssA/IDF1 là ORU gốc chính xác hơn; dương ở IDSW/est/track/p95/drop là ORU gốc tốn hơn.",
        "",
        "## 1. Bảng đối chiếu cặp (Offline cache & Real-time Orin)",
        "",
        "| Cấu hình | n | HOTA (fast → exact) | ΔHOTA | ΔAssA | ΔIDF1 | ΔIDSW | est ms (fast → exact) | track ms (fast → exact) | p95 ms (fast → exact) | drop% (fast → exact) |",
        "|---|---:|---|---:|---:|---:|---:|---|---|---|---|",
    ]
    for base in sorted(grouped):
        f_rows = grouped[base]["fast"]
        e_rows = grouped[base]["exact"]
        n = min(len(f_rows), len(e_rows)) if (f_rows and e_rows) else max(len(f_rows), len(e_rows))
        f = {k: _mean([r[k] for r in f_rows]) for k in ("drop_pct", "fps", "p95", "est_ms", "track_ms", "HOTA", "AssA", "IDF1", "IDSW")}
        e = {k: _mean([r[k] for r in e_rows]) for k in ("drop_pct", "fps", "p95", "est_ms", "track_ms", "HOTA", "AssA", "IDF1", "IDSW")}
        lines.append(
            f"| {base} | {n} | {_fmt(f['HOTA'])} → {_fmt(e['HOTA'])} | {_fmt(_diff(e['HOTA'], f['HOTA']), 2, True)} | "
            f"{_fmt(_diff(e['AssA'], f['AssA']), 2, True)} | {_fmt(_diff(e['IDF1'], f['IDF1']), 2, True)} | "
            f"{_fmt(_diff(e['IDSW'], f['IDSW']), 1, True)} | "
            f"{_fmt(f['est_ms'], 3)} → {_fmt(e['est_ms'], 3)} | {_fmt(f['track_ms'], 3)} → {_fmt(e['track_ms'], 3)} | "
            f"{_fmt(f['p95'], 1)} → {_fmt(e['p95'], 1)} | {_fmt(f['drop_pct'], 2)} → {_fmt(e['drop_pct'], 2)} |"
        )

    fast_b = phase_dir / "bench_tracker_oru_fast.json"
    exact_b = phase_dir / "bench_tracker_oru_exact.json"
    if fast_b.exists() and exact_b.exists():
        fb = {r["k"]: r for r in json.loads(fast_b.read_text(encoding="utf-8"))}
        eb = {r["k"]: r for r in json.loads(exact_b.read_text(encoding="utf-8"))}
        lines.extend([
            "",
            "## 2. Micro-benchmark thuần tracker (`bench_tracker.py`, k = 1..6)",
            "",
            "| k | skip mean ms (fast → exact) | Δskip% | update mean ms (fast → exact) | Δupdate% | live_tracks mean (fast → exact) |",
            "|---:|---|---:|---|---:|---|",
        ])
        for k in sorted(set(fb) & set(eb)):
            fs, es = fb[k]["skip"]["mean_ms"], eb[k]["skip"]["mean_ms"]
            fu, eu = fb[k]["update"]["mean_ms"], eb[k]["update"]["mean_ms"]
            d_skip = 100.0 * (es - fs) / max(fs, 1e-6)
            d_upd = 100.0 * (eu - fu) / max(fu, 1e-6)
            fl = (fb[k].get("live_tracks") or {}).get("mean")
            el = (eb[k].get("live_tracks") or {}).get("mean")
            lines.append(
                f"| {k} | {_fmt(fs, 3)} → {_fmt(es, 3)} | {_fmt(d_skip, 1, True)}% | "
                f"{_fmt(fu, 3)} → {_fmt(eu, 3)} | {_fmt(d_upd, 1, True)}% | "
                f"{_fmt(fl, 1)} → {_fmt(el, 1)} |"
            )

    dst = Path(args.output) if args.output else phase_dir / "oru_ab_summary.md"
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(dst)


if __name__ == "__main__":
    main()
