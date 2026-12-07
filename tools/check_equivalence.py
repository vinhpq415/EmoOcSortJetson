"""Compare batched Kalman paths and proc0/proc1 equivalence on detection caches."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

from emo_ocsort import paths  # noqa: E402
from emo_ocsort.tracker import OCSortTracker  # noqa: E402
from bench_tracker import detections  # noqa: E402


def build_case(seed, kind, k, frames=100):
    dets = detections(seed=seed, frames=frames)
    if kind == "empty":
        return [d[:0] for d in dets]
    if kind == "single":
        return [d[:1] for d in dets]
    if kind == "gaps":
        # Drop the first five objects for a run, then let them reappear.
        return [np.concatenate((d[5:],), axis=0) if 25 <= i % 70 < 42 else d
                for i, d in enumerate(dets)]
    if kind == "detect":
        return dets
    return [d if i % (k + 1) == 0 else d[:0] for i, d in enumerate(dets)]


def run(dets, cfg, advance_every=0, sparse_k=None):
    tracker = OCSortTracker(**cfg)
    outputs = []
    for i, frame in enumerate(dets):
        if sparse_k is not None and i % (sparse_k + 1):
            out = tracker.skip()
        else:
            out = tracker.update(frame, (1080, 1920))
        outputs.append(out.copy())
        if advance_every and (i + 1) % advance_every == 0:
            tracker.advance((1, 2, 5, 10)[(i // advance_every) % 4])
    return outputs


def assert_same(reference, candidate, label):
    if len(reference) != len(candidate):
        raise AssertionError(f"{label}: frame count changed")
    for frame, (a, b) in enumerate(zip(reference, candidate)):
        if a.shape != b.shape:
            raise AssertionError(f"{label}: output shape differs at frame {frame}: {a.shape} != {b.shape}")
        if a.size and (not np.array_equal(a[:, 4], b[:, 4]) or
                       not np.allclose(a[:, :4], b[:, :4], rtol=0, atol=1e-6)):
            raise AssertionError(f"{label}: IDs or boxes differ at frame {frame}")


def normalize_mot_text(text):
    """Map arbitrary track IDs to sequential IDs by first appearance."""
    mapping = {}
    lines = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.split(",")
        identity = int(fields[1])
        mapping.setdefault(identity, len(mapping) + 1)
        fields[1] = str(mapping[identity])
        lines.append(",".join(fields))
    return "\n".join(lines) + ("\n" if lines else "")


def compare_mot_dirs(dir_a, dir_b, streams):
    """Compare raw/s<i>.txt after ID normalization across all streams."""
    mismatches = []
    for sid in range(streams):
        file_a = Path(dir_a) / "raw" / f"s{sid}.txt"
        file_b = Path(dir_b) / "raw" / f"s{sid}.txt"
        if not file_a.is_file() or not file_b.is_file():
            mismatches.append(f"s{sid}: missing raw MOT file")
            continue
        norm_a = normalize_mot_text(file_a.read_text(encoding="utf-8")).splitlines()
        norm_b = normalize_mot_text(file_b.read_text(encoding="utf-8")).splitlines()
        if norm_a != norm_b:
            first_diff = next(
                (
                    f"line {idx + 1}: proc0={la!r} vs proc1={lb!r}"
                    for idx, (la, lb) in enumerate(zip(norm_a, norm_b))
                    if la != lb
                ),
                f"line count {len(norm_a)} vs {len(norm_b)}",
            )
            mismatches.append(f"s{sid}: {first_diff}")
    return len(mismatches) == 0, mismatches


def check_kalman_equivalence(seeds):
    checked = 0
    for seed in seeds:
        for mode in ("V0", "V1", "V2"):
            for oru in (True, False):
                cfg = {"skip_mode": mode, "skip_oru": oru}
                for kind in ("detect", "sparse", "gaps", "empty", "single"):
                    for k in ((2, 3, 6) if kind == "sparse" else (3,)):
                        dets = build_case(seed, kind, k)
                        cadence = k if kind == "sparse" else None
                        ref = run(dets, {**cfg, "vectorized": False}, advance_every=17, sparse_k=cadence)
                        got = run(dets, {**cfg, "vectorized": True}, advance_every=17, sparse_k=cadence)
                        assert_same(ref, got, f"seed={seed},mode={mode},oru={oru},case={kind},k={k}")
                        checked += 1
    print(f"equivalence passed: {checked} scenarios")


def _extract_metrics(metrics_path):
    if not metrics_path.is_file():
        return None
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    agg = data.get("mean_std", {})
    return {m: agg.get(m, {}).get("mean") for m in ("HOTA", "IDSW", "FP", "FN")}


def check_proc_cache_equivalence(args):
    out_phase = paths.output_root() / args.phase
    out_phase.mkdir(parents=True, exist_ok=True)
    results = []
    all_ok = True
    for k in args.ks:
        exp_dirs = {}
        metrics_by_proc = {}
        for proc in (0, 1):
            exp = f"EQ_OFF_B3_k{k}__proc{proc}"
            cmd = [
                sys.executable, str(ROOT / "tools" / "run_multi.py"),
                "--phase", args.phase, "--exp", exp, "--seq", args.seq,
                "--mode", "offline", "--streams", str(args.streams),
                "--offsets", *map(str, args.offsets[:args.streams]),
                "--use_cache", "--policy", "periodic_est", "--k", str(k),
                "--skip_oru", "False", "--async_gpu", "1", "--cuda_graph", "0",
                "--switch_interval", "0", "--tracker_procs", str(proc),
            ]
            if args.max_frames is not None:
                cmd.extend(["--max_frames", str(args.max_frames)])
            if args.skip_eval:
                cmd.append("--skip_eval")
            subprocess.run(cmd, cwd=ROOT, check=True)
            exp_dir = out_phase / exp
            exp_dirs[proc] = exp_dir
            metrics_by_proc[proc] = _extract_metrics(exp_dir / "metrics.json")

        mot_match, mismatches = compare_mot_dirs(exp_dirs[0], exp_dirs[1], args.streams)
        m0, m1 = metrics_by_proc[0], metrics_by_proc[1]
        metrics_match = True
        deltas = {}
        if m0 is not None and m1 is not None:
            for key in ("HOTA", "IDSW", "FP", "FN"):
                deltas[key] = round(float(m1[key] - m0[key]), 4)
                if m0[key] != m1[key]:
                    metrics_match = False
        ok = mot_match and metrics_match
        all_ok = all_ok and ok
        results.append({
            "k": k,
            "mot_match_after_id_map": mot_match,
            "mot_mismatches": mismatches,
            "proc0_metrics": m0,
            "proc1_metrics": m1,
            "metric_deltas_proc1_minus_proc0": deltas,
            "pass": ok,
        })

    lines = [
        f"# Kiểm tra tương đương proc0/proc1 trên detection cache ({args.seq}, offline, {args.streams} luồng)",
        "",
        "| k | MOT khớp (sau ánh xạ ID) | HOTA (proc0 / proc1) | IDSW (proc0 / proc1) | FP (proc0 / proc1) | FN (proc0 / proc1) | Kết quả |",
        "|---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    for row in results:
        m0, m1 = row["proc0_metrics"], row["proc1_metrics"]
        if m0 and m1:
            hota = f"{m0['HOTA']:.3f} / {m1['HOTA']:.3f}"
            idsw = f"{m0['IDSW']:.1f} / {m1['IDSW']:.1f}"
            fp = f"{m0['FP']:.1f} / {m1['FP']:.1f}"
            fn = f"{m0['FN']:.1f} / {m1['FN']:.1f}"
        else:
            hota = idsw = fp = fn = "—"
        lines.append(
            f"| {row['k']} | {'Có' if row['mot_match_after_id_map'] else 'Không'} | "
            f"{hota} | {idsw} | {fp} | {fn} | {'ĐẠT' if row['pass'] else 'KHÔNG ĐẠT'} |"
        )
    report_md = out_phase / "proc_equivalence.md"
    report_json = out_phase / "proc_equivalence.json"
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    report_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(report_md.read_text(encoding="utf-8"), end="")
    if not all_ok:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("kalman", "proc", "all"), default="kalman")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 73, 1729])
    parser.add_argument("--seq", default="VNTraffic")
    parser.add_argument("--phase", default="proc_equivalence")
    parser.add_argument("--streams", type=int, default=4)
    parser.add_argument("--offsets", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75])
    parser.add_argument("--ks", type=int, nargs="+", default=[2, 3, 6])
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--skip_eval", action="store_true")
    args = parser.parse_args()

    if args.mode in ("kalman", "all"):
        check_kalman_equivalence(args.seeds)
    if args.mode in ("proc", "all"):
        check_proc_cache_equivalence(args)


if __name__ == "__main__":
    main()
