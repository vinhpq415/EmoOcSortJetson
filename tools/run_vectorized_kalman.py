"""Run the vectorized Kalman equivalence, microbenchmarks, and optional Orin pipeline."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from emo_ocsort import paths  # noqa: E402


def run(command):
    print("\n$ " + " ".join(map(str, command)), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def compare_offline_metrics(phase):
    baseline = paths.output_root() / "jetson_trt" / "OFF_B3_k3_fast" / "metrics.json"
    vectorized = paths.output_root() / phase / "OFF_B3_k3_fast" / "metrics.json"
    if not baseline.is_file():
        raise FileNotFoundError(f"Baseline metrics are missing: {baseline}")
    if not vectorized.is_file():
        raise FileNotFoundError(f"Vectorized metrics are missing: {vectorized}")
    base_rows = json.loads(baseline.read_text())["per_stream"]
    vec_rows = json.loads(vectorized.read_text())["per_stream"]
    if base_rows.keys() != vec_rows.keys():
        raise AssertionError("Offline baseline and vectorized runs contain different stream IDs")
    fields = ("HOTA", "IDSW", "FP", "FN")
    differences = []
    for stream in base_rows:
        for field in fields:
            before, after = base_rows[stream][field], vec_rows[stream][field]
            if before != after:
                differences.append(f"{stream} {field}: baseline={before}, vectorized={after}")
    if differences:
        raise AssertionError("Offline metrics changed:\n" + "\n".join(differences))
    print(f"Offline metrics match baseline for {len(base_rows)} streams (HOTA, IDSW, FP, FN).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=5, help="microbenchmark repetitions")
    parser.add_argument("--frames", type=int, default=240, help="synthetic sequence length")
    parser.add_argument("--replay", type=Path, help="optional detection-cache .npz used by every benchmark")
    parser.add_argument("--orin", action="store_true", help="also run the Phase 4 Orin matrix and compare offline metrics")
    parser.add_argument("--phase", default="jetson_trt_vec", help="output phase for the optional Orin matrix")
    parser.add_argument("--skip-equivalence", action="store_true", help="skip the equivalence scenarios")
    parser.add_argument("--skip-benchmarks", action="store_true", help="skip all four microbenchmarks")
    args = parser.parse_args()

    if not args.skip_equivalence:
        run([sys.executable, ROOT / "tools" / "check_equivalence.py"])

    if not args.skip_benchmarks:
        result_dir = Path("outputs/bench_tracker")
        for k in (3, 6):
            for vectorized in (False, True):
                suffix = "vec" if vectorized else "base"
                command = [sys.executable, ROOT / "tools" / "bench_tracker.py",
                           "--repeat", str(args.repeat), "--frames", str(args.frames), "--k", str(k),
                           "--output", result_dir / f"{suffix}_k{k}.json",
                           "--references", result_dir / f"{suffix}_k{k}_refs.json"]
                if args.replay:
                    command.extend(["--replay", args.replay])
                if vectorized:
                    command.append("--vectorized")
                run(command)

    if args.orin:
        run([sys.executable, ROOT / "tools" / "run_phase4.py", "rt1", "ksweep", "off7",
             "--phase", args.phase, "--vectorized", "--force"])
        run([sys.executable, ROOT / "tools" / "summarize_multi.py", "--phase", args.phase])
        compare_offline_metrics(args.phase)
    elif not args.skip_benchmarks or not args.skip_equivalence:
        print("Local equivalence and benchmarks complete. Add --orin on the Jetson to run Phase 4 and compare HOTA/IDSW/FP/FN.")


if __name__ == "__main__":
    main()
