"""Multi-stream experiment matrix: 4 staggered copies of VNTraffic on one GPU.

Production defaults of tools/run_multi.py: periodic_est k=2, skip_oru=False, tracker_procs=1 (falls back
to 0 for --policy ncc / --async_gpu 0), gpu_preprocess=1, gpu_postprocess=1, async GPU/CPU overlap,
closed-form advance over dropped frames, dropped frames not counted toward k, CUDA-graph forward
(PyTorch weights; TensorRT engines need none) and a 0.5 ms GIL switch interval.
B1 baselines pass --policy none explicitly so matrix behavior remains identical.

Groups
  rt1     real-time, 1 stream, B1 (reference without overload)
  ksweep  real-time, 4 streams: B1, B3 k2..k6 (fast ORU), NCC 0.75 k4/k6 (fast ORU)
  o7      real-time B3 k3 / k6 with CUDA graph and/or switch interval off (PyTorch weights only)
  off7    offline (no drops): B1, B3 k3, B3 k6 (default / without O7 / synchronous)

    python tools/run_phase4.py rt1 ksweep off7 --phase jetson_trt
    python tools/summarize_multi.py --phase jetson_trt
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from emo_ocsort import paths  # noqa: E402

B3 = lambda k: ["--policy", "periodic_est", "--k", str(k)]  # noqa: E731
NCC = lambda th, k: ["--policy", "ncc", "--k", str(k), "--sim_thresh", str(th)]  # noqa: E731
FAST = ["--skip_oru", "False"]
OFF = ["--mode", "offline"]
NO_O7 = ["--cuda_graph", "0", "--switch_interval", "0"]


def rt1():
    yield "RT1_B1", ["--streams", "1", "--offsets", "0", "--policy", "none"]


def ksweep():
    yield "RT_B1", ["--policy", "none"]
    for k in (2, 3, 4, 5, 6):
        yield f"RT_B3_k{k}_fast", B3(k) + FAST
    yield "RT_NCC0.75_k4_fast", NCC(0.75, 4) + FAST
    yield "RT_NCC0.75_k6_fast", NCC(0.75, 6) + FAST


def o7():
    for k in (3, 6):
        yield f"O7_B3_k{k}_fast_none", B3(k) + FAST + NO_O7
        yield f"O7_B3_k{k}_fast_graphonly", B3(k) + FAST + ["--switch_interval", "0"]
        yield f"O7_B3_k{k}_fast_switchonly", B3(k) + FAST + ["--cuda_graph", "0"]


def off7():
    yield "OFF_B1", OFF + ["--policy", "none"]
    yield "OFF_B3_k3_fast", OFF + B3(3) + FAST
    yield "OFF_B3_k6_fast", OFF + B3(6) + FAST
    yield "OFF_B3_k6_fast_noO7", OFF + B3(6) + FAST + NO_O7
    yield "OFF_B3_k6_fast_sync", OFF + B3(6) + FAST + ["--async_gpu", "0"]


def ab_b3k3():
    yield "RT_B3_k3_fast", B3(3) + FAST


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+", choices=["rt1", "ksweep", "o7", "off7", "ab_b3k3"])
    ap.add_argument("--phase", default="multi", help="output subfolder under EMO_OUTPUT_ROOT")
    ap.add_argument("--seq", default="VNTraffic", help="sequence name from sequences.json")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--vectorized", action="store_true", help="enable the opt-in batched OC-SORT Kalman path")
    ap.add_argument("--sysmon", type=int, choices=[0, 1], default=0)
    ap.add_argument("--sysmon_interval", type=float, default=0.5)
    ap.add_argument("--long_window_s", type=float, default=60.0)
    ap.add_argument("--temp_threshold_c", type=float, default=80.0)
    ap.add_argument("--repeat", type=int, default=1, help="repeat configurations; paired tracker modes alternate each round")
    ap.add_argument("--tracker_procs", choices=["0", "1", "both"], default=None,
                    help="override tracker mode, or run paired A/B in alternating 0,1 / 1,0 order")
    a = ap.parse_args()
    if a.repeat < 1:
        ap.error("--repeat must be >= 1")
    if a.sysmon_interval <= 0 or a.long_window_s <= 0 or a.temp_threshold_c < 0:
        ap.error("--sysmon_interval and --long_window_s must be positive; --temp_threshold_c non-negative")
    gens = {"rt1": rt1, "ksweep": ksweep, "o7": o7, "off7": off7, "ab_b3k3": ab_b3k3}
    configs = [item for g in a.groups for item in gens[g]()]
    modes = [int(a.tracker_procs)] if a.tracker_procs in ("0", "1") else ([0, 1] if a.tracker_procs == "both" else [None])
    for repeat_i in range(a.repeat):
        round_modes = modes if repeat_i % 2 == 0 else list(reversed(modes))
        for original_exp, args in configs:
            for mode in round_modes:
                if mode == 1 and ("--policy" in args and args[args.index("--policy") + 1] == "ncc" or
                                  "--async_gpu" in args and args[args.index("--async_gpu") + 1] == "0"):
                    print(f"[skip] {original_exp} tracker_procs=1 is unsupported")
                    continue
                exp = original_exp
                if a.seq != "VNTraffic":
                    exp = f"{a.seq}_{exp}"
                if mode is not None:
                    exp += f"__proc{mode}"
                if a.repeat > 1:
                    exp += f"__r{repeat_i + 1}"
                if (paths.output_root() / a.phase / exp / "metrics.json").exists() and not a.force:
                    print(f"[skip] {exp} (done)")
                    continue
                print(f"[run ] {exp}: {' '.join(args)}", flush=True)
                vectorized = ["--vectorized", "True"] if a.vectorized else []
                process_mode = ["--tracker_procs", str(mode)] if mode is not None else []
                sysmon = ["--sysmon", str(a.sysmon), "--sysmon_interval", str(a.sysmon_interval),
                          "--long_window_s", str(a.long_window_s),
                          "--temp_threshold_c", str(a.temp_threshold_c)]
                r = subprocess.run([sys.executable, str(ROOT / "tools" / "run_multi.py"), "--phase", a.phase,
                                    "--seq", a.seq,
                                    "--exp", exp, *args, *vectorized, *process_mode, *sysmon],
                                   capture_output=True, text=True)
                keep = [l for l in r.stdout.splitlines() if l.startswith(f"[{exp}]") and "stream {" not in l]
                print("\n".join(keep) if r.returncode == 0 else r.stdout[-3000:] + r.stderr[-3000:], flush=True)
                if r.returncode != 0:
                    raise SystemExit(f"{exp} failed")


if __name__ == "__main__":
    main()
