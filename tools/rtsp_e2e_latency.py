"""End-to-end latency of an RTSP run: publisher send time -> Jetson arrival (and -> result).

Needs
  * a run with --frame_tag 1 (tagged video, writes rtsp_arrivals_s<i>.csv),
  * the publisher manifest written by tools/rtsp_publish.sh / .ps1 (start time of each stream),
  * the clock offset between the two machines (receiver clock - publisher clock, ms),
    e.g. from `chronyc tracking` when the Jetson syncs to the PC, or 0 if both sync to the
    same NTP server and you accept a few ms of error.

How the send time is estimated
  ffmpeg -re sends file frame n of loop L at   T_start + (L * period + n) / fps
  (T_start = manifest start time of that stream). The loop L of the first received frame is the
  one that makes the arrival closest in time; later frames follow from the tag index.
  ffmpeg start-up adds a constant bias (typically tens to a few hundred ms): measure it once with
  --calibrate (receiver on the same LAN with a clean link) or report latency differences between
  network profiles, which cancel the bias.

    python tools/rtsp_e2e_latency.py --exp_dir outputs/<phase>/<exp> --manifest publish_manifest.json \
        --clock_offset_ms 0 [--bias_ms 0]

Writes <exp_dir>/e2e_latency.json and prints a short table.
"""
import argparse
import csv
import json
import math
from pathlib import Path


def _pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return s[int(k)]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _stats(vals):
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "mean": round(sum(vals) / len(vals), 2), "p50": round(_pct(vals, 50), 2),
            "p95": round(_pct(vals, 95), 2), "p99": round(_pct(vals, 99), 2), "max": round(max(vals), 2),
            "min": round(min(vals), 2)}


def read_arrivals(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("file_idx"):
                continue  # tag not decoded for this frame
            rows.append({"idx": int(r["idx"]), "file_idx": int(r["file_idx"]),
                         "global_idx": int(r["global_idx"]), "wall": float(r["wall_time_s"])})
    return rows


def send_times(rows, t_start, fps, period, clock_offset_s):
    """Estimated publisher send time (publisher clock) for each arrival row."""
    if not rows:
        return []
    first = rows[0]
    recv_pub_clock = first["wall"] - clock_offset_s
    elapsed_frames = (recv_pub_clock - t_start) * fps
    loop0 = max(0, round((elapsed_frames - first["file_idx"]) / float(period)))
    base_abs = loop0 * period + first["file_idx"] - first["global_idx"]
    return [t_start + (base_abs + r["global_idx"]) / fps for r in rows]


def e2e_for_stream(rows, t_start, fps, period, clock_offset_ms=0.0, bias_ms=0.0):
    off = clock_offset_ms / 1000.0
    sends = send_times(rows, t_start, fps, period, off)
    return [1e3 * (r["wall"] - off - s) - bias_ms for r, s in zip(rows, sends)]


def load_processed_latency(exp_dir):
    """(sid, frame_1based) -> processing latency ms, from frame_events.jsonl (runs with --sysmon 1)."""
    p = Path(exp_dir) / "frame_events.jsonl"
    out = {}
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("type") == "processed" and e.get("latency_ms") is not None:
            out[(int(e["sid"]), int(e["frame"]))] = float(e["latency_ms"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp_dir", required=True)
    ap.add_argument("--manifest", required=True, help="publish_manifest.json from rtsp_publish.sh/.ps1")
    ap.add_argument("--clock_offset_ms", type=float, default=0.0,
                    help="receiver clock minus publisher clock, ms")
    ap.add_argument("--bias_ms", type=float, default=0.0, help="constant publisher start-up bias to subtract")
    ap.add_argument("--calibrate", action="store_true",
                    help="report the minimum arrival e2e as the bias estimate (use on a clean, idle link)")
    a = ap.parse_args()

    exp = Path(a.exp_dir)
    cfg = json.loads((exp / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8-sig"))  # PowerShell writes a BOM
    streams = manifest.get("streams", {})
    urls = cfg.get("rtsp_urls") or []
    fps_list = cfg.get("fps_per_stream") or [cfg.get("fps", 30.0)] * len(urls)
    period_cfg = (cfg.get("rtsp") or {}).get("frame_tag_period")
    proc_lat = load_processed_latency(exp)

    result = {"exp": exp.name, "manifest": str(a.manifest), "clock_offset_ms": a.clock_offset_ms,
              "bias_ms": a.bias_ms, "per_stream": {}}
    all_arr, all_done = [], []
    for sid, url in enumerate(urls):
        name = str(url).rstrip("/").split("/")[-1]
        arr_path = exp / f"rtsp_arrivals_s{sid}.csv"
        if name not in streams or not arr_path.is_file():
            result["per_stream"][name] = {"error": "missing manifest entry or arrivals file"}
            continue
        m = streams[name]
        fps = float(m.get("fps") or fps_list[sid])
        period = int(m.get("frames") or period_cfg or 0)
        if period <= 0:
            result["per_stream"][name] = {"error": "unknown loop period (frames)"}
            continue
        rows = read_arrivals(arr_path)
        e2e = e2e_for_stream(rows, float(m["start_epoch_s"]), fps, period, a.clock_offset_ms, a.bias_ms)
        done = [v + proc_lat[(sid, r["idx"] + 1)] for v, r in zip(e2e, rows) if (sid, r["idx"] + 1) in proc_lat]
        all_arr += e2e
        all_done += done
        result["per_stream"][name] = {"sid": sid, "arrival_e2e_ms": _stats(e2e), "result_e2e_ms": _stats(done)}
    result["all"] = {"arrival_e2e_ms": _stats(all_arr), "result_e2e_ms": _stats(all_done)}
    if a.calibrate and all_arr:
        result["bias_estimate_ms"] = round(min(all_arr), 2)
    (exp / "e2e_latency.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"{'stream':<10} {'arrival mean/p95 (ms)':>24} {'result mean/p95 (ms)':>24}")
    for name, s in result["per_stream"].items():
        if "error" in s:
            print(f"{name:<10} {s['error']}")
            continue
        a_s, d_s = s["arrival_e2e_ms"], s["result_e2e_ms"]
        fmt = lambda x: f"{x.get('mean', '-')}/{x.get('p95', '-')}"  # noqa: E731
        print(f"{name:<10} {fmt(a_s):>24} {fmt(d_s):>24}")
    if "bias_estimate_ms" in result:
        print(f"bias estimate (min arrival e2e): {result['bias_estimate_ms']} ms")
    print(f"wrote {exp / 'e2e_latency.json'}")


if __name__ == "__main__":
    main()
