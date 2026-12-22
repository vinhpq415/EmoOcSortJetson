"""Clip a tracker result file (MOT format) to the sequence's GT eval range.

VNTraffic keeps frames 1..500 (video has 510 frames); AICC22-Custom keeps 3..200
(frames 1-2 have no GT, predictions there would count as false positives).

Usage:
    python tools/filter_preds.py --seq VNTraffic --inp raw.txt --out data/VNTraffic.txt
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emo_ocsort import paths  # noqa: E402

DEFAULT_META = str(paths.sequences_json())


def _seq_meta(seq, meta_path=DEFAULT_META):
    return json.loads(Path(meta_path).read_text())["sequences"][seq]


def eval_range(seq, meta_path=DEFAULT_META):
    return _seq_meta(seq, meta_path)["eval_range"]


def _load_roi_mask(meta, meta_path):
    roi_rel = meta.get("roi_mask")
    if not roi_rel:
        return None
    roi_path = Path(roi_rel)
    if not roi_path.is_absolute():
        roi_path = Path(meta_path).resolve().parent / roi_path
    if not roi_path.is_file():
        raise FileNotFoundError(f"ROI mask not found: {roi_path}")
    import cv2
    mask = cv2.imread(str(roi_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"cannot read ROI mask: {roi_path}")
    return mask


def _in_roi(mask, x, y, w, h):
    mh, mw = mask.shape[:2]
    xc = int(round(x + w / 2.0))
    yc = int(round(y + h / 2.0))
    xc = max(0, min(mw - 1, xc))
    yc = max(0, min(mh - 1, yc))
    return int(mask[yc, xc]) > 127


def filter_file(inp, out, seq, meta_path=DEFAULT_META):
    meta = _seq_meta(seq, meta_path)
    lo, hi = meta["eval_range"]
    mask = _load_roi_mask(meta, meta_path)
    kept = removed = 0
    lines = []
    for line in Path(inp).read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split(",")
        fr = int(float(parts[0]))
        if not (lo <= fr <= hi):
            removed += 1
            continue
        if mask is not None and len(parts) >= 6:
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            if not _in_roi(mask, x, y, w, h):
                removed += 1
                continue
        lines.append(line)
        kept += 1
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("\n".join(lines) + ("\n" if lines else ""), newline="\n")
    return kept, removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", default=DEFAULT_META)
    a = ap.parse_args()
    kept, removed = filter_file(a.inp, a.out, a.seq, a.meta)
    print(f"{a.seq}: kept {kept} rows, removed {removed} rows outside eval range {eval_range(a.seq, a.meta)}")


if __name__ == "__main__":
    main()
