#!/usr/bin/env bash
# Ghép cứng 2 video bất kỳ đặt cạnh nhau (Side-by-Side H.264 MP4), tự động chuẩn hoá kích thước.
# Cách dùng:
#   bash tools/make_side_by_side.sh <video_trai.mp4> <video_phai.mp4> <output.mp4> [tieu_de_trai] [tieu_de_phai]

set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Cách dùng: bash $0 <video_trai.mp4> <video_phai.mp4> <output.mp4> [tieu_de_trai] [tieu_de_phai]"
  exit 1
fi

LEFT_VID="$1"
RIGHT_VID="$2"
OUT_VID="$3"
LEFT_TITLE="${4:-GROUND TRUTH}"
RIGHT_TITLE="${5:-TEST RESULT}"
PANEL_W="${PANEL_W:-960}"
PANEL_H="${PANEL_H:-540}"

mkdir -p "$(dirname "$OUT_VID")"

ffmpeg -y -loglevel error \
  -i "$LEFT_VID" -i "$RIGHT_VID" \
  -filter_complex "\
    [0:v]scale=${PANEL_W}:${PANEL_H},pad=iw:ih+36:0:36:color=0x131a26,\
    drawtext=expansion=none:text='${LEFT_TITLE}':fontcolor=0x10b981:fontsize=20:x=16:y=9[l];\
    [1:v]scale=${PANEL_W}:${PANEL_H},pad=iw:ih+36:0:36:color=0x131a26,\
    drawtext=expansion=none:text='${RIGHT_TITLE}':fontcolor=0x38bdf8:fontsize=20:x=16:y=9[r];\
    [l][r]hstack=inputs=2,drawbox=x=$((PANEL_W - 1)):y=0:w=2:h=ih:color=0x334155@1:t=fill[v]" \
  -map "[v]" -c:v libx264 -preset fast -crf 22 -pix_fmt yuv420p -movflags +faststart \
  "$OUT_VID"

echo "Đã xuất video ghép đôi: $OUT_VID ($(du -h "$OUT_VID" | cut -f1))"
