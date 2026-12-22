# HANDOFF — EmoOcSortJetson (Phase 11 Complete)
Branch: `main` (Phase 11 merged)

## Goal
Phase 11: Re-architect & validate 4-stream realtime vehicle tracking on Jetson Orin AGX (`NVDEC -> GPU pre/TRT/post -> OC-SORT -> NVENC 2x2`) across urban (`VNTraffic`, 17s/83s/350s) and unlooped highway (`GRAM-RTM M-30-HD`, 75s/313s) footage, resolving Kalman skip scale-lag, aspect-ratio distortion, and batch resonance.

## State
- **Done — Stage 1 & 2 (`VNTraffic` 17s, `outputs/phase11_step2/` & `outputs/phase11_step4_gst/`):** Full GStreamer `gst_file` (`360x640`) + `gst_nvenc` cut Bg display `62.85 -> 13.55 ms/f`, `p95` `34.2 -> 30.7 ms`, Drop `0.00%`, `PTS 4/4 OK`.
- **Done — Step 5 Validation (`VNTraffic` skip-phase & long runs, `outputs/phase11_step5_val/summary_step5.md`):**
  - Skip-phase sweep (`k+1` phases): `k=1` HOTA `73.67±0.12` (`32.0W`), `k=2` `72.05±0.87` (`25.2W`), `k=3` `70.38±0.82` (`p95=30.4ms`, `22.5W`).
  - Disjoint 4×83.3s (`VNTraffic_c1..c4`) & seamless 350s (`VNTraffic_x21`, 42,000f): `120.0` steady FPS, `0.00%` drop, `PTS 36/36 (4/4 ch OK)`, `Tj max 54.8–59.3°C`, `Throttle=NO`.
- **Done — GRAM-RTM `M-30-HD` Real Highway A/B + 4 General Fixes (`outputs/phase11_gram_m30_hd/summary_gram.md`):**
  - **Kalman scale-velocity fix (`kf_r_scale=1.0, kf_q_scale_vel=0.01` vs legacy `10.0, 0.0001`):** Direct A/B `GST4_75s_k2_legacyKF -> GST4_75s_k2` jumped **HOTA `57.37 -> 73.43` (+16.06)**, **MOTA `54.62 -> 90.45` (+35.83)**, **IDF1 `75.67 -> 94.91` (+19.24)**, **LocA `78.71 -> 83.78` (+5.07)**, **FP/FN `1488/1834 -> 178/519`**.
  - **Auto-isotropic `--source_hw 0 0` (`384x640` on `1200x720`):** Closed `GST4` vs `CV4` `LocA` gap from `-1.0` to `<= 0.17` (`85.42` vs `85.59` at `k=1`).
  - **Coprime `--offset_step_frames 7`:** Cut `k=2` `p95` resonance from `47.0 / 47.3 ms` down to **`25.3 ms` (`75s`) / `27.6 ms` (`313s`)**.
  - **GStreamer NVDEC + NVENC on 313s (`5:13`, 37,560f):** `GST4_313s_k2` achieved `120.0` steady FPS, `0.00%` drop (`60s Max Drop 0.00%`), `Out Video FPS = 29.6` (vs `CV4` `14.6` 2× sped-up), `Display Bg = 7.76 ms/f` (vs `69.54`), `CPU max = 15.4%` (vs `29.5%`), `26.1W`, `Tj = 56.7°C`, `Throttle = NO`, `HOTA = 73.20`, `MOTA = 90.21`, `IDF1 = 94.74`. `GST4_313s_k1` hit `HOTA = 78.19`, `MOTA = 93.79`, `IDF1 = 96.35`, `p95 = 29.5 ms`.
- **Verification:** `check_equivalence.py --mode kalman` (`126/126` PASS); `34/34` offline unit tests PASS (`test_phase11_gram_fixes.py`, `test_phase9_fixes.py`, `test_phase11_step2.py`, `test_phase11_step4_gst.py`, `test_phase11_step5.py`, `test_sources.py`).
- **Merged into `main`:** Full Phase 0–11 synthesis report (`docs/Bao_cao_tong_hop_Phase0_11.md`), `docs/phase11_gram_m30_hd_report.md`, `docs/phase11_stage2_gstreamer_report.md`, `tools/render_gt_video.py`, and lightweight summaries/JSON metadata for `outputs/phase11_step5_val/` & `outputs/phase11_gram_m30_hd/` are committed and merged into `main`. Historical `results/*` & `exp/*` branches are archived as `archive/*` Git tags.

## Files touched
- `emo_ocsort/ocsort_tracker/ocsort.py`, `emo_ocsort/tracker.py` - Added `kf_r_scale=1.0, kf_q_scale_vel=0.01` to `KalmanBoxTracker`/`OCSort`/`DEFAULT_OCSORT`; keyed `_multi_cache` by `(n, Q[4,4], Q[6,6])`.
- `emo_ocsort/sources.py`, `tools/run_multi.py` - Added `compute_isotropic_source_hw`, `--source_hw 0 0`, `--tile_hw 0 0`, >3% aspect-ratio warnings, `--offset_step_frames`, `--skip_phase`, multi-stream PTS check + reference frame cache.
- `emo_ocsort/vis.py`, `emo_ocsort/emo_policy.py` - GStreamer NVENC/x264/sink backend + zero-resize tile path; `SkipPolicy` `skip_phase` rotation.
- `tools/filter_preds.py`, `tools/import_gram_m30_hd.py`, `tools/build_vntraffic_long_suite.py` - Official GRAM ROI mask filter + `GRAM_M30_HD` (`313s` + `4×75s`) & `VNTraffic_x21` (`350s` + `4×83s`) builders.
- `tools/jetson_phase11_gram_ab.sh`, `tools/summarize_phase11_gram.py`, `tools/jetson_phase11_step5_val.sh`, `tools/summarize_phase11_step5.py` - Orin A/B suites & summaries (`Out Video FPS`, `LocA`, `FP/FN`, 3-rail Orin power sum).
- `tests/test_phase11_gram_fixes.py`, `tests/test_phase11_step5.py`, `tests/test_phase11_step4_gst.py`, `tests/test_phase11_step2.py` - Full unit/regression coverage.

## Decisions
- Default `kf_r_scale=1.0, kf_q_scale_vel=0.01` globally (proven +16.1 HOTA / +35.8 MOTA on highway `k=2` while keeping legacy `10.0, 0.0001` available via CLI).
- Use `--source_hw 0 0 --tile_hw 0 0 --offset_step_frames 7` as the universal GStreamer 4-stream recipe across any camera resolution/aspect ratio.
- Keep `VIN_SYS_5V0` excluded from `POWER_TOTAL_RAILS` so Orin AGX sums all 3 sub-rails (`VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0`).

## Tried and rejected
- Fixed `--source_hw 360 640` on `1200x720` (`5:3`) - squashed height 6.7%, costing `-1.0 LocA` and `-0.6..-1.2 HOTA`; replaced by `--source_hw 0 0`.
- `--offsets 0.0 0.3 0.6 0.9` (`9 frames`) - resonated with `k=2` (`9 % 3 == 0`), spiking `p95` to `47.3 ms`; replaced by coprime `--offset_step_frames 7`.
- Legacy SORT `R_s/Q_vs = 100,000:1` under EMO skip - locked negative `ds/dt` on receding highway vehicles, collapsing `k=2` MOTA to `54.6%`.
- FastTracker (12 GB) - skipped in favor of GRAM-RTM `M-30-HD` (9,390f real highway).

## Next steps
1. Capacity ceiling (5–6 GStreamer streams at `k = 1, 2, 3`) + 30–60 min soak test on Jetson Orin AGX.
2. Real LAN RTSP test (separate sender + `tc netem` delay/jitter/loss) and live IP camera test.
3. Fine-tune detector (YOLOv8/YOLO11 at `384x640`, consider INT8) for distant small vehicles.
4. Optional local PC cleanup (~3.5 GB): remove `/home/tuan/emo/GRAM-RTMv4/Images/M-30-HD`, `/home/tuan/Downloads/M-30-HD.zip`, and `/home/tuan/emo/EmoOcSortJetson/outputs/gt_vis/`.
