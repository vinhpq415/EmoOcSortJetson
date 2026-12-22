# HANDOFF — EmoOcSortJetson (Phase 11)
Branch: `work/phase11-step2` | HEAD: `ea8615d`

## Goal
Phase 11: Re-architect and benchmark the 4-stream realtime tracking pipeline (`preprocess -> inference -> postprocess -> ocsort -> display`) on Jetson Orin AGX in two stages: (1) non-GStreamer baseline + 2x2 display (`offset=0.3s`), then (2) GStreamer hardware decode + hardware display/encode (DeepStream deferred).

## State
- **Done (Stage 1 verified on Orin AGX):** Full `VNTraffic` 4-stream (`510f = 17s`, `offsets=[0,0.3,0.6,0.9]`, non-blocking 30Hz 2x2 display) pulled to `outputs/phase11_step2/` (10 runs + `summary_step2.md/.csv` + 2 H.264 2x2 preview videos). `test_phase11_step2.py` 5/5 passed; full pytest 52 passed, 11 skipped (CUDA).
  - Key Orin results: `ASYNC_PRE_k3` (`100% b1`, Drop `0.00%`, `114.2 FPS` avg / `120 FPS` steady, `p95=28.5ms`, `HOTA=71.78`, `display=0.05ms/f`); `ASYNC_CV_k3` (`100% b1`, Drop `0.20%`, `p95=34.2ms`, `HOTA=70.02`, CPU decode `5.70ms/f`); `ASYNC_PRE_k2` (`b4`, `p95=50.1ms`, `HOTA=71.01`); `ASYNC_CV_k2` (`b4`, `p95=54.7ms`, `HOTA=72.67`).
- **Done (Stage 2 verified on Orin AGX):** Full `VNTraffic` end-to-end GStreamer suite (`1-stream` `GST1_k0..k5` & `4-stream` `GST4_k0..k5`, `offsets=[0,0.3,0.6,0.9]`, `--source gst_file --source_hw 360 640 --tile_hw 360 640`, `gst_nvenc` HW encode) pulled to `outputs/phase11_step4_gst/` (12 runs + `summary_step4_gst.{md,csv}` + `gstreamer_pipeline_stage2.{png,svg}`). Offline unit tests: `test_phase11_step4_gst.py` 4/4, `test_phase11_step2.py` 5/5, `test_sources.py` 8/8 passed.
  - Key Orin Stage 2 results (all `gst_nvenc`, `PTS 4/4 OK`):
    - **1-stream:** `GST1_k0` (`Drop 0.00%`, `p95=24.6ms`, `HOTA=74.37`); `GST1_k1` (`Drop 0.00%`, `p95=25.4ms`, `HOTA=73.56`, recommended); `GST1_k3` (`p95=26.5ms`, `HOTA=71.80`). Bg display `3.25–3.97ms/f`.
    - **4-stream (`offset=0.3s`):** `GST4_k0` (`Drop 24.71%`, `85.1 FPS`, `p95=76.9ms`, `HOTA=56.49`); `GST4_k1` (`Drop 0.00%`, `113.1 FPS`, `p95=37.9ms`, `HOTA=73.55`); `GST4_k2` (`Drop 0.00%`, `p95=39.9ms`, `HOTA=70.93`); `GST4_k3` (`100% b1`, `Drop 0.00%`, `113.1 FPS`, `p95=30.7ms`, `HOTA=71.80`).
    - **Stage 1 -> Stage 2 gain (`ASYNC_CV_k3` -> `GST4_k3`):** Display Bg `62.85 -> 13.55 ms/f` (`-49.30ms`), `p95` `34.2 -> 30.7 ms` (`-3.5ms`), Drop `0.20% -> 0.00%`, HOTA `70.02 -> 71.80` (`+1.78`). *(Note: `gst_file` `decode_ms=33.19ms` reflects 30 FPS `sync=true` pacing wait, not CPU decode time.)*
- **Broken:** None. (Local machine has no CUDA/TrackEval/filterpy; Orin runs full benchmark + TrackEval.)

## Files touched
- `emo_ocsort/vis.py` - Added `build_gst_writer_pipeline`, `build_gst_display_pipeline`, GStreamer NVENC/x264/sink backend with OpenCV fallback, zero-resize in-place `_render_tile` fast path, and extended `stats()`.
- `emo_ocsort/multistream.py` - Added `frames_per_stream`, `fps_per_stream`, `seq_names`, `display_sink` hooks, and 5-stage `stage_breakdown_ms`.
- `tools/run_multi.py` - Added `--seqs`, `--display 0/1`, `--save_tiled_video`, `--display_backend`, `--tile_hw` (safe `getattr`), per-stream TrackEval.
- `tools/split_vntraffic_4way.py` - 4-way 125-frame `VNTraffic_p1..p4` splitter + MOT GT verifier.
- `tools/jetson_phase11_step2.sh` & `tools/summarize_phase11_step2.py` - Stage 1 10-config full-`VNTraffic` Orin suite + H.264 transcode + summary/Mermaid generator.
- `tools/jetson_phase11_step4_gst.sh` & `tools/summarize_phase11_step4_gst.py` - Stage 2 12-config GStreamer end-to-end Orin suite (`GST1_k0..k5`, `GST4_k0..k5`, `offset=0.3s`, `source_hw=tile_hw=360x640`) + Stage 1 vs Stage 2 summary/Mermaid generator.
- `tests/test_phase11_step2.py` & `tests/test_phase11_step4_gst.py` - Unit/integration tests for Stage 1 and Stage 2.

## Decisions
- Keep manual `--offsets 0.0 0.3 0.6 0.9` for now (no auto-offset helper yet); defer DeepStream until after GStreamer stage.
- Benchmark on full `VNTraffic` (4 streams x 510f) instead of 4-way split so preview videos are 17s and directly comparable with Phase 6-10.
- Remaining 2 CPU bottlenecks targeted by Stage 2: (1) `cv_file` CPU decode (`5.7ms/f`) -> GStreamer `nvv4l2decoder ! nvvidconv` (`360x640`), (2) `TiledDisplaySink` CPU `mp4v` (`~77ms/f` bg thread) -> GStreamer `nvvidconv ! nvv4l2h264enc` / `nveglglessink`.

## Tried and rejected
- Synchronous `TiledDisplaySink` (`cv2.VideoWriter` on main loop) - took `54.8ms/tick`, caused `57-62%` drop and `HOTA` collapse to `24-29`; replaced by async background thread (`display=0.05ms/f`).
- Equal-length split combining `VNTraffic` (30 FPS) + `AICC22-Custom` (10 FPS) - rejected due to FPS mismatch; 4-way `VNTraffic_p1..p4` (4.17s) superseded by full `VNTraffic` (17s).

## Next steps
1. Push Stage 1 (`outputs/phase11_step2/`) & Stage 2 (`outputs/phase11_step4_gst/`) summaries, diagrams, JSONs, and `HANDOFF.md` to `origin/work/phase11-step2`.
2. Review Phase 11 results (`GST4_k1` highest HOTA `73.55` vs `GST4_k3` lowest `p95=30.7ms`, both `Drop 0.00%`) and decide whether to proceed to DeepStream or multi-video distinct-source evaluation / merge PR.
