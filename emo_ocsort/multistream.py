"""Multi-stream EMO tracking on one GPU (Phase 4).

N streams (Phase 4: copies of VNTraffic with staggered starts) share one YOLOv5x. Each stream has its own
OC-SORT tracker and EMO skip policy. A central loop works in "ticks":

  1. pick the frame to process for every stream that has a new one
  2. CPU: EMO decision per stream (skip or detect)
  3. GPU: ONE batched forward for all streams that need detection (batch 0..N)
  4. CPU: OC-SORT update (detected) / Kalman estimation (skipped) per stream

Modes
  offline   : every frame of every stream is processed (no drops); measures maximum aggregate throughput.
              Stream s starts at tick offset_frames[s].
  realtime  : frame i of stream s "arrives" at t0 + offset_s + i / fps (wall clock). Each tick takes the
              NEWEST arrived frame per stream; frames that arrived in between are DROPPED: never processed,
              no output (they count as missed in the evaluation), the tracker is moved over them
              (OCSortTracker.advance) and they count toward the policy's k-consecutive limit.

Frames are decoded once before the run and shared by all streams (same video), so decode time is
measured separately and not part of the tick (on Jetson decoding would go to the hardware decoder).
"""
import threading
import time

import numpy as np

from .emo_policy import SkipPolicy
from .sources import assess_denominator, compute_observed_frames, summarize_missing_frames
from .tracker import OCSortTracker
from .video import VideoReader


def predecode(path, max_frames=None):
    frames, ms = [], []
    for _, f, dt in VideoReader(path, max_frames):
        frames.append(f)
        ms.append(dt)
    return frames, float(np.mean(ms))


class Stream:
    def __init__(self, sid, frames, fps, offset_s, tracker_cfg, policy_cfg, tracker=None, source=None,
                 seq_name=None):
        self.sid, self.frames, self.fps, self.offset_s = sid, frames, fps, offset_s
        self.seq_name = seq_name
        self.source = source
        self._n = len(frames) if frames is not None else 0
        self._frame_cache = {}
        self._frame_arrivals = {}
        self._frame_orig_hw = {}
        self.tracker = tracker if tracker is not None else OCSortTracker(**tracker_cfg)
        self.policy = SkipPolicy(fps=fps, **(policy_cfg or {"name": "none"}))
        self.last = -1            # index of the last processed frame (0-based)
        self.rows = []            # MOT rows (frame ids 1-based)
        self.log = []             # per processed frame
        self.dropped = 0

    @property
    def observed_frames(self):
        if self.source is None:
            return self._n
        return compute_observed_frames(self.last, len(self.log), self.dropped, self.source.stats())

    @property
    def n(self):
        if self.source is None:
            return self._n
        exp = self.source.expected_frames
        obs = self.observed_frames
        return max(exp, obs) if exp is not None else obs

    @property
    def done(self):
        if self.source is not None:
            return self.source.done(self.last)
        return self.last >= self._n - 1

    def get_frame(self, idx):
        if self.source is None:
            return self.frames[idx]
        return self._frame_cache[idx]

    def get_orig_hw(self, idx):
        orig = self._frame_orig_hw.get(idx)
        if orig is not None:
            return orig
        return self.get_frame(idx).shape[:2]

    def emit(self, idx, tracks):
        fid = idx + 1
        for x1, y1, x2, y2, tid in tracks:
            self.rows.append(f"{fid},{int(tid)},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},1,-1,-1,-1")


class MultiStreamRunner:
    def __init__(self, frames, fps, n_streams, offsets_s, detector, tracker_cfg, policy_cfg, mode="realtime",
                 async_gpu=False, closed_form_advance=True, tracker_procs=False, remote_trackers=None,
                 record_frame_events=False, sources=None, frames_per_stream=None, fps_per_stream=None,
                 seq_names=None, display_sink=None):
        if mode not in ("offline", "realtime"):
            raise ValueError("mode must be offline or realtime")
        if tracker_procs and not async_gpu:
            raise ValueError("tracker_procs requires async_gpu=True")
        if tracker_procs and (policy_cfg or {}).get("name", "none") == "ncc":
            raise ValueError("tracker_procs does not support policy ncc; use none, reuse, or periodic_est")
        if sources is not None:
            if len(sources) != n_streams:
                raise ValueError("sources must contain one source per stream")
            if mode != "realtime":
                raise ValueError("live sources require mode='realtime'")
        if frames_per_stream is not None and len(frames_per_stream) != n_streams:
            raise ValueError("frames_per_stream must contain one frame list per stream")
        if fps_per_stream is not None and len(fps_per_stream) != n_streams:
            raise ValueError("fps_per_stream must contain one fps value per stream")
        if seq_names is not None and len(seq_names) != n_streams:
            raise ValueError("seq_names must contain one sequence name per stream")
        self.mode, self.detector = mode, detector
        self.fps = float(fps_per_stream[0]) if fps_per_stream is not None else fps
        self.async_gpu, self.closed_form = async_gpu, closed_form_advance
        self.tracker_procs = bool(tracker_procs)
        self.record_frame_events = bool(record_frame_events)
        self._has_sources = sources is not None
        self.display_sink = display_sink
        self._tracker_pool = None
        self._owns_tracker_pool = False
        if self.tracker_procs and remote_trackers is None:
            from .tracker_proc import TrackerProcessPool
            self._tracker_pool = TrackerProcessPool(n_streams, tracker_cfg)
            self._owns_tracker_pool = True
            remote_trackers = self._tracker_pool.trackers
        elif self.tracker_procs and hasattr(remote_trackers, "trackers"):
            self._tracker_pool = remote_trackers
            remote_trackers = remote_trackers.trackers
        if self.tracker_procs and len(remote_trackers) != n_streams:
            raise ValueError("remote_trackers must contain one worker per stream")
        self.streams = [
            Stream(
                i,
                frames_per_stream[i] if frames_per_stream is not None else frames,
                float(fps_per_stream[i]) if fps_per_stream is not None else fps,
                offsets_s[i],
                tracker_cfg,
                policy_cfg,
                tracker=remote_trackers[i] if self.tracker_procs else None,
                source=sources[i] if sources is not None else None,
                seq_name=seq_names[i] if seq_names is not None else None,
            )
            for i in range(n_streams)
        ]
        self.ticks = []
        self.frame_events = []
        self._det_executor = None
        self._notify_read = None
        self._notify_write = None
        self._det_worker_tid = None
        self._runtime_warmed = False

    def _ensure_async_runtime(self):
        if not self.async_gpu:
            return
        if self._det_executor is None:
            from concurrent.futures import ThreadPoolExecutor

            self._det_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="emo-det")
        if self.tracker_procs and self._notify_read is None:
            import multiprocessing as mp

            ctx = mp.get_context("spawn")
            self._notify_read, self._notify_write = ctx.Pipe(duplex=False)

    def _close_async_runtime(self):
        if self._det_executor is not None:
            self._det_executor.shutdown(wait=True, cancel_futures=True)
            self._det_executor = None
        for conn_attr in ("_notify_read", "_notify_write"):
            conn = getattr(self, conn_attr)
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
                setattr(self, conn_attr, None)
        self._runtime_warmed = False

    def close(self):
        """Release async worker executor, pipes, owned tracker processes, live sources, and display sink."""
        self._close_async_runtime()
        if self._owns_tracker_pool and self._tracker_pool is not None:
            self._tracker_pool.close()
        if self._has_sources:
            for s in self.streams:
                if s.source is not None:
                    s.source.close()
        if self.display_sink is not None:
            self.display_sink.close()

    def warmup_runtime(self, warmup_hw=None, batch_sizes=None, iters=1):
        """Pre-create the async detector worker thread/pipe and warm up detector state inside it before t0."""
        batches = list(batch_sizes) if batch_sizes is not None else [1]
        hw = tuple(int(v) for v in warmup_hw) if warmup_hw is not None else None
        if hw is None:
            for s in self.streams:
                if s.frames:
                    hw = tuple(int(v) for v in s.frames[0].shape[:2])
                    break
        det_warmup = getattr(self.detector, "warmup", None)
        if not self.async_gpu:
            if callable(det_warmup):
                for b in batches:
                    det_warmup(b, iters, frame_hw=hw)
            self._runtime_warmed = True
            return threading.get_ident()

        self._ensure_async_runtime()

        def _worker_warmup():
            if callable(det_warmup):
                for b in batches:
                    det_warmup(b, iters, frame_hw=hw)
            if self._notify_write is not None:
                self._notify_write.send_bytes(b"w")
            return threading.get_ident()

        self._det_worker_tid = self._det_executor.submit(_worker_warmup).result()
        if self._notify_read is not None and self._notify_read.poll(1.0):
            self._notify_read.recv_bytes()
        self._runtime_warmed = True
        return self._det_worker_tid

    def _record_drops(self, s, idx, gap, now_fn):
        if not gap or not self.record_frame_events:
            return
        dropped_at = now_fn()
        for frame_idx in range(idx - gap, idx):
            arrival = s.offset_s + frame_idx / s.fps
            self.frame_events.append({"type": "dropped", "sid": s.sid, "frame": frame_idx + 1,
                                      "arrival_s": arrival, "event_s": dropped_at})

    # ------------------------------------------------------------------ one tick
    def process(self, items, now_fn):
        """items: list of (stream, idx, n_dropped_before). Returns the tick record."""
        t0 = time.perf_counter()
        rec = {"n_streams": len(items), "dropped": 0, "decision_ms": 0.0, "advance_ms": 0.0,
               "est_ms": 0.0, "det_ms": 0.0, "det_pre_ms": 0.0, "det_infer_ms": 0.0,
               "det_post_ms": 0.0, "track_ms": 0.0,
               "ipc_ms": 0.0, "display_ms": 0.0, "batch": 0}
        to_detect, to_skip = [], []
        for s, idx, gap in items:
            if gap:
                self._record_drops(s, idx, gap, now_fn)
                ta = time.perf_counter()
                s.tracker.advance(gap, self.closed_form)
                s.policy.note_dropped(gap)
                s.dropped += gap
                rec["dropped"] += gap
                rec["advance_ms"] += 1e3 * (time.perf_counter() - ta)
            frame = s.get_frame(idx)
            skip, info = s.policy.decide(frame, idx + 1, s.tracker)
            rec["decision_ms"] += info["decision_ms"]
            (to_skip if skip else to_detect).append((s, idx, info))

        for s, idx, info in to_skip:
            te = time.perf_counter()
            tracks = s.tracker.skip()
            rec["est_ms"] += 1e3 * (time.perf_counter() - te)
            self._finish(s, idx, tracks, True, info, rec, now_fn)

        if to_detect:
            td = time.perf_counter()
            batch_frames = [s.get_frame(idx) for s, idx, _ in to_detect]
            orig_shapes = [s._frame_orig_hw.get(idx) for s, idx, _ in to_detect]
            dets = self._call_detector(batch_frames, orig_shapes)
            rec["det_ms"] = 1e3 * (time.perf_counter() - td)
            rec["det_pre_ms"] = self.detector.last_timing.get("pre_ms", 0.0)
            rec["det_infer_ms"] = self.detector.last_timing.get("infer_ms", 0.0)
            rec["det_post_ms"] = self.detector.last_timing.get("post_ms", 0.0)
            rec["batch"] = len(to_detect)
            for (s, idx, info), d in zip(to_detect, dets):
                tt = time.perf_counter()
                tracks = s.tracker.update(d, s.get_orig_hw(idx))
                rec["track_ms"] += 1e3 * (time.perf_counter() - tt)
                self._finish(s, idx, tracks, False, info, rec, now_fn)
        if self.display_sink is not None and items:
            t_disp = time.perf_counter()
            self.display_sink.present()
            rec["display_ms"] += 1e3 * (time.perf_counter() - t_disp)
        rec["tick_ms"] = 1e3 * (time.perf_counter() - t0)
        return rec

    def _call_detector(self, frames, orig_shapes=None):
        if orig_shapes is not None and any(o is not None for o in orig_shapes):
            try:
                return self.detector(frames, orig_shapes=orig_shapes)
            except TypeError:
                return self.detector(frames)
        return self.detector(frames)

    def _finish(self, s, idx, tracks, skipped, info, rec, now_fn):
        frame = s.get_frame(idx)
        orig_hw = s.get_orig_hw(idx)
        rec["decision_ms"] += s.policy.commit(frame, skipped)
        s.last = idx
        s.emit(idx, tracks)
        if self.display_sink is not None:
            t_disp = time.perf_counter()
            self.display_sink.update_tile(s.sid, frame, tracks, fid=idx + 1, skipped=skipped, orig_hw=orig_hw)
            rec["display_ms"] = rec.get("display_ms", 0.0) + 1e3 * (time.perf_counter() - t_disp)
        if s.source is not None:
            arrival = s._frame_arrivals.pop(idx, s.offset_s + idx / s.fps)
            s._frame_cache.pop(idx, None)
            s._frame_orig_hw.pop(idx, None)
        else:
            arrival = s.offset_s + idx / s.fps
        completed = now_fn()
        latency = 1e3 * (completed - arrival) if self.mode == "realtime" else None
        log_row = {"frame": idx + 1, "skipped": skipped, "sim": info["sim"], "latency_ms": latency}
        if self.record_frame_events and self.mode == "realtime":
            log_row.update({"arrival_s": arrival, "completed_s": completed})
        s.log.append(log_row)
        if self.mode == "realtime" and self.record_frame_events:
            self.frame_events.append({"type": "processed", "sid": s.sid, "frame": idx + 1,
                                      "arrival_s": arrival, "event_s": completed,
                                      "latency_ms": latency})

    # ------------------------------------------------------------------ asynchronous loop (O4)
    def _next_item(self, s, t, start_frame):
        """(idx, gap) of the frame stream s should process now, or None.
        offline: stream s starts once stream 0 has processed start_frame frames (staggered start), then runs
        free; realtime: newest arrived frame, the ones in between are dropped."""
        if s.done:
            return None
        if s.source is not None:
            pkt = s.source.get_latest(s.last)
            if pkt is None:
                return None
            s._frame_cache[pkt.frame_idx] = pkt.frame
            s._frame_arrivals[pkt.frame_idx] = pkt.arrival_s
            if getattr(pkt, "orig_hw", None) is not None:
                s._frame_orig_hw[pkt.frame_idx] = pkt.orig_hw
            return (pkt.frame_idx, pkt.frame_idx - s.last - 1)
        if self.mode == "offline":
            started = s.last >= 0 or self.streams[0].last + 1 >= start_frame
            return (s.last + 1, 0) if started else None
        arrived = min(int(np.floor((t - s.offset_s) * s.fps)), s.n - 1)
        return (arrived, arrived - s.last - 1) if arrived > s.last else None

    def run_async(self, now):
        """GPU/CPU overlap (Phase 4 O4). A worker thread runs batched detections; this thread alone touches the
        trackers and policies. A stream waiting for its detection is busy: frames arriving meanwhile are dropped
        (real-time) or wait (offline). While the GPU works on one batch, this thread handles skipped frames,
        tracker updates of the previous batch and the decisions that form the next batch."""
        if self.tracker_procs:
            return self._run_async_tracker_procs(now)

        from concurrent.futures import wait

        self._ensure_async_runtime()
        pool = self._det_executor
        pending, inflight, busy = [], None, set()
        start = {s.sid: round(s.offset_s * s.fps) for s in self.streams}  # offline staggered start (frames)

        def det_job(frames, orig_shapes):
            t = time.perf_counter()
            d = self._call_detector(frames, orig_shapes)
            return d, 1e3 * (time.perf_counter() - t), dict(self.detector.last_timing)

        try:
            while True:
                worked = False
                # 1. finished detection batch -> tracker updates (CPU)
                if inflight is not None and inflight[0].done():
                    dets, det_ms, det_timing = inflight[0].result()
                    rec = {"n_streams": len(inflight[1]), "dropped": 0, "decision_ms": 0.0, "advance_ms": 0.0,
                           "est_ms": 0.0, "det_ms": det_ms,
                           "det_pre_ms": det_timing.get("pre_ms", 0.0),
                           "det_infer_ms": det_timing.get("infer_ms", 0.0),
                           "det_post_ms": det_timing.get("post_ms", 0.0), "track_ms": 0.0,
                           "ipc_ms": 0.0, "display_ms": 0.0, "batch": len(inflight[1])}
                    t0 = time.perf_counter()
                    for (s, idx, info), d in zip(inflight[1], dets):
                        tt = time.perf_counter()
                        tracks = s.tracker.update(d, s.get_orig_hw(idx))
                        rec["track_ms"] += 1e3 * (time.perf_counter() - tt)
                        self._finish(s, idx, tracks, False, info, rec, now)
                        busy.discard(s.sid)
                    if self.display_sink is not None and inflight[1]:
                        t_disp = time.perf_counter()
                        self.display_sink.present()
                        rec["display_ms"] += 1e3 * (time.perf_counter() - t_disp)
                    rec["tick_ms"] = 1e3 * (time.perf_counter() - t0)
                    self.ticks.append(rec)
                    inflight, worked = None, True
                # 2. free streams with a new frame -> decision; skipped frames are finished right away
                t = now()
                rec = {"n_streams": 0, "dropped": 0, "decision_ms": 0.0, "advance_ms": 0.0, "est_ms": 0.0,
                       "det_ms": 0.0, "det_pre_ms": 0.0, "det_infer_ms": 0.0,
                       "det_post_ms": 0.0, "track_ms": 0.0, "ipc_ms": 0.0, "display_ms": 0.0, "batch": 0}
                t0 = time.perf_counter()
                skipped_any = False
                for s in self.streams:
                    if s.sid in busy:
                        continue
                    nxt = self._next_item(s, t, start[s.sid])
                    if nxt is None:
                        continue
                    idx, gap = nxt
                    rec["n_streams"] += 1
                    if gap:
                        self._record_drops(s, idx, gap, now)
                        ta = time.perf_counter()
                        s.tracker.advance(gap, self.closed_form)
                        s.policy.note_dropped(gap)
                        s.dropped += gap
                        rec["dropped"] += gap
                        rec["advance_ms"] += 1e3 * (time.perf_counter() - ta)
                    skip, info = s.policy.decide(s.get_frame(idx), idx + 1, s.tracker)
                    rec["decision_ms"] += info["decision_ms"]
                    if skip:
                        te = time.perf_counter()
                        tracks = s.tracker.skip()
                        rec["est_ms"] += 1e3 * (time.perf_counter() - te)
                        self._finish(s, idx, tracks, True, info, rec, now)
                        skipped_any = True
                    else:
                        pending.append((s, idx, info))
                        busy.add(s.sid)
                if self.display_sink is not None and skipped_any:
                    t_disp = time.perf_counter()
                    self.display_sink.present()
                    rec["display_ms"] += 1e3 * (time.perf_counter() - t_disp)
                if rec["n_streams"]:
                    rec["tick_ms"] = 1e3 * (time.perf_counter() - t0)
                    self.ticks.append(rec)
                    worked = True
                # 3. GPU idle -> submit everything that waits for detection as one batch
                if inflight is None and pending:
                    inflight = (
                        pool.submit(
                            det_job,
                            [s.get_frame(idx) for s, idx, _ in pending],
                            [s._frame_orig_hw.get(idx) for s, idx, _ in pending],
                        ),
                        pending,
                    )
                    pending, worked = [], True
                # 4. finished?
                if all(s.done for s in self.streams) and inflight is None and not pending:
                    break
                # 5. nothing to do: wait for the GPU or the next frame arrival
                if not worked:
                    timeout = 0.002
                    if self.mode == "realtime" and not self._has_sources:
                        nxt = [s.offset_s + (s.last + 1) / s.fps for s in self.streams if not s.done and s.sid not in busy]
                        if nxt:
                            timeout = max(0.0, min(nxt) - now())
                    if inflight is not None:
                        wait([inflight[0]], timeout=timeout if self.mode == "realtime" else None)
                    elif self.mode == "realtime":
                        time.sleep(timeout)
        finally:
            self._close_async_runtime()

    def _run_async_tracker_procs(self, now):
        """Overlap batched detection with one ordered tracker worker per stream."""
        from multiprocessing.connection import wait as wait_connections

        from .tracker_proc import TrackerWorkerError

        self._ensure_async_runtime()
        executor = self._det_executor
        notify_read, notify_write = self._notify_read, self._notify_write
        trackers = [s.tracker for s in self.streams]
        start = {s.sid: round(s.offset_s * s.fps) for s in self.streams}
        busy, active = set(), {}
        pending_detect = []
        inflight = None

        def det_job(frames, orig_shapes):
            started = time.perf_counter()
            dets = self._call_detector(frames, orig_shapes)
            return dets, 1e3 * (time.perf_counter() - started), dict(self.detector.last_timing)

        def signal_done(_future):
            try:
                notify_write.send_bytes(b"d")
            except (BrokenPipeError, EOFError, OSError):
                pass

        try:
            while True:
                worked = False

                # A completed detect batch queues ordered tracker updates. Any preceding
                # advance command remains ahead of update in that stream's pipe.
                if inflight is not None and inflight[0].done():
                    future, states = inflight
                    dets, det_ms, det_timing = future.result()
                    det_rec = {"n_streams": len(states), "dropped": 0, "decision_ms": 0.0,
                               "advance_ms": 0.0, "est_ms": 0.0, "det_ms": det_ms,
                               "det_pre_ms": det_timing.get("pre_ms", 0.0),
                               "det_infer_ms": det_timing.get("infer_ms", 0.0),
                               "det_post_ms": det_timing.get("post_ms", 0.0),
                               "track_ms": 0.0, "ipc_ms": 0.0, "display_ms": 0.0,
                               "batch": len(states), "tick_ms": 0.0}
                    self.ticks.append(det_rec)
                    for state, det in zip(states, dets):
                        state["det_rec"] = det_rec
                        req_id = state["stream"].tracker.send_update(
                            det, state["stream"].get_orig_hw(state["idx"]), self.t0
                        )
                        state["commands"][req_id] = "update"
                    inflight, worked = None, True

                # Consume tracker acknowledgements without blocking the event loop.
                last_finished_rec = None
                for s in self.streams:
                    for req_id, command, tracks, parts, ipc_ms, completed_s in s.tracker.poll_results():
                        state = active.get(s.sid)
                        if state is None or req_id not in state["commands"]:
                            raise TrackerWorkerError(f"unexpected tracker result for stream {s.sid}")
                        expected = state["commands"].pop(req_id)
                        if command != expected:
                            raise TrackerWorkerError(f"unexpected {command} response for stream {s.sid}")
                        rec = state["det_rec"] if command == "update" else state["rec"]
                        for key, value in parts.items():
                            rec[key] += value
                        rec["ipc_ms"] += ipc_ms
                        worked = True
                        if command in ("update", "skip", "advance_skip"):
                            completed_now = (lambda value=completed_s: value) if completed_s is not None else now
                            self._finish(s, state["idx"], tracks, state["skipped"],
                                         state["info"], rec, completed_now)
                            last_finished_rec = rec
                            active.pop(s.sid)
                            busy.discard(s.sid)
                if self.display_sink is not None and last_finished_rec is not None:
                    t_disp = time.perf_counter()
                    self.display_sink.present()
                    last_finished_rec["display_ms"] = last_finished_rec.get("display_ms", 0.0) + (
                        1e3 * (time.perf_counter() - t_disp)
                    )

                # Each stream keeps ordered commands in its own pipe. A busy worker
                # blocks only that stream; other streams can continue and form a new batch.
                t = now()
                rec = {"n_streams": 0, "dropped": 0, "decision_ms": 0.0, "advance_ms": 0.0,
                       "est_ms": 0.0, "det_ms": 0.0, "det_pre_ms": 0.0,
                       "det_infer_ms": 0.0, "det_post_ms": 0.0, "track_ms": 0.0,
                       "ipc_ms": 0.0, "display_ms": 0.0, "batch": 0}
                t0 = time.perf_counter()
                detect_states = []
                for s in self.streams:
                    if s.sid in busy:
                        continue
                    nxt = self._next_item(s, t, start[s.sid])
                    if nxt is None:
                        continue
                    idx, gap = nxt
                    rec["n_streams"] += 1
                    if gap:
                        self._record_drops(s, idx, gap, now)
                        s.policy.note_dropped(gap)
                        s.dropped += gap
                        rec["dropped"] += gap
                    skip, info = s.policy.decide(s.get_frame(idx), idx + 1, s.tracker)
                    rec["decision_ms"] += info["decision_ms"]
                    state = {"stream": s, "idx": idx, "gap": gap, "skipped": skip,
                             "info": info, "rec": rec, "commands": {}}
                    active[s.sid] = state
                    busy.add(s.sid)
                    if skip:
                        req_id = (s.tracker.send_advance_skip(gap, self.closed_form, self.t0)
                                  if gap else s.tracker.send_skip(self.t0))
                        state["commands"][req_id] = "advance_skip" if gap else "skip"
                    else:
                        if gap:
                            req_id = s.tracker.send_advance(gap, self.closed_form, self.t0)
                            state["commands"][req_id] = "advance"
                        detect_states.append(state)

                rec["batch"] = 0
                if rec["n_streams"]:
                    rec["tick_ms"] = 1e3 * (time.perf_counter() - t0)
                    self.ticks.append(rec)
                    worked = True
                pending_detect.extend(detect_states)

                if inflight is None and pending_detect:
                    states = pending_detect
                    pending_detect = []
                    future = executor.submit(
                        det_job,
                        [state["stream"].get_frame(state["idx"]) for state in states],
                        [state["stream"]._frame_orig_hw.get(state["idx"]) for state in states],
                    )
                    future.add_done_callback(signal_done)
                    inflight = (future, states)
                    worked = True

                if all(s.done for s in self.streams) and inflight is None and not active:
                    break

                if not worked:
                    handles = [notify_read] + [tracker.conn for tracker in trackers]
                    timeout = 0.002 if self._has_sources else None
                    if self.mode == "realtime" and not self._has_sources:
                        next_arrivals = [s.offset_s + (s.last + 1) / s.fps
                                         for s in self.streams
                                         if not s.done and s.sid not in busy]
                        if next_arrivals:
                            timeout = max(0.0, min(next_arrivals) - now())
                    wait_connections(handles, timeout=timeout)
                    if notify_read.poll():
                        notify_read.recv_bytes()
        finally:
            self._close_async_runtime()
            if self._owns_tracker_pool and self._tracker_pool is not None:
                self._tracker_pool.close()

    # ------------------------------------------------------------------ main loops
    def run(self):
        try:
            if self.async_gpu and not self._runtime_warmed:
                self.warmup_runtime()
            self.t0 = time.perf_counter()
            now = lambda: time.perf_counter() - self.t0  # noqa: E731
            if self._has_sources:
                for s in self.streams:
                    s.source.start(self.t0)
            if self.async_gpu:
                self.run_async(now)
            elif self.mode == "offline":
                tick = 0
                start = [round(s.offset_s * s.fps) for s in self.streams]
                while not all(s.done for s in self.streams):
                    items = [(s, s.last + 1, 0) for s, st in zip(self.streams, start) if tick >= st and not s.done]
                    if items:
                        self.ticks.append(self.process(items, now))
                    tick += 1
            else:
                while not all(s.done for s in self.streams):
                    t = now()
                    items = []
                    for s in self.streams:
                        if s.done:
                            continue
                        if s.source is not None:
                            nxt_item = self._next_item(s, t, 0)
                            if nxt_item is not None:
                                items.append((s, nxt_item[0], nxt_item[1]))
                        else:
                            arrived = min(int(np.floor((t - s.offset_s) * s.fps)), s.n - 1)
                            if arrived > s.last:
                                items.append((s, arrived, arrived - s.last - 1))
                    if items:
                        self.ticks.append(self.process(items, now))
                    elif self._has_sources:
                        time.sleep(0.002)
                    else:  # nothing new: sleep until the next arrival
                        nxt = min(s.offset_s + (s.last + 1) / s.fps for s in self.streams if not s.done)
                        time.sleep(max(0.0, nxt - now()))
            self.wall_s = time.perf_counter() - self.t0
        finally:
            self._close_async_runtime()
            if self._has_sources:
                for s in self.streams:
                    if s.source is not None:
                        s.source.close()
            if self.display_sink is not None:
                self.display_sink.close()
        return self

    # ------------------------------------------------------------------ report
    def summary(self):
        T = self.ticks
        n_proc = sum(len(s.log) for s in self.streams)
        n_total = sum(s.n for s in self.streams)
        n_unproc = max(0, n_total - n_proc)
        n_skip = sum(r["skipped"] for s in self.streams for r in s.log)
        # async: CPU events have batch 0 and are not detection ticks; keep only real batches in the histogram
        batches = [r["batch"] for r in T if not (self.async_gpu and r["batch"] == 0)]
        sm = lambda k: round(float(np.sum([r.get(k, 0.0) for r in T])) / max(n_proc, 1), 3)  # noqa: E731
        drop_ratio = (n_unproc / n_total) if n_total > 0 else 0.0
        out = {
            "mode": self.mode, "async_gpu": self.async_gpu, "closed_form_advance": self.closed_form,
            "tracker_procs": self.tracker_procs,
            # async: "tick" = main-thread CPU time only (the detection runs in the worker thread)
            "streams": len(self.streams), "wall_s": round(self.wall_s, 2), "ticks": len(T),
            "frames_total": n_total, "frames_processed": n_proc,
            "frames_dropped": n_unproc, "frames_unprocessed": n_unproc,
            "drop_ratio": drop_ratio,
            "skip_ratio_of_processed": round(n_skip / max(n_proc, 1), 4),
            "detect_ratio_of_all": round((n_proc - n_skip) / max(n_total, 1), 4),
            "throughput_fps": round(n_proc / self.wall_s, 1),
            "demand_fps": round(sum(s.fps for s in self.streams), 1),
            "det_busy_ratio": round(float(np.sum([r.get("det_ms", 0.0) for r in T])) /
                                     max(self.wall_s * 1e3, 1e-9), 4),
            "batch_hist": {str(b): batches.count(b) for b in sorted(set(batches))},
            "ms_per_processed_frame": {k.replace("_ms", ""): sm(k) for k in
                                       ("decision_ms", "advance_ms", "est_ms", "det_ms", "track_ms", "ipc_ms",
                                        "display_ms", "tick_ms")},
            "det_ms_per_batch": {str(b): round(float(np.mean([r["det_ms"] for r in T if r["batch"] == b])), 2)
                                 for b in sorted(set(batches)) if b > 0},
            "det_infer_ms_per_batch": {str(b): round(float(np.mean([r["det_infer_ms"] for r in T if r["batch"] == b])), 2)
                                       for b in sorted(set(batches)) if b > 0},
            "det_pre_ms_per_batch": {str(b): round(float(np.mean([r.get("det_pre_ms", 0.0) for r in T
                                                                     if r["batch"] == b])), 2)
                                     for b in sorted(set(batches)) if b > 0},
            "det_post_ms_per_batch": {str(b): round(float(np.mean([r.get("det_post_ms", 0.0) for r in T
                                                                      if r["batch"] == b])), 2)
                                      for b in sorted(set(batches)) if b > 0},
            "per_stream": [],
        }
        det_ticks = [r for r in T if r.get("batch", 0) > 0]
        n_det_ticks = len(det_ticks)
        n_det_frames = max(n_proc - n_skip, 0)
        per_frame_pre = sm("det_pre_ms")
        per_frame_infer = sm("det_infer_ms")
        per_frame_post = sm("det_post_ms")
        per_frame_track = sm("track_ms")
        per_frame_est = sm("est_ms")
        per_frame_ocsort = round(sm("decision_ms") + sm("advance_ms") + per_frame_est + per_frame_track, 3)
        per_frame_disp = sm("display_ms")
        per_batch_pre = round(float(np.mean([r.get("det_pre_ms", 0.0) for r in det_ticks])), 3) if n_det_ticks else 0.0
        per_batch_infer = round(float(np.mean([r.get("det_infer_ms", 0.0) for r in det_ticks])), 3) if n_det_ticks else 0.0
        per_batch_post = round(float(np.mean([r.get("det_post_ms", 0.0) for r in det_ticks])), 3) if n_det_ticks else 0.0
        per_det_track = round(float(np.sum([r.get("track_ms", 0.0) for r in T])) / max(n_det_frames, 1), 3) if n_det_frames else 0.0
        per_skip_est = round(float(np.sum([r.get("est_ms", 0.0) for r in T])) / max(n_skip, 1), 3) if n_skip else 0.0
        per_batch_ocsort = round(float(np.mean([
            r.get("decision_ms", 0.0) + r.get("advance_ms", 0.0) + r.get("est_ms", 0.0) + r.get("track_ms", 0.0)
            for r in det_ticks
        ])), 3) if n_det_ticks else 0.0
        per_batch_disp = round(float(np.mean([r.get("display_ms", 0.0) for r in det_ticks])), 3) if n_det_ticks else 0.0
        out["stage_breakdown_ms"] = {
            "per_processed_frame": {
                "preprocess_ms": per_frame_pre,
                "inference_ms": per_frame_infer,
                "postprocess_ms": per_frame_post,
                "ocsort_ms": per_frame_ocsort,
                "ocsort_track_update_ms": per_frame_track,
                "ocsort_kalman_skip_ms": per_frame_est,
                "display_ms": per_frame_disp,
                "total_sequential_ms": round(
                    per_frame_pre + per_frame_infer + per_frame_post + per_frame_ocsort + per_frame_disp, 3
                ),
            },
            "per_detect_batch": {
                "preprocess_ms": per_batch_pre,
                "inference_ms": per_batch_infer,
                "postprocess_ms": per_batch_post,
                "ocsort_ms": per_batch_ocsort,
                "ocsort_track_update_per_det_frame_ms": per_det_track,
                "ocsort_kalman_skip_per_skip_frame_ms": per_skip_est,
                "display_ms": per_batch_disp,
                "total_sequential_ms": round(
                    per_batch_pre + per_batch_infer + per_batch_post + per_batch_ocsort + per_batch_disp, 3
                ),
            },
        }
        all_latency = []
        source_stats_list = []
        src_missing_vals = []
        proc_dropped_vals = []
        max_gaps = []
        for s in self.streams:
            lat = [r["latency_ms"] for r in s.log if r["latency_ms"] is not None]
            all_latency.extend(lat)
            expected_n = s.n
            audit = summarize_missing_frames([r["frame"] for r in s.log], expected_n)
            unproc_s = audit["unprocessed"]
            max_gaps.append(audit["max_frame_gap"])
            if s.source is None:
                frame_index_reliable = True
                source_missing_s = 0
                processing_dropped_s = unproc_s
            else:
                st = s.source.stats()
                source_stats_list.append(st)
                pts_ok = bool(st.get("pts_reliable", True))
                frame_index_reliable = pts_ok
                if (not pts_ok) and (s.source.expected_frames is None):
                    source_missing_s = None
                    processing_dropped_s = None
                elif hasattr(s.source, "source_missing_in_range"):
                    source_missing_s = s.source.source_missing_in_range(expected_n)
                    processing_dropped_s = max(0, unproc_s - source_missing_s)
                else:
                    delivered = st.get("unique_frames_delivered")
                    if delivered is None and "frames_read" in st:
                        delivered = st["frames_read"]
                    if delivered is not None:
                        delivered_in_range = min(int(delivered), expected_n)
                        source_missing_s = max(0, expected_n - delivered_in_range)
                        processing_dropped_s = max(0, unproc_s - source_missing_s)
                    else:
                        source_missing_s = None
                        processing_dropped_s = None
            src_missing_vals.append(source_missing_s)
            proc_dropped_vals.append(processing_dropped_s)
            out["per_stream"].append({
                "sid": s.sid, "seq": s.seq_name, "offset_s": s.offset_s,
                "expected_frames": expected_n,
                "processed": len(s.log), "dropped": unproc_s, "unprocessed": unproc_s,
                "source_missing": source_missing_s,
                "processing_dropped": processing_dropped_s,
                "frame_index_reliable": frame_index_reliable,
                "skipped": sum(r["skipped"] for r in s.log),
                "first_frame": audit["first_frame"],
                "last_frame": audit["last_frame"],
                "start_missing": audit["start_missing"],
                "end_missing": audit["end_missing"],
                "max_frame_gap": audit["max_frame_gap"],
                "unprocessed_frame_ranges": audit["unprocessed_frame_ranges"],
                "unprocessed_frame_indices": audit["unprocessed_frame_indices"],
                "latency_ms_mean": round(float(np.mean(lat)), 1) if lat else None,
                "latency_ms_p95": round(float(np.percentile(lat, 95)), 1) if lat else None,
                "latency_ms_p99": round(float(np.percentile(lat, 99)), 1) if lat else None,
                "latency_ms_max": round(float(np.max(lat)), 1) if lat else None})
        out["frame_index_reliable"] = all(p["frame_index_reliable"] for p in out["per_stream"])
        if all(v is not None for v in src_missing_vals):
            total_src_missing = int(sum(src_missing_vals))
            total_proc_dropped = int(sum(proc_dropped_vals))
            out["frames_source_missing"] = total_src_missing
            out["frames_processing_dropped"] = total_proc_dropped
            out["source_missing_ratio"] = (total_src_missing / n_total) if n_total > 0 else 0.0
            out["processing_drop_ratio"] = (total_proc_dropped / n_total) if n_total > 0 else 0.0
        else:
            out["frames_source_missing"] = None
            out["frames_processing_dropped"] = None
            out["source_missing_ratio"] = None
            out["processing_drop_ratio"] = None
        out["max_frame_gap"] = max(max_gaps, default=0)
        out["latency_ms_mean"] = round(float(np.mean(all_latency)), 1) if all_latency else None
        out["latency_ms_p95"] = round(float(np.percentile(all_latency, 95)), 1) if all_latency else None
        out["latency_ms_p99"] = round(float(np.percentile(all_latency, 99)), 1) if all_latency else None
        out["latency_ms_max"] = round(float(np.max(all_latency)), 1) if all_latency else None
        if self._has_sources:
            out["source_stats"] = source_stats_list
        if self.display_sink is not None and hasattr(self.display_sink, "stats"):
            out["display_stats"] = self.display_sink.stats()
        if self.record_frame_events and self.mode == "realtime":
            out["frame_events"] = self.frame_events
        return out
