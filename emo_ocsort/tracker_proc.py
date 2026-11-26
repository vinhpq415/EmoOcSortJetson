"""One OC-SORT tracker process per stream for the async multi-stream runner."""
import multiprocessing as mp
import os
import time
import traceback
import numpy as np


class TrackerWorkerError(RuntimeError):
    """A tracker worker exited or reported an exception."""


def _install_parent_id_allocator(conn, current_request):
    """Ask the parent for IDs so allocation follows the original stream order."""
    from .ocsort_tracker.ocsort import KalmanBoxTracker

    original_init = KalmanBoxTracker.__init__
    reset_value = KalmanBoxTracker.count

    def init_with_shared_id(self, *args, **kwargs):
        request_id = current_request[0]
        conn.send(("allocate_id", request_id))
        response = conn.recv()
        if response[0] != "allocated_id" or response[1] != request_id:
            raise RuntimeError(f"invalid ID allocation response: {response[0]}")
        assigned_id = int(response[2])
        KalmanBoxTracker.count = assigned_id
        try:
            original_init(self, *args, **kwargs)
        finally:
            # OC-SORT only uses this class variable while creating a tracker.
            KalmanBoxTracker.count = reset_value

    KalmanBoxTracker.__init__ = init_with_shared_id


def _tracker_worker(conn, tracker_cfg, cpu_id):
    """Own one tracker and service ordered commands from the parent process."""
    try:
        if cpu_id is not None:
            os.sched_setaffinity(0, {cpu_id})
        from .tracker import OCSortTracker

        tracker = OCSortTracker(**tracker_cfg)
        current_request = [None]
        _install_parent_id_allocator(conn, current_request)
        conn.send(("ready", os.getpid()))
        while True:
            request = conn.recv()
            request_id, command, args, runner_t0 = request
            if command == "stop":
                conn.send(("stopped", request_id))
                break

            parts = {"track_ms": 0.0, "advance_ms": 0.0, "est_ms": 0.0}
            current_request[0] = request_id
            if command == "advance_skip":
                n, closed_form = args
                if n:
                    started = time.perf_counter()
                    tracker.advance(n, closed_form)
                    parts["advance_ms"] = 1e3 * (time.perf_counter() - started)
                started = time.perf_counter()
                tracks = tracker.skip()
                parts["est_ms"] = 1e3 * (time.perf_counter() - started)
            elif command == "advance":
                n, closed_form = args
                started = time.perf_counter()
                tracker.advance(n, closed_form)
                parts["advance_ms"] = 1e3 * (time.perf_counter() - started)
                tracks = None
            elif command == "skip":
                started = time.perf_counter()
                tracks = tracker.skip()
                parts["est_ms"] = 1e3 * (time.perf_counter() - started)
            elif command == "update":
                dets, img_hw = args
                started = time.perf_counter()
                tracks = tracker.update(dets, img_hw)
                parts["track_ms"] = 1e3 * (time.perf_counter() - started)
            else:
                raise ValueError(f"unknown tracker command: {command}")
            compute_ms = sum(parts.values())
            completed_at = time.perf_counter()
            completed_since_start = completed_at - runner_t0 if runner_t0 is not None else None
            conn.send(("result", request_id, command, tracks, parts, compute_ms,
                       completed_at, completed_since_start))
            current_request[0] = None
    except EOFError:
        pass
    except BaseException:
        try:
            conn.send(("fatal", traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        conn.close()


class RemoteTracker:
    """Nonblocking proxy for a tracker process; one pipe preserves command order."""

    def __init__(self, conn, process, sid):
        self.conn, self.process, self.sid = conn, process, sid
        self._next_id = 0
        self._pending = {}
        self._ready = False
        self._allocate_id = None

    @property
    def fileno(self):
        return self.conn.fileno()

    def _send(self, command, args=(), runner_t0=None):
        if not self.process.is_alive():
            raise TrackerWorkerError(f"tracker worker {self.sid} exited")
        request_id = self._next_id
        self._next_id += 1
        sent_at = time.perf_counter()
        self.conn.send((request_id, command, args, runner_t0))
        self._pending[request_id] = (command, sent_at)
        return request_id

    # Explicit async API used by MultiStreamRunner.
    def send_advance(self, n, closed_form=True, runner_t0=None):
        return self._send("advance", (int(n), bool(closed_form)), runner_t0)

    def send_advance_skip(self, n, closed_form=True, runner_t0=None):
        return self._send("advance_skip", (int(n), bool(closed_form)), runner_t0)

    def send_skip(self, runner_t0=None):
        return self._send("skip", runner_t0=runner_t0)

    def send_update(self, dets, img_hw, runner_t0=None):
        # Keep IPC bounded and stable regardless of detector backend dtypes.
        values = np.asarray(dets, dtype=np.float32)
        if values.size == 0:
            values = np.empty((0, 6), dtype=np.float32)
        else:
            values = np.ascontiguousarray(values.reshape(-1, values.shape[-1]))
        return self._send("update", (values, tuple(map(int, img_hw))), runner_t0)

    def send_allocated_id(self, request_id, assigned_id):
        self.conn.send(("allocated_id", request_id, int(assigned_id)))

    def poll_results(self):
        """Drain responses as (id, command, tracks, timing parts, ipc_ms, completed_s)."""
        results = []
        while self.conn.poll():
            try:
                message = self.conn.recv()
            except EOFError as exc:
                raise TrackerWorkerError(f"tracker worker {self.sid} closed its pipe") from exc
            if message[0] == "allocate_id":
                results.append((message[1], "allocate_id", None, {}, 0.0, None))
                continue
            if message[0] == "fatal":
                raise TrackerWorkerError(f"tracker worker {self.sid} failed:\n{message[1]}")
            if message[0] != "result":
                raise TrackerWorkerError(f"unexpected response from tracker worker {self.sid}: {message[0]}")
            _, request_id, command, tracks, parts, compute_ms, completed_at, completed_s = message
            pending = self._pending.pop(request_id, None)
            if pending is None:
                raise TrackerWorkerError(f"unknown response {request_id} from tracker worker {self.sid}")
            expected_command, sent_at = pending
            if command != expected_command:
                raise TrackerWorkerError(f"response order mismatch from tracker worker {self.sid}")
            ipc_ms = max(0.0, 1e3 * (completed_at - sent_at) - compute_ms)
            results.append((request_id, command, tracks, parts, ipc_ms, completed_s))
        if not self.process.is_alive() and self._pending:
            raise TrackerWorkerError(f"tracker worker {self.sid} exited with pending commands")
        return results

    # Blocking-compatible interface for equivalence checks and simple callers.
    def _call(self, request_id):
        while True:
            for result in self.poll_results():
                if result[1] == "allocate_id":
                    if self._allocate_id is None:
                        raise TrackerWorkerError(f"no ID allocator for tracker worker {self.sid}")
                    self.send_allocated_id(result[0], self._allocate_id())
                    continue
                if result[0] == request_id:
                    return result[2]
            if not self.process.is_alive():
                raise TrackerWorkerError(f"tracker worker {self.sid} exited")
            time.sleep(0.001)

    def advance(self, n, closed_form=True):
        return self._call(self.send_advance(n, closed_form))

    def skip(self):
        return self._call(self.send_skip())

    def update(self, dets, img_hw):
        return self._call(self.send_update(dets, img_hw))


class TrackerProcessPool:
    """Spawn and own the per-stream tracker workers, with deterministic cleanup."""

    def __init__(self, n_streams, tracker_cfg, pin_trackers=False, startup_timeout=30.0):
        self.ctx = mp.get_context("spawn")
        self.processes = []
        self.trackers = []
        self._closed = False
        self._next_track_id = 0
        available = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
        if pin_trackers and not available:
            raise RuntimeError("--pin_trackers requires os.sched_getaffinity/os.sched_setaffinity support")
        try:
            for sid in range(n_streams):
                parent_conn, child_conn = self.ctx.Pipe(duplex=True)
                cpu_id = available[sid % len(available)] if pin_trackers else None
                process = self.ctx.Process(target=_tracker_worker,
                                           args=(child_conn, dict(tracker_cfg), cpu_id),
                                           name=f"ocsort-tracker-{sid}", daemon=True)
                process.start()
                child_conn.close()
                remote = RemoteTracker(parent_conn, process, sid)
                remote._allocate_id = self.next_track_id
                self.processes.append(process)
                self.trackers.append(remote)
            deadline = time.monotonic() + startup_timeout
            for remote in self.trackers:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not remote.conn.poll(remaining):
                    raise TimeoutError(f"tracker worker {remote.sid} did not become ready")
                message = remote.conn.recv()
                if message[0] == "fatal":
                    raise TrackerWorkerError(f"tracker worker {remote.sid} failed to start:\n{message[1]}")
                if message[0] != "ready":
                    raise TrackerWorkerError(f"unexpected startup response from tracker worker {remote.sid}")
                remote._ready = True
        except BaseException:
            self.close()
            raise

    def close(self):
        if self._closed:
            return
        self._closed = True
        for remote in self.trackers:
            process = remote.process
            if process.is_alive():
                try:
                    remote._send("stop")
                except (BrokenPipeError, EOFError, OSError, TrackerWorkerError):
                    pass
        deadline = time.monotonic() + 1.0
        for process in self.processes:
            process.join(max(0.0, deadline - time.monotonic()))
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
        for remote in self.trackers:
            try:
                remote.conn.close()
            except OSError:
                pass

    def next_track_id(self):
        assigned_id = self._next_track_id
        self._next_track_id += 1
        return assigned_id

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


__all__ = ["RemoteTracker", "TrackerProcessPool", "TrackerWorkerError"]
