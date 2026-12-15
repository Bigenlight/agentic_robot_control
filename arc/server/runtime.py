"""SimRuntime: the MuJoCo side of the server.

Owns the task's model/data, the physics loop (run on the MAIN thread), the optional passive viewer, the
motion executor and a render worker thread. Everything else (HTTP handler threads, the tool layer) talks
to it through a few thread-safe methods:

    snapshot()          private, mj_forward-ed copy of the live state (for planning, measuring, rendering)
    render(snap, ...)   RGB (+ depth) images of a snapshot, rendered by the single render-worker thread
    submit(plan)        hand a MotionPlan to the executor; returns a handle with .wait(timeout)
    judge_now()         privileged judge on the live state
    wait_settled(...)   block until given joints move slower than a threshold (bounded by sim time)
    reset(seed)         task.reset + settle steps, fresh executor
    request_stop()      make run() return

Locking (docs/research/env_check.md): one `threading.Lock` of our own guards `data`; while the viewer
window is alive the viewer's mutex is taken inside it as well (the viewer thread only uses its own mutex,
so the order own -> viewer cannot deadlock). Holding our own lock as the outer one keeps every thread
safe even after the window is closed, when `viewer.lock()` silently degrades to a no-op.
"""
from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
import traceback
from concurrent.futures import Future
from typing import Callable

import mujoco
import numpy as np

from arc.control.motion import MotionExecutor, MotionPlan
from arc.scenes.base import JudgeResult
from arc.scenes.registry import make_task

log = logging.getLogger("arc.server")

CONTROL_DT = 0.02          # 50 Hz control (CONTRACT section 3)
JUDGE_PERIOD_S = 0.2       # judge polled every 0.2 s of sim time
VIEWER_SYNC_PERIOD_S = 1 / 60
MAX_LAG_S = 0.25           # real-time pacing: if the sim falls further behind than this, drop the backlog


class RenderWorker:
    """The one thread that owns every `mujoco.Renderer` (GL contexts are bound to their creating thread).

    Renderers are created lazily per (width, height). Agent cameras show geom groups 0-2 only (group 3+ =
    collision-only geoms) and no sites. The depth pass (used by probe) additionally hides
    `depth_hidden_groups` (e.g. translucent goal ghosts that are visible in RGB but are not surfaces)."""

    def __init__(self, model: mujoco.MjModel, depth_hidden_groups=()):
        self._model = model
        self._queue: queue.Queue = queue.Queue()
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self.scene_option = mujoco.MjvOption()
        self.scene_option.geomgroup[:] = 0
        self.scene_option.geomgroup[:3] = 1
        self.scene_option.sitegroup[:] = 0
        self.depth_option = None   # None = depth uses the RGB scene as is
        hidden = sorted({int(g) for g in depth_hidden_groups if 0 <= int(g) < len(self.scene_option.geomgroup)})
        if hidden:
            self.depth_option = mujoco.MjvOption()
            self.depth_option.geomgroup[:] = self.scene_option.geomgroup
            self.depth_option.sitegroup[:] = 0
            for g in hidden:
                self.depth_option.geomgroup[g] = 0
        # metric depth at the far clipping plane = "no surface"
        self.far_m = float(model.vis.map.zfar * model.stat.extent)
        self.max_size = (int(model.vis.global_.offwidth), int(model.vis.global_.offheight))
        self._thread = threading.Thread(target=self._loop, name="arc-render", daemon=True)
        self._thread.start()

    def render(self, data: mujoco.MjData, cameras: list[str], width: int, height: int, *,
               depth: bool = True, timeout: float = 30.0) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
        """Render `cameras` (MJCF names) from `data` (a private snapshot the caller does not mutate meanwhile).
        Returns {camera_name: (rgb uint8 HxWx3, depth float32 HxW metres or None)}."""
        if width > self.max_size[0] or height > self.max_size[1]:
            raise ValueError(f"image {width}x{height} exceeds the model's offscreen buffer "
                             f"{self.max_size[0]}x{self.max_size[1]} (<visual><global offwidth/offheight>)")
        fut: Future = Future()
        self._queue.put((data, list(cameras), int(width), int(height), bool(depth), fut))
        return fut.result(timeout)

    def close(self, timeout: float = 2.0) -> None:
        self._queue.put(None)
        self._thread.join(timeout)

    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            data, cameras, w, h, depth, fut = item
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                fut.set_result(self._render(data, cameras, w, h, depth))
            except BaseException as exc:  # delivered to the waiting caller
                fut.set_exception(exc)
        for r in self._renderers.values():
            try:
                r.close()
            except Exception:
                pass

    def _render(self, data, cameras, w, h, depth):
        r = self._renderers.get((w, h))
        if r is None:
            r = self._renderers[(w, h)] = mujoco.Renderer(self._model, h, w)  # height first
        out = {}
        for cam in cameras:
            r.update_scene(data, camera=cam, scene_option=self.scene_option)
            rgb = r.render().copy()
            dep = None
            if depth:  # depth pass: same scene, or re-built without the depth-hidden groups
                if self.depth_option is not None:
                    r.update_scene(data, camera=cam, scene_option=self.depth_option)
                r.enable_depth_rendering()
                try:
                    dep = r.render().copy()
                finally:
                    r.disable_depth_rendering()
            out[cam] = (rgb, dep)
        return out


class SimRuntime:
    """Physics + viewer + executor + renderer for one task. See module docstring for the threading model."""

    def __init__(self, task_name: str, *, seed: int = 0, viewer: bool = True, realtime: bool = True,
                 control_dt: float = CONTROL_DT):
        self.task_name = task_name
        self.task = make_task(task_name)
        self.model = self.task.build_model()
        self.data = mujoco.MjData(self.model)
        self.robot = self.task.robot()
        self.ids = self.robot.ids(self.model)
        self.control_dt = float(control_dt)
        self.n_substeps = max(1, int(round(self.control_dt / self.model.opt.timestep)))
        self.tick_dt = self.n_substeps * float(self.model.opt.timestep)
        if abs(self.tick_dt - self.control_dt) > 0.01 * self.control_dt:
            log.warning("control_dt %.4f is not a multiple of timestep %.5f; control tick = %.4f s",
                        self.control_dt, self.model.opt.timestep, self.tick_dt)
        self.realtime = bool(realtime)
        self.want_viewer = bool(viewer)
        self.seed = int(seed)

        self._lock = threading.Lock()
        self._viewer = None                      # mujoco.viewer.Handle while the window is open
        self._stop = threading.Event()
        self._wake = threading.Event()           # cuts the idle sleep short when work arrives (no-realtime)
        self._idle = threading.Event()           # set by the physics loop whenever the executor is idle
        self._idle.set()
        self._running = False
        self._error_counts: dict[str, int] = {}

        self.executor = MotionExecutor(self.model, self.robot, self.control_dt)
        self.renderer = RenderWorker(self.model, depth_hidden_groups=self.task.depth_hidden_geomgroups())
        self.latest_judge: JudgeResult | None = None
        self.judge_hooks: list[Callable[[JudgeResult, float], None]] = []
        self.viewer_target_world: np.ndarray | None = None   # drawn as a small sphere in the viewer
        self.recorder = None                     # optional arc.server.recorder.VideoRecorder (people only)
        self.reset(seed)

    # ------------------------------------------------------------------ locking & state access
    @contextlib.contextmanager
    def locked(self):
        """Exclusive access to `self.data` (our lock, plus the viewer's mutex while the window is open)."""
        with self._lock:
            v = self._viewer
            if v is None:
                yield
            else:
                with v.lock():
                    yield

    def snapshot(self) -> mujoco.MjData:
        """A private copy of the live state with all derived quantities (kinematics, contacts) recomputed.
        Only the state vectors are copied under the lock; mj_forward runs outside it."""
        m = self.model
        snap = mujoco.MjData(m)
        with self.locked():
            d = self.data
            snap.time = d.time
            snap.qpos[:] = d.qpos
            snap.qvel[:] = d.qvel
            snap.act[:] = d.act
            snap.ctrl[:] = d.ctrl
            snap.qacc_warmstart[:] = d.qacc_warmstart
            if m.nmocap:
                snap.mocap_pos[:] = d.mocap_pos
                snap.mocap_quat[:] = d.mocap_quat
            if m.neq:
                snap.eq_active[:] = d.eq_active
        mujoco.mj_forward(m, snap)
        return snap

    @property
    def sim_time(self) -> float:
        return float(self.data.time)

    @property
    def viewer_alive(self) -> bool:
        return self._viewer is not None

    def judge_now(self) -> JudgeResult:
        with self.locked():
            return self.task.judge(self.model, self.data)

    def busy(self) -> bool:
        with self.locked():
            return bool(self.executor.busy())

    # ------------------------------------------------------------------ commands from other threads
    def submit(self, plan: MotionPlan):
        """Queue a motion plan on the executor; returns its handle (`.wait(timeout) -> MotionOutcome`)."""
        with self.locked():
            handle = self.executor.submit(plan)
            self._idle.clear()
        self._wake.set()
        return handle

    def abort_motions(self) -> None:
        with self.locked():
            self.executor.abort_all()

    def wait_idle(self, timeout: float) -> bool:
        """Block until the executor has no motion left (event-driven; set by the physics loop)."""
        if not self._running:
            return not self.busy()
        return self._idle.wait(timeout)

    def wait_settled(self, dof_adr, speed_tol: float, max_sim_s: float, *, n_ticks: int = 3,
                     poll_s: float = 0.004) -> tuple[bool, float]:
        """Block until every dof in `dof_adr` moves slower than `speed_tol` on `n_ticks` consecutive control
        ticks, or until `max_sim_s` of simulated time passed (wall-clock guard 3x + 2 s, in case physics
        stalls). Returns (settled, max |qvel| of the last sample). Without a running physics loop it only
        samples the current state once."""
        adr = np.asarray(dof_adr, dtype=int)

        def sample() -> tuple[float, float]:
            with self.locked():
                return float(self.data.time), float(np.max(np.abs(self.data.qvel[adr]))) if adr.size else 0.0

        t0, v = sample()
        if not self._running or max_sim_s <= 0:
            return v < speed_tol, v
        wall_end = time.monotonic() + 3.0 * max_sim_s + 2.0
        last_t, count = t0, (1 if v < speed_tol else 0)
        while count < n_ticks:
            if last_t - t0 >= max_sim_s or time.monotonic() > wall_end or not self._running:
                return False, v
            time.sleep(poll_s)
            t, v = sample()
            if t == last_t:
                continue
            last_t = t
            count = count + 1 if v < speed_tol else 0
        return True, v

    def render(self, data: mujoco.MjData, cameras: list[str], width: int, height: int, *, depth: bool = True):
        return self.renderer.render(data, cameras, width, height, depth=depth)

    def reset(self, seed: int) -> None:
        """Abort motions, reset the task with `seed` and let it settle while the executor holds the reset pose
        (so gravity feed-forward is active during settling and no stale targets survive the reset)."""
        rng = np.random.default_rng(int(seed))
        with self.locked():
            self.executor.abort_all()
            mujoco.mj_resetData(self.model, self.data)
            self.task.reset(self.model, self.data, rng)
            self.executor.reset(self.data)           # hold the measured (= reset) configuration
            n_ticks = -(-int(self.task.settle_steps()) // self.n_substeps)   # ceil
            for _ in range(n_ticks):
                self.executor.tick(self.data)
                for _ in range(self.n_substeps):
                    mujoco.mj_step(self.model, self.data)
            self.latest_judge = self.task.judge(self.model, self.data)
            self.seed = int(seed)
        self.viewer_target_world = None
        self._idle.set()

    def request_stop(self) -> None:
        self._stop.set()
        self._wake.set()

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    # ------------------------------------------------------------------ viewer
    def start_viewer(self) -> None:
        """Open the passive viewer (main thread, before run()). The window appears ~1 s later."""
        import mujoco.viewer  # imported lazily: needs a display

        with self._lock:
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data,
                                                        show_left_ui=False, show_right_ui=False)
            # Initial free camera: in front of the work area looking back at the robot (like the agent's `front`
            # camera), framed on the workspace instead of the whole floor. The user can still orbit/zoom freely.
            try:
                lo, hi = self.task.workspace_bounds()
                centre = 0.5 * (np.asarray(lo, float) + np.asarray(hi, float))
                centre[2] = self.task.table_height() + 0.08
                cam = self._viewer.cam
                cam.lookat[:] = self.robot.base_to_world(self.model, self.data, centre)   # data: lock held
                cam.distance = 1.35
                cam.azimuth = 180.0
                cam.elevation = -28.0
            except Exception:  # noqa: BLE001 - cosmetic only
                log.debug("could not set the initial viewer camera", exc_info=True)
        log.info("viewer window opened")

    def _viewer_step(self, now: float, next_sync: float) -> float:
        v = self._viewer
        if v is None:
            return next_sync
        if not v.is_running():
            with self._lock:
                self._viewer = None
            log.warning("viewer window was closed; the server keeps running headless")
            return next_sync
        if now < next_sync:
            return next_sync
        try:
            self._draw_viewer_markers(v)
            v.sync()  # locks the viewer mutex internally; we hold no lock here
        except Exception:
            self._log_error("viewer.sync")
        return now + VIEWER_SYNC_PERIOD_S

    def _draw_viewer_markers(self, v) -> None:
        scn = v.user_scn
        if scn is None:
            return
        pos = self.viewer_target_world
        if pos is None:
            scn.ngeom = 0
            return
        mujoco.mjv_initGeom(scn.geoms[0], int(mujoco.mjtGeom.mjGEOM_SPHERE), np.array([0.01, 0.0, 0.0]),
                            np.asarray(pos, float), np.eye(3).reshape(9), np.array([0.1, 0.9, 0.2, 0.5], np.float32))
        scn.ngeom = 1

    # ------------------------------------------------------------------ physics loop (main thread)
    def run(self) -> None:
        """Physics loop. Returns after request_stop(). Real-time paced when `realtime`; otherwise motions run
        as fast as possible while the executor is busy and the idle arm is still simulated at real-time pace
        (so an idle server does not burn a CPU core)."""
        m, d = self.model, self.data
        judge_every = max(1, int(round(JUDGE_PERIOD_S / self.tick_dt)))
        tick = 0
        next_sync = 0.0
        anchor_wall, anchor_sim = time.perf_counter(), 0.0
        self._running = True
        try:
            while not self._stop.is_set():
                with self.locked():
                    ex = self.executor
                    try:
                        ex.tick(d)
                    except Exception:
                        self._log_error("executor.tick")
                        with contextlib.suppress(Exception):
                            ex.abort_all()
                    for _ in range(self.n_substeps):
                        mujoco.mj_step(m, d)
                    busy = bool(ex.busy())
                    if busy:  # updated under the lock so it cannot race with submit()
                        self._idle.clear()
                    else:
                        self._idle.set()
                    if self.recorder is not None:
                        try:
                            self.recorder.maybe_capture(d, busy)
                        except Exception:
                            self._log_error("recorder")
                tick += 1
                if tick % judge_every == 0:
                    self._poll_judge()

                now = time.perf_counter()
                next_sync = self._viewer_step(now, next_sync)

                if self.realtime or not busy:
                    anchor_sim += self.tick_dt
                    slack = anchor_wall + anchor_sim - time.perf_counter()
                    if slack > 0:
                        if self.realtime:
                            time.sleep(slack)
                        else:
                            self._wake.wait(slack)
                            self._wake.clear()
                    elif slack < -MAX_LAG_S:
                        anchor_wall, anchor_sim = time.perf_counter(), 0.0
                else:  # as fast as possible; keep the anchor fresh for when we go idle again
                    anchor_wall, anchor_sim = time.perf_counter(), 0.0
        finally:
            self._running = False
            self._idle.set()

    def _poll_judge(self) -> None:
        try:
            with self.locked():
                res = self.task.judge(self.model, self.data)
                t = float(self.data.time)
        except Exception:
            self._log_error("task.judge")
            return
        self.latest_judge = res
        for hook in list(self.judge_hooks):
            try:
                hook(res, t)
            except Exception:
                self._log_error("judge hook")

    def _log_error(self, where: str) -> None:
        """Log a traceback, but only the first few times per call site (the loop runs at 50 Hz)."""
        n = self._error_counts.get(where, 0) + 1
        self._error_counts[where] = n
        if n <= 3:
            log.error("error in %s (occurrence %d):\n%s", where, n, traceback.format_exc())
        elif n == 4:
            log.error("error in %s keeps happening; suppressing further tracebacks", where)

    # ------------------------------------------------------------------ shutdown
    def start_recording(self, path, *, idle_hold_s: float | None = None, title: str = "") -> None:
        """Record an MP4 of the episode from the viewer's initial view (see arc/server/recorder.py)."""
        from arc.server.recorder import VideoRecorder

        lookat = self._workspace_lookat()
        self.recorder = VideoRecorder(self.model, path, lookat_world=lookat, idle_hold_s=idle_hold_s, title=title)

    def _workspace_lookat(self) -> np.ndarray:
        lo, hi = self.task.workspace_bounds()
        centre = 0.5 * (np.asarray(lo, float) + np.asarray(hi, float))
        centre[2] = self.task.table_height() + 0.08
        return np.asarray(self.robot.base_to_world(self.model, self.snapshot(), centre), float)

    def close(self) -> None:
        """Stop motions, the render worker, the recorder and the viewer. Call after run() returned."""
        with contextlib.suppress(Exception):
            self.abort_motions()
        rec, self.recorder = self.recorder, None
        if rec is not None:
            with contextlib.suppress(Exception):
                rec.close()
        with contextlib.suppress(Exception):
            self.renderer.close()
        v = self._viewer
        if v is not None:
            with self._lock:
                self._viewer = None
            with contextlib.suppress(Exception):
                v.close()
