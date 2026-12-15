"""The 8 agent tools (docs/CONTRACT.md section 6.2) and the episode bookkeeping around them.

`ToolService.call(name, args)` is the single entry point used by the HTTP layer. Calls are serialised (one
agent drives one robot). Each call: assigns a call index, starts the episode clock on the first call,
dispatches to a handler, encodes + saves the returned images, appends a trace row (with a privileged judge
snapshot) and rewrites episode.json.

Motion validation order (each rejection = one explanatory line, robot does not move):
    episode over -> budget -> arguments -> workspace bounds -> |target - measured TCP| -> |dyaw| -> IK path
"""
from __future__ import annotations

import base64
import logging
import math
import secrets
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np

from arc.control.contacts import gripper_contacts
from arc.control.ik import IKSolver
from arc.control.motion import MotionOutcome, MotionPlan, plan_cartesian, plan_gripper, plan_joint
from arc.perception.camera import CameraCalib, calib_text, calibrate, deproject, intersect_plane, project
from arc.perception.overlay import annotate, png_bytes
from arc.robots.base import topdown_quat, yaw_of_tcp
from arc.scenes.base import JudgeResult

from .profile import Profile
from .runtime import SimRuntime
from .trace import TraceWriter, to_jsonable

log = logging.getLogger("arc.server")

TOOL_NAMES = ("get_task_info", "observe", "probe", "move_to", "move_by", "gripper", "go_home", "finish")
ACTION_TOOLS = frozenset({"move_to", "move_by", "gripper", "go_home"})

HOME_JOINT_SPEED = 0.8       # rad/s average joint speed of go_home (min-jerk peak = 1.875x)
REACHED_TOL_M = 0.01         # "reached target" if the measured TCP ends within this distance
YAW_REPORT_TOL = 0.05        # report the yaw error when it exceeds this [rad]
PNG_COMPRESS_LEVEL = 1       # ~5x faster than PIL's default 6 for ~10% larger files (pixels identical)
PROBE_MAX_POINTS = 8

END_REASONS = {  # end_reason code -> words used in "Episode is over (<words>). Stop now."
    "success": "the judge confirmed success",
    "give_up": "you gave up",
    "finish_attempts_exhausted": "no finish attempts left",
    "finish_claimed": "the finish claim was submitted",
    "max_actions": "the action budget is used up",
    "max_wall_time": "the wall-time budget is used up",
    "admin_reset": "the operator reset the simulation",
    "admin_shutdown": "the server was shut down",
}


class ArgError(ValueError):
    """Agent-facing argument problem (returned as ok=false text, never an HTTP error)."""


# =============================================================================================== args
@dataclass(frozen=True)
class P:
    """One tool parameter: kind in num | bool | choice | note | cameras | label | points."""
    kind: str
    required: bool = False
    default: Any = None
    choices: tuple = ()


NOTE = P("note", required=True)
_SPECS: dict[str, dict[str, P]] = {
    "get_task_info": {},
    "observe": {"cameras": P("cameras")},
    "probe": {"camera": P("label", required=True), "points": P("points", required=True), "plane_z": P("num")},
    "move_to": {"x": P("num", True), "y": P("num", True), "z": P("num", True), "yaw": P("num"),
                "gripper": P("choice", choices=("open", "close")), "guarded": P("bool"), "note": NOTE},
    "move_by": {"dx": P("num", default=0.0), "dy": P("num", default=0.0), "dz": P("num", default=0.0),
                "dyaw": P("num", default=0.0), "gripper": P("choice", choices=("open", "close")),
                "guarded": P("bool"), "note": NOTE},
    "gripper": {"command": P("choice", True, choices=("open", "close")), "note": NOTE},
    "go_home": {"note": NOTE},
    "finish": {"status": P("choice", True, choices=("success", "give_up")), "note": NOTE},
}


def _to_float(name: str, v: Any) -> float:
    if isinstance(v, bool):
        raise ArgError(f"`{name}` must be a number, got {v!r}")
    if isinstance(v, str):
        try:
            v = float(v.strip())
        except ValueError:
            raise ArgError(f"`{name}` must be a number, got {v!r}") from None
    if not isinstance(v, (int, float)):
        raise ArgError(f"`{name}` must be a number, got {v!r}")
    try:
        x = float(v)
    except OverflowError:
        raise ArgError(f"`{name}` is out of range") from None
    if not math.isfinite(x):
        raise ArgError(f"`{name}` must be a finite number, got {v!r}")
    return x


def _convert(name: str, v: Any, p: P) -> Any:
    if v is None or (isinstance(v, str) and v.strip() == "" and p.kind not in ("note",)):
        if p.required:
            if p.kind == "note":
                raise ArgError(f"`{name}` is required: one sentence on what you see and why you act (>= 3 characters)")
            hint = {"num": "a number", "choice": " or ".join(repr(c) for c in p.choices)}.get(p.kind, "a value")
            raise ArgError(f"`{name}` is required ({hint})")
        return p.default
    if p.kind == "num":
        return _to_float(name, v)
    if p.kind == "bool":
        if isinstance(v, bool):
            return v
        if isinstance(v, str) and v.strip().lower() in ("true", "false"):
            return v.strip().lower() == "true"
        raise ArgError(f"`{name}` must be true or false, got {v!r}")
    if p.kind == "choice":
        s = str(v).strip().lower()
        if s not in p.choices:
            raise ArgError(f"`{name}` must be one of {', '.join(repr(c) for c in p.choices)}, got {v!r}")
        return s
    if p.kind == "note":
        s = str(v).strip()
        if len(s) < 3:
            raise ArgError(f"`{name}` is required: one sentence on what you see and why you act (>= 3 characters)")
        return s
    if p.kind == "label":
        return str(v).strip()
    if p.kind == "cameras":
        if isinstance(v, str):
            v = [x for x in v.replace(",", " ").split() if x]
        if not isinstance(v, (list, tuple)) or not all(isinstance(x, str) for x in v):
            raise ArgError(f"`{name}` must be a list of camera labels or null, got {v!r}")
        out: list[str] = []
        for x in v:
            if x.strip() and x.strip() not in out:
                out.append(x.strip())
        if not out:
            raise ArgError(f"`{name}` must name at least one camera (or be null for the default cameras)")
        return out
    if p.kind == "points":
        if (isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) and
                                                                not isinstance(x, bool) for x in v)):
            v = [v]  # a single [u, v] pair
        if not isinstance(v, (list, tuple)) or not (1 <= len(v) <= PROBE_MAX_POINTS):
            raise ArgError(f"`{name}` must be a list of 1-{PROBE_MAX_POINTS} [u, v] pixel pairs, got {v!r}")
        pts = []
        for k, pt in enumerate(v):
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise ArgError(f"`{name}[{k}]` must be a [u, v] pixel pair, got {pt!r}")
            pts.append((_to_float(f"{name}[{k}][0]", pt[0]), _to_float(f"{name}[{k}][1]", pt[1])))
        return pts
    raise AssertionError(p.kind)


def parse_args(tool: str, args: Any) -> SimpleNamespace:
    """Validate and convert raw JSON args against the tool's spec; raises ArgError with an LLM-readable message."""
    spec = _SPECS[tool]
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ArgError("arguments must be a JSON object of named parameters")
    unknown = sorted(set(args) - set(spec))
    if unknown:
        valid = ", ".join(spec) or "no arguments"
        raise ArgError(f"unknown argument(s) {', '.join(unknown)}; {tool} takes: {valid}")
    return SimpleNamespace(**{n: _convert(n, args.get(n), p) for n, p in spec.items()})


# =============================================================================================== state
@dataclass
class Reply:
    ok: bool
    text: str
    images: list[tuple[str, np.ndarray]] = field(default_factory=list)  # (label, annotated rgb)
    data: dict = field(default_factory=dict)
    privileged: dict = field(default_factory=dict)  # trace-only (never returned to the agent)


@dataclass
class Measured:
    pos: np.ndarray        # TCP position, base frame
    yaw: float
    opening: float
    tactile: dict | None   # None when the profile disables tactile feedback
    t_sim: float


@dataclass
class CameraView:
    """What the agent last received from one camera (probe uses exactly this depth + calibration)."""
    call_index: int
    calib: CameraCalib
    depth: np.ndarray | None


def _iso(t: float | None) -> str | None:
    return None if t is None else datetime.fromtimestamp(t).astimezone().isoformat(timespec="milliseconds")


@dataclass
class Episode:
    episode_id: str
    task: str
    seed: int
    profile: str
    started_wall: float
    first_call_wall: float | None = None
    ended_wall: float | None = None
    end_reason: str | None = None
    success: bool = False
    time_to_success_s: float | None = None
    first_judge_success_s: float | None = None
    n_tool_calls: Counter = field(default_factory=Counter)
    n_actions: int = 0
    n_rejected: int = 0
    n_grasp_attempts: int = 0
    n_finish_attempts: int = 0
    n_guarded_stops: int = 0
    judge_final: dict | None = None

    @property
    def over(self) -> bool:
        return self.end_reason is not None

    def to_json(self) -> dict:
        return {
            "task": self.task, "seed": self.seed, "profile": self.profile, "episode_id": self.episode_id,
            "started_at": _iso(self.started_wall), "first_call_at": _iso(self.first_call_wall),
            "ended_at": _iso(self.ended_wall), "end_reason": self.end_reason, "success": self.success,
            "time_to_success_s": self.time_to_success_s, "first_judge_success_s": self.first_judge_success_s,
            "n_tool_calls": dict(self.n_tool_calls), "n_actions": self.n_actions, "n_rejected": self.n_rejected,
            "n_grasp_attempts": self.n_grasp_attempts, "n_finish_attempts": self.n_finish_attempts,
            "n_guarded_stops": self.n_guarded_stops, "judge_final": self.judge_final,
        }


def _judge_dict(res: JudgeResult | None, details: bool = False) -> dict | None:
    if res is None:
        return None
    out = {"success": bool(res.success), "progress": float(res.progress)}
    if details:
        out["details"] = to_jsonable(res.details)
    return out


def _new_episode_id() -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"


def _calib_dict(c: CameraCalib) -> dict:
    return {"width": c.width, "height": c.height, "fx": round(c.fx, 3), "fy": round(c.fy, 3),
            "cx": round(c.cx, 3), "cy": round(c.cy, 3), "moving": bool(c.moving),
            "R_base_cam": np.round(np.asarray(c.R_base_cam), 5).tolist(),
            "t_base_cam": np.round(np.asarray(c.t_base_cam), 5).tolist()}


def _f(x: float, nd: int) -> str:
    """Fixed-point format without a "-0.00" for values that round to zero."""
    return f"{round(float(x), nd) + 0.0:.{nd}f}"


def _fmt_wall_left(s: float) -> str:
    return f"{int(s // 60)} min" if s >= 120 else f"{int(max(s, 0))} s"


def normalize_yaw(yaw_req: float, yaw_now: float) -> float:
    """Parallel-gripper symmetry: the yaw equivalent to `yaw_req` modulo pi that is closest to `yaw_now`."""
    return float(yaw_req + math.pi * round((yaw_now - yaw_req) / math.pi))


# =============================================================================================== service
class ToolService:
    """Agent tools + episode state for one SimRuntime. Thread-safe; tool calls are serialised."""

    def __init__(self, runtime: SimRuntime, profile: Profile, trace: TraceWriter, *, task_name: str, seed: int):
        self.rt = runtime
        self.prof = profile
        self.trace = trace
        self.task_name = task_name
        self.model = runtime.model
        self.robot = runtime.robot
        self.task = runtime.task
        self.ik = IKSolver(self.model, self.robot)   # used only from the (serialised) tool thread
        self.cams = {c.label: c for c in self.task.cameras()}
        self.default_cams = [lbl for lbl in self.task.default_cameras() if lbl in self.cams] or list(self.cams)[:1]
        lo, hi = self.task.workspace_bounds()
        self.ws_lo, self.ws_hi = np.asarray(lo, float), np.asarray(hi, float)
        self.table_z = float(self.task.table_height())
        self.settle_ticks = int(round(profile.action.settle_s / runtime.control_dt))
        W, H = profile.perception.image_width, profile.perception.image_height
        mw, mh = runtime.renderer.max_size
        if W > mw or H > mh:
            raise ValueError(f"profile image size {W}x{H} exceeds the model offscreen buffer {mw}x{mh}")

        self._call_lock = threading.Lock()     # one tool call at a time
        self._reset_gen = 0                    # bumped by admin_reset; plans of an older generation never start
        self._call_gen = 0
        self._state_lock = threading.RLock()   # episode state (also touched by the physics-thread judge hook)
        self._call_index = 0
        self._views: dict[str, CameraView] = {}
        self._gripper_word = "open"            # last commanded gripper state (task.reset opens the gripper)
        self.episode = Episode(_new_episode_id(), task_name, int(seed), profile.name, time.time())
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="arc-img")  # PIL/zlib release the GIL
        runtime.judge_hooks.append(self._on_judge)
        self.trace.write_episode(self.episode.to_json())

    # ------------------------------------------------------------------------------------- entry point
    def call(self, name: str, args: Any) -> tuple[int, dict]:
        """Run one agent tool. Returns (http_status, response dict as in CONTRACT 6.1)."""
        arrived_in = self.episode.episode_id   # a request queued across an admin reset must not leak into
        with self._call_lock:                   # the new episode
            return self._call(name, args, arrived_in)

    def _call(self, name: str, args: Any, arrived_in: str) -> tuple[int, dict]:
        t0 = time.time()
        stale = arrived_in != self.episode.episode_id
        with self._state_lock:
            self._call_gen = self._reset_gen
            self._call_index += 1
            i = self._call_index
            ep = self.episode
            if not stale:
                if ep.first_call_wall is None and not ep.over:
                    ep.first_call_wall = t0       # the episode clock starts at the first agent call
                self._check_wall_budget()
            was_over = ep.over
            if not was_over and not stale and name in _SPECS:
                ep.n_tool_calls[name] += 1
        status = 200
        try:
            if stale:
                reply = Reply(False, f"Episode is over ({END_REASONS['admin_reset']}). Stop now.",
                              data={"episode_over": True, "end_reason": "admin_reset"})
            elif was_over:
                reply = self._over_reply()
            elif name not in _SPECS:
                reply = Reply(False, f"Unknown tool {name!r}. Available tools: {', '.join(TOOL_NAMES)}.")
            else:
                reply = getattr(self, f"_tool_{name}")(i, args)
                if name in ACTION_TOOLS and reply.data.get("rejected"):
                    with self._state_lock:
                        ep.n_rejected += 1
        except ArgError as e:
            reply = Reply(False, f"[{name} #{i}] Bad arguments: {e}.")
        except Exception as exc:  # a server bug, not an agent mistake
            log.error("tool %s #%d failed:\n%s", name, i, traceback.format_exc())
            status = 500
            reply = Reply(False, f"[{name} #{i}] Internal server error ({type(exc).__name__}). "
                                 "This is a harness bug, not your fault; observe and continue.",
                          privileged={"traceback": traceback.format_exc()})

        # images: encode once (in parallel), save exactly what is sent
        images, paths = [], []
        pngs = self._pool.map(lambda li: png_bytes(li[1], compress_level=PNG_COMPRESS_LEVEL), reply.images)
        for (label, _), png in zip(reply.images, pngs):
            paths.append(self.trace.save_frame(i, label, png))
            images.append({"label": label, "png_b64": base64.b64encode(png).decode("ascii")})

        with self._state_lock:
            if not ep.over and ep.n_actions >= self.prof.episode.max_actions:
                self._end_episode("max_actions")
                reply.text += f"\nEpisode is over ({END_REASONS['max_actions']}). Stop now."
            judge = self._safe_judge()
            row = {
                "i": i, "tool": name, "args": args, "ok": reply.ok, "text": reply.text, "images": paths,
                "t_wall": t0, "t_rel_s": (t0 - ep.first_call_wall) if ep.first_call_wall else None,
                "t_sim": self.rt.sim_time, "judge": _judge_dict(judge), "episode_id": ep.episode_id,
                "duration_s": round(time.time() - t0, 4), "http_status": status,
            }
            if reply.privileged:
                row["privileged"] = reply.privileged
            self.trace.append(row)
            self.trace.write_episode(ep.to_json())
        data = dict(reply.data)
        data.setdefault("call", i)
        return status, {"ok": bool(reply.ok), "text": reply.text, "images": images, "data": to_jsonable(data)}

    # ------------------------------------------------------------------------------------- episode
    def _check_wall_budget(self) -> None:
        ep = self.episode
        if (not ep.over and ep.first_call_wall is not None
                and time.time() - ep.first_call_wall > self.prof.episode.max_wall_time_s):
            self._end_episode("max_wall_time")

    def _end_episode(self, reason: str, *, success: bool = False, judge: JudgeResult | None = None) -> None:
        """Mark the current episode over (idempotent) and rewrite episode.json."""
        with self._state_lock:
            ep = self.episode
            if ep.over:
                return
            ep.end_reason = reason
            ep.ended_wall = time.time()
            ep.success = bool(success)
            if success and ep.first_call_wall is not None:
                ep.time_to_success_s = round(ep.ended_wall - ep.first_call_wall, 3)
                if ep.first_judge_success_s is None:
                    ep.first_judge_success_s = ep.time_to_success_s
            if judge is None:
                judge = self._safe_judge()
            ep.judge_final = _judge_dict(judge, details=True)
            self.trace.write_episode(ep.to_json())
        log.info("episode %s ended: %s (success=%s)", ep.episode_id, reason, success)

    def _over_reply(self) -> Reply:
        reason = self.episode.end_reason or "admin_shutdown"
        return Reply(False, f"Episode is over ({END_REASONS.get(reason, reason)}). Stop now.",
                     data={"episode_over": True, "end_reason": reason})

    def _on_judge(self, res: JudgeResult, t_sim: float) -> None:
        """Physics-thread hook (every 0.2 s sim): first judge success time + wall-time budget."""
        with self._state_lock:
            ep = self.episode
            if ep.first_call_wall is None or ep.over:
                return
            if res.success and ep.first_judge_success_s is None:
                ep.first_judge_success_s = round(time.time() - ep.first_call_wall, 3)
                self.trace.write_episode(ep.to_json())
            self._check_wall_budget()

    def _safe_judge(self) -> JudgeResult | None:
        try:
            return self.rt.judge_now()
        except Exception:
            log.error("judge failed:\n%s", traceback.format_exc())
            return None

    # ------------------------------------------------------------------------------------- measuring
    def _measure(self, snap: mujoco.MjData) -> Measured:
        pos, R = self.robot.tcp_pose_base(self.model, snap)
        tactile = gripper_contacts(self.model, snap, self.robot) if self.prof.perception.tactile else None
        return Measured(pos=np.asarray(pos, float), yaw=float(yaw_of_tcp(self.robot, R)),
                        opening=float(self.robot.gripper_opening(self.model, snap)), tactile=tactile,
                        t_sim=float(snap.time))

    @staticmethod
    def _tactile_text(t: dict | None) -> str:
        if t is None:
            return "off"
        parts = []
        if t.get("left_finger") and t.get("right_finger"):
            parts.append("both fingers touching")
        elif t.get("left_finger"):
            parts.append("left finger touching")
        elif t.get("right_finger"):
            parts.append("right finger touching")
        if t.get("palm"):
            parts.append("palm touching")
        if t.get("holding"):
            parts.append("something is held between the fingers")
        return ", ".join(parts) if parts else "no contact"

    def _budget(self) -> dict:
        ep, E = self.episode, self.prof.episode
        elapsed = 0.0 if ep.first_call_wall is None else time.time() - ep.first_call_wall
        return {"actions_left": max(0, E.max_actions - ep.n_actions), "max_actions": E.max_actions,
                "wall_left_s": round(max(0.0, E.max_wall_time_s - elapsed), 1),
                "finish_attempts_left": max(0, E.max_finish_attempts - ep.n_finish_attempts)}

    def _state_lines(self, m: Measured, image_labels: list[str] | None = None) -> list[str]:
        b = self._budget()
        lines = [
            f"TCP (base frame): x={_f(m.pos[0], 3)} y={_f(m.pos[1], 3)} z={_f(m.pos[2], 3)} m, yaw={_f(m.yaw, 2)} rad | "
            f"gripper: {self._gripper_word} ({m.opening:.3f} m) | tactile: {self._tactile_text(m.tactile)}",
            f"Budget: {b['actions_left']}/{b['max_actions']} actions left, {_fmt_wall_left(b['wall_left_s'])} "
            f"wall left, finish attempts left: {b['finish_attempts_left']}",
        ]
        if image_labels:
            P = self.prof.perception
            extras = []
            if P.grid:
                extras.append(f"pixel grid every {P.grid} px")
            if P.mark_tcp:
                extras.append("'+' marks the TCP")
            lines.append(f"Images: {', '.join(image_labels)}" + (f"  ({', '.join(extras)})" if extras else ""))
        return lines

    def _state_data(self, m: Measured) -> dict:
        return {"tcp": {"x": round(float(m.pos[0]), 4), "y": round(float(m.pos[1]), 4),
                        "z": round(float(m.pos[2]), 4), "yaw": round(m.yaw, 4)},
                "gripper": {"state": self._gripper_word, "opening_m": round(m.opening, 4)},
                "tactile": m.tactile, "budget": self._budget(), "t_sim": round(m.t_sim, 3)}

    # ------------------------------------------------------------------------------------- images
    def _capture(self, i: int, labels: list[str], snap: mujoco.MjData, m: Measured) -> tuple[list, dict]:
        """Render + annotate `labels` from `snap`; remember depth/calibration per camera for probe.
        Returns ([(label, annotated rgb)], {label: calib dict} for moving cameras)."""
        P = self.prof.perception
        W, H = P.image_width, P.image_height
        names = [self.cams[lbl].name for lbl in labels]
        frames = self.rt.render(snap, names, W, H, depth=(P.probe == "depth"))
        jobs, moving = [], {}
        for label, name in zip(labels, names):
            rgb, depth = frames[name]
            calib = calibrate(self.model, snap, self.robot, name, label, W, H)
            markers = []
            if P.mark_tcp:
                u, v, in_front = project(calib, m.pos)
                if in_front and calib.in_image(u, v):
                    markers.append((u, v, ""))
            jobs.append(self._pool.submit(annotate, rgb, grid_step_px=P.grid, caption=f"{label} #{i}",
                                          markers=markers))
            self._views[label] = CameraView(i, calib, depth)
            if calib.moving:
                moving[label] = _calib_dict(calib)
        return [(label, job.result()) for label, job in zip(labels, jobs)], moving

    def _action_images(self, i: int, snap: mujoco.MjData, m: Measured) -> tuple[list, dict]:
        if not self.prof.perception.images_after_action:
            return [], {}
        return self._capture(i, self.default_cams, snap, m)

    # ------------------------------------------------------------------------------------- motion helpers
    def _reject(self, i: int, tool: str, msg: str, code: str, snap: mujoco.MjData | None = None) -> Reply:
        if snap is None:
            snap = self.rt.snapshot()
        m = self._measure(snap)
        if not msg.startswith("Rejected"):
            msg = f"Rejected: {msg}"
        if "did not move" not in msg:
            msg += " The robot did not move."
        data = self._state_data(m)
        data["rejected"] = code
        return Reply(False, "\n".join([f"[{tool} #{i}] {msg}"] + self._state_lines(m)), data=data)

    def _action_precheck(self, i: int, tool: str) -> Reply | None:
        """Budget check shared by all action tools (the episode-over check happens in _call)."""
        with self._state_lock:
            self._check_wall_budget()
            if self.episode.over:
                return self._over_reply()
            if self.episode.n_actions >= self.prof.episode.max_actions:
                self._end_episode("max_actions")
                return self._over_reply()
        return None

    def _run_plan(self, plan: MotionPlan) -> MotionOutcome:
        """Execute a plan on the physics thread and block until it finishes (bounded wait). A plan whose call
        started before an admin reset is never submitted."""
        if self._call_gen != self._reset_gen:
            return MotionOutcome("aborted", 0, 0.0, None)
        handle = self.rt.submit(plan)
        expected = (plan.n_ticks + plan.settle_ticks) * self.rt.control_dt
        outcome = handle.wait(timeout=3.0 * expected + 10.0)
        if outcome is None:
            log.error("motion did not finish in time (expected %.2f s sim); aborting", expected)
            self.rt.abort_motions()
            outcome = handle.wait(timeout=2.0) or MotionOutcome("aborted", 0, 0.0, None)
        return outcome

    def _count_action(self) -> None:
        with self._state_lock:
            self.episode.n_actions += 1

    def _gripper_motion(self, command: str) -> MotionOutcome:
        snap = self.rt.snapshot()
        plan = plan_gripper(self.robot, snap, command, control_dt=self.rt.control_dt,
                            duration_s=self.prof.action.gripper_timeout_s, model=self.model)
        if command == "close":
            with self._state_lock:
                self.episode.n_grasp_attempts += 1
        outcome = self._run_plan(plan)
        self._gripper_word = "open" if command == "open" else "closed"
        return outcome

    @staticmethod
    def _contact_words(c: dict | None, prefix: str) -> str:
        if not c:
            return "unknown contact"
        other = {"table": "the table", "floor": "the floor", "fixture": "a fixed part of the scene",
                 "object": "an object"}.get(c.get("other", ""), "something")
        body = str(c.get("body", "gripper"))
        if body == "held_object":
            return f"the held object touched {other}"
        if prefix and body.startswith(prefix):
            body = body[len(prefix):]
        return f"{body.replace('_', ' ')} touched {other}"

    def _cartesian(self, i: int, tool: str, a: SimpleNamespace, snap: mujoco.MjData, m: Measured,
                   target: np.ndarray, yaw_req: float) -> Reply:
        """Shared body of move_to / move_by after the target has been computed."""
        A = self.prof.action
        target = np.asarray(target, float)
        # 1) workspace bounds
        if np.any(target < self.ws_lo - 1e-9) or np.any(target > self.ws_hi + 1e-9):
            lo, hi = self.ws_lo, self.ws_hi
            return self._reject(i, tool, (
                f"target x={target[0]:.3f} y={target[1]:.3f} z={target[2]:.3f} is outside the workspace "
                f"bounds x [{lo[0]:.2f}, {hi[0]:.2f}], y [{lo[1]:.2f}, {hi[1]:.2f}], z [{lo[2]:.2f}, {hi[2]:.2f}] m."),
                "workspace", snap)
        # 2) translation cap (from the MEASURED TCP)
        dist = float(np.linalg.norm(target - m.pos))
        if dist > A.max_translation_m + 1e-9:
            return self._reject(i, tool, (
                f"target is {dist:.3f} m from the current TCP; the limit is {A.max_translation_m:.3f} m per call. "
                "Move in smaller steps (intermediate waypoints)."), "max_translation", snap)
        # 3) rotation cap (yaw modulo pi, closest to the current yaw)
        yaw_t = normalize_yaw(yaw_req, m.yaw)
        dyaw = yaw_t - m.yaw
        if abs(dyaw) > A.max_rotation_rad + 1e-9:
            return self._reject(i, tool, (
                f"yaw change {abs(dyaw):.2f} rad exceeds the limit of {A.max_rotation_rad:.2f} rad per call "
                f"(yaw is taken modulo pi, closest to the current yaw {m.yaw:.2f}). Rotate in smaller steps."),
                "max_rotation", snap)
        # 4) IK along the straight-line path
        guarded = A.guarded_default if a.guarded is None else bool(a.guarded)
        quat = topdown_quat(self.robot, yaw_t)
        plan, reason = plan_cartesian(self.model, self.robot, self.ik, snap, target, quat,
                                      speed_mps=A.tcp_speed_mps, control_dt=self.rt.control_dt,
                                      max_duration_s=A.max_duration_s, settle_ticks=self.settle_ticks,
                                      guarded=guarded, symmetric_gripper=True)
        if plan is None:
            return self._reject(i, tool, reason, "ik", snap)
        flipped = reason.startswith("ok (used")   # IK chose yaw + pi: same grasp, shorter joint path
        yaw_used = math.remainder(yaw_t + math.pi, 2 * math.pi) if flipped else yaw_t
        if flipped and abs(math.remainder(yaw_used - m.yaw, 2 * math.pi)) > A.max_rotation_rad + 1e-9:
            # the flip would turn the hand by ~pi - |dyaw|: only the direct orientation respects the cap
            plan, reason = plan_cartesian(self.model, self.robot, self.ik, snap, target, quat,
                                          speed_mps=A.tcp_speed_mps, control_dt=self.rt.control_dt,
                                          max_duration_s=A.max_duration_s, settle_ticks=self.settle_ticks,
                                          guarded=guarded, symmetric_gripper=False)
            if plan is None:
                return self._reject(i, tool, reason, "ik", snap)
            flipped, yaw_used = False, yaw_t

        # execute: arm motion, then the optional gripper command
        self._count_action()
        self.rt.viewer_target_world = self.robot.base_to_world(self.model, snap, target)
        outcome = self._run_plan(plan)
        privileged: dict = {"outcome": {"status": outcome.status, "contact": outcome.contact}}
        grip_text = ""
        if a.gripper is not None:
            if outcome.status == "done":
                g = self._gripper_motion(a.gripper)
                privileged["gripper_outcome"] = g.status
                grip_text = f" Then gripper {a.gripper}: done in {g.sim_time_s:.2f} s sim."
            else:
                grip_text = f" The gripper command ({a.gripper}) was skipped because the arm motion did not complete."
        if outcome.status == "contact":
            with self._state_lock:
                self.episode.n_guarded_stops += 1

        snap2 = self.rt.snapshot()
        m2 = self._measure(snap2)
        err = float(np.linalg.norm(m2.pos - target))
        yaw_err = abs(normalize_yaw(m2.yaw, yaw_used) - yaw_used)
        yaw_txt = f", yaw err {yaw_err:.2f} rad" if yaw_err > YAW_REPORT_TOL else ""
        t = outcome.sim_time_s
        if flipped:
            yaw_txt += (f"; the host used the equivalent yaw {yaw_used:.2f} rad (= requested + pi: the same grasp "
                        "for a parallel gripper, with a shorter arm motion)")
        if outcome.status == "done" and err <= REACHED_TOL_M:
            head, ok = f"OK: reached target (pos err {err:.3f} m{yaw_txt}) in {t:.2f} s sim.", True
        elif outcome.status == "done":
            head, ok = (f"DONE, but the TCP stopped {err:.3f} m from the target{yaw_txt} after {t:.2f} s sim "
                        "(something may be blocking the gripper; check the images)."), True
        elif outcome.status == "contact":
            head, ok = (f"STOPPED (guarded): {self._contact_words(outcome.contact, self.robot.robot_body_prefix)} "
                        f"after {t:.2f} s sim; the TCP is {err:.3f} m from the target."), True
        else:
            head, ok = f"ABORTED after {t:.2f} s sim (the motion was cancelled by the host).", False
        images, moving = self._action_images(i, snap2, m2)
        data = self._state_data(m2)
        data.update(outcome={"status": outcome.status, "sim_time_s": round(t, 3), "pos_err_m": round(err, 4),
                             "target": np.round(target, 4).tolist(), "target_yaw": round(yaw_used, 4),
                             "yaw_flipped_by_pi": flipped,
                             "contact": None if not outcome.contact else
                             {k: outcome.contact.get(k) for k in ("body", "other")}})
        if moving:
            data["cameras"] = moving
        lines = [f"[{tool} #{i}] {head}{grip_text}"] + self._state_lines(m2, [lbl for lbl, _ in images])
        return Reply(ok, "\n".join(lines), images, data, privileged)

    # ------------------------------------------------------------------------------------- tools
    def _tool_get_task_info(self, i: int, args: Any) -> Reply:
        parse_args("get_task_info", args)
        snap = self.rt.snapshot()
        m = self._measure(snap)
        A, P, E = self.prof.action, self.prof.perception, self.prof.episode
        W, H = P.image_width, P.image_height
        lo, hi = self.ws_lo, self.ws_hi
        cam_blocks, cam_data = [], {}
        for label, info in self.cams.items():
            calib = calibrate(self.model, snap, self.robot, info.name, label, W, H)
            cam_data[label] = _calib_dict(calib)
            note = (" It moves with the hand: the calibration below is only valid right now; every observe "
                    "that includes this camera reports its calibration at that moment.") if calib.moving else ""
            cam_blocks.append(f"- {label}: {info.description}{note}\n" + "\n".join(
                "  " + ln for ln in calib_text(calib).splitlines()))
        if P.probe == "depth":
            probe_txt = ("probe(camera, points, plane_z=null): pixel -> base-frame xyz using the depth of the most "
                         "recent image you received from that camera (so use pixels of that image). With plane_z it "
                         "instead intersects the pixel ray with the horizontal plane z = plane_z.")
        elif P.probe == "plane":
            probe_txt = ("probe(camera, points, plane_z=null): RGB-only - intersects the pixel ray of the most recent "
                         f"image from that camera with the horizontal plane z = plane_z (default: the table, "
                         f"z = {self.table_z:.3f}). There is no depth sensing: to locate the top of an object, pass "
                         "its estimated height as plane_z.")
        else:
            probe_txt = "probe is disabled in this profile: estimate positions from the images and the calibration."
        fb = {"binary": "you are told pass/fail", "none": "you are not told the result; the first claim is final"}
        hint = f"\n{self.task.max_finish_hint}" if getattr(self.task, "max_finish_hint", "") else ""
        text = "\n".join([
            f"[get_task_info #{i}]",
            "TASK",
            f"{self.task.instruction}{hint}",
            "Success is decided by a judge in the simulator when you call finish(status=\"success\"), not by you.",
            "",
            "ROBOT",
            self.robot.description or self.robot.name,
            "",
            "FRAMES AND CONVENTIONS",
            "- Everything (TCP pose, probe results, camera extrinsics, workspace bounds) is in the robot base frame: "
            "+x forward (away from the robot), +y to the robot's left, +z up. Metres and radians.",
            "- TCP (tool centre point) = midpoint between the finger pads, not the flange. move_to / move_by "
            "command the TCP.",
            "- Orientation: top-down grasps only, parameterised by yaw (rad) about +z. yaw = 0: the fingers close "
            "along the base Y axis; yaw = +pi/2: they close along X. Yaw is equivalent modulo pi (parallel "
            "gripper); the host uses the equivalent closest to the current yaw.",
            "- Gripper: \"open\" / \"close\" only (close squeezes until the fingers stop). The opening is reported "
            "in metres between the pads.",
            "- Images: RGB, pixel (u, v) = (column, row), origin top-left. Calibration in the OpenCV convention "
            "(camera x right, y down, z forward): fx, fy, cx, cy; R_base_cam (3x3, columns = camera axes in the "
            "base frame) and t_base_cam (camera centre in the base frame).",
            "",
            f"CAMERAS (images {W}x{H})",
            *cam_blocks,
            f"Default cameras (observe without arguments, and images after every action): {', '.join(self.default_cams)}.",
            "",
            "WORKSPACE",
            f"- Table / work surface height: z = {self.table_z:.3f} m.",
            f"- Allowed TCP targets: x [{lo[0]:.2f}, {hi[0]:.2f}], y [{lo[1]:.2f}, {hi[1]:.2f}], "
            f"z [{lo[2]:.2f}, {hi[2]:.2f}] m. Targets outside are rejected.",
            "",
            "ACTION LIMITS (per motion call; larger requests are rejected and the robot does not move)",
            f"- Translation at most {A.max_translation_m:.3f} m from the MEASURED TCP; yaw change at most "
            f"{A.max_rotation_rad:.2f} rad.",
            f"- TCP speed {A.tcp_speed_mps:.2f} m/s (straight line); one motion lasts at most {A.max_duration_s:.1f} s sim.",
            f"- guarded=true stops a move at the first NEW contact of the gripper (or of a held object) with "
            f"anything (default: {'true' if A.guarded_default else 'false'}).",
            "- gripper=\"open\"/\"close\" on move_to / move_by runs AFTER the arm motion (skipped if the move "
            "stopped early).",
            "- note (required, >= 3 characters) on every action and on finish: one sentence on what you see and "
            "why you act.",
            "",
            "PERCEPTION",
            f"- Overlay: {'pixel grid every %d px with coordinate labels at the borders' % P.grid if P.grid else 'none'}"
            f"{'; a + marks the projected TCP' if P.mark_tcp else ''}; caption '<camera> #<call>'.",
            f"- {probe_txt}",
            f"- Tactile: {'finger / palm contact and whether something is held between the fingers, after every call' if P.tactile else 'off'}.",
            "",
            "BUDGET",
            f"- {E.max_actions} actions (move_to, move_by, gripper, go_home; rejected requests do not count); "
            f"{int(E.max_wall_time_s // 60)} min wall time from your first tool call; {E.max_finish_attempts} "
            f"finish attempts ({fb.get(E.finish_feedback, E.finish_feedback)}). get_task_info, observe and probe "
            "are free.",
            "",
            "CURRENT STATE",
            *self._state_lines(m),
        ])
        data = self._state_data(m)
        data.update(instruction=self.task.instruction, cameras=cam_data, default_cameras=self.default_cams,
                    table_height=self.table_z, workspace={"lo": lo.tolist(), "hi": hi.tolist()},
                    limits=dict(self.prof.raw.get("action", {})), probe_mode=P.probe,
                    episode_limits=dict(self.prof.raw.get("episode", {})))
        return Reply(True, text, data=data)

    def _tool_observe(self, i: int, args: Any) -> Reply:
        try:
            a = parse_args("observe", args)
            labels = a.cameras or list(self.default_cams)
            bad = [lbl for lbl in labels if lbl not in self.cams]
            if bad:
                raise ArgError(f"unknown camera(s) {', '.join(bad)}; available: {', '.join(self.cams)}")
        except ArgError as e:
            return Reply(False, f"[observe #{i}] Bad arguments: {e}.")
        snap = self.rt.snapshot()
        m = self._measure(snap)
        images, moving = self._capture(i, labels, snap, m)
        lines = [f"[observe #{i}] Current images and measured state."] + self._state_lines(m, labels)
        for label in moving:
            lines.append(calib_text(self._views[label].calib))
        data = self._state_data(m)
        if moving:
            data["cameras"] = moving
        return Reply(True, "\n".join(lines), images, data)

    def _tool_probe(self, i: int, args: Any) -> Reply:
        mode = self.prof.perception.probe
        try:
            a = parse_args("probe", args)
            if a.camera not in self.cams:
                raise ArgError(f"unknown camera {a.camera!r}; available: {', '.join(self.cams)}")
        except ArgError as e:
            return Reply(False, f"[probe #{i}] Bad arguments: {e}.")
        if mode == "off":
            return Reply(False, f"[probe #{i}] probe is disabled in this harness profile; estimate positions from "
                                "the images and the camera calibration instead.")
        use_plane = mode == "plane" or a.plane_z is not None
        plane_z = self.table_z if a.plane_z is None else a.plane_z
        view = self._views.get(a.camera)
        if view is None or (not use_plane and view.depth is None):
            # no image from this camera yet: use a fresh render (not returned, not cached - it would go stale)
            snap = self.rt.snapshot()
            P = self.prof.perception
            info = self.cams[a.camera]
            calib = calibrate(self.model, snap, self.robot, info.name, a.camera, P.image_width, P.image_height)
            depth = None
            if not use_plane:
                depth = self.rt.render(snap, [info.name], P.image_width, P.image_height, depth=True)[info.name][1]
            view = CameraView(-1, calib, depth)
            source = ("the current camera pose" if use_plane else "a fresh render") + \
                " (you have not received an image from this camera yet)"
        else:
            source = f"image #{view.call_index}"
        c = view.calib
        how = f"ray / plane z={plane_z:.3f} intersection" if use_plane else "depth"
        lines = [f"[probe #{i}] {a.camera} camera, {how} of {source}; base frame, metres:"]
        results = []
        for (u, v) in a.points:
            entry: dict = {"uv": [u, v]}
            if not c.in_image(u, v):
                entry.update(xyz=None, status="outside_image")
                lines.append(f"  ({u:g}, {v:g}) -> outside the image ({c.width}x{c.height})")
            else:
                p = intersect_plane(c, u, v, plane_z) if use_plane else deproject(c, u, v, view.depth)
                if p is None:
                    st = "no_intersection" if use_plane else "background"
                    entry.update(xyz=None, status=st)
                    lines.append(f"  ({u:g}, {v:g}) -> " + ("the ray does not hit that plane" if use_plane
                                                          else "no surface (background)"))
                else:
                    entry.update(xyz=[round(float(x), 4) for x in p], status="ok")
                    lines.append(f"  ({u:g}, {v:g}) -> x={_f(p[0], 3)} y={_f(p[1], 3)} z={_f(p[2], 3)}")
            results.append(entry)
        return Reply(True, "\n".join(lines), data={"camera": a.camera, "mode": "plane" if use_plane else "depth",
                                                   "plane_z": plane_z if use_plane else None,
                                                   "source_call": view.call_index if view.call_index > 0 else None,
                                                   "points": results})

    def _tool_move_to(self, i: int, args: Any) -> Reply:
        pre = self._action_precheck(i, "move_to")
        if pre:
            return pre
        try:
            a = parse_args("move_to", args)
        except ArgError as e:
            return self._reject(i, "move_to", f"Rejected: bad arguments: {e}.", "bad_args")
        snap = self.rt.snapshot()
        m = self._measure(snap)
        yaw_req = m.yaw if a.yaw is None else a.yaw
        return self._cartesian(i, "move_to", a, snap, m, np.array([a.x, a.y, a.z]), yaw_req)

    def _tool_move_by(self, i: int, args: Any) -> Reply:
        pre = self._action_precheck(i, "move_by")
        if pre:
            return pre
        try:
            a = parse_args("move_by", args)
        except ArgError as e:
            return self._reject(i, "move_by", f"Rejected: bad arguments: {e}.", "bad_args")
        snap = self.rt.snapshot()
        m = self._measure(snap)
        target = m.pos + np.array([a.dx, a.dy, a.dz])
        return self._cartesian(i, "move_by", a, snap, m, target, m.yaw + a.dyaw)

    def _tool_gripper(self, i: int, args: Any) -> Reply:
        pre = self._action_precheck(i, "gripper")
        if pre:
            return pre
        try:
            a = parse_args("gripper", args)
        except ArgError as e:
            return self._reject(i, "gripper", f"Rejected: bad arguments: {e}.", "bad_args")
        self._count_action()
        outcome = self._gripper_motion(a.command)
        snap = self.rt.snapshot()
        m = self._measure(snap)
        verb = "closed" if a.command == "close" else "opened"
        ok = outcome.status != "aborted"
        head = (f"OK: gripper {verb} (opening {m.opening:.3f} m) in {outcome.sim_time_s:.2f} s sim." if ok
                else "ABORTED: the gripper command was cancelled by the host.")
        images, moving = self._action_images(i, snap, m)
        data = self._state_data(m)
        data["outcome"] = {"status": outcome.status, "sim_time_s": round(outcome.sim_time_s, 3)}
        if moving:
            data["cameras"] = moving
        lines = [f"[gripper #{i}] {head}"] + self._state_lines(m, [lbl for lbl, _ in images])
        return Reply(ok, "\n".join(lines), images, data)

    def _tool_go_home(self, i: int, args: Any) -> Reply:
        pre = self._action_precheck(i, "go_home")
        if pre:
            return pre
        try:
            parse_args("go_home", args)
        except ArgError as e:
            return self._reject(i, "go_home", f"Rejected: bad arguments: {e}.", "bad_args")
        snap = self.rt.snapshot()
        q_now = snap.qpos[self.rt.ids["arm_qpos_adr"]].copy()
        q_home = np.asarray(self.robot.home_qpos, float)
        plan = plan_joint(q_now, q_home, max_joint_speed=HOME_JOINT_SPEED, control_dt=self.rt.control_dt,
                          settle_ticks=self.settle_ticks, kind="home")
        self._count_action()
        self.rt.viewer_target_world = None
        outcome = self._run_plan(plan)
        snap2 = self.rt.snapshot()
        m = self._measure(snap2)
        q_err = float(np.max(np.abs(snap2.qpos[self.rt.ids["arm_qpos_adr"]] - q_home)))
        ok = outcome.status == "done"
        head = (f"OK: arm at the home pose (max joint err {q_err:.3f} rad) in {outcome.sim_time_s:.2f} s sim."
                if ok else f"ABORTED after {outcome.sim_time_s:.2f} s sim (the motion was cancelled by the host).")
        images, moving = self._action_images(i, snap2, m)
        data = self._state_data(m)
        data["outcome"] = {"status": outcome.status, "sim_time_s": round(outcome.sim_time_s, 3),
                           "max_joint_err_rad": round(q_err, 4)}
        if moving:
            data["cameras"] = moving
        lines = [f"[go_home #{i}] {head}"] + self._state_lines(m, [lbl for lbl, _ in images])
        return Reply(ok, "\n".join(lines), images, data)

    def _tool_finish(self, i: int, args: Any) -> Reply:
        try:
            a = parse_args("finish", args)
        except ArgError as e:
            return Reply(False, f"[finish #{i}] Bad arguments: {e}. Nothing was submitted.")
        E = self.prof.episode
        if a.status == "give_up":
            self._end_episode("give_up")
            return Reply(True, "Episode over: you gave up. Stop now.", data={"episode_over": True,
                                                                              "end_reason": "give_up"})
        self.rt.wait_idle(timeout=10.0)
        res = self._safe_judge()
        success = bool(res is not None and res.success)
        with self._state_lock:
            ep = self.episode
            if ep.over:                  # e.g. the wall-time budget ran out while waiting for the judge
                return self._over_reply()
            ep.n_finish_attempts += 1
            left = max(0, E.max_finish_attempts - ep.n_finish_attempts)
            privileged = {"judge": _judge_dict(res, details=True)}
            if E.finish_feedback == "none":
                self._end_episode("finish_claimed", success=success, judge=res)
                return Reply(True, "Claim recorded. Episode over. Stop now.",
                             data={"episode_over": True, "end_reason": "finish_claimed"}, privileged=privileged)
            if success:
                self._end_episode("success", success=True, judge=res)
                return Reply(True, "Judge: SUCCESS. Episode over.",
                             data={"episode_over": True, "end_reason": "success", "judge": "success"},
                             privileged=privileged)
            if left <= 0:
                self._end_episode("finish_attempts_exhausted", judge=res)
                return Reply(False, "Judge: the task is NOT complete yet. Finish attempts left: 0. "
                                    f"Episode is over ({END_REASONS['finish_attempts_exhausted']}). Stop now.",
                             data={"episode_over": True, "end_reason": "finish_attempts_exhausted",
                                   "judge": "not_complete"}, privileged=privileged)
        return Reply(False, f"Judge: the task is NOT complete yet. Finish attempts left: {left}. Keep working.",
                     data={"judge": "not_complete", "finish_attempts_left": left}, privileged=privileged)

    # ------------------------------------------------------------------------------------- admin
    def health(self) -> dict:
        return {"ok": True, "task": self.task_name, "episode_id": self.episode.episode_id}

    def admin_status(self) -> dict:
        """Privileged episode summary: episode.json fields, live judge (with details), object positions."""
        snap = self.rt.snapshot()
        m = self.model
        objects = {}
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                b = int(m.jnt_bodyid[j])
                objects[m.body(b).name] = np.round(self.robot.world_to_base(m, snap, snap.xpos[b]), 4).tolist()
        tcp = self._measure(snap)
        with self._state_lock:
            ep = self.episode.to_json()
            calls = self._call_index
        return to_jsonable({
            "ok": True, "episode": ep, "judge": _judge_dict(self._safe_judge(), details=True),
            "objects_base": objects, "tcp": self._state_data(tcp)["tcp"], "gripper_opening_m": tcp.opening,
            "busy": self.rt.busy(), "t_sim": self.rt.sim_time, "viewer": self.rt.viewer_alive,
            "realtime": self.rt.realtime, "n_calls_total": calls, "profile": self.prof.name,
        })

    def admin_reset(self, seed: int | None) -> dict:
        """End the current episode, reset the simulation and start a new episode."""
        with self._state_lock:
            self._reset_gen += 1         # an in-flight call submits nothing more ...
        self.rt.abort_motions()          # ... and its running motion returns now
        with self._call_lock:
            seed = self.episode.seed if seed is None else int(seed)
            self._end_episode("admin_reset")
            self.trace.archive_episode(self.episode.to_json())
            self.rt.reset(seed)
            with self._state_lock:
                self._views.clear()
                self._gripper_word = "open"
                self.episode = Episode(_new_episode_id(), self.task_name, seed, self.prof.name, time.time())
                self.trace.write_episode(self.episode.to_json())
        log.info("admin reset: new episode %s (seed %d)", self.episode.episode_id, seed)
        return {"ok": True, "episode_id": self.episode.episode_id, "seed": seed}

    def end_for_shutdown(self) -> None:
        """Called on /admin/shutdown or process stop: closes the episode if still running."""
        self._end_episode("admin_shutdown")
