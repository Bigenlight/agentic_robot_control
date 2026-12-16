"""The 8 agent tools (docs/CONTRACT.md section 6.2) and the episode bookkeeping around them.

`ToolService.call(name, args)` is the single entry point used by the HTTP layer. Calls are serialised (one
agent drives one robot). Each call: assigns a call index, starts the episode clock on the first call,
dispatches to a handler, encodes + saves the returned images, appends a trace row and rewrites episode.json.
Judge snapshots are kept IN MEMORY while the episode runs and written (judge_trace.jsonl + the judge fields
of episode.json) only when it ends, so nothing judge-derived is on disk while the agent works.

Motion validation order (each rejection = one explanatory line, robot does not move, no action used):
    episode over -> one motion per turn -> budget -> arguments -> workspace bounds -> |target - measured TCP|
    (clamp = PARTIAL move, or reject) -> |dyaw| (yaw equivalents modulo pi) -> IK path
After a motion the server waits until the arm joints are slow (settle_joint_speed, at most settle_max_s)
before it measures the result.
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

from arc.control.contacts import gripper_contacts, is_movable, robot_bodies
from arc.control.ik import IKSolver
from arc.control.motion import MotionOutcome, MotionPlan, plan_cartesian, plan_gripper, plan_joint, quat_angle
from arc.perception.camera import CameraCalib, calib_text, calibrate, deproject, intersect_plane, project
from arc.perception.overlay import annotate, png_bytes
from arc.robots.base import tilted_quat, topdown_quat, yaw_of_tcp, yaw_tilt_of_tcp
from arc.scenes.base import JudgeResult

from .profile import Profile
from .runtime import SimRuntime
from .trace import TraceWriter, to_jsonable

log = logging.getLogger("arc.server")

TOOL_NAMES = ("get_task_info", "observe", "probe", "move_to", "move_by", "gripper", "go_home", "finish")
ACTION_TOOLS = frozenset({"move_to", "move_by", "gripper", "go_home"})
TURN_LIMITED_TOOLS = ACTION_TOOLS | {"finish"}   # profile action.one_motion_per_turn applies to these

HOME_JOINT_SPEED = 0.8       # rad/s average joint speed of go_home (min-jerk peak = 1.875x)
REACHED_TOL_M = 0.01         # "reached target" if the measured TCP ends within this distance
MAX_TILT_RAD = 1.6         # scenes with Task.allow_tilt: |tilt| limit (a little over pi/2)
TILT_EPS = 0.05            # below this the hand counts as pointing straight down [rad]
HAND_HIT_DEPTH_M = 0.002   # tilted poses: robot/table overlap above this is refused before moving
YAW_REPORT_TOL = 0.05        # report the yaw error when it exceeds this [rad]
DIST_TOL_M = 1e-6            # tolerance of the per-call distance limit (reject mode)
CLAMP_SLACK_M = 0.005        # clamp mode: a target at most this much beyond the limit is reached in full
                             # (agents compute targets from a TCP printed to 3 decimals)
CLOSE_AFTER_STOP_TOL_M = 0.01  # after a contact/blocked stop, "close" runs only this close to the target
                               # (or when the palm touched first, i.e. the object is between the fingers)
WRIST_WARN_MARGIN = 0.35     # rad: warn when a move leaves the wrist joint this close to its limit
PNG_COMPRESS_LEVEL = 1       # ~5x faster than PIL's default 6 for ~10% larger files (pixels identical)
PROBE_MAX_POINTS = 8
GO_HOME_HINT = (" If the arm is in an awkward pose (e.g. the wrist turned far after several rotations in one "
                "direction), go_home brings it back to its home pose.")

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


_TILT_SPECS = {"move_to": {"tilt": P("num")}}      # extra parameters in scenes with Task.allow_tilt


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


def parse_args(tool: str, args: Any, tilt: bool = False) -> SimpleNamespace:
    """Validate and convert raw JSON args against the tool's spec; raises ArgError with an LLM-readable message."""
    spec = {**_SPECS[tool], **(_TILT_SPECS.get(tool, {}) if tilt else {})}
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
    privileged: dict = field(default_factory=dict)  # trace-only (never returned to the agent; NOT judge data)
    judge: dict | None = None                       # judge verdict with details (memory until the episode ends)


@dataclass
class Measured:
    pos: np.ndarray        # TCP position, base frame
    yaw: float
    opening: float
    tactile: dict | None   # None when the profile disables tactile feedback
    t_sim: float
    tilt: float = 0.0      # hand tilt about the closing axis (only measured in scenes that allow it)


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
    n_batched_rejected: int = 0     # motions/finish refused by one_motion_per_turn (also in n_rejected if actions)
    n_partial_moves: int = 0        # moves shortened to the per-call limit (too_far: clamp)
    judge_final: dict | None = None

    @property
    def over(self) -> bool:
        return self.end_reason is not None

    def to_json(self, *, live_judge: bool = False) -> dict:
        """Episode summary. Judge-derived fields stay empty until the episode is over unless `live_judge`
        (privileged admin view): episode.json is on disk while the agent works."""
        show = live_judge or self.over
        return {
            "task": self.task, "seed": self.seed, "profile": self.profile, "episode_id": self.episode_id,
            "started_at": _iso(self.started_wall), "first_call_at": _iso(self.first_call_wall),
            "ended_at": _iso(self.ended_wall), "end_reason": self.end_reason, "success": self.success,
            "time_to_success_s": self.time_to_success_s,
            "first_judge_success_s": self.first_judge_success_s if show else None,
            "n_tool_calls": dict(self.n_tool_calls), "n_actions": self.n_actions, "n_rejected": self.n_rejected,
            "n_batched_rejected": self.n_batched_rejected, "n_partial_moves": self.n_partial_moves,
            "n_grasp_attempts": self.n_grasp_attempts, "n_finish_attempts": self.n_finish_attempts,
            "n_guarded_stops": self.n_guarded_stops, "judge_final": self.judge_final if show else None,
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


def _fmt_dist(d: float, limit: float) -> str:
    """Distance with 3 decimals, or 4 if 3 would print the same number as the limit it exceeds."""
    s = f"{d:.3f}"
    return f"{d:.4f}" if s == f"{limit:.3f}" else s


def normalize_yaw(yaw_req: float, yaw_now: float) -> float:
    """Parallel-gripper symmetry: the yaw equivalent to `yaw_req` modulo pi that is closest to `yaw_now`."""
    return float(yaw_req + math.pi * round((yaw_now - yaw_req) / math.pi))


def yaw_candidates(yaw_req: float, yaw_now: float, max_rot: float) -> list[float]:
    """Equivalents of `yaw_req` modulo pi that are reachable from `yaw_now` within `max_rot` [rad] of
    rotation, closest first (0, 1 or 2 values; 2 only when the request is ~pi/2 away)."""
    base = normalize_yaw(yaw_req, yaw_now)
    out = [y for y in (base, base - math.pi, base + math.pi) if abs(y - yaw_now) <= max_rot + 1e-6]
    return sorted(out, key=lambda y: abs(y - yaw_now))


def _floor2(x: float) -> float:
    """Round down to 2 decimals (a suggested step must not exceed the limit it is derived from)."""
    return math.floor(x * 100 + 1e-6) / 100


def _same_angle(a: float, b: float, tol: float = 1e-3) -> bool:
    return abs(math.remainder(a - b, 2 * math.pi)) < tol


# =============================================================================================== service
def _caption_of(i: int, name: str, args) -> str:
    """One-line description of a tool call for the (people-only) video caption."""
    a = args if isinstance(args, dict) else {}
    parts = []
    for k in ("x", "y", "z", "dx", "dy", "dz", "yaw", "dyaw", "tilt"):
        v = a.get(k)
        if isinstance(v, (int, float)) and not (k.startswith("d") and v == 0):
            parts.append(f"{k}={v:.3f}" if k not in ("yaw", "dyaw", "tilt") else f"{k}={v:.2f}")
    for k in ("gripper", "command", "status"):
        if a.get(k):
            parts.append(f"{k}={a[k]}")
    if a.get("guarded"):
        parts.append("guarded")
    note = str(a.get("note") or "").strip()
    return f"#{i} {name}({', '.join(parts)})" + (f"  - {note}" if note else "")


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
        ids = runtime.ids
        self._arm_dof_adr = list(ids["arm_dof_adr"])
        jw = int(ids["arm_joint_ids"][-1])         # the wrist joint (last arm joint) turns the hand about z
        self._wrist_home = float(self.robot.home_qpos[-1])
        self.tilt_ok = bool(getattr(self.task, "allow_tilt", False))   # move_to takes `tilt` in this scene
        self._tilt_cmd = 0.0                                           # last commanded hand tilt
        self._scratch: mujoco.MjData | None = None                     # collision pre-check of tilted moves
        self._wrist_range = (tuple(float(x) for x in self.model.jnt_range[jw])
                             if self.model.jnt_limited[jw] else None)
        self._depth_hides_markers = bool(self.task.depth_hidden_geomgroups()) and profile.perception.probe == "depth"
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
        self._last_action_reply_t: float | None = None   # monotonic time the last motion/finish reply left
        self._last_action_index = 0
        self._judge_rows: list[dict] = []      # privileged judge snapshots of the running episode (memory only)
        self._polled_success: bool | None = None
        self.episode = Episode(_new_episode_id(), task_name, int(seed), profile.name, time.time())
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="arc-img")  # PIL/zlib release the GIL
        runtime.judge_hooks.append(self._on_judge)
        self.trace.write_episode(self.episode.to_json())

    # ------------------------------------------------------------------------------------- entry point
    def call(self, name: str, args: Any) -> tuple[int, dict]:
        """Run one agent tool. Returns (http_status, response dict as in CONTRACT 6.1)."""
        arrived_in = self.episode.episode_id   # a request queued across an admin reset must not leak into
        t_arrival = time.monotonic()           # the new episode; arrival time for one_motion_per_turn
        with self._call_lock:
            rec = getattr(self.rt, "recorder", None)
            if rec is not None and name in TURN_LIMITED_TOOLS | {"go_home", "gripper"}:
                rec.set_caption(_caption_of(self._call_index + 1, name, args))
            try:
                status, reply = self._call(name, args, arrived_in, t_arrival)
                if rec is not None and name == "finish":
                    text = str(reply.get("text", "")) if isinstance(reply, dict) else ""
                    rec.set_caption(text.splitlines()[0] if text else "", hold_s=2.5)
                return status, reply
            finally:
                if name in TURN_LIMITED_TOOLS:
                    self._last_action_reply_t = time.monotonic()   # the reply leaves right after this

    def _batched(self, name: str, t_arrival: float) -> bool:
        """one_motion_per_turn: a motion/finish that arrived < min_think_s after the previous motion/finish
        reply was sent (or even before it, i.e. queued behind it) was issued without seeing that result."""
        A = self.prof.action
        return (A.one_motion_per_turn and name in TURN_LIMITED_TOOLS and self._last_action_reply_t is not None
                and t_arrival - self._last_action_reply_t < A.min_think_s)

    def _batched_reply(self, i: int, name: str) -> Reply:
        prev = self._last_action_index
        why = (f"issued before you could see the previous result (#{prev}); motions are executed one at a time: "
               "look at the last result, then send the next motion.")
        with self._state_lock:
            self.episode.n_batched_rejected += 1
        if name == "finish":
            return Reply(False, f"[finish #{i}] Not submitted: {why} No finish attempt was used.",
                         data={"rejected": "batched"})
        return self._reject(i, name, why, "batched")

    def _call(self, name: str, args: Any, arrived_in: str, t_arrival: float) -> tuple[int, dict]:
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
            actions_before = ep.n_actions
        status = 200
        try:
            if stale:
                reply = Reply(False, f"Episode is over ({END_REASONS['admin_reset']}). Stop now.",
                              data={"episode_over": True, "end_reason": "admin_reset"})
            elif was_over:
                reply = self._over_reply()
            elif name not in _SPECS:
                reply = Reply(False, f"Unknown tool {name!r}. Available tools: {', '.join(TOOL_NAMES)}.")
            elif self._batched(name, t_arrival):
                reply = self._batched_reply(i, name)
            else:
                reply = getattr(self, f"_tool_{name}")(i, args)
            if name in ACTION_TOOLS and reply.data.get("rejected") and not stale and not was_over:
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
        if name in TURN_LIMITED_TOOLS:
            self._last_action_index = i

        # images: encode once (in parallel), save exactly what is sent
        images, paths = [], []
        pngs = self._pool.map(lambda li: png_bytes(li[1], compress_level=PNG_COMPRESS_LEVEL), reply.images)
        for (label, _), png in zip(reply.images, pngs):
            paths.append(self.trace.save_frame(i, label, png))
            images.append({"label": label, "png_b64": base64.b64encode(png).decode("ascii")})

        with self._state_lock:
            E = self.prof.episode
            if not ep.over and actions_before < E.max_actions <= ep.n_actions:
                reply.text += ("\nThat was your last action (the action budget is used up): you can still "
                               "observe, probe and call finish.")
            row = {
                "i": i, "tool": name, "args": args, "ok": reply.ok, "text": reply.text, "images": paths,
                "t_wall": t0, "t_rel_s": (t0 - ep.first_call_wall) if ep.first_call_wall else None,
                "t_sim": self.rt.sim_time, "episode_id": ep.episode_id,
                "duration_s": round(time.time() - t0, 4), "http_status": status,
            }
            if reply.privileged:
                row["privileged"] = reply.privileged
            self.trace.append(row)
            if not stale:   # privileged judge snapshot: memory only until the episode ends
                judge = self._safe_judge()
                jrow = {"i": i, "tool": name, "episode_id": ep.episode_id, "t_wall": t0, "t_rel_s": row["t_rel_s"],
                        "t_sim": row["t_sim"], "judge": _judge_dict(judge)}
                if reply.judge is not None:
                    jrow["verdict"] = reply.judge
                self._judge_rows.append(jrow)
            if ep.over:
                self._flush_judge_rows()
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

    def _flush_judge_rows(self) -> None:
        """Write the in-memory judge snapshots to judge_trace.jsonl (only once the episode is over)."""
        with self._state_lock:
            rows, self._judge_rows = self._judge_rows, []
        try:
            self.trace.append_judge_rows(rows)
        except OSError:
            log.error("could not write judge_trace.jsonl:\n%s", traceback.format_exc())

    def _end_episode(self, reason: str, *, success: bool = False, judge: JudgeResult | None = None) -> None:
        """Mark the current episode over (idempotent), write its judge data and rewrite episode.json."""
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
            self._flush_judge_rows()
            self.trace.write_episode(ep.to_json())
        log.info("episode %s ended: %s (success=%s)", ep.episode_id, reason, success)

    def _over_reply(self) -> Reply:
        reason = self.episode.end_reason or "admin_shutdown"
        return Reply(False, f"Episode is over ({END_REASONS.get(reason, reason)}). Stop now.",
                     data={"episode_over": True, "end_reason": reason})

    def _on_judge(self, res: JudgeResult, t_sim: float) -> None:
        """Physics-thread hook (every 0.2 s sim): first judge success time (memory only), success flips for
        judge_trace.jsonl, and the wall-time budget."""
        with self._state_lock:
            ep = self.episode
            if ep.first_call_wall is None or ep.over:
                return
            now = time.time()
            if res.success and ep.first_judge_success_s is None:
                ep.first_judge_success_s = round(now - ep.first_call_wall, 3)
            if self._polled_success is not None and bool(res.success) != self._polled_success:
                self._judge_rows.append({"poll": True, "episode_id": ep.episode_id, "t_wall": now,
                                         "t_rel_s": round(now - ep.first_call_wall, 3), "t_sim": t_sim,
                                         "judge": _judge_dict(res)})
            self._polled_success = bool(res.success)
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
        yaw, tilt = yaw_tilt_of_tcp(self.robot, R) if self.tilt_ok else (float(yaw_of_tcp(self.robot, R)), 0.0)
        return Measured(pos=np.asarray(pos, float), yaw=yaw,
                        opening=float(self.robot.gripper_opening(self.model, snap)), tactile=tactile,
                        t_sim=float(snap.time), tilt=tilt)

    @staticmethod
    def _fingers_touching(t: dict | None) -> int:
        """Number of fingers in contact (the agent text never says which one: "left" differs per robot)."""
        if not t:
            return 0
        for k in ("fingers_touching", "n_fingers", "n_fingers_touching"):
            v = t.get(k)
            if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                return int(v)
        return int(bool(t.get("left_finger"))) + int(bool(t.get("right_finger")))

    @classmethod
    def _tactile_text(cls, t: dict | None) -> str:
        if t is None:
            return "off"
        parts = []
        n = cls._fingers_touching(t)
        if n >= 2:
            parts.append("both fingers touching")
        elif n == 1:
            parts.append("one finger touching")
        if t.get("palm"):
            parts.append("palm touching")
        if t.get("holding"):
            parts.append("something is held between the fingers")
        return ", ".join(parts) if parts else "no contact"

    @classmethod
    def _tactile_data(cls, t: dict | None) -> dict | None:
        if t is None:
            return None
        return {"fingers_touching": cls._fingers_touching(t), "palm": bool(t.get("palm")),
                "holding": bool(t.get("holding"))}

    def _budget(self) -> dict:
        ep, E = self.episode, self.prof.episode
        elapsed = 0.0 if ep.first_call_wall is None else time.time() - ep.first_call_wall
        return {"actions_left": max(0, E.max_actions - ep.n_actions), "max_actions": E.max_actions,
                "wall_left_s": round(max(0.0, E.max_wall_time_s - elapsed), 1),
                "finish_attempts_left": max(0, E.max_finish_attempts - ep.n_finish_attempts)}

    def _state_lines(self, m: Measured, image_labels: list[str] | None = None) -> list[str]:
        b = self._budget()
        lines = [
            f"TCP (base frame): x={_f(m.pos[0], 3)} y={_f(m.pos[1], 3)} z={_f(m.pos[2], 3)} m, yaw={_f(m.yaw, 2)} rad"
            f"{f', tilt={_f(m.tilt, 2)} rad' if self.tilt_ok else ''} | "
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
                        "z": round(float(m.pos[2]), 4), "yaw": round(m.yaw, 4),
                        **({"tilt": round(m.tilt, 4)} if self.tilt_ok else {})},
                "gripper": {"state": self._gripper_word, "opening_m": round(m.opening, 4)},
                "tactile": self._tactile_data(m.tactile), "budget": self._budget(), "t_sim": round(m.t_sim, 3)}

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
        msg += " No action was used."
        data = self._state_data(m)
        data["rejected"] = code
        return Reply(False, "\n".join([f"[{tool} #{i}] {msg}"] + self._state_lines(m)), data=data)

    def _action_precheck(self, i: int, tool: str) -> Reply | None:
        """Budget check shared by all action tools (the episode-over check happens in _call). With the action
        budget used up the episode goes on (observe, probe and finish still work); only actions are refused."""
        with self._state_lock:
            self._check_wall_budget()
            if self.episode.over:
                return self._over_reply()
            n_max = self.prof.episode.max_actions
            if self.episode.n_actions >= n_max:
                return self._reject(i, tool, (
                    f"the action budget is used up ({n_max}/{n_max} actions): no more motions are possible. "
                    "Check the scene with observe / probe, then call finish (status \"success\" if the task is "
                    "done, otherwise \"give_up\")."), "budget")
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

    def _settle(self) -> bool:
        """Wait until every arm joint is slower than settle_joint_speed (at most settle_max_s sim) so that the
        reply reports where the arm actually stays. Returns False if it was still moving at the cap."""
        A = self.prof.action
        if self._call_gen != self._reset_gen:
            return True
        settled, _ = self.rt.wait_settled(self._arm_dof_adr, A.settle_joint_speed, A.settle_max_s)
        return settled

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
    def _contact_part(c: dict | None) -> str:
        """Robot-side body of a contact in robot-independent words: finger | palm | held_object."""
        body = str((c or {}).get("body", "")).lower()
        if body == "held_object":
            return "held_object"
        leaf = body.rsplit("/", 1)[-1]
        if any(w in leaf for w in ("left", "right", "finger", "pad", "follower", "tip")):
            return "finger"
        return "palm"

    @classmethod
    def _contact_words(cls, c: dict | None) -> str:
        if not c:
            return "unknown contact"
        other = {"table": "the table", "floor": "the floor", "fixture": "a fixed part of the scene",
                 "object": "an object"}.get(c.get("other", ""), "something")
        who = {"held_object": "the held object", "finger": "a finger", "palm": "the palm"}[cls._contact_part(c)]
        return f"{who} touched {other}"

    def _wrist_of(self, plan: MotionPlan) -> float:
        return float(plan.arm_q[-1, -1])

    def _wrist_margin(self, q_wrist: float) -> float:
        if self._wrist_range is None:
            return math.inf
        lo, hi = self._wrist_range
        return min(q_wrist - lo, hi - q_wrist)

    def _plan_move(self, snap: mujoco.MjData, target: np.ndarray, yaw: float, guarded: bool, tilt: float = 0.0):
        A = self.prof.action
        quat = tilted_quat(self.robot, yaw, tilt) if tilt else topdown_quat(self.robot, yaw)
        plan, reason = plan_cartesian(self.model, self.robot, self.ik, snap, target, quat,
                                      speed_mps=A.tcp_speed_mps, control_dt=self.rt.control_dt,
                                      max_duration_s=A.max_duration_s, settle_ticks=self.settle_ticks,
                                      guarded=guarded, symmetric_gripper=False)
        if plan is not None and self.tilt_ok and abs(tilt) > TILT_EPS:
            hit = self._arm_hits(snap, plan)
            if hit:
                return None, hit
        return plan, reason

    def _arm_hits(self, snap: mujoco.MjData, plan) -> str:
        """Tilted hands bring the wrist down to the table: refuse a plan on which the arm or the hand would hit the
        table, a fixture or the arm itself (robot geometry only; movable objects are NOT checked or mentioned)."""
        m, rb = self.model, robot_bodies(self.model, self.robot)
        if self._scratch is None:
            self._scratch = mujoco.MjData(m)
        d = self._scratch
        d.qpos[:] = snap.qpos
        adr = self.rt.ids["arm_qpos_adr"]
        n = len(plan.arm_q)
        for k in sorted({*range(4, n, 5), n - 1}):
            d.qpos[adr] = plan.arm_q[k]
            mujoco.mj_fwdPosition(m, d)
            for c in d.contact[:d.ncon]:
                if c.dist > -HAND_HIT_DEPTH_M:
                    continue
                b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                r1, r2 = bool(rb.is_robot[b1]), bool(rb.is_robot[b2])
                pct = round(100 * (k + 1) / n)
                if r1 and r2 and (rb.side[b1] < 0 or rb.side[b2] < 0):
                    return (f"Rejected: with this tilt the arm would hit itself ({pct}% along the move). The robot did "
                            "not move. Try another yaw, the opposite tilt, or a different place.")
                rob, other = (b1, b2) if r1 else (b2, b1)
                if r1 != r2 and not is_movable(m, other) and is_movable(m, rob):
                    part = "hand" if rb.side[rob] >= 0 else "arm"
                    return (f"Rejected: with this tilt the {part} would hit the table ({pct}% along the move). The robot "
                            "did not move. Tilt the opposite way (other sign), turn the yaw, or stay higher.")
        return ""

    def _tilt_candidates(self, yaw_req: float, tilt_req: float, m: Measured) -> list[tuple[float, float]]:
        """(yaw, tilt) equivalents of the requested grasp - (yaw + pi, -tilt) is the same one - within the per-call
        rotation limit of the measured orientation, closest first."""
        q0 = tilted_quat(self.robot, m.yaw, m.tilt)
        out = []
        base = round((m.yaw - yaw_req) / math.pi)
        for k in (base - 1, base, base + 1):
            y, t = yaw_req + k * math.pi, tilt_req * (-1) ** k
            ang = quat_angle(q0, tilted_quat(self.robot, y, t))
            if ang <= self.prof.action.max_rotation_rad + 1e-6:
                out.append((ang, y, t))
        uniq: list[tuple[float, float]] = []
        for _, y, t in sorted(out):
            if not any(_same_angle(y, y2) and abs(t - t2) < 1e-6 for y2, t2 in uniq):
                uniq.append((y, t))
        return uniq

    def _other_way_hint(self, snap: mujoco.MjData, m: Measured, target: np.ndarray, yaw_closest: float,
                        requested: np.ndarray) -> str:
        """After an IK rejection: is the same grasp reachable by turning the hand the OTHER way (yaw +- pi)?
        If so, say how in concrete calls (the per-call rotation limit still applies)."""
        cap = self.prof.action.max_rotation_rad
        for y in sorted((yaw_closest - math.pi, yaw_closest + math.pi), key=lambda v: abs(v - m.yaw)):
            d = y - m.yaw
            if abs(d) <= cap + 1e-6:  # within the limit: it was a candidate already (and failed)
                continue
            if abs(d) > 2 * cap:      # needs more than one extra rotation call: go_home is the better advice
                continue
            plan, _ = self._plan_move(snap, target, y, False)
            if plan is None:
                continue
            step = math.copysign(_floor2(min(cap, abs(d))), d)
            y_txt = math.remainder(y, 2 * math.pi)       # same angle, printed in (-pi, pi]
            return (f" Turning the hand the other way works: the same grasp is yaw={y_txt:.2f} rad, {abs(d):.2f} rad "
                    f"the other way (more than the {cap:.2f} rad per call): first move_by(dyaw={step:.2f}) without "
                    f"translation, then move_to(x={_f(requested[0], 3)}, y={_f(requested[1], 3)}, "
                    f"z={_f(requested[2], 3)}, yaw={y_txt:.2f}).")
        return ""

    def _cartesian(self, i: int, tool: str, a: SimpleNamespace, snap: mujoco.MjData, m: Measured,
                   target: np.ndarray, yaw_req: float, tilt_req: float | None = None) -> Reply:
        """Shared body of move_to / move_by after the target has been computed."""
        A = self.prof.action
        requested = np.asarray(target, float)
        # 1) workspace bounds (of the requested target)
        if np.any(requested < self.ws_lo - 1e-9) or np.any(requested > self.ws_hi + 1e-9):
            lo, hi = self.ws_lo, self.ws_hi
            return self._reject(i, tool, (
                f"target x={requested[0]:.3f} y={requested[1]:.3f} z={requested[2]:.3f} is outside the workspace "
                f"bounds x [{lo[0]:.3f}, {hi[0]:.3f}], y [{lo[1]:.3f}, {hi[1]:.3f}], z [{lo[2]:.3f}, {hi[2]:.3f}] m."),
                "workspace", snap)
        # 2) distance limit from the MEASURED TCP: clamp (PARTIAL move toward the target) or reject
        dist = float(np.linalg.norm(requested - m.pos))
        slack = CLAMP_SLACK_M if A.too_far == "clamp" else DIST_TOL_M
        partial = dist > A.max_translation_m + slack
        target = requested
        if partial:
            if A.too_far != "clamp":
                return self._reject(i, tool, (
                    f"target is {_fmt_dist(dist, A.max_translation_m)} m from the current TCP; the limit is "
                    f"{A.max_translation_m:.3f} m per call. Move in smaller steps (intermediate waypoints)."),
                    "max_translation", snap)
            target = m.pos + (requested - m.pos) * (A.max_translation_m / dist)
            target = np.clip(target, self.ws_lo, self.ws_hi)
        # 3) yaw: equivalents modulo pi reachable within the per-call rotation limit
        if tilt_req is None:        # keep the tilt (the commanded one, so small errors do not add up)
            tilt_req = self._tilt_cmd if abs(m.tilt - self._tilt_cmd) < TILT_EPS else m.tilt
        if abs(tilt_req) > MAX_TILT_RAD:
            return self._reject(i, tool, f"tilt {tilt_req:.2f} rad is outside [-{MAX_TILT_RAD}, {MAX_TILT_RAD}] rad.",
                                "max_rotation", snap)
        if self.tilt_ok:
            cands = self._tilt_candidates(yaw_req, tilt_req, m)
        else:
            cands = [(y, 0.0) for y in yaw_candidates(yaw_req, m.yaw, A.max_rotation_rad)]
        if not cands and (abs(tilt_req) > TILT_EPS or abs(m.tilt) > TILT_EPS):
            return self._reject(i, tool, (
                f"the rotation from yaw {m.yaw:.2f}, tilt {m.tilt:.2f} to yaw {yaw_req:.2f}, tilt {tilt_req:.2f} exceeds "
                f"the limit of {A.max_rotation_rad:.2f} rad per call. Change yaw and tilt in separate calls."),
                "max_rotation", snap)
        if not cands:
            closest = normalize_yaw(yaw_req, m.yaw)
            dyaw = closest - m.yaw
            step = math.copysign(_floor2(A.max_rotation_rad), dyaw)
            return self._reject(i, tool, (
                f"yaw change {abs(dyaw):.2f} rad exceeds the limit of {A.max_rotation_rad:.2f} rad per call "
                f"(yaw is taken modulo pi, closest to the current yaw {m.yaw:.2f}). Rotate in steps, e.g. "
                f"move_by(dyaw={step:.2f}) first."), "max_rotation", snap)
        # 4) IK along the straight-line path for each candidate; keep the one that leaves the wrist joint
        #    nearest its home angle (well inside its range), so repeated rotations do not wind it up
        guarded = A.guarded_default if a.guarded is None else bool(a.guarded)
        plans = [((y, tl), *self._plan_move(snap, target, y, guarded, tl)) for y, tl in cands]
        feasible = [(yt, p) for yt, p, _ in plans if p is not None]
        if not feasible:
            reason = plans[0][2]
            hint = ("" if abs(tilt_req) > TILT_EPS or abs(m.tilt) > TILT_EPS
                    else self._other_way_hint(snap, m, target, cands[0][0], requested))
            return self._reject(i, tool, reason + hint + GO_HOME_HINT, "ik", snap)

        def wrist_cost(yp):
            q_w = self._wrist_of(yp[1])
            return (self._wrist_margin(q_w) < WRIST_WARN_MARGIN, abs(q_w - self._wrist_home))
        (yaw_used, tilt_used), plan = min(feasible, key=wrist_cost)
        self._tilt_cmd = tilt_used
        wrist_margin = self._wrist_margin(self._wrist_of(plan))
        yaw_alt = not _same_angle(yaw_used, yaw_req)    # differs from the requested value (by pi)

        # execute: arm motion, then the optional gripper command (also after a contact stop; not after a
        # PARTIAL move, whose target is not reached yet)
        self._count_action()
        if partial:
            with self._state_lock:
                self.episode.n_partial_moves += 1
        self.rt.viewer_target_world = self.robot.base_to_world(self.model, snap, requested)
        outcome = self._run_plan(plan)
        st = outcome.status
        privileged: dict = {"outcome": {"status": st, "contact": outcome.contact}}
        grip_text = ""
        if a.gripper is not None:
            if partial:
                grip_text = (f" The gripper command ({a.gripper}) was not run: the target is not reached yet "
                             "(PARTIAL move).")
            elif st in ("done", "contact", "blocked"):
                self._settle()
                short_m = 0.0
                if st != "done":
                    short_m = float(np.linalg.norm(self._measure(self.rt.snapshot()).pos - target))
                first_part = self._contact_part(outcome.contact) if outcome.contact else ""
                if (a.gripper == "close" and st != "done" and short_m > CLOSE_AFTER_STOP_TOL_M
                        and first_part != "palm"):
                    # a finger stopped on something 1+ cm before the grasp pose (an object's top edge or a
                    # neighbour): closing here would grab the wrong thing or nothing
                    grip_text = (f" The gripper command (close) was NOT run: the arm stopped {short_m:.3f} m short "
                                 "of the target because a finger touched something; closing there would not grasp "
                                 "the intended object. Re-check the images, re-centre, and try again.")
                else:
                    g = self._gripper_motion(a.gripper)
                    privileged["gripper_outcome"] = g.status
                    after = "" if st == "done" else (" after the contact stop" if st == "contact" else " where the arm stopped")
                    grip_text = f" Then gripper {a.gripper}{after}: done in {g.sim_time_s:.2f} s sim."
            else:
                grip_text = f" The gripper command ({a.gripper}) was skipped because the motion was cancelled."
        if st == "contact":
            with self._state_lock:
                self.episode.n_guarded_stops += 1

        settled = self._settle()
        snap2 = self.rt.snapshot()
        m2 = self._measure(snap2)
        err = float(np.linalg.norm(m2.pos - target))
        yaw_err = abs(normalize_yaw(m2.yaw, yaw_used) - yaw_used)
        yaw_txt = f", yaw err {yaw_err:.2f} rad" if yaw_err > YAW_REPORT_TOL else ""
        if self.tilt_ok and abs(m2.tilt - tilt_used) > YAW_REPORT_TOL:
            yaw_txt += f", tilt err {abs(m2.tilt - tilt_used):.2f} rad"
        notes = []
        if yaw_alt and abs(tilt_used) > TILT_EPS:
            notes.append(f"The host used yaw={math.remainder(yaw_used, 2 * math.pi):.2f}, tilt={tilt_used:.2f} rad, the "
                         f"same grasp as the requested yaw={yaw_req:.2f}, tilt={tilt_req:.2f}.")
        elif yaw_alt:
            notes.append(f"yaw: the host used {yaw_used:.2f} rad, the equivalent of the requested "
                         f"{yaw_req:.2f} rad (same grasp for a parallel gripper) reachable within the rotation "
                         "limit with the wrist well inside its range.")
        if wrist_margin < WRIST_WARN_MARGIN:
            notes.append(f"Note: the wrist joint is near its rotation limit ({max(wrist_margin, 0.0):.2f} rad left); "
                         "if a rotation is refused, turn the other way or use go_home.")
        t = outcome.sim_time_s
        remaining_vec = requested - m2.pos
        remaining = float(np.linalg.norm(remaining_vec))
        if tool == "move_by":
            cont = (f"to continue call move_by(dx={_f(remaining_vec[0], 3)}, dy={_f(remaining_vec[1], 3)}, "
                    f"dz={_f(remaining_vec[2], 3)})")
        else:
            cont = "call move_to again with the same target to continue"
        partial_note = (f" This was a PARTIAL move (the requested target is {dist:.3f} m away, more than the "
                        f"{A.max_translation_m:.3f} m per call); it is now {remaining:.3f} m away.") if partial else ""
        touching = self._touching(snap2)
        if st == "done" and err <= REACHED_TOL_M:
            if partial:
                head = (f"PARTIAL: the target is {dist:.3f} m away; moved {float(np.linalg.norm(m2.pos - m.pos)):.3f} m "
                        f"toward it in {t:.2f} s sim (per-call limit {A.max_translation_m:.3f} m{yaw_txt}); "
                        f"{remaining:.3f} m remain - {cont}.")
            else:
                head = f"OK: reached target (pos err {err:.3f} m{yaw_txt}) in {t:.2f} s sim."
            ok = True
        elif st == "done":
            if touching:
                head = (f"DONE, but the TCP stopped {err:.3f} m from the target{yaw_txt} after {t:.2f} s sim "
                        "(the gripper is touching something that may be blocking it; check the images).")
            else:
                head = (f"DONE, but the TCP is still {err:.3f} m from the target{yaw_txt} after {t:.2f} s sim: "
                        "the arm is still settling (no contact); observe again to re-measure.")
            head += partial_note
            ok = True
        elif st == "contact":
            head = (f"STOPPED (guarded): {self._contact_words(outcome.contact)} after {t:.2f} s sim; the TCP is "
                    f"{err:.3f} m from the target.") + partial_note
            ok = True
        elif st == "blocked":
            what = (f" ({self._contact_words(outcome.contact)})" if outcome.contact else "")
            head = (f"BLOCKED: the arm could not reach the target; it stopped {err:.3f} m short after {t:.2f} s sim "
                    f"and now holds where it is (something is in the way{what}; check the images).") + partial_note
            ok = True
        else:
            head, ok = f"ABORTED after {t:.2f} s sim (the motion was cancelled by the host).", False
        if not settled and st != "aborted" and "still settling" not in head:
            notes.append("The arm was still moving slightly when this was measured.")
        images, moving = self._action_images(i, snap2, m2)
        data = self._state_data(m2)
        data.update(outcome={"status": st, "sim_time_s": round(t, 3), "pos_err_m": round(err, 4),
                             "target": np.round(target, 4).tolist(), "target_yaw": round(yaw_used, 4),
                             "yaw_flipped_by_pi": yaw_alt, "partial": partial, "settled": settled,
                             **({"target_tilt": round(tilt_used, 4)} if self.tilt_ok else {}),
                             "requested_target": np.round(requested, 4).tolist() if partial else None,
                             "remaining_m": round(remaining, 4) if partial else None,
                             "contact": None if not outcome.contact else
                             {"body": self._contact_part(outcome.contact), "other": outcome.contact.get("other")}})
        if moving:
            data["cameras"] = moving
        first = f"[{tool} #{i}] {head}{grip_text}" + "".join(" " + n for n in notes)
        lines = [first] + self._state_lines(m2, [lbl for lbl, _ in images])
        return Reply(ok, "\n".join(lines), images, data, privileged)

    def _touching(self, snap: mujoco.MjData) -> bool:
        """Gripper contact other than simply holding an object (host-side decision for the reply wording;
        independent of the tactile profile switch)."""
        try:
            t = gripper_contacts(self.model, snap, self.robot)
        except Exception:
            return False
        return bool(t.get("palm") or (self._fingers_touching(t) and not t.get("holding")))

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
            if self._depth_hides_markers:
                probe_txt += (" Translucent markers (e.g. goal markers) are invisible to the depth probe: it returns "
                              "the surface behind them. To locate a marker, probe with plane_z = the height of the "
                              "marker's centre, or read its position from the top camera.")
        elif P.probe == "plane":
            probe_txt = ("probe(camera, points, plane_z=null): RGB-only - intersects the pixel ray of the most recent "
                         f"image from that camera with the horizontal plane z = plane_z (default: the table, "
                         f"z = {self.table_z:.3f}). There is no depth sensing: to locate the top of an object, pass "
                         "its estimated height as plane_z.")
        else:
            probe_txt = "probe is disabled in this profile: estimate positions from the images and the calibration."
        fb = {"binary": "you are told pass/fail", "none": "you are not told the result; the first claim is final"}
        hint = getattr(self.task, "max_finish_hint", "") or ""
        if A.too_far == "clamp":
            dist_txt = (f"- Translation at most {A.max_translation_m:.3f} m from the MEASURED TCP per call. A farther "
                        f"target is not refused: the TCP moves {A.max_translation_m:.3f} m along the straight line "
                        "toward it and the reply starts with PARTIAL and says how far remains (call again to "
                        "continue; a gripper command given with a PARTIAL move is not run).")
        else:
            dist_txt = (f"- Translation at most {A.max_translation_m:.3f} m from the MEASURED TCP per call; a farther "
                        "target is rejected: split long moves into steps.")
        turn_txt = ([f"- One motion per turn: motions run one at a time. A motion (or finish) that arrives less than "
                     f"{A.min_think_s:.1f} s after the reply of your previous action - e.g. several motions sent "
                     "together as parallel tool calls - is refused without moving and costs nothing. Look at each "
                     "result before sending the next motion. observe and probe are never limited."]
                    if A.one_motion_per_turn else [])
        text = "\n".join([
            f"[get_task_info #{i}]",
            "TASK",
            self.task.instruction,
            *([f"Done looks like: {hint}"] if hint else []),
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
            *(["- TILT (only in this scene, it replaces any general rule that the gripper always points straight down): "
               "move_to also takes tilt (rad), a turn of the hand about the fingers' closing axis. tilt = 0: gripper "
               "straight down; |tilt| = pi/2: gripper horizontal. At yaw = 0 a positive tilt swings the fingertips "
               "toward the robot (-x) and puts the wrist on the far side (+x); a negative tilt does the opposite; the "
               "direction turns with yaw. The TCP stays at the commanded point while the hand turns, and a held object "
               "turns with the hand. Omit tilt to keep the current one (move_by always keeps it); go_home returns to "
               "tilt 0. (yaw + pi, -tilt) is the same grasp, and the host may use it. A tilt with which the arm or hand "
               "would hit the table is refused before moving. The hand is about 0.08 m thick, so a horizontal hand "
               "needs the TCP about 0.05 m or more above the table."] if self.tilt_ok else []),
            (("- Yaw (rad) is the rotation about +z. " if self.tilt_ok else
              "- Orientation: top-down grasps only, parameterised by yaw (rad) about +z. ") + "yaw = 0: the fingers close "
            "along the base Y axis; yaw = +pi/2: they close along X. Yaw is equivalent modulo pi (parallel "
            "gripper): the host uses an equivalent of the requested yaw that is reachable within the per-call yaw "
            "limit, preferring the one that keeps the wrist joint near the middle of its range, and the reply says "
            "when it used a different equivalent than the value you sent."),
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
            f"- Allowed TCP targets: x [{lo[0]:.3f}, {hi[0]:.3f}], y [{lo[1]:.3f}, {hi[1]:.3f}], "
            f"z [{lo[2]:.3f}, {hi[2]:.3f}] m. Targets outside are rejected.",
            "",
            "ACTION LIMITS (per motion call; a rejected request does not move the robot and costs no action)",
            dist_txt,
            f"- {'Rotation (yaw and tilt together)' if self.tilt_ok else 'Yaw change'} at most "
            f"{A.max_rotation_rad:.2f} rad per call (larger requests are rejected).",
            f"- TCP speed {A.tcp_speed_mps:.2f} m/s (straight line); one motion lasts at most {A.max_duration_s:.1f} s sim. "
            "Each reply is measured after the arm has settled.",
            f"- guarded=true stops a move at the first NEW contact of the gripper (or of a held object) with "
            f"anything (default: {'true' if A.guarded_default else 'false'}).",
            "- gripper=\"open\"/\"close\" on move_to / move_by runs AFTER the arm motion, also after a guarded "
            "contact stop ('close' only when that stop is within 0.01 m of the target, or the palm touched first)" + (" (not after a PARTIAL move)." if A.too_far == "clamp" else "."),
            *turn_txt,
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
            f"- {E.max_actions} actions (move_to, move_by, gripper, go_home; rejected or refused requests do not "
            f"count); {int(E.max_wall_time_s // 60)} min wall time from your first tool call; {E.max_finish_attempts} "
            f"finish attempts ({fb.get(E.finish_feedback, E.finish_feedback)}). get_task_info, observe and probe "
            "are free. When the actions are used up you can still observe, probe and call finish.",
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
            a = parse_args("move_to", args, tilt=self.tilt_ok)
        except ArgError as e:
            return self._reject(i, "move_to", f"Rejected: bad arguments: {e}.", "bad_args")
        snap = self.rt.snapshot()
        m = self._measure(snap)
        yaw_req = m.yaw if a.yaw is None else a.yaw
        return self._cartesian(i, "move_to", a, snap, m, np.array([a.x, a.y, a.z]), yaw_req,
                               getattr(a, "tilt", None))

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
        settled = self._settle()
        snap = self.rt.snapshot()
        m = self._measure(snap)
        verb = "closed" if a.command == "close" else "opened"
        ok = outcome.status != "aborted"
        head = (f"OK: gripper {verb} (opening {m.opening:.3f} m) in {outcome.sim_time_s:.2f} s sim." if ok
                else "ABORTED: the gripper command was cancelled by the host.")
        images, moving = self._action_images(i, snap, m)
        data = self._state_data(m)
        data["outcome"] = {"status": outcome.status, "sim_time_s": round(outcome.sim_time_s, 3), "settled": settled}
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
        self._tilt_cmd = 0.0
        outcome = self._run_plan(plan)
        settled = self._settle()
        snap2 = self.rt.snapshot()
        m = self._measure(snap2)
        q_err = float(np.max(np.abs(snap2.qpos[self.rt.ids["arm_qpos_adr"]] - q_home)))
        st = outcome.status
        ok = st != "aborted"
        if st == "done":
            head = f"OK: arm at the home pose (max joint err {q_err:.3f} rad) in {outcome.sim_time_s:.2f} s sim."
        elif st in ("blocked", "contact"):
            head = (f"BLOCKED: the arm could not reach the home pose (max joint err {q_err:.3f} rad) after "
                    f"{outcome.sim_time_s:.2f} s sim and now holds where it is (something is in the way; check "
                    "the images).")
        else:
            head = f"ABORTED after {outcome.sim_time_s:.2f} s sim (the motion was cancelled by the host)."
        images, moving = self._action_images(i, snap2, m)
        data = self._state_data(m)
        data["outcome"] = {"status": st, "sim_time_s": round(outcome.sim_time_s, 3),
                           "max_joint_err_rad": round(q_err, 4), "settled": settled}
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
        verdict = _judge_dict(res, details=True)
        with self._state_lock:
            ep = self.episode
            if ep.over:                  # e.g. the wall-time budget ran out while waiting for the judge
                return self._over_reply()
            ep.n_finish_attempts += 1
            left = max(0, E.max_finish_attempts - ep.n_finish_attempts)
            if E.finish_feedback == "none":
                self._end_episode("finish_claimed", success=success, judge=res)
                return Reply(True, "Claim recorded. Episode over. Stop now.",
                             data={"episode_over": True, "end_reason": "finish_claimed"}, judge=verdict)
            if success:
                self._end_episode("success", success=True, judge=res)
                return Reply(True, "Judge: SUCCESS. Episode over. Stop now.",
                             data={"episode_over": True, "end_reason": "success", "judge": "success"},
                             judge=verdict)
            if ep.n_actions >= E.max_actions:   # nothing can be fixed any more
                self._end_episode("max_actions", judge=res)
                return Reply(False, "Judge: the task is NOT complete yet. No actions are left, so "
                                    f"the episode is over ({END_REASONS['max_actions']}). Stop now.",
                             data={"episode_over": True, "end_reason": "max_actions", "judge": "not_complete"},
                             judge=verdict)
            if left <= 0:
                self._end_episode("finish_attempts_exhausted", judge=res)
                return Reply(False, "Judge: the task is NOT complete yet. Finish attempts left: 0. "
                                    f"Episode is over ({END_REASONS['finish_attempts_exhausted']}). Stop now.",
                             data={"episode_over": True, "end_reason": "finish_attempts_exhausted",
                                   "judge": "not_complete"}, judge=verdict)
        return Reply(False, f"Judge: the task is NOT complete yet. Finish attempts left: {left}. Keep working.",
                     data={"judge": "not_complete", "finish_attempts_left": left}, judge=verdict)

    # ------------------------------------------------------------------------------------- admin
    def health(self) -> dict:
        return {"ok": True, "task": self.task_name, "episode_id": self.episode.episode_id,
                **({"features": ["tilt"]} if self.tilt_ok else {})}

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
            ep = self.episode.to_json(live_judge=True)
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
                self._tilt_cmd = 0.0
                self._last_action_reply_t = None
                self._last_action_index = 0
                self._judge_rows = []
                self._polled_success = None
                self.episode = Episode(_new_episode_id(), self.task_name, seed, self.prof.name, time.time())
                self.trace.write_episode(self.episode.to_json())
        log.info("admin reset: new episode %s (seed %d)", self.episode.episode_id, seed)
        return {"ok": True, "episode_id": self.episode.episode_id, "seed": seed}

    def end_for_shutdown(self) -> None:
        """Called on /admin/shutdown or process stop: closes the episode if still running."""
        self._end_episode("admin_shutdown")
