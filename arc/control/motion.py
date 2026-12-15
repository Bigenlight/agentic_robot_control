"""Motion planning (Cartesian / joint / gripper) and the per-control-tick executor.

Planning functions are pure (they read a data snapshot and return a MotionPlan of per-tick joint targets).
The MotionExecutor lives in the physics thread: ``tick(data)`` is called once per control tick BEFORE
the physics steps of that tick and writes the arm + gripper actuator ctrl.

Time scaling: every arm motion uses the minimum-jerk profile s(t) = 10t^3 - 15t^4 + 6t^5 (zero velocity
and acceleration at both ends), so the arm visibly accelerates and decelerates smoothly in the viewer.
Durations are computed from AVERAGE speeds (peak speed of the profile = 1.875 x average).

Outcome statuses: "done" (plan finished, TCP within BLOCKED_POS_ERR_M of the planned final pose), "blocked"
(plan finished but the TCP is further away, e.g. pressing on an object: the arm then holds its MEASURED
configuration instead of pushing on), "contact" (guarded stop) and "aborted".
"""
from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass, field

import mujoco
import numpy as np

from arc.control import contacts
from arc.control.ik import IKSolver
from arc.robots.base import RobotSpec, mat_to_quat_wxyz, quat_mul, quat_wxyz_to_mat

# Planning defaults (overridable per call)
MAX_ANGULAR_SPEED = 1.0       # rad/s, average TCP rotation speed for Cartesian moves
MIN_MOTION_TIME_S = 0.1       # shortest motion (avoids step commands to the PD controllers)
MAX_JOINT_JUMP = 0.25         # rad between consecutive per-tick targets; more = IK branch flip -> reject
PATH_POS_TOL = 5e-3           # m, accepted IK error at intermediate waypoints
PATH_ROT_TOL = 5e-2           # rad
FINAL_POS_TOL = 2e-3          # m, accepted IK error at the final waypoint (else: rejected as unreachable)
FINAL_ROT_TOL = 2e-2          # rad
FINAL_SOLVE_POS_TOL = 2e-4    # m, IK convergence tolerance at the final waypoint (moves land within ~0.2 mm)
FINAL_SOLVE_ROT_TOL = 2e-3    # rad
POSTURE_RATE = 0.5            # rad/s, max joint speed spent on drifting back to the IK posture (redundant arms)
WRIST_PIN_TOL = 1e-3          # rad: the last arm joint this close to a limit counts as "at its end stop"
WRIST_SOFT_MARGIN = 0.35      # rad: symmetric-gripper choice avoids ending the wrist closer than this to a limit
WRIST_MARGIN_PENALTY = 20.0   # joint-travel-equivalent cost per rad of missing wrist margin
BLOCKED_POS_ERR_M = 5e-3      # TCP error at the end of a plan above which the outcome is "blocked"
BLOCKED_ROT_ERR_RAD = 0.05    # same for the TCP orientation error
STALL_JOINT_SPEED = 0.05      # rad/s: an arm with a larger joint speed is still converging, not blocked
MAX_EXTRA_SETTLE_S = 0.5      # extra settle time granted to a still-converging arm before "blocked"
BLOCKED_RELAX_S = 0.2         # "blocked": the hold follows the measured configuration this long (contact unloads)
FORCE_LIMIT_MARGIN = 0.9      # a chattering held joint gets its ctrl clipped so the servo force at the
                              # measured state stays within 90% of the forcerange (breaks the chatter)
CHATTER_MIN_SPEED = 0.02      # rad/s: chatter = saturated servo, measured speed above this, but the joint
CHATTER_MOVE_RATIO = 0.3      # moved less than this fraction of speed * control_dt during the last tick
GRIPPER_RAMP_FRACTION = 0.5   # fraction of the gripper duration used for the ctrl ramp (rest = settle)
GRIPPER_SETTLE_VEL = 0.02     # finger joint speed (rad/s or m/s) under which the gripper counts as settled
GRIPPER_SETTLE_TICKS = 3      # consecutive slow ticks (after the ramp) that end a gripper plan early


@dataclass
class MotionPlan:
    """Per-control-tick targets.

    arm_q: (N, n_arm) joint position targets, one row per control tick. A plan whose ``arm_q`` has ZERO
        columns (shape (N, 0)) leaves the arm holding its current target (used by gripper plans).
    gripper_ctrl: (N,) gripper actuator ctrl per tick, or None = keep the current gripper ctrl.
    guarded: stop at the first NEW contact between a gripper body (or the object held at plan start)
        and a non-robot geom that the motion pushes into (see arc.control.contacts); on stop the arm holds
        its MEASURED configuration.
    kind: "move" | "gripper" | "home". Gripper plans may end early once the fingers stop moving.
    settle_ticks: hold the last target this many ticks before the plan reports "done".
    tcp_dir_base: unit direction of the TCP translation (base frame) for Cartesian plans, else None. Used
        by guarded stops to ignore contacts the motion is moving away from.
    q_start: (n_arm,) arm configuration the plan starts from (the measured one at planning time). The
        velocity feed-forward of the first tick is (arm_q[0] - q_start) / control_dt; None = use the
        configuration measured when the plan starts executing.
    """
    arm_q: np.ndarray
    gripper_ctrl: np.ndarray | None
    guarded: bool = False
    kind: str = "move"
    settle_ticks: int = 0
    tcp_dir_base: np.ndarray | None = None
    q_start: np.ndarray | None = None

    @property
    def n_ticks(self) -> int:
        return int(self.arm_q.shape[0])


@dataclass
class MotionOutcome:
    status: str                  # "done" | "blocked" | "contact" | "aborted"
    ticks: int                   # control ticks consumed (incl. settle)
    sim_time_s: float            # simulated time from plan start to completion
    contact: dict | None = None  # guarded stops: first entry of contacts.new_unexpected_contacts(...);
                                 # "blocked": first new gripper contact since plan start, if any
    tcp_err_m: float | None = None    # arm plans: |measured TCP - TCP of the plan's last target| at the end
    tcp_rot_err: float | None = None  # same for the orientation [rad]


class MotionHandle:
    """Returned by MotionExecutor.submit; completed from the physics thread."""

    def __init__(self, plan: MotionPlan) -> None:
        self.plan = plan
        self._event = threading.Event()
        self._outcome: MotionOutcome | None = None

    def _complete(self, outcome: MotionOutcome) -> None:
        self._outcome = outcome
        self._event.set()

    def done(self) -> bool:
        return self._event.is_set()

    @property
    def outcome(self) -> MotionOutcome | None:
        return self._outcome

    def wait(self, timeout: float | None = None) -> MotionOutcome | None:
        """Block until the plan finished (thread-safe). Returns None if ``timeout`` [s] expired first."""
        if not self._event.wait(timeout):
            return None
        return self._outcome


# ---------------------------------------------------------------------------------------------- helpers
def min_jerk(s: np.ndarray | float) -> np.ndarray | float:
    """Minimum-jerk time scaling on [0, 1]."""
    s = np.clip(s, 0.0, 1.0)
    return s**3 * (10.0 - 15.0 * s + 6.0 * s**2)


def quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation of unit quaternions (wxyz) along the shortest arc."""
    q0 = np.asarray(q0, float) / np.linalg.norm(q0)
    q1 = np.asarray(q1, float) / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(min(1.0, dot))
    s0 = math.sin((1.0 - t) * theta) / math.sin(theta)
    s1 = math.sin(t * theta) / math.sin(theta)
    return s0 * q0 + s1 * q1


def quat_angle(q0: np.ndarray, q1: np.ndarray) -> float:
    """Rotation angle [rad] between two unit quaternions (in [0, pi])."""
    dot = abs(float(np.dot(np.asarray(q0, float), np.asarray(q1, float))))
    dot /= float(np.linalg.norm(q0) * np.linalg.norm(q1))
    return 2.0 * math.acos(min(1.0, dot))


def _n_ticks(duration_s: float, control_dt: float) -> int:
    return max(1, math.ceil(max(duration_s, MIN_MOTION_TIME_S) / control_dt - 1e-9))


def arm_qpos(model: mujoco.MjModel, data: mujoco.MjData, robot: RobotSpec) -> np.ndarray:
    """Measured arm joint angles (n_arm,)."""
    return data.qpos[robot.ids(model)["arm_qpos_adr"]].copy()


# ---------------------------------------------------------------------------------------------- planning
def plan_cartesian(
    model: mujoco.MjModel,
    robot: RobotSpec,
    ik: IKSolver,
    data_snapshot: mujoco.MjData,
    target_pos_base: np.ndarray,
    target_quat_base: np.ndarray,
    *,
    speed_mps: float,
    control_dt: float,
    max_duration_s: float,
    settle_ticks: int,
    guarded: bool = False,
    max_angular_speed: float = MAX_ANGULAR_SPEED,
    symmetric_gripper: bool = False,
) -> tuple[MotionPlan | None, str]:
    """Straight-line TCP motion from the MEASURED TCP pose in ``data_snapshot`` to the target.

    Position is interpolated linearly and orientation by slerp, both with minimum-jerk timing. Duration =
    max(distance / speed_mps, angle / max_angular_speed), at least 0.1 s, capped at ``max_duration_s``
    (a long move then simply runs faster). IK is solved per control tick, warm-started from the previous
    tick's solution. Rejected if the goal is unreachable, if any waypoint's IK error is too large, or if
    consecutive joint targets jump by more than 0.25 rad (IK branch flip). The final waypoint is solved to
    0.2 mm / 2 mrad. Redundant arms (Panda) drift back towards the IK posture by at most POSTURE_RATE along
    the path (nullspace motion, the TCP path is unchanged), so repeated pick cycles stay near home.
    Wrist end stop: a path on which the last arm joint (flange rotation) would sit at its limit is rejected
    with a "wrist rotation limit" reason (a redundant arm could otherwise keep turning the hand through a
    large elbow/shoulder twist, which leaves the arm in odd postures); the same grasp is usually available
    with yaw +- pi.

    Args:
        guarded: copied into the plan (stop on first new gripper contact).
        max_angular_speed: average TCP rotation speed [rad/s] used for the duration.
        symmetric_gripper: also consider the target rotated by pi about the approach axis (identical grasp
            for a parallel gripper) and keep the feasible plan with the shorter joint-space path, unless that
            one leaves the wrist (last joint) within WRIST_SOFT_MARGIN of a limit and the other does not.
            Avoids wrist joint limits (Panda joint7) after many same-direction yaw rotations.

    Returns:
        (plan, "ok...") or (None, reason) where reason is one LLM-readable sentence. The robot must not move
        when None is returned.
    """
    p1 = np.asarray(target_pos_base, dtype=float).reshape(3)
    quat1 = np.asarray(target_quat_base, dtype=float).reshape(4)
    if not (np.all(np.isfinite(p1)) and np.all(np.isfinite(quat1))) or np.linalg.norm(quat1) < 1e-9:
        return None, "Rejected: the target pose contains invalid numbers."
    quat1 = quat1 / np.linalg.norm(quat1)

    ik.sync(data_snapshot)
    q_start = arm_qpos(model, data_snapshot, robot)
    p0, R0 = robot.tcp_pose_base(model, data_snapshot)
    quat0 = mat_to_quat_wxyz(R0)

    candidates = [quat1]
    if symmetric_gripper:
        # approach axis in the TCP frame = TCP-frame direction of base -z in the top-down reference pose
        approach_tcp = quat_wxyz_to_mat(robot.tcp_down_quat_wxyz).T @ np.array([0.0, 0.0, -1.0])
        candidates.append(quat_mul(quat1, np.concatenate(([0.0], approach_tcp))))

    best: tuple[np.ndarray, float] | None = None
    flipped = False
    first_reason = ""
    for k, qc in enumerate(candidates):
        if float(np.dot(quat0, qc)) < 0.0:
            qc = -qc
        arm_q, reason = _track_line(ik, q_start, p0, quat0, p1, qc, speed_mps=speed_mps,
                                    control_dt=control_dt, max_duration_s=max_duration_s,
                                    max_angular_speed=max_angular_speed)
        if arm_q is None:
            first_reason = first_reason or reason
            continue
        travel = float(np.sum(np.abs(np.diff(np.vstack((q_start, arm_q)), axis=0))))
        margin = float(min(arm_q[-1, -1] - ik.lower[-1], ik.upper[-1] - arm_q[-1, -1]))
        cost = travel + WRIST_MARGIN_PENALTY * max(0.0, WRIST_SOFT_MARGIN - margin)
        if best is None or cost < best[1]:
            best = (arm_q, cost)
            flipped = k == 1
    if best is None:
        return None, first_reason
    dist = float(np.linalg.norm(p1 - p0))
    plan = MotionPlan(arm_q=best[0], gripper_ctrl=None, guarded=guarded, kind="move",
                      settle_ticks=int(settle_ticks),
                      tcp_dir_base=(p1 - p0) / dist if dist > 1e-3 else None, q_start=q_start.copy())
    if flipped:
        return plan, ("ok (used the equivalent gripper orientation rotated by pi about the approach axis; "
                      "same grasp for a parallel gripper)")
    return plan, "ok"


def _track_line(
    ik: IKSolver,
    q_start: np.ndarray,
    p0: np.ndarray,
    quat0: np.ndarray,
    p1: np.ndarray,
    quat1: np.ndarray,
    *,
    speed_mps: float,
    control_dt: float,
    max_duration_s: float,
    max_angular_speed: float,
) -> tuple[np.ndarray | None, str]:
    """Per-tick IK along the straight line p0->p1 / slerp quat0->quat1. Returns (arm_q, "") or (None, reason)."""
    # 1) is the goal reachable at all? (warm start + restarts)
    goal = ik.solve(q_start, p1, quat1, pos_tol=1e-3, rot_tol=1e-2, max_iters=300, restarts=3)
    if goal.pos_err > FINAL_POS_TOL or goal.rot_err > FINAL_ROT_TOL:
        if _wrist_pinned(ik, goal.q):
            return None, WRIST_LIMIT_REASON.format(pct=100)
        return None, (
            "Rejected: the target is outside the robot's reachable workspace for this gripper orientation "
            f"(closest reachable pose is {goal.pos_err:.3f} m / {goal.rot_err:.2f} rad away). "
            "The robot did not move. Try a target closer to the robot base or a different yaw."
        )

    # 2) timing
    dist = float(np.linalg.norm(p1 - p0))
    ang = quat_angle(quat0, quat1)
    duration = max(dist / max(speed_mps, 1e-6), ang / max(max_angular_speed, 1e-6))
    duration = min(duration, max_duration_s)
    n = _n_ticks(duration, control_dt)

    # 3) track the straight line tick by tick
    s = min_jerk(np.arange(1, n + 1) / n)
    arm_q = np.zeros((n, ik.n))
    q_prev = q_start
    posture_step = POSTURE_RATE * control_dt
    for k in range(n):
        p_k = p0 + s[k] * (p1 - p0)
        quat_k = quat_slerp(quat0, quat1, float(s[k]))
        last = k == n - 1
        res = ik.solve(
            q_prev, p_k, quat_k,
            pos_tol=FINAL_SOLVE_POS_TOL if last else 5e-4,
            rot_tol=FINAL_SOLVE_ROT_TOL if last else 5e-3,
            max_iters=300 if last else 60,
            restarts=0,
            posture_budget=posture_step,
        )
        tol_p, tol_r = (FINAL_POS_TOL, FINAL_ROT_TOL) if last else (PATH_POS_TOL, PATH_ROT_TOL)
        pct = round(100 * (k + 1) / n)
        failed = res.pos_err > tol_p or res.rot_err > tol_r
        if _wrist_pinned(ik, res.q) and (failed or ik.n > 6):
            return None, WRIST_LIMIT_REASON.format(pct=pct)
        if failed:
            return None, (
                f"Rejected: the straight-line path to the target is not followable ({pct}% along the path the "
                f"arm would hit a joint limit or singularity; IK error {res.pos_err:.3f} m / "
                f"{res.rot_err:.2f} rad). The robot did not move. Try a shorter move, an intermediate "
                "waypoint, or a different yaw."
            )
        jump = float(np.max(np.abs(res.q - q_prev)))
        if jump > MAX_JOINT_JUMP:
            return None, (
                f"Rejected: following this path needs a sudden arm reconfiguration at {pct}% of the move "
                f"(a joint would jump {jump:.2f} rad in one control tick). The robot did not move. Try a "
                "shorter move or a yaw closer to the current yaw."
            )
        arm_q[k] = res.q
        q_prev = res.q
    return arm_q, ""


WRIST_LIMIT_REASON = (
    "Rejected: this rotation would turn the wrist to its rotation limit ({pct}% along the move). The robot did "
    "not move. A parallel gripper gives the same grasp with yaw + pi or yaw - pi: rotate the other way.")


def _wrist_pinned(ik: IKSolver, q: np.ndarray) -> bool:
    """True if the last arm joint (flange rotation) sits at one of its limits."""
    lo, hi = ik.lower[-1], ik.upper[-1]
    return bool((np.isfinite(lo) and q[-1] <= lo + WRIST_PIN_TOL) or (np.isfinite(hi) and q[-1] >= hi - WRIST_PIN_TOL))


def plan_joint(
    q_now: np.ndarray,
    q_target: np.ndarray,
    *,
    max_joint_speed: float,
    control_dt: float,
    settle_ticks: int,
    kind: str = "home",
) -> MotionPlan:
    """Joint-space minimum-jerk move; duration = max |dq| / max_joint_speed (average speed), >= 0.1 s."""
    q0 = np.asarray(q_now, dtype=float)
    q1 = np.asarray(q_target, dtype=float)
    duration = float(np.max(np.abs(q1 - q0))) / max(max_joint_speed, 1e-6) if q0.size else 0.0
    n = _n_ticks(duration, control_dt)
    s = min_jerk(np.arange(1, n + 1) / n)[:, None]
    arm_q = q0[None, :] + s * (q1 - q0)[None, :]
    return MotionPlan(arm_q=arm_q, gripper_ctrl=None, guarded=False, kind=kind,
                      settle_ticks=int(settle_ticks), q_start=q0.copy())


def plan_gripper(
    robot: RobotSpec,
    data_snapshot: mujoco.MjData,
    command: str,
    *,
    control_dt: float,
    duration_s: float,
    model: mujoco.MjModel | None = None,
) -> MotionPlan:
    """Gripper ctrl ramp from the CURRENT ctrl to the open/closed value.

    The ramp takes the first half of ``duration_s``; the rest holds the final ctrl so the fingers can
    settle (the executor ends the plan early once the fingers stop moving). The arm holds its target.
    ``model`` is optional (it is taken from ``data_snapshot.model`` when omitted).
    """
    if command not in ("open", "close"):
        raise ValueError(f"gripper command must be 'open' or 'close', got {command!r}")
    if model is None:
        model = data_snapshot.model
    aid = robot.ids(model)["gripper_actuator_id"]
    c0 = float(data_snapshot.ctrl[aid])
    c1 = float(robot.gripper_ctrl_open if command == "open" else robot.gripper_ctrl_closed)
    n = _n_ticks(duration_s, control_dt)
    n_ramp = max(1, round(n * GRIPPER_RAMP_FRACTION))
    s = np.ones(n)
    s[:n_ramp] = min_jerk(np.arange(1, n_ramp + 1) / n_ramp)
    ctrl = c0 + s * (c1 - c0)
    return MotionPlan(arm_q=np.zeros((n, 0)), gripper_ctrl=ctrl, guarded=False, kind="gripper",
                      settle_ticks=0)


# ---------------------------------------------------------------------------------------------- executor
@dataclass
class _Active:
    plan: MotionPlan
    handle: MotionHandle
    idx: int = 0                 # next row of the plan to apply
    ticks: int = 0
    settle_left: int = 0
    t_start: float = 0.0
    baseline: set = field(default_factory=set)
    slow_ticks: int = 0
    q_meas_start: np.ndarray | None = None   # measured arm configuration when the plan started
    extra_settle: int = 0                    # settle ticks added because the arm was still converging
    relax_left: int = -1                     # >= 0 while relaxing after a blocked move (hold follows measured)
    blocked_contact: dict | None = None      # new gripper contact seen when the move was found blocked


class MotionExecutor:
    """Executes MotionPlans one control tick at a time. Lives in the physics thread.

    All public methods are meant to be called under the simulation lock; an internal lock additionally
    makes ``submit`` / ``abort_all`` / ``busy`` safe to call from other threads.

    Feed-forward (both default on; only for fixed-gain / affine-bias actuators, i.e. MuJoCo position
    servos force = kp*(ctrl - q) - kd*qdot):
      * gravity compensation: the ctrl gets an offset ``qfrc_bias / kp`` so the arm settles exactly on the
        target despite gravity (real Franka / UR controllers compensate gravity internally too);
      * velocity feed-forward: an offset ``kd * v_target / kp`` so the damping term tracks the planned
        joint velocity instead of braking against it (removes the ~kd/kp = 0.1 s tracking lag). The planned
        velocity of a plan's first tick is taken from the plan's own start configuration (``q_start``),
        never from a target held before the plan.
    The written ctrl is therefore not exactly the joint angle; ``targets()`` returns the pure joint targets.

    Servo chatter breaker (``force_limit_margin``, default 0.9). Root cause of the Panda settle/idle drift:
    MuJoCo's implicit integrators drop the velocity derivative of an actuator whose force is clamped by
    forcerange, so a clamped stiff servo (Panda joints 5-7: kd = 200 N m s/rad vs forcerange 12 N m,
    armature 0.1, i.e. kd*dt/I ~ 4 > 2) is integrated with explicit damping and can fall into a
    +-forcerange bang-bang limit cycle at the 500 Hz step rate that never decays (joint7: speed +-0.11 rad/s
    forever at a constant 4 mrad offset; the joint1/joint3 self-motion likewise at +-87 N m after fast wrist
    rotations, leaving a 0.04 rad / 2 mm TCP offset for ~0.3 s). A held joint (target not moving) is
    detected as chattering when its servo force is at the clamp and its measured speed exceeds
    CHATTER_MIN_SPEED while it moved less than CHATTER_MOVE_RATIO * speed * control_dt over the last tick;
    its ctrl is then clipped so the servo force at the MEASURED (q, qdot) lies within margin x forcerange,
    which keeps the implicit damping active and breaks the cycle within one tick. Only chattering joints
    are clipped: with one ctrl per 20 ms tick an unclamped servo can change its speed by only forcerange/kd
    per tick (0.06 rad/s for Panda joint7), far too slow for tracking or for braking after a guarded stop.

    Blocked moves: when an arm plan ends (after its settle ticks) with the TCP further than
    ``blocked_pos_err_m`` (or ``blocked_rot_err_rad``) from the TCP pose of the plan's last target, the
    executor keeps settling while the arm still converges (joint speed > STALL_JOINT_SPEED, at most
    MAX_EXTRA_SETTLE_S more); if the error remains, the hold target follows the MEASURED configuration for
    BLOCKED_RELAX_S (the servos stop pushing and the contact unloads), then stays there and the outcome is
    "blocked": the arm no longer presses on towards the unreachable target while the agent thinks.
    ``MotionOutcome.tcp_err_m`` / ``tcp_rot_err`` report the final error of every arm plan.
    """

    def __init__(self, model: mujoco.MjModel, robot: RobotSpec, control_dt: float, *,
                 gravity_compensation: bool = True, velocity_feedforward: bool = True,
                 force_limit_margin: float | None = FORCE_LIMIT_MARGIN,
                 blocked_pos_err_m: float = BLOCKED_POS_ERR_M,
                 blocked_rot_err_rad: float = BLOCKED_ROT_ERR_RAD) -> None:
        self.model = model
        self.robot = robot
        self.control_dt = float(control_dt)
        self.gravity_compensation = bool(gravity_compensation)
        self.velocity_feedforward = bool(velocity_feedforward)
        self.force_limit_margin = None if not force_limit_margin else float(force_limit_margin)
        self.blocked_pos_err_m = float(blocked_pos_err_m)
        self.blocked_rot_err_rad = float(blocked_rot_err_rad)
        ids = robot.ids(model)
        self._qadr = np.asarray(ids["arm_qpos_adr"], dtype=int)
        self._dadr = np.asarray(ids["arm_dof_adr"], dtype=int)
        self._act = np.asarray(ids["arm_actuator_ids"], dtype=int)
        self._gact = int(ids["gripper_actuator_id"])
        self._site = int(ids["tcp_site_id"])
        self._finger_dof = np.asarray(
            [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
             for n in robot.finger_joints], dtype=int)
        self.n = len(self._qadr)
        self._scratch = mujoco.MjData(model)     # FK only (blocked check at plan end)

        # actuator model for feed-forward: force = g*ctrl + b0 + b1*length + b2*velocity, length = gear*q
        self._gain = model.actuator_gainprm[self._act, 0].copy()
        self._b0 = model.actuator_biasprm[self._act, 0].copy()
        self._b1 = model.actuator_biasprm[self._act, 1].copy()
        self._b2 = model.actuator_biasprm[self._act, 2].copy()
        self._gear = model.actuator_gear[self._act, 0].copy()
        self._ff_ok = (
            (model.actuator_gaintype[self._act] == mujoco.mjtGain.mjGAIN_FIXED)
            & (model.actuator_biastype[self._act] == mujoco.mjtBias.mjBIAS_AFFINE)
            & (np.abs(self._gain) > 1e-9)
        )
        lim = model.actuator_ctrllimited[self._act].astype(bool)
        self._clo = np.where(lim, model.actuator_ctrlrange[self._act, 0], -np.inf)
        self._chi = np.where(lim, model.actuator_ctrlrange[self._act, 1], np.inf)
        flim = model.actuator_forcelimited[self._act].astype(bool) & self._ff_ok
        self._flim = flim
        self._flo = np.where(flim, model.actuator_forcerange[self._act, 0], -np.inf)
        self._fhi = np.where(flim, model.actuator_forcerange[self._act, 1], np.inf)

        self._lock = threading.RLock()
        self._queue: deque[tuple[MotionPlan, MotionHandle]] = deque()
        self._active: _Active | None = None
        self._hold_q: np.ndarray | None = None
        self._hold_v = np.zeros(self.n)          # planned joint velocity of the current target
        self._hold_grip: float | None = None
        self._hold_measured_next = False
        self._prev_q: np.ndarray | None = None   # measured arm q at the previous tick (chatter detection)
        self.n_chatter_ticks = 0                 # diagnostics: ticks on which the chatter breaker acted

    # ---------------------------------------------------------------- public API
    def hold_current(self, data: mujoco.MjData) -> None:
        """Hold the MEASURED arm configuration and the current gripper ctrl (call after a reset)."""
        with self._lock:
            self._hold_q = data.qpos[self._qadr].copy()
            self._hold_v = np.zeros(self.n)
            self._hold_grip = float(data.ctrl[self._gact])
            self._hold_measured_next = False

    def reset(self, data: mujoco.MjData) -> None:
        """Abort everything and hold the measured state. Call after every scene reset (otherwise the arm
        would be driven back to the targets held before the reset)."""
        with self._lock:
            self.abort_all()
            self.hold_current(data)

    def targets(self) -> tuple[np.ndarray | None, float | None]:
        """(arm joint targets, gripper ctrl) currently being held / tracked."""
        with self._lock:
            q = None if self._hold_q is None else self._hold_q.copy()
            return q, self._hold_grip

    def submit(self, plan: MotionPlan) -> MotionHandle:
        """Queue a plan; it starts at the next tick once earlier plans finished."""
        if plan.arm_q.ndim != 2 or plan.arm_q.shape[1] not in (0, self.n):
            raise ValueError(f"plan.arm_q must have shape (N, {self.n}) or (N, 0), got {plan.arm_q.shape}")
        if plan.gripper_ctrl is not None and len(plan.gripper_ctrl) != plan.n_ticks:
            raise ValueError("plan.gripper_ctrl must have one entry per tick")
        if plan.q_start is not None and np.shape(plan.q_start) != (self.n,):
            raise ValueError(f"plan.q_start must have shape ({self.n},), got {np.shape(plan.q_start)}")
        handle = MotionHandle(plan)
        with self._lock:
            self._queue.append((plan, handle))
        return handle

    def busy(self) -> bool:
        with self._lock:
            return self._active is not None or bool(self._queue)

    def abort_all(self) -> None:
        """Cancel the active and all queued plans (status "aborted"); the arm then holds its measured pose."""
        with self._lock:
            if self._active is not None:
                a = self._active
                a.handle._complete(MotionOutcome("aborted", a.ticks, a.ticks * self.control_dt, None))
                self._active = None
            while self._queue:
                _, h = self._queue.popleft()
                h._complete(MotionOutcome("aborted", 0, 0.0, None))
            self._hold_measured_next = True

    def tick(self, data: mujoco.MjData) -> None:
        """Advance one control tick: pick/advance the active plan and write arm + gripper ctrl."""
        with self._lock:
            if self._hold_q is None or self._hold_measured_next:
                prev_grip = self._hold_grip
                self.hold_current(data)
                if prev_grip is not None:
                    self._hold_grip = prev_grip
            if self._active is None:
                self._start_next(data)
            if self._active is not None:
                self._advance(data)
            self._write_ctrl(data)

    # ---------------------------------------------------------------- internals
    def _start_next(self, data: mujoco.MjData) -> None:
        if not self._queue:
            return
        plan, handle = self._queue.popleft()
        a = _Active(plan=plan, handle=handle, settle_left=int(plan.settle_ticks), t_start=float(data.time),
                    q_meas_start=data.qpos[self._qadr].copy())
        if plan.arm_q.shape[1] == self.n:
            # contacts at plan start: guarded stops, and the contact reported with a "blocked" outcome
            a.baseline = contacts.contact_baseline(self.model, data, self.robot)
        self._active = a

    def _tcp_errors(self, data: mujoco.MjData, q_target: np.ndarray) -> tuple[float, float]:
        """(pos, rot) error between the measured TCP and the TCP at arm configuration q_target."""
        m, s = self.model, self._scratch
        s.qpos[:] = data.qpos
        mujoco.mj_kinematics(m, s)
        p_meas = s.site_xpos[self._site].copy()
        R_meas = s.site_xmat[self._site].reshape(3, 3).copy()
        s.qpos[self._qadr] = q_target
        mujoco.mj_kinematics(m, s)
        p_tgt = s.site_xpos[self._site]
        R_tgt = s.site_xmat[self._site].reshape(3, 3)
        cos = (float(np.trace(R_tgt @ R_meas.T)) - 1.0) / 2.0
        return float(np.linalg.norm(p_meas - p_tgt)), float(math.acos(min(1.0, max(-1.0, cos))))

    def _finish(self, data: mujoco.MjData, status: str, contact: dict | None = None) -> None:
        a = self._active
        assert a is not None
        self._active = None
        pos_err = rot_err = None
        plan = a.plan
        if plan.arm_q.shape[1] == self.n and plan.n_ticks > 0:
            pos_err, rot_err = self._tcp_errors(data, plan.arm_q[-1])
        if status == "blocked":
            self._hold_q = data.qpos[self._qadr].copy()    # hold where the arm actually is
            self._hold_v = np.zeros(self.n)
            contact = a.blocked_contact
        a.handle._complete(MotionOutcome(status, a.ticks, float(data.time) - a.t_start, contact,
                                         tcp_err_m=pos_err, tcp_rot_err=rot_err))

    def _advance(self, data: mujoco.MjData) -> None:
        a = self._active
        assert a is not None
        plan = a.plan

        # guarded stop: contacts reflect the physics steps of the previous tick(s)
        if plan.guarded and a.ticks > 0:
            new = contacts.new_unexpected_contacts(self.model, data, self.robot, a.baseline,
                                                   moving_dir_base=plan.tcp_dir_base)
            if new:
                self._hold_q = data.qpos[self._qadr].copy()   # stop pushing: hold where we are
                self._hold_v = np.zeros(self.n)
                self._finish(data, "contact", new[0])
                self._start_next(data)
                if self._active is not None:
                    self._advance(data)
                return

        self._hold_v = np.zeros(self.n)
        if a.idx < plan.n_ticks:
            if plan.arm_q.shape[1] == self.n:
                q_next = plan.arm_q[a.idx].copy()
                if a.idx > 0:
                    q_prev = plan.arm_q[a.idx - 1]
                elif plan.q_start is not None:
                    q_prev = np.asarray(plan.q_start, dtype=float)
                else:
                    q_prev = a.q_meas_start
                self._hold_v = (q_next - q_prev) / self.control_dt
                self._hold_q = q_next
            if plan.gripper_ctrl is not None:
                self._hold_grip = float(plan.gripper_ctrl[a.idx])
            a.idx += 1
            a.ticks += 1
            if plan.kind == "gripper" and self._gripper_settled(a, data):
                a.idx = plan.n_ticks
                a.settle_left = 0
            return
        if a.settle_left > 0:
            a.settle_left -= 1
            a.ticks += 1
            return
        if a.relax_left >= 0:
            # blocked: let the arm yield to the contact (target = measured), then report
            self._hold_q = data.qpos[self._qadr].copy()
            if a.relax_left > 0:
                a.relax_left -= 1
                a.ticks += 1
                return
            self._finish(data, "blocked")
            self._start_next(data)
            if self._active is not None:
                self._advance(data)
            return
        if plan.arm_q.shape[1] == self.n and plan.n_ticks > 0:
            pos_err, rot_err = self._tcp_errors(data, plan.arm_q[-1])
            if pos_err > self.blocked_pos_err_m or rot_err > self.blocked_rot_err_rad:
                moving = float(np.max(np.abs(data.qvel[self._dadr]))) > STALL_JOINT_SPEED
                if moving and a.extra_settle < round(MAX_EXTRA_SETTLE_S / self.control_dt):
                    a.extra_settle += 1        # still converging: settle one more tick
                    a.ticks += 1
                    return
                # blocked: remember what is touched now (vs plan start), then relax
                new = contacts.new_unexpected_contacts(self.model, data, self.robot, a.baseline)
                a.blocked_contact = new[0] if new else None
                a.relax_left = max(0, round(BLOCKED_RELAX_S / self.control_dt) - 1)
                self._hold_q = data.qpos[self._qadr].copy()
                a.ticks += 1
                return
        self._finish(data, "done")
        self._start_next(data)
        if self._active is not None:
            self._advance(data)

    def _gripper_settled(self, a: _Active, data: mujoco.MjData) -> bool:
        """Early end of a gripper plan: ramp finished and finger joints have stopped moving."""
        n_ramp = max(1, round(a.plan.n_ticks * GRIPPER_RAMP_FRACTION))
        if a.idx <= n_ramp + 1 or self._finger_dof.size == 0:
            a.slow_ticks = 0
            return False
        speed = float(np.max(np.abs(data.qvel[self._finger_dof])))
        a.slow_ticks = a.slow_ticks + 1 if speed < GRIPPER_SETTLE_VEL else 0
        return a.slow_ticks >= GRIPPER_SETTLE_TICKS

    def _write_ctrl(self, data: mujoco.MjData) -> None:
        assert self._hold_q is not None
        q_t = self._hold_q
        ctrl = q_t.copy()
        if (self.gravity_compensation or self.velocity_feedforward) and np.any(self._ff_ok):
            if self.gravity_compensation:
                # bias forces not already cancelled by MJCF body gravcomp (qfrc_gravcomp is 0 without it)
                tau = data.qfrc_bias[self._dadr] - data.qfrc_gravcomp[self._dadr]
            else:
                tau = np.zeros(self.n)
            v_t = self._hold_v if self.velocity_feedforward else np.zeros(self.n)
            # choose ctrl so that at (q, qdot) = (q_t, v_t) the joint torque gear*force equals tau:
            # g*ctrl + b0 + b1*gear*q_t + b2*gear*v_t = tau/gear
            num = tau / self._gear - self._b0 - self._b1 * self._gear * q_t - self._b2 * self._gear * v_t
            ff = num / np.where(self._ff_ok, self._gain, 1.0)
            ctrl = np.where(self._ff_ok, ff, ctrl)
        q = data.qpos[self._qadr].copy()
        prev, self._prev_q = self._prev_q, q
        if self.force_limit_margin is not None and prev is not None and np.any(self._flim):
            v = data.qvel[self._dadr]
            f = data.actuator_force[self._act]
            clamped = (f >= self._fhi - 1e-6 * np.abs(self._fhi)) | (f <= self._flo + 1e-6 * np.abs(self._flo))
            speed = np.abs(v)
            chatter = (self._flim & clamped & (self._hold_v == 0.0) & (speed > CHATTER_MIN_SPEED)
                       & (np.abs(q - prev) < CHATTER_MOVE_RATIO * speed * self.control_dt))
            if np.any(chatter):
                # keep the servo force at the MEASURED state inside margin * forcerange (class docstring)
                self.n_chatter_ticks += 1
                bias = self._b0 + self._b1 * self._gear * q + self._b2 * self._gear * v
                g = np.where(chatter, self._gain, 1.0)
                with np.errstate(invalid="ignore"):
                    c1 = (self.force_limit_margin * self._flo - bias) / g
                    c2 = (self.force_limit_margin * self._fhi - bias) / g
                lo, hi = np.minimum(c1, c2), np.maximum(c1, c2)
                ctrl = np.where(chatter, np.clip(ctrl, lo, hi), ctrl)
        data.ctrl[self._act] = np.clip(ctrl, self._clo, self._chi)
        if self._hold_grip is not None:
            data.ctrl[self._gact] = self._hold_grip
