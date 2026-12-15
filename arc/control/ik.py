"""Damped-least-squares inverse kinematics for the TCP site (position + orientation).

The solver works on a PRIVATE scratch ``mujoco.MjData`` so it never touches the live simulation state.
Only the arm joints (``RobotSpec.arm_joints``) are varied; every other joint keeps the value last copied
in with :meth:`IKSolver.sync` (defaults to ``model.qpos0``), so the base pose (which may be offset or
rotated in the world) is taken from the actual scene.

Targets are expressed in the ROBOT BASE FRAME (``RobotSpec.base_body``), orientation as a unit quaternion
(w, x, y, z). Algorithm per iteration (Astranomy-style local DLS, see docs/research/dexharness.md 3c):

    e   = [p_target - p_tcp ; rotvec(R_target R_tcp^T)]          (world frame, 6-vector)
    dq  = J^T (J J^T + lambda^2 I)^-1 e                          (damped least squares)
    dq += N k_null g(q)                                          (posture bias, redundant arms only)
    joints already at a limit and pushed further out are frozen (their Jacobian column is zeroed)
    dq  is scaled so that max |dq_i| <= max_step                 (per-iteration increment cap)
    q   = clip(q + dq, joint limits)

N is the exact nullspace projector of J (from its SVD) and g(q) the secondary objective: a weighted pull
towards the posture q_posture (``RobotSpec.ik_nullspace_qpos``, default home) plus a push away from joint
limits inside ``limit_margin`` (for the joints with a non-zero posture weight). The LAST arm joint (flange
rotation, fixed by the requested yaw of a top-down grasp) has weight 0 by default: otherwise the pull would
trade wrist rotation for an elbow/shoulder self-motion that turns the hand (the Panda drift joint1 ~ 2,
joint3 ~ -1.6 seen in review).

Posture refinement: once the task tolerance is met, a redundant arm keeps iterating PURELY in the
nullspace (+ the task correction J^+ e) to move towards the posture, accepting a step only while the
task stays within tolerance. The total joint motion spent on this per solve is capped by
``posture_budget`` [rad, max-abs norm], so per-tick path tracking can drift back to the posture slowly
(e.g. 0.5 rad/s) while one-shot solves converge fully. Without it the min-norm DLS solution is not cyclic:
the redundant joints drift a little on every pick/place cycle and later in-bounds targets get rejected.

If the warm start does not converge the solver restarts from the home posture (and a few deterministic
perturbations of it) and returns the best result.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from arc.robots.base import RobotSpec, quat_wxyz_to_mat


@dataclass
class IKResult:
    q: np.ndarray        # (n_arm,) arm joint angles [rad] (best found, even when ok is False)
    ok: bool             # True if pos_err <= pos_tol and rot_err <= rot_tol
    pos_err: float       # |p_target - p_tcp| [m]
    rot_err: float       # rotation angle between target and achieved TCP orientation [rad]
    iters: int           # total iterations used (summed over restarts)


def rotation_error_vec(R_target: np.ndarray, R_current: np.ndarray) -> np.ndarray:
    """Axis * angle (3,) of the rotation R_target @ R_current.T (expressed in the frame of both matrices).

    The angle is in [0, pi]; it is the angular velocity that rotates R_current onto R_target in unit time.
    """
    R_err = R_target @ R_current.T
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R_err.reshape(9))
    if quat[0] < 0.0:
        quat = -quat
    vel = np.zeros(3)
    mujoco.mju_quat2Vel(vel, quat, 1.0)
    return vel


class IKSolver:
    """DLS IK on ``robot.tcp_site`` over ``robot.arm_joints`` using a private scratch MjData.

    Not thread-safe (one scratch MjData per solver); create one solver per thread if needed.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        robot: RobotSpec,
        *,
        damping: float = 1e-2,
        max_step: float = 0.2,
        nullspace_gain: float = 0.05,
        posture_gain: float = 0.5,
        posture_budget: float = 1.0,
        posture_iters: int = 30,
        posture_weights: np.ndarray | list[float] | None = None,
        limit_margin: float = 0.25,
        limit_gain: float = 2.0,
    ) -> None:
        """
        Args:
            model: compiled scene model (the same one the simulation uses).
            robot: robot description with full (prefixed) names valid in ``model``.
            damping: DLS damping lambda (in the units of the 6-D error, m and rad).
            max_step: cap on the largest joint increment per iteration [rad].
            nullspace_gain: gain of the posture bias (nullspace-projected) while converging on the task.
            posture_gain: gain of the nullspace steps of the posture refinement after convergence.
            posture_budget: default cap [rad, max-abs] on the joint motion spent on posture refinement
                per solve (``solve(..., posture_budget=...)`` overrides it; 0 disables the refinement).
            posture_iters: max refinement iterations per solve.
            posture_weights: (n_arm,) weights of the posture pull; default 1 for every joint except the
                last (0) on redundant arms.
            limit_margin: joints closer than this to a limit [rad] are pushed away (nullspace only; only
                joints with a non-zero posture weight).
            limit_gain: strength of that push relative to the posture pull.
        """
        self.model = model
        self.robot = robot
        self._data = mujoco.MjData(model)
        ids = robot.ids(model)
        self._qadr = np.asarray(ids["arm_qpos_adr"], dtype=int)
        self._dadr = np.asarray(ids["arm_dof_adr"], dtype=int)
        self._site = int(ids["tcp_site_id"])
        self._base = int(ids["base_body_id"])
        self.n = len(self._qadr)

        lo = np.full(self.n, -np.inf)
        hi = np.full(self.n, np.inf)
        for k, j in enumerate(ids["arm_joint_ids"]):
            if model.jnt_limited[j]:
                lo[k], hi[k] = model.jnt_range[j]
        self.lower = lo
        self.upper = hi

        self.home = np.asarray(robot.home_qpos, dtype=float)
        if self.home.shape != (self.n,):
            raise ValueError(f"home_qpos has {self.home.size} entries, robot has {self.n} arm joints")
        posture = robot.ik_nullspace_qpos if robot.ik_nullspace_qpos is not None else robot.home_qpos
        self.posture = np.asarray(posture, dtype=float)

        self.damping = float(damping)
        self.max_step = float(max_step)
        self.nullspace_gain = float(nullspace_gain)
        self.posture_gain = float(posture_gain)
        self.posture_budget = float(posture_budget)
        self.posture_iters = int(posture_iters)
        if posture_weights is None:
            w = np.ones(self.n)
            if self.n > 6:
                w[-1] = 0.0
        else:
            w = np.asarray(posture_weights, dtype=float).reshape(self.n)
        self.posture_weights = w
        self.limit_margin = float(limit_margin)
        self.limit_gain = float(limit_gain)

        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    # ------------------------------------------------------------------ helpers
    def sync(self, data: mujoco.MjData) -> None:
        """Copy the full qpos (and mocap poses) of ``data`` into the scratch data.

        Call this when the base could have moved or to make non-arm joints match the live scene.
        """
        self._data.qpos[:] = data.qpos
        if self.model.nmocap:
            self._data.mocap_pos[:] = data.mocap_pos
            self._data.mocap_quat[:] = data.mocap_quat

    def clip(self, q: np.ndarray) -> np.ndarray:
        """Clip arm joint angles to the joint limits."""
        return np.clip(np.asarray(q, dtype=float), self.lower, self.upper)

    def _fk(self, q: np.ndarray) -> None:
        d = self._data
        d.qpos[self._qadr] = q
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)

    def base_pose_world(self) -> tuple[np.ndarray, np.ndarray]:
        """(pos, R) of the base body in the scratch data (valid after the last FK call)."""
        d = self._data
        return d.xpos[self._base].copy(), d.xmat[self._base].reshape(3, 3).copy()

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward kinematics: TCP (pos[3], R[3,3]) in the base frame for arm angles ``q``."""
        self._fk(np.asarray(q, dtype=float))
        bp, bR = self.base_pose_world()
        d = self._data
        sp = d.site_xpos[self._site]
        sR = d.site_xmat[self._site].reshape(3, 3)
        return bR.T @ (sp - bp), bR.T @ sR

    # ------------------------------------------------------------------ solve
    def solve(
        self,
        q_init: np.ndarray,
        target_pos_base: np.ndarray,
        target_quat_base_wxyz: np.ndarray,
        *,
        pos_tol: float = 1e-3,
        rot_tol: float = 1e-2,
        max_iters: int = 200,
        restarts: int = 2,
        data_ref: mujoco.MjData | None = None,
        posture_budget: float | None = None,
    ) -> IKResult:
        """Solve for arm angles that put the TCP at the given base-frame pose.

        Args:
            q_init: (n_arm,) warm start (usually the current arm configuration).
            target_pos_base: (3,) TCP position in the robot base frame [m].
            target_quat_base_wxyz: (4,) TCP orientation in the base frame (w, x, y, z).
            pos_tol, rot_tol: convergence tolerances [m], [rad].
            max_iters: iteration budget PER attempt.
            restarts: extra attempts if the warm start fails: first from the home posture, then from
                deterministic perturbations of it. 0 = warm start only (use for path tracking).
            data_ref: if given, ``sync(data_ref)`` first (copies the live qpos into the scratch data).
            posture_budget: cap [rad, max-abs] on the nullspace posture refinement after convergence
                (redundant arms only); None = the solver default, 0 = off. Use a small value per control
                tick for path tracking (slow drift back to the posture), the default for one-shot solves.

        Returns:
            IKResult; ``ok`` tells whether both tolerances were met. On failure ``q`` is the best attempt.
        """
        if data_ref is not None:
            self.sync(data_ref)
        p_t = np.asarray(target_pos_base, dtype=float).reshape(3)
        quat = np.asarray(target_quat_base_wxyz, dtype=float).reshape(4)
        quat = quat / np.linalg.norm(quat)
        R_t = quat_wxyz_to_mat(quat)

        # base pose does not depend on the arm joints (fixed-base arm): evaluate once
        self._fk(self.clip(q_init))
        bp, bR = self.base_pose_world()
        p_w = bR @ p_t + bp
        R_w = bR @ R_t

        seeds = [self.clip(q_init)]
        if restarts > 0:
            seeds.append(self.clip(self.home))
            rng = np.random.default_rng(12345)
            for _ in range(restarts - 1):
                seeds.append(self.clip(self.home + rng.uniform(-0.5, 0.5, self.n)))

        budget = self.posture_budget if posture_budget is None else float(posture_budget)
        best: IKResult | None = None
        total_iters = 0
        for seed in seeds:
            res = self._solve_from(seed, p_w, R_w, pos_tol, rot_tol, max_iters, budget)
            total_iters += res.iters
            if best is None or _cost(res) < _cost(best):
                best = res
            if res.ok:
                break
        assert best is not None
        best.iters = total_iters
        return best

    def _solve_from(
        self,
        q0: np.ndarray,
        p_w: np.ndarray,
        R_w: np.ndarray,
        pos_tol: float,
        rot_tol: float,
        max_iters: int,
        posture_budget: float = 0.0,
    ) -> IKResult:
        m, d = self.model, self._data
        n = self.n
        q = q0.copy()
        lam2 = self.damping**2
        eye6 = np.eye(6)
        eye_n = np.eye(n)
        redundant = n > 6
        perr = rerr = np.inf
        best_q, best_cost, best_errs = q.copy(), np.inf, (np.inf, np.inf)
        it = 0
        for it in range(1, max_iters + 1):
            self._fk(q)
            e_p = p_w - d.site_xpos[self._site]
            e_r = rotation_error_vec(R_w, d.site_xmat[self._site].reshape(3, 3))
            perr = float(np.linalg.norm(e_p))
            rerr = float(np.linalg.norm(e_r))
            cost = perr / pos_tol + rerr / rot_tol
            if cost < best_cost:
                best_q, best_cost, best_errs = q.copy(), cost, (perr, rerr)
            if perr <= pos_tol and rerr <= rot_tol:
                if redundant and posture_budget > 0.0 and self.posture_iters > 0:
                    q, perr, rerr, n_ref = self._refine_posture(q, p_w, R_w, pos_tol, rot_tol, posture_budget)
                    it += n_ref
                return IKResult(q=q.copy(), ok=True, pos_err=perr, rot_err=rerr, iters=it)

            mujoco.mj_jacSite(m, d, self._jacp, self._jacr, self._site)
            J = np.vstack((self._jacp[:, self._dadr], self._jacr[:, self._dadr]))
            e = np.concatenate((e_p, e_r))

            dq = self._dls_step(J, e, q, lam2, eye6, eye_n, redundant)
            # active-set joint limits: freeze joints that sit on a limit and are pushed outward
            push_out = ((q <= self.lower + 1e-9) & (dq < 0)) | ((q >= self.upper - 1e-9) & (dq > 0))
            if np.any(push_out):
                Jf = J.copy()
                Jf[:, push_out] = 0.0
                dq = self._dls_step(Jf, e, q, lam2, eye6, eye_n, redundant)
                dq[push_out] = 0.0

            step = float(np.max(np.abs(dq)))
            if step > self.max_step:
                dq *= self.max_step / step
            q = np.clip(q + dq, self.lower, self.upper)
            if step < 1e-10:
                break

        return IKResult(q=best_q, ok=False, pos_err=best_errs[0], rot_err=best_errs[1], iters=it)

    def _dls_step(
        self,
        J: np.ndarray,
        e: np.ndarray,
        q: np.ndarray,
        lam2: float,
        eye6: np.ndarray,
        eye_n: np.ndarray,
        redundant: bool,
    ) -> np.ndarray:
        A = J @ J.T + lam2 * eye6
        J_pinv = J.T @ np.linalg.inv(A)  # (n, 6) damped pseudo-inverse
        dq = J_pinv @ e
        if redundant and self.nullspace_gain > 0.0:
            dq += _null_projector(J) @ (self.nullspace_gain * self._secondary(q))
        return dq

    # ------------------------------------------------------------------ posture (nullspace)
    def _secondary(self, q: np.ndarray) -> np.ndarray:
        """Gradient of the secondary objective: weighted pull to the posture + push away from close limits."""
        g = self.posture_weights * (self.posture - q)
        if self.limit_margin > 0.0 and self.limit_gain > 0.0:
            lo_gap = q - self.lower           # +inf for unlimited joints
            hi_gap = self.upper - q
            push = np.where(lo_gap < self.limit_margin, self.limit_margin - lo_gap, 0.0)
            push -= np.where(hi_gap < self.limit_margin, self.limit_margin - hi_gap, 0.0)
            g = g + self.limit_gain * np.where(self.posture_weights > 0.0, push, 0.0)
        return g

    def _refine_posture(
        self,
        q: np.ndarray,
        p_w: np.ndarray,
        R_w: np.ndarray,
        pos_tol: float,
        rot_tol: float,
        budget: float,
    ) -> tuple[np.ndarray, float, float, int]:
        """Nullspace steps towards the posture after convergence; every accepted step keeps the task error
        within tolerance and the summed max-abs step stays <= budget. Returns (q, pos_err, rot_err, iters)."""
        m, d = self.model, self._data
        lam2 = self.damping**2
        self._fk(q)
        e_p = p_w - d.site_xpos[self._site]
        e_r = rotation_error_vec(R_w, d.site_xmat[self._site].reshape(3, 3))
        perr, rerr = float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r))
        it = 0
        for it in range(1, self.posture_iters + 1):
            if budget <= 1e-7:
                break
            mujoco.mj_jacSite(m, d, self._jacp, self._jacr, self._site)
            J = np.vstack((self._jacp[:, self._dadr], self._jacr[:, self._dadr]))
            dn = _null_projector(J) @ (self.posture_gain * self._secondary(q))
            step = float(np.max(np.abs(dn)))
            if step < 1e-6:
                break
            cap = min(budget, self.max_step)
            if step > cap:
                dn *= cap / step
                step = cap
            e = np.concatenate((e_p, e_r))
            dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), e) + dn
            q_new = np.clip(q + dq, self.lower, self.upper)
            self._fk(q_new)
            e_p2 = p_w - d.site_xpos[self._site]
            e_r2 = rotation_error_vec(R_w, d.site_xmat[self._site].reshape(3, 3))
            p2, r2 = float(np.linalg.norm(e_p2)), float(np.linalg.norm(e_r2))
            if p2 > pos_tol or r2 > rot_tol:
                if step <= 1e-4:
                    break
                budget = step * 0.25        # retry once with a smaller step from the last accepted q
                self._fk(q)
                continue
            q, e_p, e_r, perr, rerr = q_new, e_p2, e_r2, p2, r2
            budget -= step
        self._fk(q)
        return q, perr, rerr, it


def _null_projector(J: np.ndarray) -> np.ndarray:
    """Orthogonal projector onto the nullspace of J (rank from the SVD; near-singular directions count as
    null). Zero matrix when J has full column rank."""
    n = J.shape[1]
    _, S, Vt = np.linalg.svd(J, full_matrices=True)
    tol = max(1e-3 * (float(S[0]) if S.size else 0.0), 1e-9)
    rank = int(np.sum(S > tol))
    if rank >= n:
        return np.zeros((n, n))
    V0 = Vt[rank:].T
    return V0 @ V0.T


def _cost(r: IKResult) -> float:
    # rank attempts: successes first, then by a combined (1 mm ~ 0.01 rad) error
    return (0.0 if r.ok else 1e6) + r.pos_err / 1e-3 + r.rot_err / 1e-2
