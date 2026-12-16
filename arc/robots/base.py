"""Robot description contract (owned by the lead; do not change signatures without updating docs/CONTRACT.md).

A RobotSpec describes one arm + gripper *after* it has been composed into a full scene model.
All names are the FULL names in the compiled mujoco.MjModel (i.e. including any attach prefix).

Frames: every pose the harness exposes is expressed in the ROBOT BASE FRAME = the frame of
`base_body` (+x forward, away from the robot base; +y to the robot's left; +z up; metres; radians).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass
class RobotSpec:
    name: str                       # "panda" | "ur5e_2f85"
    base_body: str                  # body whose frame is the robot base frame
    arm_joints: list[str]           # hinge joints of the arm, base -> wrist order
    arm_actuators: list[str]        # position actuators driving arm_joints (same order); ctrl = joint angle [rad]
    gripper_actuator: str           # single actuator driving the gripper
    gripper_ctrl_open: float        # ctrl value for fully open
    gripper_ctrl_closed: float      # ctrl value for fully closed (max squeeze)
    tcp_site: str                   # site at the midpoint between the finger pads (tool centre point)
    finger_joints: list[str]        # joints whose qpos determine the finger opening
    max_opening_m: float            # distance between finger pads when fully open [m]
    home_qpos: list[float]          # arm joint angles of the home pose (TCP above the table, pointing down)
    gripper_bodies: list[str] = field(default_factory=list)  # bodies of hand+fingers (for contact/tactile checks)
    robot_body_prefix: str = ""     # every robot body name starts with this prefix (used to tell robot vs world contacts)
    # Rotation (wxyz, in base frame) of the TCP site when the gripper points straight down (approach = -z_base)
    # and yaw = 0. Convention: at yaw = 0 the fingers close along the base Y axis.
    tcp_down_quat_wxyz: list[float] = field(default_factory=lambda: [0.0, 1.0, 0.0, 0.0])
    # Optional per-robot IK hints
    ik_nullspace_qpos: list[float] | None = None   # posture bias for redundant arms (defaults to home_qpos)
    description: str = ""           # one paragraph shown to the agent (dims, gripper stroke, payload hints)

    # ---- helpers every robot gets for free (implemented here, generic) -----------------
    def ids(self, model: mujoco.MjModel) -> dict:
        """Resolve names -> integer ids. Raises KeyError with a clear message on typos."""
        def jid(n):
            i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
            if i < 0:
                raise KeyError(f"joint {n!r} not in model")
            return i

        def aid(n):
            i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
            if i < 0:
                raise KeyError(f"actuator {n!r} not in model")
            return i

        def bid(n):
            i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
            if i < 0:
                raise KeyError(f"body {n!r} not in model")
            return i

        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, self.tcp_site)
        if sid < 0:
            raise KeyError(f"site {self.tcp_site!r} not in model")
        arm_j = [jid(n) for n in self.arm_joints]
        return dict(
            arm_joint_ids=arm_j,
            arm_qpos_adr=[int(model.jnt_qposadr[j]) for j in arm_j],
            arm_dof_adr=[int(model.jnt_dofadr[j]) for j in arm_j],
            arm_actuator_ids=[aid(n) for n in self.arm_actuators],
            gripper_actuator_id=aid(self.gripper_actuator),
            finger_qpos_adr=[int(model.jnt_qposadr[jid(n)]) for n in self.finger_joints],
            tcp_site_id=sid,
            base_body_id=bid(self.base_body),
            gripper_body_ids=[bid(n) for n in self.gripper_bodies],
        )

    def base_pose_world(self, model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """(pos[3], rotmat[3,3]) of the base frame in world coordinates."""
        b = self.ids(model)["base_body_id"]
        return data.xpos[b].copy(), data.xmat[b].reshape(3, 3).copy()

    def world_to_base(self, model, data, p_world: np.ndarray) -> np.ndarray:
        bp, bR = self.base_pose_world(model, data)
        return bR.T @ (np.asarray(p_world, float) - bp)

    def base_to_world(self, model, data, p_base: np.ndarray) -> np.ndarray:
        bp, bR = self.base_pose_world(model, data)
        return bR @ np.asarray(p_base, float) + bp

    def tcp_pose_base(self, model, data) -> tuple[np.ndarray, np.ndarray]:
        """(pos[3], rotmat[3,3]) of the TCP site in the base frame (measured, from data after mj_forward/step)."""
        ids = self.ids(model)
        bp, bR = self.base_pose_world(model, data)
        sp = data.site_xpos[ids["tcp_site_id"]]
        sR = data.site_xmat[ids["tcp_site_id"]].reshape(3, 3)
        return bR.T @ (sp - bp), bR.T @ sR

    def gripper_opening(self, model, data) -> float:
        """Distance between finger pads in metres. Robot modules MUST override if the generic
        linear map below is not accurate for their gripper (it assumes opening is proportional
        to the summed finger qpos normalised by its range)."""
        raise NotImplementedError("robot module must implement gripper_opening()")


def quat_wxyz_to_mat(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def mat_to_quat_wxyz(R) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def yaw_quat_wxyz(yaw: float) -> np.ndarray:
    """Rotation about +z by yaw (wxyz)."""
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def quat_mul(a, b) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def topdown_quat(spec: RobotSpec, yaw: float) -> np.ndarray:
    """TCP orientation (wxyz, base frame) for a straight-down grasp rotated by `yaw` about base +z."""
    return quat_mul(yaw_quat_wxyz(yaw), spec.tcp_down_quat_wxyz)


def tilted_quat(spec: RobotSpec, yaw: float, tilt: float) -> np.ndarray:
    """TCP orientation (wxyz, base frame): the top-down pose turned by `tilt` about the fingers' closing axis, then by
    `yaw` about base +z. tilt = 0 is topdown_quat(); at yaw = 0 a positive tilt swings the fingertips towards -x
    (towards the robot). (yaw + pi, -tilt) is the same grasp for a parallel gripper."""
    ry = np.array([np.cos(tilt / 2), 0.0, np.sin(tilt / 2), 0.0])
    return quat_mul(yaw_quat_wxyz(yaw), quat_mul(ry, spec.tcp_down_quat_wxyz))


def yaw_tilt_of_tcp(spec: RobotSpec, R_tcp_base: np.ndarray) -> tuple[float, float]:
    """Inverse of tilted_quat: (yaw in (-pi, pi], tilt in (-pi, pi])."""
    M = R_tcp_base @ quat_wxyz_to_mat(spec.tcp_down_quat_wxyz).T      # = Rz(yaw) Ry(tilt)
    return float(np.arctan2(-M[0, 1], M[1, 1])), float(np.arctan2(-M[2, 0], M[2, 2]))


def yaw_of_tcp(spec: RobotSpec, R_tcp_base: np.ndarray) -> float:
    """Inverse of topdown_quat for (near) top-down orientations: returns yaw in (-pi, pi]."""
    R0 = quat_wxyz_to_mat(spec.tcp_down_quat_wxyz)
    Rz = R_tcp_base @ R0.T  # ~ pure rotation about z for top-down poses
    return float(np.arctan2(Rz[1, 0], Rz[0, 0]))
