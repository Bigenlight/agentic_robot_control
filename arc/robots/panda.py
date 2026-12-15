"""Franka Emika Panda + Franka Hand (mujoco_menagerie model, vendored in assets/tabletop/panda).

Composition: `add_panda(world_spec, prefix)` attaches the arm (body `link0` and everything below it,
plus its actuators / tendon / equality / contact excludes) into a scene MjSpec; `panda_spec(prefix)`
returns the matching RobotSpec. The vendored panda.xml stays byte-identical to menagerie; every change
is applied here, in code, on the loaded spec:

* TCP site `tcp` in the `hand` body at the midpoint of the two fingertip pads (hand +z = approach
  axis, hand +y = finger closing axis). Fingertips extend ~9 mm below the TCP.
* Wrist camera `wrist_cam` on the hand, looking along the approach axis; the fingertips appear at the
  bottom edge of the image. At yaw = 0 image "up" = base +x (away from the robot), image "right" =
  base -y, i.e. the same orientation as the overhead `top` camera of the tabletop scene.
* Gripper actuator (`actuator8`, tendon `split`) re-tuned: menagerie's position servo has kp = 100 N/m
  on the mean finger travel, i.e. only ~1.5 N per finger when squeezing a 6 cm object (objects slip).
  The ctrl semantics are unchanged (0..255, 255 = fully open 0.08 m, 0 = closed) but kp = 500 N/m and
  the closed target lies 1.5 cm "inside" the fingers, so ctrl = 0 squeezes with ~5 N (thin objects) ..
  ~11 N (6 cm objects) per finger; kv = 20 (about critically damped).
* Gravity compensation (`gravcomp = 1`) on every Panda body, like the real Franka controller; without it
  the position servos sag by several mm. (arc.control's feed-forward subtracts qfrc_gravcomp, so the two
  do not double count.)
* Menagerie's world light and `home` keyframe are dropped (the scene owns lighting and resets).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from arc.robots.base import RobotSpec

ASSET_DIR = Path(__file__).resolve().parents[2] / "assets" / "tabletop" / "panda"
PANDA_XML = ASSET_DIR / "panda.xml"

# hand frame: finger bodies sit at z = 0.0584, the main fingertip pad box is centred 0.0445 below that.
TCP_IN_HAND = (0.0, 0.0, 0.0584 + 0.0445)
FINGERTIP_BELOW_TCP_M = 0.0094        # lowest finger vertex is this far beyond the TCP along the approach axis
PAD_GAP_AT_ZERO_M = 0.003             # pad faces are 3 mm apart when both finger joints are at 0
MAX_OPENING_M = 0.08                  # finger_joint1 + finger_joint2 at the open limit (0.04 + 0.04)

# Gripper servo on the tendon length L = (q1 + q2) / 2 in [0, 0.04]:
#   force = kp * (L_target(ctrl) - L) - kv * dL/dt,   L_target = L_CLOSED + ctrl / 255 * (L_OPEN - L_CLOSED)
GRIP_KP = 500.0
GRIP_KV = 20.0
GRIP_L_OPEN = 0.041                   # slightly beyond the 0.04 joint limit so "open" seats firmly
GRIP_L_CLOSED = -0.015                # beyond the closed limit: ctrl = 0 keeps squeezing
GRIP_FORCE_LIMIT = 100.0              # tendon force limit [N] (each finger gets half)

# Top-down TCP orientation at yaw = 0: TCP x = +x_base, TCP y = -y_base, TCP z (approach) = -z_base.
# Fingers close along TCP y, i.e. along the base Y axis at yaw = 0 (contract section 3).
TCP_DOWN_QUAT_WXYZ = [0.0, 1.0, 0.0, 0.0]

# Home: TCP at (0.35, 0.00, 0.30) in the base frame, pointing straight down, yaw = 0, elbow up.
# Computed with a DLS IK from menagerie's home posture (see tests/test_scene_tabletop.py::test_robot_home).
HOME_QPOS = [0.0, -0.5930, 0.0, -2.7162, 0.0, 2.1232, 0.7854]
HOME_TCP_BASE = (0.35, 0.00, 0.30)

ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
ARM_ACTUATORS = [f"actuator{i}" for i in range(1, 8)]
GRIPPER_ACTUATOR = "actuator8"
FINGER_JOINTS = ["finger_joint1", "finger_joint2"]
GRIPPER_BODIES = ["hand", "left_finger", "right_finger"]

WRIST_CAMERA = "wrist_cam"
WRIST_CAM_POS_IN_HAND = (0.072, 0.0, 0.040)
WRIST_CAM_TILT_RAD = 0.30             # camera tilted from the approach axis towards the fingers
WRIST_CAM_FOVY_DEG = 70.0

DESCRIPTION = (
    "Franka Emika Panda: 7-joint arm with a parallel-jaw two-finger gripper (Franka Hand), mounted on "
    "the table top; the robot base frame origin is the centre of the arm's base on the table top. "
    "Reach for top-down grasps is roughly 0.25-0.70 m in front of the base. The tool centre point (TCP) is "
    "the midpoint between the two fingertip pads; the fingertips stick out about 1 cm beyond the TCP "
    "along the approach direction, and the fingers are about 5 cm long below the hand, so objects "
    "taller than ~4.5 cm above the TCP touch the palm. The gripper opens to at most 0.08 m between "
    "the fingers (only objects narrower than ~7 cm across the closing direction can be grasped "
    "safely), fingers are about 2 cm wide, closing squeezes with roughly 5-11 N per finger, enough to "
    "hold any of the small household objects on the table. At yaw = 0 the fingers "
    "close along the base Y axis (left-right); at yaw = +pi/2 they close along the base X axis."
)


@dataclass
class PandaRobotSpec(RobotSpec):
    """RobotSpec with the Panda-specific gripper opening (sum of the two finger slide joints)."""

    def gripper_opening(self, model: mujoco.MjModel, data: mujoco.MjData) -> float:
        adr = self.ids(model)["finger_qpos_adr"]
        return float(np.clip(data.qpos[adr[0]] + data.qpos[adr[1]], 0.0, MAX_OPENING_M))


def panda_spec(prefix: str = "panda/") -> PandaRobotSpec:
    """RobotSpec for a Panda attached with `add_panda(..., prefix=prefix)`."""
    p = prefix
    return PandaRobotSpec(
        name="panda",
        base_body=p + "link0",
        arm_joints=[p + j for j in ARM_JOINTS],
        arm_actuators=[p + a for a in ARM_ACTUATORS],
        gripper_actuator=p + GRIPPER_ACTUATOR,
        gripper_ctrl_open=255.0,
        gripper_ctrl_closed=0.0,
        tcp_site=p + "tcp",
        finger_joints=[p + j for j in FINGER_JOINTS],
        max_opening_m=MAX_OPENING_M,
        home_qpos=list(HOME_QPOS),
        gripper_bodies=[p + b for b in GRIPPER_BODIES],
        robot_body_prefix=p,
        tcp_down_quat_wxyz=list(TCP_DOWN_QUAT_WXYZ),
        ik_nullspace_qpos=list(HOME_QPOS),
        description=DESCRIPTION,
    )


def _wrist_cam_quat() -> np.ndarray:
    """Camera orientation in the hand frame (MuJoCo camera: looks along -z_cam, y_cam = image up).

    Untilted: x_cam = +y_hand, y_cam = +x_hand, -z_cam = +z_hand (looks along the approach axis, the
    fingers, which lie at -x_hand from the camera, appear towards the image bottom). Then rotate about
    x_cam so the view centre tilts towards the fingers.
    """
    R0 = np.array([[0.0, 1.0, 0.0],     # columns: x_cam, y_cam, z_cam expressed in the hand frame
                   [1.0, 0.0, 0.0],
                   [0.0, 0.0, -1.0]])
    t = -WRIST_CAM_TILT_RAD   # negative rotation about x_cam turns the view towards -x_hand (fingers)
    Rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    R = R0 @ Rx
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(9))
    return q


def load_panda_spec() -> mujoco.MjSpec:
    """Load the vendored menagerie panda.xml and apply the modifications listed in the module docstring."""
    spec = mujoco.MjSpec.from_file(str(PANDA_XML))
    # Resolve asset paths to absolute ones so the spec can be attached into a scene living elsewhere.
    meshdir = Path(spec.modelfiledir) / spec.meshdir
    for mesh in spec.meshes:
        if mesh.file and not Path(mesh.file).is_absolute():
            mesh.file = str(meshdir / mesh.file)
    spec.meshdir = ""
    for light in list(spec.lights):
        spec.delete(light)
    for key in list(spec.keys):
        spec.delete(key)

    # Gravity compensation (the real Franka controller compensates gravity; menagerie's position servos
    # alone sag by several mm under gravity).
    for body in spec.bodies:
        if body.name:
            body.gravcomp = 1.0

    hand = spec.body("hand")
    hand.add_site(name="tcp", pos=list(TCP_IN_HAND), size=[0.004, 0.0, 0.0], group=5,
                  rgba=[1.0, 0.2, 0.2, 0.0])
    hand.add_camera(name=WRIST_CAMERA, pos=list(WRIST_CAM_POS_IN_HAND), quat=list(_wrist_cam_quat()),
                    fovy=WRIST_CAM_FOVY_DEG)

    act = spec.actuator(GRIPPER_ACTUATOR)
    span = GRIP_L_OPEN - GRIP_L_CLOSED
    gain = np.zeros(10)
    gain[0] = GRIP_KP * span / 255.0
    bias = np.zeros(10)
    bias[:3] = [GRIP_KP * GRIP_L_CLOSED, -GRIP_KP, -GRIP_KV]
    act.gainprm = gain
    act.biasprm = bias
    act.forcerange = [-GRIP_FORCE_LIMIT, GRIP_FORCE_LIMIT]
    return spec


def add_panda(world: mujoco.MjSpec, prefix: str = "panda/", pos=(0.0, 0.0, 0.0),
              quat=(1.0, 0.0, 0.0, 0.0)) -> PandaRobotSpec:
    """Attach a Panda (base body `link0`) into `world` at pos/quat (world frame). Returns its RobotSpec."""
    child = load_panda_spec()
    frame = world.worldbody.add_frame(pos=list(pos), quat=list(quat))
    frame.attach_body(child.body("link0"), prefix, "")
    return panda_spec(prefix)


def set_home(model: mujoco.MjModel, data: mujoco.MjData, spec: RobotSpec, *, gripper_open: bool = True) -> None:
    """Write home joint angles + matching ctrl targets (no mj_forward)."""
    ids = spec.ids(model)
    for adr, dof, a, q in zip(ids["arm_qpos_adr"], ids["arm_dof_adr"], ids["arm_actuator_ids"], spec.home_qpos):
        data.qpos[adr] = q
        data.qvel[dof] = 0.0
        data.ctrl[a] = q
    q_f = MAX_OPENING_M / 2 if gripper_open else 0.0
    for adr in ids["finger_qpos_adr"]:
        data.qpos[adr] = q_f
    for j in spec.finger_joints:
        data.qvel[model.jnt_dofadr[model.joint(j).id]] = 0.0
    data.ctrl[ids["gripper_actuator_id"]] = spec.gripper_ctrl_open if gripper_open else spec.gripper_ctrl_closed
