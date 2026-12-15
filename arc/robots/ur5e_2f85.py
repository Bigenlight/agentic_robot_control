"""UR5e arm + Robotiq 2F-85 gripper, composed exactly like OGBench's manipspace (cube-triple etc.).

Assets: `assets/cube_triple/universal_robots_ur5e/` and `assets/cube_triple/robotiq_2f85/` (verbatim copies of the
MuJoCo-Menagerie-derived descriptions shipped in OGBench 1.2.1; see assets/cube_triple/LICENSES.md).

Composition (pure `mujoco.MjSpec`, no dm_control):
    worldbody
      └─ body "ur5e/base_frame"  (static, identity pose = OGBench world frame = ROBOT BASE FRAME)
           └─ UR5e (prefix "ur5e/"; its body "ur5e/base" is rotated 90 deg about z, as in OGBench)
                └─ 2F-85 attached at "ur5e/attachment_site" (prefix "ur5e/robotiq/")
After compile, `apply_ogbench_gains()` must be called (OGBench overrides the arm PD gains post-compilation).

Names (full, compiled): arm joints "ur5e/<joint>", arm actuators "ur5e/shoulder_pan" ... "ur5e/wrist_3",
gripper actuator "ur5e/robotiq/fingers_actuator" (ctrl 0 = open ... 255 = closed),
TCP site "ur5e/robotiq/pinch" (OGBench's effector site, so effector coordinates/bounds match OGBench).

TCP notes (measured, gripper-base frame, z = approach axis): pinch is at z = 0.145 on the closing axis. The pad
centres move along z with the opening (4-bar linkage): z = 0.131 fully open, 0.142 at a 4 cm grasp, 0.144 closed, so
pinch is laterally exactly between the pads and 1-14 mm beyond their centre towards the fingertips, always inside
the pad's length (pad z-span 0.112-0.150 open ... 0.125-0.163 closed).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from arc.robots.base import RobotSpec

ASSET_DIR = Path(__file__).resolve().parents[2] / "assets" / "cube_triple"
UR5E_XML = ASSET_DIR / "universal_robots_ur5e" / "ur5e.xml"
GRIPPER_XML = ASSET_DIR / "robotiq_2f85" / "2f85.xml"

PREFIX = "ur5e/"
GRIPPER_PREFIX = PREFIX + "robotiq/"
BASE_FRAME_BODY = PREFIX + "base_frame"
GRIPPER_BASE_BODY = GRIPPER_PREFIX + "base"
TCP_SITE = GRIPPER_PREFIX + "pinch"

ARM_JOINTS = [PREFIX + n for n in ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                                   "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")]
ARM_ACTUATORS = [PREFIX + n for n in ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")]
GRIPPER_ACTUATOR = GRIPPER_PREFIX + "fingers_actuator"
FINGER_JOINTS = [GRIPPER_PREFIX + "right_driver_joint", GRIPPER_PREFIX + "left_driver_joint"]
GRIPPER_BODIES = [GRIPPER_PREFIX + n for n in (
    "base_mount", "base",
    "right_driver", "right_coupler", "right_spring_link", "right_follower", "right_pad", "right_silicone_pad",
    "left_driver", "left_coupler", "left_spring_link", "left_follower", "left_pad", "left_silicone_pad")]
PAD_GEOMS = {"right": (GRIPPER_PREFIX + "right_pad1", GRIPPER_PREFIX + "right_pad2"),
             "left": (GRIPPER_PREFIX + "left_pad1", GRIPPER_PREFIX + "left_pad2")}
PAD_HALF_THICKNESS = 0.004       # pad_box1/pad_box2 half-size along the closing axis (2f85.xml)

GRIPPER_CTRL_OPEN = 0.0
GRIPPER_CTRL_CLOSED = 255.0
MAX_OPENING_M = 0.085            # measured: 0.0851 m between pad faces at ctrl 0 (see tests/test_scene_cube_triple.py)

# OGBench ManipSpaceEnv.post_compilation(): arm PD gains (kp) overridden after compile.
OGBENCH_KP = np.array([4500.0, 4500.0, 4500.0, 2000.0, 2000.0, 500.0])
OGBENCH_GAINPRM2 = np.array([-450.0, -450.0, -450.0, -200.0, -200.0, -50.0])   # written by OGBench (no-op for fixed gain)
OGBENCH_HOME_QPOS = [-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0]   # TCP at (0.492, 0.134, 0.332)

# Our home: same IK branch as the OGBench home, TCP straight down (yaw 0) at (0.30, 0.00, 0.25) in the base frame,
# i.e. above the near edge of the cube area so the fixed cameras see all cubes. Computed with DLS IK from
# OGBench's home (tests/test_scene_cube_triple.py::test_robot_spec re-checks the TCP pose).
HOME_TCP_POS = (0.30, 0.0, 0.25)
HOME_QPOS = [-2.0338325, -2.1235345, 2.1718014, -1.6190633, -1.5707963, -0.4630362]

# TCP orientation for a straight-down grasp at yaw 0: R = diag(1, -1, -1) (180 deg about x). The 2F-85 fingers close
# along the gripper-base y axis, which is then the base -y axis, i.e. "fingers close along base Y". Same as OGBench's
# `_effector_down_rotation` (wxyz [0, 1, 0, 0]).
TCP_DOWN_QUAT_WXYZ = [0.0, 1.0, 0.0, 0.0]

DESCRIPTION = (
    "Universal Robots UR5e 6-DoF arm (base at the origin of the base frame, reach ~0.85 m) with a Robotiq 2F-85 "
    "two-finger parallel gripper. The TCP is the point midway between the two finger pads. The gripper opens to "
    "about 0.085 m between the pads; each pad is ~0.022 m wide and ~0.038 m long, and the fingertips reach up to "
    "~0.018 m beyond the TCP along the approach direction when the gripper is closed (~0.005 m when open). "
    "With the TCP pointing straight down and yaw = 0 the fingers close along the base Y axis (left-right as seen "
    "from the robot). 'close' squeezes with a gentle force limit, enough to hold small blocks; a held object "
    "keeps the gripper opening at the object's width (a 0.04 m cube gives ~0.04 m)."
)


# ----------------------------------------------------------------------------------------------------------------
# composition
# ----------------------------------------------------------------------------------------------------------------
def load_ur5e_2f85_spec() -> mujoco.MjSpec:
    """UR5e MjSpec with the 2F-85 attached at the flange (names not yet prefixed with "ur5e/")."""
    arm = mujoco.MjSpec.from_file(str(UR5E_XML))
    gripper = mujoco.MjSpec.from_file(str(GRIPPER_XML))
    for light in list(arm.lights):      # OGBench removes the arm's tracking spotlight
        arm.delete(light)
    # dm_control keeps the child's options (2F-85: elliptic cone, impratio 10); MjSpec.attach keeps the parent's and
    # logs an "Attach conflict" warning (+ MUJOCO_LOG.TXT) on mismatch -> copy them to the parent first.
    arm.option.cone = gripper.option.cone
    arm.option.impratio = gripper.option.impratio
    arm.attach(gripper, prefix="robotiq/", site=arm.site("attachment_site"))
    return arm


def attach_ur5e_2f85(root: mujoco.MjSpec, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0)) -> None:
    """Attach the composed robot to `root` under a static body "ur5e/base_frame" (the robot base frame).

    Also sets the physics options that OGBench's dm_control composition inherits from the child models
    (UR5e: implicitfast integrator; 2F-85: elliptic friction cone + impratio 10 for no-slip grasps), because
    MjSpec.attach keeps the parent's options.
    """
    robot = load_ur5e_2f85_spec()
    root.option.integrator = robot.option.integrator     # implicitfast (ur5e.xml)
    root.option.cone = robot.option.cone                 # elliptic (2f85.xml)
    root.option.impratio = robot.option.impratio         # 10 (2f85.xml)
    base_frame = root.worldbody.add_body(name=BASE_FRAME_BODY, pos=list(pos), quat=list(quat))
    root.attach(robot, prefix=PREFIX, frame=base_frame.add_frame())


def apply_ogbench_gains(model: mujoco.MjModel) -> None:
    """OGBench ManipSpaceEnv.post_compilation(): stiffer arm position servos (call once after compile)."""
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_ACTUATORS]
    model.actuator_gainprm[ids, 0] = OGBENCH_KP
    model.actuator_gainprm[ids, 2] = OGBENCH_GAINPRM2
    model.actuator_biasprm[ids, 1] = -OGBENCH_KP


# ----------------------------------------------------------------------------------------------------------------
# RobotSpec
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class UR5e2F85Spec(RobotSpec):
    def gripper_opening(self, model: mujoco.MjModel, data: mujoco.MjData) -> float:
        """Distance [m] between the inner faces of the two finger pads, measured along the closing axis
        (gripper-base y axis) from the pad collision boxes. Needs kinematics (geom_xpos) of `data` to be current
        (true after mj_forward / mj_step). 0.085 fully open, ~0 fully closed on nothing."""
        name2id = mujoco.mj_name2id
        g = mujoco.mjtObj.mjOBJ_GEOM
        centres = {}
        for side, names in PAD_GEOMS.items():
            centres[side] = np.mean([data.geom_xpos[name2id(model, g, n)] for n in names], axis=0)
        gb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, GRIPPER_BASE_BODY)
        axis = data.xmat[gb].reshape(3, 3)[:, 1]
        gap = abs(float(np.dot(centres["right"] - centres["left"], axis))) - 2 * PAD_HALF_THICKNESS
        return max(gap, 0.0)


def ur5e_2f85_spec(home_qpos=None) -> UR5e2F85Spec:
    """RobotSpec for the scene built with attach_ur5e_2f85() (names are the full compiled names)."""
    home = list(HOME_QPOS if home_qpos is None else home_qpos)
    return UR5e2F85Spec(
        name="ur5e_2f85",
        base_body=BASE_FRAME_BODY,
        arm_joints=list(ARM_JOINTS),
        arm_actuators=list(ARM_ACTUATORS),
        gripper_actuator=GRIPPER_ACTUATOR,
        gripper_ctrl_open=GRIPPER_CTRL_OPEN,
        gripper_ctrl_closed=GRIPPER_CTRL_CLOSED,
        tcp_site=TCP_SITE,
        finger_joints=list(FINGER_JOINTS),
        max_opening_m=MAX_OPENING_M,
        home_qpos=home,
        gripper_bodies=list(GRIPPER_BODIES),
        robot_body_prefix=PREFIX,
        tcp_down_quat_wxyz=list(TCP_DOWN_QUAT_WXYZ),
        ik_nullspace_qpos=list(home),
        description=DESCRIPTION,
    )


def driver_qpos_to_opening(q: float) -> float:
    """Reference calibration (free fingers, no object): pad gap [m] vs driver joint angle [rad] (0..0.8),
    cubic fit to measured pad-box distances (max error < 0.5 mm). gripper_opening() measures the geometry
    directly and is preferred; this is for planners that only have qpos."""
    q = float(np.clip(q, 0.0, 0.8))
    return max(0.0, float(np.polyval(_OPENING_POLY, q)))


# opening(q) = 0.022687 q^3 - 0.043509 q^2 - 0.088278 q + 0.085332   (q = right_driver_joint qpos)
_OPENING_POLY = [0.022687, -0.043509, -0.088278, 0.085332]
