"""OGBench cube-triple, restored as a standalone scene (pure `mujoco`, no gym / ogbench / dm_control at runtime).

Source of truth: ogbench 1.2.1 `manipspace/envs/cube_env.py` (CubeEnv, env_type='triple', mode='task') and
`manipspace/envs/manipspace_env.py`. Kept identical:
  * world frame = robot base frame (UR5e mounted at the origin, floor/work surface at z = 0),
  * UR5e + Robotiq 2F-85 composition, physics options, arm PD gains (arc/robots/ur5e_2f85.py),
  * floor/skybox/lights/invisible cube-only walls (assets/cube_triple/floor_wall.xml, verbatim),
  * three 4 cm cubes (assets/cube_triple/cube.xml "cube" class: density 1240, solref 0.004) coloured
    red / blue / orange, and translucent same-colour mocap "ghost" cubes at the goals,
  * the five evaluation tasks' init/goal tables, the random permutation of the cube <-> (init, goal)
    assignment, +-1 cm xy jitter and uniform random yaw of each cube at reset (stacked inits: resampled until the
    tower is statically stable, see reset()),
  * OGBench success: every cube within 0.04 m (3-D Euclidean, orientation ignored) of its own goal (kept as
    JudgeResult.details["ogbench_success"] and as progress = fraction of cubes within 0.04 m),
  * workspace clip of the effector (OGBench `pinch` site = our TCP): [[0.25,-0.35,0.02],[0.6,0.35,0.35]].
Differences (on purpose, for an RGB-driven LLM agent): the arm starts at a fixed home pose (TCP straight down at
(0.30, 0, 0.25)) instead of a random IK pose; ghosts are 4.3 cm, alpha 0.25 (OGBench 4 cm, 0.2) with thin opaque
same-colour edges so they read as "ghost boxes", and live in geom group 0 (see GHOST_GEOMGROUP); cubes are NOT
recoloured when they reach their goal (that would leak the privileged judge); success additionally needs every cube
released (no contact with any robot body) and at rest (|v| < 0.05 m/s, |w| < 0.5 rad/s), else a cube still held in
the gripper 3.5 cm above its ghost would count; softer lights (colours do not
saturate from above); extra agent cameras `top`, `side`, `wrist`; 1280x960 offscreen buffer; znear 1.4 cm.
"""
from __future__ import annotations

import numpy as np
import mujoco

from arc.robots import ur5e_2f85 as ur
from arc.robots.base import RobotSpec, mat_to_quat_wxyz
from arc.scenes.base import CameraInfo, JudgeResult, Task
from arc.scenes.registry import register

FLOOR_WALL_XML = ur.ASSET_DIR / "floor_wall.xml"
CUBE_XML = ur.ASSET_DIR / "cube.xml"

NUM_CUBES = 3
CUBE_HALF = 0.02
SUCCESS_DIST = 0.04
# Our success additionally requires every cube released (no contact with any robot body) and at rest; OGBench's
# criterion (distance only) would count a cube still held in the gripper at its goal.
REST_SPEED = 0.05        # m/s, linear speed of each cube
REST_ANGSPEED = 0.5      # rad/s, angular speed of each cube
COLOR_NAMES = ("red", "blue", "orange")
# OGBench ManipSpaceEnv._colors[red, blue, orange]
CUBE_RGBA = np.array([[0.96, 0.26, 0.33, 1.0],
                      [0.35, 0.55, 0.91, 1.0],
                      [1.00, 0.69, 0.21, 1.0]])
# Ghosts: translucent fill + thin opaque edges in the cube colour (reads unambiguously as a "ghost box" in images),
# slightly larger than a cube (no z-fighting when a cube sits exactly inside). Visual only (no collisions), all in
# geom group GHOST_GEOMGROUP = 0, which nothing else in this scene uses, so a depth pass can hide them (translucent
# geoms still write depth in MuJoCo; probing a real cube inside the ghost tower of task5 would otherwise hit the ghost).
GHOST_ALPHA = 0.25
GHOST_HALF = 0.0215
GHOST_EDGE_RADIUS = 0.0012
GHOST_GEOMGROUP = 0
WORKSPACE_LO = [0.25, -0.35, 0.02]
WORKSPACE_HI = [0.60, 0.35, 0.35]

# OGBench CubeEnv.set_tasks(), env_type == 'triple' (verbatim).
TASKS = {
    "task1_single_pnp": dict(
        init=[[0.35, -0.1, 0.02], [0.35, 0.1, 0.02], [0.50, -0.1, 0.02]],
        goal=[[0.35, -0.1, 0.02], [0.35, 0.1, 0.02], [0.50, 0.1, 0.02]]),
    "task2_triple_pnp": dict(
        init=[[0.35, -0.2, 0.02], [0.35, 0.0, 0.02], [0.35, 0.2, 0.02]],
        goal=[[0.50, 0.0, 0.02], [0.50, 0.2, 0.02], [0.50, -0.2, 0.02]]),
    "task3_pnp_from_stack": dict(
        init=[[0.425, 0.2, 0.02], [0.425, 0.2, 0.06], [0.425, 0.2, 0.10]],
        goal=[[0.35, -0.1, 0.02], [0.50, -0.2, 0.02], [0.50, 0.0, 0.02]]),
    "task4_cycle": dict(
        init=[[0.35, 0.0, 0.02], [0.50, -0.1, 0.02], [0.50, 0.1, 0.02]],
        goal=[[0.50, -0.1, 0.02], [0.50, 0.1, 0.02], [0.35, 0.0, 0.02]]),
    "task5_stack": dict(
        init=[[0.35, -0.1, 0.02], [0.50, -0.2, 0.02], [0.50, 0.0, 0.02]],
        goal=[[0.425, 0.2, 0.02], [0.425, 0.2, 0.06], [0.425, 0.2, 0.10]]),
}

_GHOST_RULE = ("Each translucent (see-through) ghost cube marks where the solid cube of the same colour must end up; "
               "a cube counts as placed when it sits inside its ghost, released (the gripper no longer touches it) "
               "and resting. Ghosts are only markers with no physical presence: the gripper and the cubes pass "
               "through them.")
INSTRUCTIONS = {
    "task1_single_pnp": (
        "Move each coloured cube (red, blue, orange) onto the translucent ghost cube of the same colour. "
        "Two of the cubes already sit inside their ghosts and must stay there; only one cube has to be moved. "
        + _GHOST_RULE),
    "task2_triple_pnp": (
        "Move each coloured cube (red, blue, orange) onto the translucent ghost cube of the same colour. "
        + _GHOST_RULE),
    "task3_pnp_from_stack": (
        "The three coloured cubes (red, blue, orange) start stacked in a tower. Take the tower apart and move "
        "each cube onto the translucent ghost cube of the same colour on the table. " + _GHOST_RULE),
    "task4_cycle": (
        "Move each coloured cube (red, blue, orange) onto the translucent ghost cube of the same colour. Every "
        "ghost currently overlaps a cube of a different colour, so a cube may have to be set down somewhere "
        "else temporarily. " + _GHOST_RULE),
    "task5_stack": (
        "Build the tower shown by the translucent ghost cubes: stack the three coloured cubes (red, blue, orange) "
        "so that each cube ends up inside the ghost cube of the same colour (bottom, middle and top exactly as "
        "the ghosts show). " + _GHOST_RULE),
}
FINISH_HINTS = {
    name: "Every solid cube overlaps the translucent ghost of its own colour (resting on the table"
          + (" or on the cube below it, as the ghosts show)" if name == "task5_stack" else ")")
          + " and the gripper has let go of all cubes."
    for name in TASKS
}

_CAMERAS = [
    CameraInfo("front", "front",
               "Fixed camera in front of the work area, facing the robot (robot base at the far side, the robot's "
               "left (+y) is image right), looking slightly downwards over the cubes."),
    CameraInfo("top", "top",
               "Fixed camera straight above the work area looking down; the robot base is at the top of the image, "
               "+y (robot's left) is image right, +x (away from the robot) is image down."),
    CameraInfo("side", "side",
               "Fixed camera on the robot's right side (-y) looking across the work area towards +y; the robot is on "
               "the left of the image, +x (away from the robot) is image right. Best view for heights/stacking."),
    CameraInfo("wrist", "wrist",
               "Camera on the gripper, behind the fingers, looking along the gripper's approach direction; the two "
               "fingertips are visible at the bottom of the image. With top-down yaw = 0 the image is oriented "
               "like the top camera (+y to the right).", moving=True),
]


def _cam_quat(x_axis, y_axis) -> list[float]:
    """MuJoCo camera quaternion (wxyz) from the camera x (image right) and y (image up) axes in the parent frame."""
    x = np.asarray(x_axis, float)
    x /= np.linalg.norm(x)
    y = np.asarray(y_axis, float)
    y = y - x * (x @ y)
    y /= np.linalg.norm(y)
    return mat_to_quat_wxyz(np.column_stack([x, y, np.cross(x, y)])).tolist()


def _lookat_quat(pos, target, up=(0.0, 0.0, 1.0)) -> list[float]:
    z = np.asarray(pos, float) - np.asarray(target, float)     # MuJoCo cameras look along -z
    x = np.cross(up, z)
    return _cam_quat(x, np.cross(z, x))


def build_spec() -> mujoco.MjSpec:
    root = mujoco.MjSpec.from_file(str(FLOOR_WALL_XML))
    root.modelname = "cube_triple"
    root.option.timestep = 0.002
    # ManipSpaceEnv.build_mjcf_model() arena settings
    root.stat.center = [0.3, 0.0, 0.15]
    root.stat.extent = 0.7
    root.stat.meansize = 0.04
    root.visual.global_.elevation = -20
    root.visual.global_.azimuth = 180
    root.visual.global_.offwidth = 1280
    root.visual.global_.offheight = 960
    root.visual.map.znear = 0.02          # OGBench 0.1 (x extent 0.7 = 7 cm); 1.4 cm so the wrist camera sees close-ups
    root.visual.map.zfar = 10.0
    # Softer light than OGBench (headlight 0.6/0.1, global 0.7, spotlight 0.3) so that the top faces of the cubes
    # receive ~1.0 in total and their colours do not saturate (orange -> yellow) in the overhead views.
    root.visual.headlight.diffuse = [0.3] * 3
    root.visual.headlight.ambient = [0.12] * 3
    root.light("global").diffuse = [0.45] * 3
    root.light("spotlight").diffuse = [0.2] * 3

    ur.attach_ur5e_2f85(root)

    # Cubes + ghosts (CubeEnv.add_objects; the "cube" default class of cube.xml carries the physical parameters).
    cube_default = mujoco.MjSpec.from_file(str(CUBE_XML)).find_default("cube").geom
    for i in range(NUM_CUBES):
        y = -0.1 + 0.1 * i
        body = root.worldbody.add_body(name=f"object_{i}", pos=[0.3, y, CUBE_HALF])
        body.add_freejoint(name=f"object_joint_{i}")
        root.add_material(name=f"cube_{COLOR_NAMES[i]}", rgba=CUBE_RGBA[i].tolist(), specular=0.2, shininess=0.3)
        body.add_geom(name=f"object_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(cube_default.size),
                      density=cube_default.density, solref=list(cube_default.solref),
                      contype=cube_default.contype, conaffinity=cube_default.conaffinity,
                      group=cube_default.group, material=f"cube_{COLOR_NAMES[i]}")
        body.add_site(name=f"com_{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0], group=5,
                      rgba=[0, 1, 0, 1])
        ghost = root.worldbody.add_body(name=f"object_target_{i}", pos=[0.45, y, CUBE_HALF], mocap=True)
        ghost.add_geom(name=f"target_object_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[GHOST_HALF] * 3,
                       contype=0, conaffinity=0, group=GHOST_GEOMGROUP,
                       rgba=[*CUBE_RGBA[i, :3].tolist(), GHOST_ALPHA])
        k = 0
        for axis in range(3):                     # 12 edges of the ghost box
            a1, a2 = [a for a in range(3) if a != axis]
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    pos = [0.0, 0.0, 0.0]
                    pos[a1], pos[a2] = s1 * GHOST_HALF, s2 * GHOST_HALF
                    size = [GHOST_EDGE_RADIUS] * 3
                    size[axis] = GHOST_HALF + GHOST_EDGE_RADIUS
                    ghost.add_geom(name=f"target_object_{i}_edge{k}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos,
                                   size=size, contype=0, conaffinity=0, group=GHOST_GEOMGROUP,
                                   rgba=[*CUBE_RGBA[i, :3].tolist(), 1.0])
                    k += 1

    # Cameras. `front` = OGBench's (states mode, opaque arm).
    wb = root.worldbody
    wb.add_camera(name="front", pos=[1.287, 0.0, 0.509], quat=_cam_quat([0, 1, 0], [-0.342, 0, 0.940]))
    wb.add_camera(name="top", pos=[0.425, 0.0, 1.25], quat=_cam_quat([0, 1, 0], [-1, 0, 0]), fovy=28.0)
    wb.add_camera(name="side", pos=[0.45, -1.0, 0.32], quat=_lookat_quat([0.45, -1.0, 0.32], [0.45, 0.0, 0.10]),
                  fovy=32.0)
    # Wrist: in the 2F-85 base frame (z = approach, y = finger closing axis). Mounted 9 cm off-axis on the -x side
    # (towards the robot at yaw 0), tilted 8 deg towards the fingers -> fingertips at the bottom of the image.
    tilt = np.deg2rad(8.0)
    gripper_base = root.body(ur.GRIPPER_BASE_BODY)
    gripper_base.add_camera(name="wrist", pos=[-0.09, 0.0, 0.03],
                            quat=_cam_quat([0, -1, 0], [-np.cos(tilt), 0, np.sin(tilt)]), fovy=70.0)
    return root


def _inside_square(p_xy, centre_xy, yaw, half) -> bool:
    c, s = np.cos(yaw), np.sin(yaw)
    d = np.asarray(p_xy) - np.asarray(centre_xy)
    local = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
    return bool(np.all(np.abs(local) <= half))


def _stack_is_stable(table_xyz, pos, yaw, margin: float = 0.004) -> bool:
    """For every cube j that supports others (same table xy, higher z in the init table): the centre of mass of
    the cubes above j must lie over j's top face and over the bottom face of the cube directly on j."""
    n = len(table_xyz)
    for j in range(n):
        above = [k for k in range(n) if k != j and np.allclose(table_xyz[k, :2], table_xyz[j, :2])
                 and table_xyz[k, 2] > table_xyz[j, 2] + 1e-6]
        if not above:
            continue
        com = pos[above, :2].mean(axis=0)
        nxt = min(above, key=lambda k: table_xyz[k, 2])
        if not (_inside_square(com, pos[j, :2], yaw[j], CUBE_HALF - margin)
                and _inside_square(com, pos[nxt, :2], yaw[nxt], CUBE_HALF - margin)):
            return False
    return True


class CubeTripleTask(Task):
    def __init__(self, task_name: str):
        if task_name not in TASKS:
            raise KeyError(task_name)
        self.task_name = task_name
        self.name = f"cube_triple/{task_name}"
        self.instruction = INSTRUCTIONS[task_name]
        self.max_finish_hint = FINISH_HINTS[task_name]
        self.init_xyzs = np.array(TASKS[task_name]["init"], float)
        self.goal_xyzs = np.array(TASKS[task_name]["goal"], float)
        self._robot = ur.ur5e_2f85_spec()
        self._ids_model = None
        self._ids: dict = {}

    # ---- Task API ---------------------------------------------------------------------------------------------
    def build_model(self) -> mujoco.MjModel:
        model = build_spec().compile()
        ur.apply_ogbench_gains(model)
        return model

    def robot(self) -> RobotSpec:
        return self._robot

    def cameras(self) -> list[CameraInfo]:
        return list(_CAMERAS)

    def default_cameras(self) -> list[str]:
        return ["front", "top", "wrist"]

    def workspace_bounds(self) -> tuple[list[float], list[float]]:
        return list(WORKSPACE_LO), list(WORKSPACE_HI)

    def table_height(self) -> float:
        return 0.0

    def settle_steps(self) -> int:
        return 300

    def depth_hidden_geomgroups(self) -> list[int]:
        """Geom groups that are visual-only markers (the translucent goal ghosts). Not part of the Task contract:
        a server may hide these groups in the depth pass used by `probe`, so probing a real cube that stands inside
        a ghost returns the cube surface instead of the ghost's (MuJoCo writes depth for translucent geoms)."""
        return [GHOST_GEOMGROUP]

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> None:
        ids = self._get_ids(model)
        mujoco.mj_resetData(model, data)
        home = np.asarray(self._robot.home_qpos, float)
        data.qpos[ids["arm_qpos_adr"]] = home
        data.ctrl[ids["arm_actuator_ids"]] = home
        data.ctrl[ids["gripper_actuator_id"]] = self._robot.gripper_ctrl_open

        # CubeEnv.initialize_episode (task mode): permute cube <-> (init, goal) jointly, jitter xy +-1 cm, random yaw.
        perm = rng.permutation(NUM_CUBES)
        init, goal = self.init_xyzs[perm], self.goal_xyzs[perm]
        for _ in range(1000):
            pos = init.copy()
            yaw = np.zeros(NUM_CUBES)
            for i in range(NUM_CUBES):
                pos[i, :2] += rng.uniform(-0.01, 0.01, size=2)
                yaw[i] = rng.uniform(0.0, 2 * np.pi)
            # Deviation: OGBench jitters stacked cubes independently, which topples the task3 tower in ~3% of resets
            # (6/200 seeds in ogbench 1.2.1). Resample until every sub-tower is statically stable (4 mm margin).
            if _stack_is_stable(init, pos, yaw):
                break
        for i in range(NUM_CUBES):
            a = ids["cube_qpos_adr"][i]
            data.qpos[a:a + 3] = pos[i]
            data.qpos[a + 3:a + 7] = [np.cos(yaw[i] / 2), 0.0, 0.0, np.sin(yaw[i] / 2)]
            data.mocap_pos[ids["ghost_mocap_ids"][i]] = goal[i]
            data.mocap_quat[ids["ghost_mocap_ids"][i]] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> JudgeResult:
        """success = every cube within SUCCESS_DIST of its own goal (OGBench) AND no cube touches any robot body
        (released) AND every cube is at rest (|v| < REST_SPEED, |w| < REST_ANGSPEED). The speeds are absolute, so
        a cube resting on a cube that is itself still counts as at rest. progress = fraction of cubes within
        SUCCESS_DIST of their goals (raw OGBench criterion, also in details["ogbench_success"])."""
        ids = self._get_ids(model)
        touch_robot, touch_gripper = self._cubes_touching_robot(model, data, ids)
        cubes, at_goal, placed, resting = {}, [], [], []
        for i, color in enumerate(COLOR_NAMES):
            a = ids["cube_qpos_adr"][i]
            dof = ids["cube_dof_adr"][i]
            pos = data.qpos[a:a + 3]
            goal = data.mocap_pos[ids["ghost_mocap_ids"][i]]
            dist = float(np.linalg.norm(pos - goal))
            speed = float(np.linalg.norm(data.qvel[dof:dof + 3]))
            angspeed = float(np.linalg.norm(data.qvel[dof + 3:dof + 6]))
            ok = dist <= SUCCESS_DIST
            rest = speed < REST_SPEED and angspeed < REST_ANGSPEED
            released = i not in touch_robot
            at_goal.append(ok)
            resting.append(rest)
            placed.append(ok and rest and released)
            cubes[color] = {"pos": [round(float(v), 4) for v in pos], "goal": [round(float(v), 4) for v in goal],
                            "dist": round(dist, 4), "at_goal": bool(ok), "speed": round(speed, 4),
                            "angspeed": round(angspeed, 3), "at_rest": bool(rest),
                            "touching_robot": not released, "placed": bool(placed[-1])}
        details = {"cubes": cubes, "success_dist_m": SUCCESS_DIST, "n_at_goal": int(sum(at_goal)),
                   "n_placed": int(sum(placed)), "ogbench_success": bool(all(at_goal)),
                   "all_at_rest": bool(all(resting)),
                   "gripper_contact": [COLOR_NAMES[i] for i in touch_gripper],
                   "robot_contact": [COLOR_NAMES[i] for i in touch_robot],
                   "any_cube_in_gripper_contact": bool(touch_gripper),
                   "rest_speed_mps": REST_SPEED, "rest_angspeed_rads": REST_ANGSPEED}
        return JudgeResult(success=bool(all(placed)), progress=float(np.mean(at_goal)), details=details)

    # ---- helpers --------------------------------------------------------------------------------------------
    def _get_ids(self, model: mujoco.MjModel) -> dict:
        if self._ids_model is not model:
            ids = self._robot.ids(model)
            joints = [model.joint(f"object_joint_{i}").id for i in range(NUM_CUBES)]
            ids["cube_qpos_adr"] = [int(model.jnt_qposadr[j]) for j in joints]
            ids["cube_dof_adr"] = [int(model.jnt_dofadr[j]) for j in joints]
            ids["cube_body_ids"] = [model.body(f"object_{i}").id for i in range(NUM_CUBES)]
            ids["ghost_mocap_ids"] = [int(model.body_mocapid[model.body(f"object_target_{i}").id])
                                      for i in range(NUM_CUBES)]
            ids["gripper_body_set"] = set(ids["gripper_body_ids"])
            prefix = self._robot.robot_body_prefix
            ids["robot_body_set"] = {b for b in range(model.nbody) if model.body(b).name.startswith(prefix)}
            self._ids, self._ids_model = ids, model
        return self._ids

    @staticmethod
    def _cubes_touching_robot(model, data, ids) -> tuple[list[int], list[int]]:
        """(cubes touching any robot body, cubes touching a gripper body), sorted cube indices."""
        robot, grip = set(), set()
        cube_of_body = {b: i for i, b in enumerate(ids["cube_body_ids"])}
        robot_bodies, grip_bodies = ids["robot_body_set"], ids["gripper_body_set"]
        for c in data.contact[:data.ncon]:
            b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
            for cb, other in ((b1, b2), (b2, b1)):
                if cb in cube_of_body and other in robot_bodies:
                    robot.add(cube_of_body[cb])
                    if other in grip_bodies:
                        grip.add(cube_of_body[cb])
        return sorted(robot), sorted(grip)


for _name in TASKS:
    register(f"cube_triple/{_name}", lambda _n=_name: CubeTripleTask(_n))
