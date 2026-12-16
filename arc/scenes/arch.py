"""Arch building: two square bars as pillars, a longer bar across their tops (UR5e + Robotiq 2F-85, cube_triple's table).

  arch/task1_standing  the two pillars already stand (too far apart to be spanned); the beam lies on the table
  arch/task2_lying     all three bars lie flat: the pillars must be stood up first

There is no goal marker: the arch may be built anywhere and in any direction, so the agent plans the spacing itself.
Standing a lying bar up needs a tilted hand (a bar gripped top-down at one end stays level when lifted: the pads hold
it too firmly to swing), hence `allow_tilt`: move_to takes `tilt` in this family only.

Judge (privileged): both pillars upright on the table, a free gap of at least MIN_GAP between them, the beam level and
resting on both pillars and on nothing else, everything released and at rest.
"""
from __future__ import annotations

import mujoco
import numpy as np

from arc.robots import ur5e_2f85 as ur
from arc.robots.base import RobotSpec
from arc.scenes import cube_triple as ct
from arc.scenes.base import CameraInfo, JudgeResult, Task
from arc.scenes.registry import register

BARS = ("red", "blue", "orange")          # red, blue = pillars, orange = beam
BAR_HALF = 0.02                           # square 4 x 4 cm section (the gripper opens to 8.5 cm)
PILLAR_LEN, BEAM_LEN = 0.12, 0.18
LENGTHS = (PILLAR_LEN, PILLAR_LEN, BEAM_LEN)
DENSITY = 700.0                           # wood: pillar 134 g, beam 202 g
MAX_TILT_DEG = 10.0                       # pillars from vertical / beam from horizontal
MIN_GAP = 0.035                           # free distance between the pillars (the task says: about a bar's width, 4 cm)
REST_SPEED, REST_ANGSPEED = ct.REST_SPEED, ct.REST_ANGSPEED

# Reset: bar centres in this rectangle, all bars at least CLEARANCE apart (an open finger reaches 5.6 cm past a bar).
INIT_X, INIT_Y = (0.34, 0.50), (-0.27, 0.27)
END_X, END_Y = (0.27, 0.60), (-0.34, 0.34)    # no bar end outside
CLEARANCE = 0.06
MIN_PILLAR_DIST = 0.22                    # task1: centre distance of the standing pillars (> BEAM_LEN: cannot be spanned)

_ARCH_RULE = (
    "The red and the blue bar are the two pillars: they must stand upright on their small ends on the table, side by side, "
    "with a clear opening between them at least as wide as a bar is thick. The longer orange bar is the beam: it must "
    "lie level across the tops of both pillars, resting on both and touching nothing else. You may build the arch "
    "anywhere within reach and in any direction. It counts when the gripper has let go of all bars and nothing moves.")
INSTRUCTIONS = {
    "task1_standing": ("Build an arch (a small gateway) from three rectangular bars. The red and the blue bar already "
                       "stand upright but too far apart for the orange bar, which lies on the table. " + _ARCH_RULE),
    "task2_lying": ("Build an arch (a small gateway) from three rectangular bars that all lie flat on the table. "
                    + _ARCH_RULE),
}
FINISH_HINT = ("The red and blue bars stand upright with a see-through opening between them, the orange bar lies level on "
               "top of both, and the gripper is away from all of them.")


def build_spec() -> mujoco.MjSpec:
    """cube_triple's table, lights, robot and cameras, with the cubes and ghosts replaced by the three bars."""
    root = ct.build_spec()
    root.modelname = "arch"
    for i in range(ct.NUM_CUBES):
        root.delete(root.body(f"object_{i}"))
        root.delete(root.body(f"object_target_{i}"))
    like = mujoco.MjSpec.from_file(str(ct.CUBE_XML)).find_default("cube").geom
    for i, (color, length) in enumerate(zip(BARS, LENGTHS)):
        body = root.worldbody.add_body(name=f"bar_{color}", pos=[0.4, -0.15 + 0.15 * i, BAR_HALF])
        body.add_freejoint(name=f"bar_joint_{color}")
        # long axis = local x
        body.add_geom(name=f"bar_{color}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[length / 2, BAR_HALF, BAR_HALF],
                      density=DENSITY, solref=list(like.solref), contype=like.contype, conaffinity=like.conaffinity,
                      group=like.group, material=f"cube_{color}")
    return root


def _bar_quat(yaw: float, standing: bool) -> np.ndarray:
    q = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    if not standing:
        return q
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, q, np.array([np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0]))      # local x -> vertical
    return out


class ArchTask(Task):
    allow_tilt = True

    def __init__(self, task_name: str):
        if task_name not in INSTRUCTIONS:
            raise KeyError(task_name)
        self.task_name = task_name
        self.name = f"arch/{task_name}"
        self.instruction = INSTRUCTIONS[task_name]
        self.max_finish_hint = FINISH_HINT
        self.pillars_standing = task_name == "task1_standing"
        self._robot = ur.ur5e_2f85_spec()
        self._ids_model = None
        self._ids: dict = {}

    def build_model(self) -> mujoco.MjModel:
        model = build_spec().compile()
        ur.apply_ogbench_gains(model)
        return model

    def robot(self) -> RobotSpec:
        return self._robot

    def cameras(self) -> list[CameraInfo]:
        return [CameraInfo(c.name, c.label, c.description.replace("over the cubes", "over the table"), c.moving)
                for c in ct._CAMERAS]

    def default_cameras(self) -> list[str]:
        return ["front", "top", "wrist"]

    def workspace_bounds(self) -> tuple[list[float], list[float]]:
        return list(ct.WORKSPACE_LO), list(ct.WORKSPACE_HI)

    def table_height(self) -> float:
        return 0.0

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> None:
        ids = self._get_ids(model)
        mujoco.mj_resetData(model, data)
        home = np.asarray(self._robot.home_qpos, float)
        data.qpos[ids["arm_qpos_adr"]] = home
        data.ctrl[ids["arm_actuator_ids"]] = home
        data.ctrl[ids["gripper_actuator_id"]] = self._robot.gripper_ctrl_open
        for _ in range(5000):
            if self._place_bars(model, data, ids, rng):
                break
        else:
            raise RuntimeError("no valid bar placement found")
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

    def _place_bars(self, model, data, ids, rng) -> bool:
        """Draw one random placement into data.qpos; True if it is valid (inside the area, bars well apart)."""
        ok = True
        centres = []
        for i, length in enumerate(LENGTHS):
            standing = self.pillars_standing and i < 2
            xy = np.array([rng.uniform(*INIT_X), rng.uniform(*INIT_Y)])
            yaw = rng.uniform(0.0, 2 * np.pi)
            half = 0.0 if standing else length / 2
            ends = xy + half * np.outer([-1, 1], [np.cos(yaw), np.sin(yaw)])
            ok &= bool(np.all(ends >= [END_X[0], END_Y[0]]) and np.all(ends <= [END_X[1], END_Y[1]]))
            a = ids["bar_qpos_adr"][i]
            data.qpos[a:a + 3] = [*xy, length / 2 if standing else BAR_HALF]
            data.qpos[a + 3:a + 7] = _bar_quat(yaw, standing)
            centres.append(xy)
        if self.pillars_standing and np.linalg.norm(centres[0] - centres[1]) < MIN_PILLAR_DIST:
            return False
        if not ok:
            return False
        mujoco.mj_kinematics(model, data)
        g = ids["bar_geom_ids"]
        return all(self._gap(model, data, g[i], g[j]) >= CLEARANCE for i, j in ((0, 1), (0, 2), (1, 2)))

    @staticmethod
    def _gap(model, data, g1: int, g2: int) -> float:
        return float(mujoco.mj_geomDistance(model, data, g1, g2, 1.0, None))

    def judge(self, model: mujoco.MjModel, data: mujoco.MjData) -> JudgeResult:
        ids = self._get_ids(model)
        geoms = ids["bar_geom_ids"]
        touch = {c: set() for c in BARS}              # what each bar touches: other bars, "robot", "table"
        bar_of = {g: c for g, c in zip(geoms, BARS)}
        for c in data.contact[:data.ncon]:
            for g, o in ((int(c.geom1), int(c.geom2)), (int(c.geom2), int(c.geom1))):
                if g in bar_of:
                    b = int(model.geom_bodyid[o])
                    touch[bar_of[g]].add(bar_of.get(o) or ("robot" if b in ids["robot_body_set"] else "table"))
        bars = {}
        for i, color in enumerate(BARS):
            a, dof, g = ids["bar_qpos_adr"][i], ids["bar_dof_adr"][i], geoms[i]
            R = data.geom_xmat[g].reshape(3, 3)
            elev = float(np.degrees(np.arcsin(np.clip(abs(R[2, 0]), 0.0, 1.0))))      # long axis above horizontal
            bottom = float(data.geom_xpos[g][2] - np.abs(R[2]) @ model.geom_size[g])
            v, w = (float(np.linalg.norm(data.qvel[dof + k:dof + k + 3])) for k in (0, 3))
            bars[color] = {"pos": np.round(data.qpos[a:a + 3], 4).tolist(), "elevation_deg": round(elev, 1),
                           "bottom_z": round(bottom, 4), "touching": sorted(touch[color]),
                           "at_rest": v < REST_SPEED and w < REST_ANGSPEED, "released": "robot" not in touch[color]}
        upright = [bars[c]["elevation_deg"] >= 90 - MAX_TILT_DEG and bars[c]["bottom_z"] < 0.008
                   and "table" in touch[c] for c in ("red", "blue")]
        gap = self._gap(model, data, geoms[0], geoms[1])
        beam = bars["orange"]
        beam_ok = bool(beam["elevation_deg"] <= MAX_TILT_DEG and beam["bottom_z"] > PILLAR_LEN - 0.01
                       and touch["orange"] - {"robot"} == {"red", "blue"})
        arch = all(upright) and gap >= MIN_GAP and beam_ok
        calm = all(b["at_rest"] and b["released"] for b in bars.values())
        details = {"bars": bars, "upright": dict(zip(("red", "blue"), map(bool, upright))),
                   "pillar_gap_m": round(gap, 4), "min_gap_m": MIN_GAP, "beam_on_both": beam_ok,
                   "arch_shape": bool(arch), "all_released_and_at_rest": bool(calm)}
        return JudgeResult(success=bool(arch and calm), progress=(sum(upright) + (all(upright) and beam_ok)) / 3,
                           details=details)

    def _get_ids(self, model: mujoco.MjModel) -> dict:
        if self._ids_model is not model:
            ids = self._robot.ids(model)
            joints = [model.joint(f"bar_joint_{c}").id for c in BARS]
            ids["bar_qpos_adr"] = [int(model.jnt_qposadr[j]) for j in joints]
            ids["bar_dof_adr"] = [int(model.jnt_dofadr[j]) for j in joints]
            ids["bar_geom_ids"] = [int(model.geom(f"bar_{c}").id) for c in BARS]
            prefix = self._robot.robot_body_prefix
            ids["robot_body_set"] = {b for b in range(model.nbody) if model.body(b).name.startswith(prefix)}
            self._ids, self._ids_model = ids, model
        return self._ids


for _name in INSTRUCTIONS:
    register(f"arch/{_name}", lambda _n=_name: ArchTask(_n))
