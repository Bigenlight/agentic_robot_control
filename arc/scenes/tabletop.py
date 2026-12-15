"""Tabletop family: Franka Panda (mujoco_menagerie) on a wooden table with RoboCasa objaverse objects.

World frame == robot base frame: the Panda's `link0` sits at the origin on the table top, so the table
surface is z = 0 in the base frame (table_height() = 0.0). +x points away from the robot over the table.

Tasks (registered at import):
  tabletop/apple_in_bowl   pick the apple, place it in the bowl (distractor: banana)
  tabletop/can_on_plate    pick the purple soda can, stand it upright on the plate (distractors: mug, orange)
  tabletop/fruits_in_bowl  put the apple AND the lemon into the (larger) bowl (distractors: can, cereal box)

RoboCasa object models are attached unmodified on disk and fixed in code when loaded:
  * collision meshes -> render group 3, invisible (objaverse apple/banana ship them red in group 0),
  * mass: visual mesh and the helper `reg_bbox` box contributed mass too (density on every geom); the
    visual geom now has density 0, `reg_bbox` is removed and the collision density is set so that the
    body has a realistic total mass (apple ~0.15 kg, bowl ~0.3 kg, ...),
  * optional uniform scale (e.g. the apple is scaled to ~6 cm so it fits the 8 cm gripper with margin),
  * condim 4 (torsional friction) so a pinched object does not pivot around the finger axis, and
    stiffer contacts with priority over the robot/table geoms (see OBJECT_SOLREF),
  * bowls: an invisible base disc (group 3) holds half of the mass and widens the collision foot to 0.5 of
    the half width (ObjectDef.ballast / foot_frac), so a fruit landing on the rim no longer tips the bowl
    onto its rim for good (the RoboCasa bowl has a narrow foot under a high centre of mass).

Judges are privileged (exact poses + contacts): "in the bowl" = centre within ~0.72 of the bowl radius,
not touching table/floor, resting on the bowl (or on the other fruit that is itself in the bowl), released
by the gripper and nearly at rest; "on the plate" = upright (< 15 deg tilt) on the plate, released, at rest.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from arc.robots import panda as panda_mod
from arc.robots.base import RobotSpec
from arc.scenes.base import CameraInfo, JudgeResult, Task
from arc.scenes.registry import register

ASSET_DIR = Path(__file__).resolve().parents[2] / "assets" / "tabletop"
OBJ_DIR = ASSET_DIR / "objects"
TEX_DIR = ASSET_DIR / "textures"

ROBOT_PREFIX = "panda/"
TABLE_Z = 0.0                     # table surface in the base (= world) frame
TABLE_X = (-0.32, 1.00)           # table extent along x
TABLE_HALF_Y = 0.75
FLOOR_Z = -0.76

# Object centres are sampled in this rectangle (base frame), and each object's footprint circle must stay
# inside PLACE_FOOTPRINT. Chosen so that every placement is reachable with top-down grasps at any yaw
# (IK checked) and fully visible in the `top` camera without the arm (at home) occluding it.
PLACE_X = (0.40, 0.66)
PLACE_Y = (-0.26, 0.26)
PLACE_FOOTPRINT_X = (0.32, 0.74)
PLACE_FOOTPRINT_Y = (-0.34, 0.34)
MIN_GAP = 0.035                   # free space between footprint circles of two objects

# TCP box (base frame). Every point of it is reachable top-down at any yaw (modulo pi; checked with
# arc.control.ik on a 7x9x5 grid x 8 yaws). z_lo = 0.012: the fingertips are then ~3 mm above the table.
WORKSPACE_LO = [0.25, -0.32, 0.012]
WORKSPACE_HI = [0.68, 0.32, 0.36]


# ---------------------------------------------------------------------------------------------------
# Object catalogue
# ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ObjectDef:
    folder: str          # sub-folder of assets/tabletop/objects
    mass: float          # kg (realistic)
    scale: float = 1.0   # uniform scale applied to the RoboCasa model
    graspable: bool = True
    # Base disc: an invisible disc at the bottom centre carrying `ballast` x mass (a bottom-heavy object; 0 = mass
    # spread over the collision volume only). foot_frac > 0: the disc also collides and has radius
    # foot_frac x min(half_x, half_y), i.e. it widens the object's effective foot (support polygon).
    ballast: float = 0.0
    foot_frac: float = 0.0


CATALOG: dict[str, ObjectDef] = {
    "apple": ObjectDef("apple", mass=0.15, scale=0.90),
    "lemon": ObjectDef("lemon", mass=0.12, scale=0.95),
    "orange": ObjectDef("orange", mass=0.16, scale=0.92),
    "banana": ObjectDef("banana", mass=0.12),
    "can": ObjectDef("can", mass=0.20),
    "mug": ObjectDef("mug", mass=0.30, graspable=False),
    "cereal_box": ObjectDef("cereal_box", mass=0.25, graspable=False),
    # Bowls: bottom-heavy (half the mass in the base disc) with a foot widened from ~0.28 to 0.5 of the half width.
    # The RoboCasa bowl alone (COM 2.8 cm above a 1.8 cm-radius foot) tipped onto its rim (42 deg) when a fruit
    # landed on the inner wall and stayed there with the fruit inside; tests/test_scene_tabletop.py::test_bowl_does_not_stay_tipped.
    "bowl": ObjectDef("bowl", mass=0.30, graspable=False, ballast=0.5, foot_frac=0.5),
    "bowl_large": ObjectDef("bowl", mass=0.40, scale=1.35, graspable=False, ballast=0.5, foot_frac=0.5),  # 2 fruits
    "plate": ObjectDef("plate", mass=0.35, graspable=False),
}

OBJECT_FRICTION = [1.0, 0.01, 0.0002]
OBJECT_CONDIM = 4
# Stiffer-than-default contacts: MuJoCo's penetration under a squeeze force F on a body of effective mass M
# is ~ (F/M) * (1-d) * d * timeconst^2; the fingers are light (0.12 kg incl. armature), so the default
# (0.02, 0.9/0.95) let the pads sink ~4 mm into a grasped object. These give < 0.5 mm.
OBJECT_SOLREF = [0.01, 1.0]
OBJECT_SOLIMP = [0.95, 0.99, 0.001, 0.5, 2.0]
# Ballast disc (see ObjectDef.ballast): radius / half height as fractions of the bbox half extents (the bowl's
# foot ring has a radius of ~0.28 of its half width, so the disc lies within the foot).
BALLAST_RADIUS_FRAC = 0.25
BALLAST_HALF_HEIGHT_FRAC = 0.1


def _abs_asset_paths(spec: mujoco.MjSpec) -> None:
    base = Path(spec.modelfiledir)
    for mesh in spec.meshes:
        if mesh.file and not Path(mesh.file).is_absolute():
            mesh.file = str(base / spec.meshdir / mesh.file)
    for tex in spec.textures:
        if tex.file and not Path(tex.file).is_absolute():
            tex.file = str(base / spec.texturedir / tex.file)
    spec.meshdir = ""
    spec.texturedir = ""


def _is_visual(g) -> bool:
    return g.contype == 0 and g.conaffinity == 0


def _base_disc_geometry(d: ObjectDef, half: np.ndarray) -> tuple[float, float]:
    """(radius, half height) of the base disc (see ObjectDef) for an object with bbox half extents `half`."""
    frac = d.foot_frac if d.foot_frac > 0 else BALLAST_RADIUS_FRAC
    return frac * float(min(half[0], half[1])), BALLAST_HALF_HEIGHT_FRAC * float(half[2])


def _load_object_spec(key: str, scale: float, collision_density: float,
                      ballast_density: float = 0.0) -> tuple[mujoco.MjSpec, np.ndarray]:
    """RoboCasa model.xml -> fixed MjSpec (see module docstring). Returns (spec, bbox half extents)."""
    d = CATALOG[key]
    spec = mujoco.MjSpec.from_file(str(OBJ_DIR / d.folder / "model.xml"))
    _abs_asset_paths(spec)
    for mesh in spec.meshes:
        mesh.scale = np.asarray(mesh.scale) * scale
    body = spec.body("object")
    half = None
    for g in list(body.geoms):
        if g.name == "reg_bbox":
            half = np.asarray(g.size, float) * scale
            spec.delete(g)
            continue
        if _is_visual(g):
            g.density = 0.0
            g.group = 1
            g.solref = [0.02, 1.0]
            g.solimp = [0.9, 0.95, 0.001, 0.5, 2.0]
        else:
            g.group = 3
            g.rgba = [0.5, 0.5, 0.5, 0.0]
            g.density = collision_density
            g.friction = OBJECT_FRICTION
            g.condim = OBJECT_CONDIM
            g.priority = 1          # these contact parameters win against the gripper / table geoms
            g.solref = OBJECT_SOLREF
            g.solimp = OBJECT_SOLIMP
    if half is None:
        raise ValueError(f"{key}: model.xml has no reg_bbox geom")
    if ballast_density > 0.0 or d.foot_frac > 0.0:
        # hidden group, transparent; bottom flush with the bbox bottom (the bbox is centred on the body origin)
        r, hh = _base_disc_geometry(d, half)
        g = body.add_geom(name="base_disc", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, hh, 0.0],
                          pos=[0.0, 0.0, -float(half[2]) + hh], group=3, rgba=[0.0, 0.0, 0.0, 0.0],
                          density=ballast_density)
        if d.foot_frac > 0.0:
            g.friction = OBJECT_FRICTION
            g.condim = OBJECT_CONDIM
            g.priority = 1
            g.solref = OBJECT_SOLREF
            g.solimp = OBJECT_SOLIMP
        else:
            g.contype = 0
            g.conaffinity = 0
    return spec, half


@functools.lru_cache(maxsize=None)
def object_info(key: str) -> dict:
    """Scaled geometry + densities giving the catalogue mass (cached; compiles the object once).
    density: collision-geom density; ballast_density: density of the ballast disc (0 = none)."""
    d = CATALOG[key]
    spec, half = _load_object_spec(key, d.scale, 1.0)
    m = spec.compile()
    bid = m.body("object").id
    vol = float(m.body_mass[bid])  # density 1 -> mass == collision volume
    r, hh = _base_disc_geometry(d, half)
    ballast_density = d.ballast * d.mass / (math.pi * r * r * 2 * hh) if d.ballast > 0 else 0.0
    return dict(half=half, density=(1.0 - d.ballast) * d.mass / vol, ballast_density=ballast_density,
                radius=float(np.hypot(half[0], half[1])), mass=d.mass, graspable=d.graspable)


def add_object(world: mujoco.MjSpec, name: str, key: str) -> None:
    """Attach catalogue object `key` as free body `name` (inner geometry body `<name>/object`)."""
    info = object_info(key)
    d = CATALOG[key]
    spec, _ = _load_object_spec(key, d.scale, info["density"], info["ballast_density"])
    outer = world.worldbody.add_body(name=name, pos=[0.0, 0.0, 1.0])
    outer.add_freejoint(name=f"{name}/joint")
    outer.add_frame().attach_body(spec.body("object"), f"{name}/", "")


# ---------------------------------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------------------------------
def _look_at_xyaxes(pos, target, up=(0.0, 0.0, 1.0)) -> list[float]:
    pos, target, up = (np.asarray(v, float) for v in (pos, target, up))
    f = target - pos
    f /= np.linalg.norm(f)
    right = np.cross(f, up)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, f)
    return [*right.tolist(), *cam_up.tolist()]


@dataclass(frozen=True)
class CamDef:
    name: str
    label: str
    pos: tuple
    xyaxes: tuple
    fovy: float
    description: str


def _xy(v) -> tuple:
    return tuple(round(float(x), 6) for x in v)


FIXED_CAMERAS = [
    CamDef("front_cam", "front", (1.02, 0.0, 0.80),
           _xy(_look_at_xyaxes((1.02, 0.0, 0.80), (0.42, 0.0, 0.10))), 45.0,
           "Oblique view from the far side of the table, facing the robot: the robot base is at the far "
           "end of the table, image left = robot's right (-y), image right = robot's left (+y)."),
    CamDef("top_cam", "top", (0.54, 0.0, 0.95), (0.0, -1.0, 0.0, 1.0, 0.0, 0.0), 31.0,
           "Overhead view looking straight down at the work area: image up = +x (away from the robot), "
           "image right = -y (robot's right); the robot base is below the bottom edge of the image."),
    CamDef("side_cam", "side", (0.50, 0.82, 0.55),
           _xy(_look_at_xyaxes((0.50, 0.82, 0.55), (0.47, 0.0, 0.12))), 45.0,
           "View from the robot's left side (+y) looking across the table towards -y: image left = +x "
           "(away from the robot), image right = towards the robot."),
]
WRIST_DESCRIPTION = (
    "Camera on the gripper looking along the approach direction (straight down for top-down poses); "
    "the two fingertips are visible at the bottom edge of the image. At yaw = 0 image up = +x and "
    "image right = -y (same orientation as the top camera); the image rotates with the gripper yaw.")


def _scene_xml(model_name: str) -> str:
    tx0, tx1 = TABLE_X
    tcx, thx = (tx0 + tx1) / 2, (tx1 - tx0) / 2
    leg_h = (TABLE_Z - 0.04 - FLOOR_Z) / 2
    leg_z = FLOOR_Z + leg_h
    legs = "\n".join(
        f'      <geom name="table_leg{i}" type="box" size="0.03 0.03 {leg_h:.4f}" '
        f'pos="{sx * (thx - 0.06):.4f} {sy * (TABLE_HALF_Y - 0.06):.4f} {leg_z - 0.0:.4f}" material="mat_leg"/>'
        for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]))
    cams = "\n".join(
        f'    <camera name="{c.name}" pos="{c.pos[0]} {c.pos[1]} {c.pos[2]}" '
        f'xyaxes="{" ".join(str(v) for v in c.xyaxes)}" fovy="{c.fovy}"/>' for c in FIXED_CAMERAS)
    return f"""
<mujoco model="{model_name}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual>
    <global offwidth="1280" offheight="960" azimuth="160" elevation="-22"/>
    <headlight ambient="0.32 0.32 0.32" diffuse="0.30 0.30 0.30" specular="0 0 0"/>
    <quality shadowsize="4096" offsamples="8"/>
    <map znear="0.01" zfar="30" shadowclip="2.0" shadowscale="0.6" haze="0.15"/>
  </visual>
  <statistic center="0.35 0 0.2" extent="1.2"/>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.86 0.89 0.93" rgb2="0.52 0.56 0.62"
             width="512" height="512"/>
    <texture name="tex_table" type="2d" file="{TEX_DIR / 'table_wood.png'}"/>
    <material name="mat_table" texture="tex_table" texrepeat="1 1" texuniform="false"
              specular="0.15" shininess="0.25" reflectance="0.03"/>
    <texture name="tex_floor" type="2d" file="{TEX_DIR / 'floor_tiles.png'}"/>
    <material name="mat_floor" texture="tex_floor" texrepeat="0.8 0.8" texuniform="true"
              specular="0.2" reflectance="0.05"/>
    <texture name="tex_wall" type="2d" file="{TEX_DIR / 'wall_plaster.png'}"/>
    <material name="mat_wall" texture="tex_wall" texrepeat="0.6 0.6" texuniform="true" specular="0.05"/>
    <material name="mat_leg" rgba="0.22 0.22 0.24 1" specular="0.5" shininess="0.6"/>
  </asset>
  <worldbody>
    <light name="key" pos="1.2 -0.8 2.4" dir="-0.45 0.3 -1" directional="false" castshadow="true"
           cutoff="50" exponent="2" diffuse="0.75 0.73 0.70" specular="0.25 0.25 0.25" attenuation="1 0 0"/>
    <light name="fill" pos="-0.4 1.4 1.8" dir="0.35 -0.55 -1" directional="true" castshadow="false"
           diffuse="0.28 0.29 0.32" specular="0 0 0"/>
    <geom name="floor" type="plane" pos="0 0 {FLOOR_Z}" size="5 5 0.05" material="mat_floor"/>
    <geom name="wall_back" type="plane" pos="-1.25 0 0.84" zaxis="1 0 0" size="1.6 5 0.05" material="mat_wall"/>
    <geom name="wall_side" type="plane" pos="0 -2.2 0.84" zaxis="0 1 0" size="5 1.6 0.05" material="mat_wall"/>
    <body name="table" pos="{tcx:.4f} 0 {TABLE_Z}">
      <geom name="table_top" type="box" size="{thx:.4f} {TABLE_HALF_Y} 0.02" pos="0 0 -0.02"
            material="mat_table" friction="0.8 0.005 0.0001"/>
{legs}
    </body>
{cams}
  </worldbody>
</mujoco>
"""


def build_scene(model_name: str, objects: list[tuple[str, str]]) -> tuple[mujoco.MjModel, RobotSpec]:
    """Compile table + Panda + objects [(body_name, catalogue_key), ...]."""
    world = mujoco.MjSpec.from_string(_scene_xml(model_name))
    robot = panda_mod.add_panda(world, ROBOT_PREFIX, pos=(0.0, 0.0, TABLE_Z))
    for name, key in objects:
        add_object(world, name, key)
    return world.compile(), robot


# ---------------------------------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------------------------------
@dataclass
class _Ids:
    robot_bodies: set
    obj_body: dict          # name -> inner geometry body id
    obj_qpos: dict          # name -> qpos address of the free joint
    obj_dof: dict           # name -> dof address of the free joint
    body_obj: dict          # inner geometry body id -> object name
    table_body: int


class TabletopTask(Task):
    """Shared scene, cameras, randomised placement and helpers. Subclasses set name/instruction/objects."""

    name = "tabletop/base"
    instruction = ""
    # (body name, catalogue key); receptacles first so they get placed first
    objects: list[tuple[str, str]] = []
    # bodies whose placement is restricted to a sub-rectangle {name: ((x0, x1), (y0, y1))}
    place_regions: dict = {}

    def __init__(self) -> None:
        self._robot = panda_mod.panda_spec(ROBOT_PREFIX)
        self._ids: _Ids | None = None
        self._ids_model = None

    # ---- contract -----------------------------------------------------------------------------
    def build_model(self) -> mujoco.MjModel:
        model, robot = build_scene(self.name.replace("/", "_"), self.objects)
        self._robot = robot
        return model

    def robot(self) -> RobotSpec:
        return self._robot

    def cameras(self) -> list[CameraInfo]:
        fixed = {c.label: c for c in FIXED_CAMERAS}
        return [
            CameraInfo(fixed["front"].name, "front", fixed["front"].description),
            CameraInfo(fixed["top"].name, "top", fixed["top"].description),
            CameraInfo(ROBOT_PREFIX + panda_mod.WRIST_CAMERA, "wrist", WRIST_DESCRIPTION, moving=True),
            CameraInfo(fixed["side"].name, "side", fixed["side"].description),
        ]

    def default_cameras(self) -> list[str]:
        return ["front", "top", "wrist"]

    def workspace_bounds(self) -> tuple[list[float], list[float]]:
        return list(WORKSPACE_LO), list(WORKSPACE_HI)

    def table_height(self) -> float:
        return TABLE_Z

    def settle_steps(self) -> int:
        return 400

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> None:
        mujoco.mj_resetData(model, data)
        panda_mod.set_home(model, data, self._robot, gripper_open=True)
        ids = self._get_ids(model)
        for (name, key), (x, y, yaw) in zip(self.objects, self._sample_layout(rng)):
            half = object_info(key)["half"]
            a = ids.obj_qpos[name]
            data.qpos[a:a + 3] = [x, y, TABLE_Z + half[2] + 0.002]
            data.qpos[a + 3:a + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
            data.qvel[ids.obj_dof[name]:ids.obj_dof[name] + 6] = 0.0
        mujoco.mj_forward(model, data)

    # ---- placement ----------------------------------------------------------------------------
    def _sample_layout(self, rng: np.random.Generator) -> list[tuple[float, float, float]]:
        radii = [object_info(k)["radius"] for _, k in self.objects]
        for _attempt in range(200):
            placed: list[tuple[float, float, float]] = []
            ok = True
            for (name, _key), r in zip(self.objects, radii):
                (x0, x1), (y0, y1) = self.place_regions.get(name, (PLACE_X, PLACE_Y))
                x0 = max(x0, PLACE_FOOTPRINT_X[0] + r)
                x1 = min(x1, PLACE_FOOTPRINT_X[1] - r)
                y0 = max(y0, PLACE_FOOTPRINT_Y[0] + r)
                y1 = min(y1, PLACE_FOOTPRINT_Y[1] - r)
                for _ in range(100):
                    x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
                    if all(math.hypot(x - px, y - py) >= r + pr + MIN_GAP
                           for (px, py, _), pr in zip(placed, radii)):
                        placed.append((x, y, float(rng.uniform(-math.pi, math.pi))))
                        break
                else:
                    ok = False
                    break
            if ok:
                return placed
        raise RuntimeError(f"{self.name}: could not place objects without overlap")

    # ---- privileged helpers -------------------------------------------------------------------
    def _get_ids(self, model: mujoco.MjModel) -> _Ids:
        if self._ids is None or self._ids_model is not model:
            robot_bodies = {b for b in range(model.nbody) if model.body(b).name.startswith(ROBOT_PREFIX)}
            obj_body, obj_qpos, obj_dof = {}, {}, {}
            for name, _ in self.objects:
                obj_body[name] = model.body(f"{name}/object").id
                j = model.joint(f"{name}/joint").id
                obj_qpos[name] = int(model.jnt_qposadr[j])
                obj_dof[name] = int(model.jnt_dofadr[j])
            self._ids = _Ids(robot_bodies, obj_body, obj_qpos, obj_dof,
                             {b: n for n, b in obj_body.items()}, model.body("table").id)
            self._ids_model = model
        return self._ids

    def _obj_state(self, model, data, name: str) -> dict:
        ids = self._get_ids(model)
        b = ids.obj_body[name]
        dof = ids.obj_dof[name]
        R = data.xmat[b].reshape(3, 3)
        return dict(pos=data.xpos[b].copy(), up=R[:, 2].copy(),
                    speed=float(np.linalg.norm(data.qvel[dof:dof + 3])),
                    angspeed=float(np.linalg.norm(data.qvel[dof + 3:dof + 6])))

    def _contacts(self, model, data, name: str) -> set[str]:
        """What the object touches: other object names, 'robot', 'table' or 'world' (floor/walls)."""
        ids = self._get_ids(model)
        b = ids.obj_body[name]
        out: set[str] = set()
        for i in range(data.ncon):
            c = data.contact[i]
            b1, b2 = model.geom_bodyid[c.geom[0]], model.geom_bodyid[c.geom[1]]
            if b1 == b:
                other = b2
            elif b2 == b:
                other = b1
            else:
                continue
            if other in ids.robot_bodies:
                out.add("robot")
            elif other in ids.body_obj:
                out.add(ids.body_obj[other])
            elif other == ids.table_body:
                out.add("table")
            else:
                out.add("world")
        return out

    def _touching_robot(self, model, data, name: str) -> bool:
        return "robot" in self._contacts(model, data, name)

    def _in_container(self, model, data, items: tuple[str, ...], container: str, *,
                      radius_frac: float = 0.72) -> tuple[dict, dict]:
        """For each item: is it inside the container?  Inside = centre horizontally within radius_frac of the
        container radius, centre no higher than rim + its half height, NOT touching the table/floor, and
        resting on the container (or on another item that is itself inside); container upright."""
        co = self._obj_state(model, data, container)
        co_half = object_info(self._key(container))["half"]
        r_in = radius_frac * min(co_half[0], co_half[1])
        bottom = co["pos"][2] - co_half[2]
        geo, touch, det = {}, {}, {}
        for item in items:
            it = self._obj_state(model, data, item)
            it_half = object_info(self._key(item))["half"]
            dxy = float(np.hypot(*(it["pos"][:2] - co["pos"][:2])))
            rel_z = float(it["pos"][2] - bottom)
            z_lim = float(2 * co_half[2] + it_half[2])
            touch[item] = self._contacts(model, data, item)
            geo[item] = (dxy <= r_in and rel_z <= z_lim and co["up"][2] > 0.85
                         and not ({"table", "world"} & touch[item]))
            det[item] = dict(dxy=round(dxy, 4), r_in=round(r_in, 4), rel_z=round(rel_z, 4),
                             z_limit=round(z_lim, 4), container_up=round(float(co["up"][2]), 3),
                             touches=sorted(touch[item]))
        inside = {}
        for item in items:
            supported = container in touch[item] or any(
                o in touch[item] and geo[o] and container in touch[o] for o in items if o != item)
            inside[item] = bool(geo[item] and supported)
        return inside, det

    def _key(self, name: str) -> str:
        return dict(self.objects)[name]

    def _placed(self, model, data, item: str, ok_geom: bool, det: dict) -> tuple[bool, dict]:
        """ok_geom + released (no robot contact) + nearly at rest."""
        st = self._obj_state(model, data, item)
        touching = self._touching_robot(model, data, item)
        at_rest = st["speed"] < 0.05 and st["angspeed"] < 1.0
        det = dict(det, touching_robot=touching, speed=round(st["speed"], 4),
                   pos=[round(float(v), 4) for v in st["pos"]])
        return bool(ok_geom and not touching and at_rest), det

    def _lifted(self, model, data, item: str) -> bool:
        st = self._obj_state(model, data, item)
        half = object_info(self._key(item))["half"]
        return bool(st["pos"][2] - TABLE_Z > half[2] + 0.03 and self._touching_robot(model, data, item))

    # privileged test helper: pose an item resting at the success configuration
    def success_pose(self, model, data) -> None:  # pragma: no cover - overridden
        raise NotImplementedError


class AppleInBowl(TabletopTask):
    name = "tabletop/apple_in_bowl"
    instruction = "Pick up the red apple and put it in the bowl."
    max_finish_hint = "The apple lies inside the bowl and the gripper has let go of it."
    objects = [("bowl", "bowl"), ("apple", "apple"), ("banana", "banana")]

    def judge(self, model, data) -> JudgeResult:
        inside, det = self._in_container(model, data, ("apple",), "bowl")
        inside = inside["apple"]
        success, det = self._placed(model, data, "apple", inside, det["apple"])
        progress = 1.0 if success else 0.75 if inside else 0.4 if self._lifted(model, data, "apple") else 0.0
        return JudgeResult(success, progress, det)

    def success_pose(self, model, data) -> None:
        _drop_into(self, model, data, "apple", "bowl", (0.0, 0.0))


class CanOnPlate(TabletopTask):
    name = "tabletop/can_on_plate"
    instruction = "Pick up the purple soda can and stand it upright on the white plate."
    max_finish_hint = "The can stands upright on the plate and the gripper has let go of it."
    objects = [("plate", "plate"), ("can", "can"), ("mug", "mug"), ("orange", "orange")]

    def judge(self, model, data) -> JudgeResult:
        can = self._obj_state(model, data, "can")
        plate = self._obj_state(model, data, "plate")
        can_half = object_info("can")["half"]
        plate_half = object_info("plate")["half"]
        dxy = float(np.hypot(*(can["pos"][:2] - plate["pos"][:2])))
        r_ok = plate_half[0] - 0.025
        rel_z = float(can["pos"][2] - (plate["pos"][2] - plate_half[2]))   # above the plate's underside
        upright = float(can["up"][2])
        on = dxy <= r_ok and upright > math.cos(math.radians(15)) and \
            can_half[2] - 0.005 <= rel_z <= can_half[2] + 2 * plate_half[2] + 0.012
        det = dict(dxy=round(dxy, 4), r_ok=round(r_ok, 4), rel_z=round(rel_z, 4), upright=round(upright, 3))
        success, det = self._placed(model, data, "can", on, det)
        progress = 1.0 if success else 0.75 if on else 0.4 if self._lifted(model, data, "can") else 0.0
        return JudgeResult(success, progress, det)

    def success_pose(self, model, data) -> None:
        _drop_into(self, model, data, "can", "plate", (0.0, 0.0))


class FruitsInBowl(TabletopTask):
    name = "tabletop/fruits_in_bowl"
    instruction = "Put both the red apple and the yellow lemon into the bowl."
    max_finish_hint = "The apple and the lemon both lie inside the bowl and the gripper has let go."
    objects = [("bowl", "bowl_large"), ("apple", "apple"), ("lemon", "lemon"), ("can", "can"),
               ("cereal_box", "cereal_box")]

    def judge(self, model, data) -> JudgeResult:
        inside, det = self._in_container(model, data, ("apple", "lemon"), "bowl", radius_frac=0.75)
        res = []
        for item in ("apple", "lemon"):
            ok, det[item] = self._placed(model, data, item, inside[item], det[item])
            res.append(ok)
        success = all(res)
        progress = 1.0 if success else 0.5 * sum(res)
        return JudgeResult(success, progress, det)

    def success_pose(self, model, data) -> None:
        _drop_into(self, model, data, "apple", "bowl", (-0.033, 0.0))
        _drop_into(self, model, data, "lemon", "bowl", (0.035, 0.0))


def _drop_into(task: TabletopTask, model, data, item: str, container: str, offset_xy) -> None:
    """Privileged: put `item` just above the centre (+offset) of `container`, at rest (caller steps)."""
    ids = task._get_ids(model)
    co = task._obj_state(model, data, container)
    co_half = object_info(task._key(container))["half"]
    it_half = object_info(task._key(item))["half"]
    a = ids.obj_qpos[item]
    z = co["pos"][2] - co_half[2] + 0.012 + it_half[2] + 0.01
    data.qpos[a:a + 3] = [co["pos"][0] + offset_xy[0], co["pos"][1] + offset_xy[1], z]
    data.qpos[a + 3:a + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[ids.obj_dof[item]:ids.obj_dof[item] + 6] = 0.0
    mujoco.mj_forward(model, data)


for _cls in (AppleInBowl, CanOnPlate, FruitsInBowl):
    register(_cls.name, _cls)
