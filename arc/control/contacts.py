"""Contact classification for the gripper: tactile summary and guarded-motion stop detection.

Robot vs world
    A body belongs to the robot if it is ``RobotSpec.base_body`` or one of its descendants in the kinematic
    tree (robust: needs no naming convention), or, if ``RobotSpec.robot_body_prefix`` is non-empty, if its
    name starts with that prefix (catches e.g. a robot pedestal that is the base's parent).

Gripper bodies and finger sides (heuristic)
    The gripper set is ``RobotSpec.gripper_bodies`` plus all their descendants (so listing only the hand
    root is enough). Each gripper body is classified by its name with the robot prefix removed:
    contains "left" -> left finger, contains "right" -> right finger, otherwise -> palm.
    Fallback when no gripper body name contains "left"/"right": the subtree of the body that owns
    ``finger_joints[0]`` is the left finger, the subtree owning ``finger_joints[1]`` is the right finger,
    the remaining gripper bodies are the palm. If ``gripper_bodies`` is empty, the gripper set is the
    subtree of the TCP site's body plus the finger-joint bodies.

"Holding" (tactile, no identity)
    Both the left and the right finger touch the SAME MOVABLE non-robot body (not welded to the world:
    ``body_weldid != 0``; open fingertips resting on the table are not "holding") and the measured opening
    is > ``HOLD_MIN_OPENING_M`` (fingers not fully closed on nothing).

Finger sides
    "left"/"right" are the robot model's names and are NOT consistent across robots (Panda left finger is
    on base -y at yaw 0, the 2F-85 left pad on +y). Agent-facing text should use the count
    ``n_fingers`` ("one finger" / "both fingers") instead of the side.

Guarded-stop semantics (new_unexpected_contacts)
    A contact is "unexpected" if its (robot-side body, other body) pair was not in the baseline taken at
    plan start AND, when the planned TCP translation direction is known, the motion pushes INTO it:
    -dot(direction, n) >= min_approach, n = contact normal pointing from the other geom to the gripper /
    held object. So lifting a just-grasped cube off the table never stops on the (flickering) cube-table
    contact, while descending onto the table, onto a cube, or moving sideways into a wall does stop.

Other-geom categories reported for guarded stops
    "floor" (plane geom or 'floor' in its name), "table" (static and 'table' in the geom/body name),
    "fixture" (any other static geom, i.e. welded to the world), "object" (anything movable).
"""
from __future__ import annotations

import weakref
from dataclasses import dataclass

import mujoco
import numpy as np

from arc.robots.base import RobotSpec

HOLD_MIN_OPENING_M = 0.002
# contacts with penetration distance above this (i.e. only within a positive margin) are ignored
CONTACT_DIST_TOL = 1e-4
# guarded stops: minimum component of the motion direction INTO a new contact (cos 75 deg ~ 0.26)
MIN_APPROACH = 0.25

SIDE_PALM, SIDE_LEFT, SIDE_RIGHT = 0, 1, 2


@dataclass
class _RobotBodies:
    is_robot: np.ndarray          # (nbody,) bool
    side: np.ndarray              # (nbody,) int: -1 = not gripper, else SIDE_*
    tcp_body: int


# model -> {(base_body, gripper_bodies, prefix, finger_joints, tcp_site): classification}
_CACHE: weakref.WeakKeyDictionary[mujoco.MjModel, dict[tuple, _RobotBodies]] = weakref.WeakKeyDictionary()


def _strip(name: str, prefix: str) -> str:
    return name[len(prefix):] if prefix and name.startswith(prefix) else name


def _subtree(model: mujoco.MjModel, root: int) -> set[int]:
    out = {root}
    for b in range(root + 1, model.nbody):  # parents always precede children in MuJoCo's body order
        if int(model.body_parentid[b]) in out:
            out.add(b)
    return out


def robot_bodies(model: mujoco.MjModel, robot: RobotSpec) -> _RobotBodies:
    """Per-body robot / gripper-side classification (cached per model + robot)."""
    key = (robot.base_body, tuple(robot.gripper_bodies), robot.robot_body_prefix,
           tuple(robot.finger_joints), robot.tcp_site)
    per_model = _CACHE.setdefault(model, {})
    cached = per_model.get(key)
    if cached is not None:
        return cached

    ids = robot.ids(model)
    nb = model.nbody
    is_robot = np.zeros(nb, dtype=bool)
    for b in _subtree(model, int(ids["base_body_id"])):
        is_robot[b] = True
    prefix = robot.robot_body_prefix
    if prefix:
        for b in range(1, nb):
            if model.body(b).name.startswith(prefix):
                is_robot[b] = True
    is_robot[0] = False

    tcp_body = int(model.site_bodyid[ids["tcp_site_id"]])
    finger_bodies: list[int] = []
    for jn in robot.finger_joints:
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if j >= 0:
            finger_bodies.append(int(model.jnt_bodyid[j]))

    gripper: set[int] = set()
    if robot.gripper_bodies:
        for b in ids["gripper_body_ids"]:
            gripper |= _subtree(model, int(b))
    else:
        gripper |= _subtree(model, tcp_body)
        for b in finger_bodies:
            gripper |= _subtree(model, b)

    side = np.full(nb, -1, dtype=int)
    for b in gripper:
        name = _strip(model.body(b).name, prefix).lower()
        side[b] = SIDE_LEFT if "left" in name else SIDE_RIGHT if "right" in name else SIDE_PALM
    if not (np.any(side == SIDE_LEFT) and np.any(side == SIDE_RIGHT)) and len(finger_bodies) >= 2:
        for b in gripper:
            side[b] = SIDE_PALM
        for s, fb in ((SIDE_LEFT, finger_bodies[0]), (SIDE_RIGHT, finger_bodies[1])):
            for b in _subtree(model, fb):
                side[b] = s

    out = _RobotBodies(is_robot=is_robot, side=side, tcp_body=tcp_body)
    per_model[key] = out
    return out


def is_movable(model: mujoco.MjModel, body: int) -> bool:
    """True if the body can move relative to the world (it has a joint somewhere up its chain, e.g. a free
    object), False for bodies welded to the world (table, fixtures, the world body)."""
    return int(model.body_weldid[body]) != 0


def _other_category(model: mujoco.MjModel, geom: int) -> str:
    body = int(model.geom_bodyid[geom])
    gname = (model.geom(geom).name or "").lower()
    bname = (model.body(body).name or "").lower()
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE or "floor" in gname or "floor" in bname:
        return "floor"
    static = int(model.body_weldid[body]) == 0
    if static:
        return "table" if ("table" in gname or "table" in bname) else "fixture"
    return "object"


def _active_contacts(model: mujoco.MjModel, data: mujoco.MjData):
    """Yield (index, geom1, geom2, body1, body2) of active geom-geom contacts."""
    for i in range(data.ncon):
        c = data.contact[i]
        if c.exclude != 0 or c.dist > CONTACT_DIST_TOL:
            continue
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 < 0 or g2 < 0:  # flex contacts are not used by our scenes
            continue
        yield i, g1, g2, int(model.geom_bodyid[g1]), int(model.geom_bodyid[g2])


def _normal_to(data: mujoco.MjData, i: int, toward_geom2: bool) -> np.ndarray:
    """World unit normal of contact i pointing toward geom2 (MuJoCo convention) or toward geom1."""
    n = np.asarray(data.contact[i].frame[:3], dtype=float)
    return n if toward_geom2 else -n


def _iter_gripper_world_contacts(model: mujoco.MjModel, data: mujoco.MjData, rb: _RobotBodies):
    """Yield (contact index, gripper body, gripper side, other geom, other body, gripper is geom2) for
    every active contact between a gripper body and a non-robot geom."""
    for i, g1, g2, b1, b2 in _active_contacts(model, data):
        for gb, og, ob, is_g2 in ((b1, g2, b2, False), (b2, g1, b1, True)):
            if rb.side[gb] >= 0 and not rb.is_robot[ob]:
                yield i, gb, int(rb.side[gb]), og, ob, is_g2


def gripper_contacts(model: mujoco.MjModel, data: mujoco.MjData, robot: RobotSpec) -> dict:
    """Tactile summary of the gripper (uses the contacts of the last mj_forward / mj_step).

    Returns:
        {"left_finger": bool, "right_finger": bool, "palm": bool, "holding": bool, "n_fingers": int}
        where each finger/palm flag means "touches some non-robot geom", ``n_fingers`` (0, 1 or 2) counts
        the touching fingers (use it for agent text: left/right differ between robot models), and
        ``holding`` means both fingers touch the same MOVABLE non-robot body while the opening is > 2 mm.
        No identity of the touched body is returned.
    """
    rb = robot_bodies(model, robot)
    touched: dict[int, set[int]] = {SIDE_PALM: set(), SIDE_LEFT: set(), SIDE_RIGHT: set()}
    for _, _, side, _, ob, _ in _iter_gripper_world_contacts(model, data, rb):
        touched[side].add(ob)
    common = {b for b in touched[SIDE_LEFT] & touched[SIDE_RIGHT] if is_movable(model, b)}
    holding = bool(common) and _opening(model, data, robot) > HOLD_MIN_OPENING_M
    left, right = bool(touched[SIDE_LEFT]), bool(touched[SIDE_RIGHT])
    return {
        "left_finger": left,
        "right_finger": right,
        "palm": bool(touched[SIDE_PALM]),
        "holding": holding,
        "n_fingers": int(left) + int(right),
    }


def held_bodies(model: mujoco.MjModel, data: mujoco.MjData, robot: RobotSpec) -> set[int]:
    """Ids of MOVABLE non-robot bodies touched by BOTH fingers (candidates for "the object in the hand").
    Bodies welded to the world (table, fixtures) are never "held".

    Privileged helper for the host (identity is never shown to the agent).
    """
    rb = robot_bodies(model, robot)
    left: set[int] = set()
    right: set[int] = set()
    for _, _, side, _, ob, _ in _iter_gripper_world_contacts(model, data, rb):
        if side == SIDE_LEFT:
            left.add(ob)
        elif side == SIDE_RIGHT:
            right.add(ob)
    if _opening(model, data, robot) <= HOLD_MIN_OPENING_M:
        return set()
    return {b for b in left & right if is_movable(model, b)}


def contact_baseline(model: mujoco.MjModel, data: mujoco.MjData, robot: RobotSpec) -> set:
    """Snapshot of current contacts, to be passed to :func:`new_unexpected_contacts` later.

    Elements are ("g", gripper_body_id, other_body_id) for gripper-vs-world contacts and
    ("h", held_body_id, other_body_id) for contacts of a held object (see below) with the world.
    The set also carries ("held", body_id) markers for the bodies held at baseline time.
    """
    rb = robot_bodies(model, robot)
    base: set = set()
    for _, gb, _, _, ob, _ in _iter_gripper_world_contacts(model, data, rb):
        base.add(("g", gb, ob))
    held = held_bodies(model, data, robot)
    for hb in held:
        base.add(("held", hb))
    if held:
        for key, _, _, _ in _held_world_pairs(model, data, rb, held):
            base.add(key)
    return base


def _held_world_pairs(model, data, rb: _RobotBodies, held: set[int]):
    """Yield (("h", held body, other body), contact index, other geom, held is geom2)."""
    for i, g1, g2, b1, b2 in _active_contacts(model, data):
        for hb, ob, og, is_g2 in ((b1, b2, g2, False), (b2, b1, g1, True)):
            if hb in held and ob not in held and not rb.is_robot[ob]:
                yield ("h", hb, ob), i, og, is_g2


def new_unexpected_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    robot: RobotSpec,
    baseline: set,
    *,
    moving_dir_base: np.ndarray | None = None,
    min_approach: float = MIN_APPROACH,
) -> list[dict]:
    """Contacts present now but not in ``baseline`` (from :func:`contact_baseline` at plan start).

    Detected:
      * a gripper body (hand, fingers) touching a non-robot body it did not touch at baseline (touching
        the object held at baseline is never unexpected);
      * an object that was held (between both fingers) at baseline touching a new non-robot body
        (e.g. a carried cube landing on the table or on another cube) - this makes guarded placing work.

    Args:
        moving_dir_base: unit direction of the planned TCP translation in the base frame (None = unknown /
            pure rotation: every new contact counts). When given, a new contact only counts if the motion
            pushes into it: -dot(moving_dir, n) >= min_approach, n = normal from the other geom toward the
            gripper / held object.

    Returns:
        list of {"body": gripper body name or "held_object", "other": "table"|"floor"|"fixture"|"object",
        "other_body": privileged body name, "pos_base": [x, y, z] contact point in the base frame,
        "approach": -dot(moving_dir, n) or None}. Empty list = nothing new. One entry per new pair.
    """
    rb = robot_bodies(model, robot)
    out: list[dict] = []
    seen: set = set()
    _, bR = robot.base_pose_world(model, data)
    direction = None
    if moving_dir_base is not None:
        v = np.asarray(moving_dir_base, dtype=float).reshape(3)
        nv = float(np.linalg.norm(v))
        direction = bR @ (v / nv) if nv > 1e-9 else None   # world frame

    def approach(i: int, robot_is_g2: bool) -> float | None:
        if direction is None:
            return None
        return float(-np.dot(direction, _normal_to(data, i, robot_is_g2)))

    def entry(body: str, i: int, og: int, ob: int, appr: float | None) -> dict:
        pos = robot.world_to_base(model, data, data.contact[i].pos)
        return {
            "body": body,
            "other": _other_category(model, og),
            "other_body": model.body(ob).name,
            "pos_base": [round(float(x), 4) for x in pos],
            "approach": None if appr is None else round(appr, 3),
        }

    held = {k[1] for k in baseline if k[0] == "held"}
    for i, gb, _, og, ob, is_g2 in _iter_gripper_world_contacts(model, data, rb):
        key = ("g", gb, ob)
        if key in baseline or key in seen or ob in held:   # re-touching the held object is expected
            continue
        appr = approach(i, is_g2)
        if appr is not None and appr < min_approach:     # moving away from / along this contact
            continue
        seen.add(key)
        out.append(entry(model.body(gb).name, i, og, ob, appr))

    if held:
        for key, i, og, is_g2 in _held_world_pairs(model, data, rb, held):
            if key in baseline or key in seen:
                continue
            appr = approach(i, is_g2)
            if appr is not None and appr < min_approach:
                continue
            seen.add(key)
            out.append(entry("held_object", i, og, key[2], appr))
    return out


def _opening(model: mujoco.MjModel, data: mujoco.MjData, robot: RobotSpec) -> float:
    try:
        return float(robot.gripper_opening(model, data))
    except NotImplementedError:
        # rough fallback: summed finger joint positions (exact for prismatic fingers like the Panda's)
        adr = robot.ids(model)["finger_qpos_adr"]
        return float(np.sum(data.qpos[adr]))
